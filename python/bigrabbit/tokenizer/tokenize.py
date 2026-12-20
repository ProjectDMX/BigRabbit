from __future__ import annotations

import json
import re
import threading
from bisect import bisect_left
from functools import cached_property
from typing import Any, List

import torch

from bigrabbit.message import TokenizeMsg, UserMsg
from bigrabbit.mm.media import image_parts
from bigrabbit.models.register import text_protocol
from bigrabbit.utils import init_logger, load_checkpoint_module
from transformers import PreTrainedTokenizerBase

from .effort import (
    EffortBudget,
    EffortProfile,
    ThinkingProfile,
    probe_effort_profile,
    probe_thinking_profile,
    quantize_effort,
)
from .qwen4 import Qwen4Encoder

logger = init_logger(__name__)


def resolve_thinking_mode(chat_template_kwargs: dict[str, Any] | None, tools: Any | None) -> str:
    """Resolve DeepSeek-V4's thinking mode (``"thinking"`` or ``"chat"``) for a chat
    request. Thinking is on when tools are offered (dsv4 only emits well-formed tool
    calls in thinking mode) or when the caller requests it via ``chat_template_kwargs``.
    """
    ctk = chat_template_kwargs or {}
    mode = str(ctk.get("thinking_mode") or "chat")
    if tools or ctk.get("enable_thinking") or ctk.get("thinking"):
        mode = "thinking"
    if mode not in ("chat", "thinking"):
        mode = "chat"
    return mode


_EFFORT_PROBE_MESSAGES = [{"role": "user", "content": "ping"}]


class TokenizeManager:
    """Renders chat requests with the prompt encoder the model's registered text
    protocol binds, and tokenizes them."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, model_path: str,
                 text_model_only: bool = False, mmproj: str | None = None) -> None:
        self.tokenizer = tokenizer
        self.model_path = model_path
        self.text_model_only = text_model_only
        self.mmproj = mmproj
        self.encoder = _ENCODERS[text_protocol(model_path).encoder](tokenizer, model_path)

    @cached_property
    def mm_processor(self):
        from bigrabbit.mm.processor import get_mm_processor

        return get_mm_processor(self.model_path, self.text_model_only, self.mmproj)

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:
        return [self.encode(msg).input_ids for msg in msgs]

    def encode(self, msg: TokenizeMsg) -> UserMsg:
        chat = isinstance(msg.text, list)
        parts = image_parts(msg.text) if chat else []
        kwargs = msg.chat_template_kwargs or {}
        if parts:
            if self.mm_processor is None:
                raise ValueError("this model does not accept images")
            # A protocol may reorder parallel tool results. Its tokens and pictures must follow
            # the same normalized conversation.
            prompt, rendered = self.encoder.render_images(msg.text, msg.tools, kwargs)
            if len(rendered) != len(parts):
                raise ValueError(f"prompt renders {len(rendered)} images for {len(parts)} image parts")
            parts = rendered
        elif chat and hasattr(self.encoder, "render_tokens"):
            prompt = self.encoder.render_tokens(msg.text, msg.tools, kwargs)
        else:
            prompt = self.render_prompt(msg)
        if isinstance(prompt, str):
            templated = chat and self.encoder.owns_special_tokens
            input_ids = self.tokenizer.encode(prompt, return_tensors="pt",
                                              add_special_tokens=not templated).view(-1).int()
        else:
            input_ids = torch.tensor(prompt, dtype=torch.int32)
        media = None
        if parts:
            if any("data" not in part for part in parts):
                raise ValueError("provide images as image content parts")
            input_ids, media = self.mm_processor.apply(input_ids, [part["data"] for part in parts])
        spans = self._tool_spans(msg, prompt, input_ids) if chat else None
        roles = self._prompt_roles(msg, prompt, input_ids, spans) if chat else None
        rejected = None
        if msg.replay:
            if msg.replay["edits"]:
                from .replay import apply_edits

                input_ids, spans, roles, media = apply_edits(
                    self, input_ids, spans, roles, media, msg.replay["edits"])
            rejected = {}
            for call in msg.replay["functions"]:
                args = call.get("arguments", {})
                rejected.setdefault(call["name"], []).append(json.loads(args) if isinstance(args, str) else args)
        return UserMsg(msg.uid, input_ids, msg.sampling_params, cache_group=msg.cache_group,
                       mm_input=media, tool_spans=spans, rejected_calls=rejected,
                       tools=msg.parser_tools or msg.tools, prompt_roles=roles)

    @cached_property
    def _chat_headers(self):
        def encode(s):
            return self.tokenizer.encode(s, add_special_tokens=False)
        headers = {role: encode(f"<|im_start|>{role}\n") for role in ("user", "system")}
        return headers, encode("<|im_end|>")[0]

    @cached_property
    def _glm_role_ids(self):
        tags = ("system", "user", "assistant", "observation")
        ids = {role: self.tokenizer.encode(f"<|{role}|>", add_special_tokens=False) for role in tags}
        if any(len(seq) != 1 for seq in ids.values()):
            return None
        roles = {role: seq[0] for role, seq in ids.items()}
        return roles if len(set(roles.values())) == len(tags) else None

    def _prompt_roles(self, msg, prompt, ids, tool_spans):
        """Label prompt message bodies after image expansion. The final assistant turn is open."""
        # GLM turns can quote ChatML. Its final assistant header is a single control.
        if isinstance(prompt, str) and "<|assistant|>" in prompt and self._glm_role_ids is not None:
            roles = self._glm_prompt_roles(msg, prompt, ids, tool_spans)
        elif isinstance(prompt, str) and "<|im_start|>" not in prompt:
            return None
        else:
            roles = self._chatml_prompt_roles(msg, prompt, ids, tool_spans)
        if roles and msg.context_messages:
            # Keep the model prompt intact. Only exclude harness context from user
            # authority when the template preserved the individual user turns.
            users = [i for i, m in enumerate(msg.text) if m["role"] == "user"]
            turns = [span for span in roles if span[2] == "user"]
            if len(users) == len(turns):
                context = {span for i, span in zip(users, turns) if i in msg.context_messages}
                roles = [span for span in roles if span not in context]
        return roles

    def _chatml_prompt_roles(self, msg, prompt, ids, tool_spans):
        headers, end_id = self._chat_headers
        start_id = headers["user"][0]
        tokens = ids.numpy()
        boundaries = ((tokens == start_id) | (tokens == end_id)).nonzero()[0].tolist()
        if isinstance(prompt, str):
            boundaries = self._template_boundaries(msg, prompt, boundaries)
        if len(boundaries) % 2 != 1:
            return None
        tool_starts = [a for a, _ in tool_spans or ()]
        roles = []
        for start, end in zip(boundaries[::2], boundaries[1::2]):
            if tokens[start] != start_id or tokens[end] != end_id:
                return None
            # Some templates wrap a run of tool results in a user turn.
            if bisect_left(tool_starts, start) != bisect_left(tool_starts, end):
                continue
            for role, header in headers.items():
                left = start + len(header)
                if tokens[start:left].tolist() == header:
                    roles.append((left, end, role))
                    break
        return roles

    def _glm_prompt_roles(self, msg, prompt, ids, tool_spans):
        """Label GLM prompt bodies delimited by single role control tokens."""
        role_ids = self._glm_role_ids
        tokens = ids.numpy()
        mask = False
        for tid in role_ids.values():
            mask = mask | (tokens == tid)
        boundaries = mask.nonzero()[0].tolist()
        controls = re.compile(r"<\|(?:system|user|assistant|observation)\|>")
        boundaries = self._template_boundaries(msg, prompt, boundaries, controls=controls)
        if len(boundaries) < 2 or tokens[boundaries[-1]] != role_ids["assistant"]:
            return None
        tool_starts = [a for a, _ in tool_spans or ()]
        labeled = {role_ids["user"]: "user", role_ids["system"]: "system"}
        roles = []
        for start, end in zip(boundaries, boundaries[1:]):
            role = labeled.get(int(tokens[start]))
            if role is None:
                continue
            if bisect_left(tool_starts, start) != bisect_left(tool_starts, end):
                continue
            left = start + 1
            if left < end:
                roles.append((left, end, role))
        return roles

    def _template_boundaries(self, msg, prompt, boundaries, *, controls=None):
        # Only string templates tokenize quoted role markers as control IDs.
        # Identify their ordinals in a marked render, never change the model input.
        if controls is None:
            controls = re.compile(r"<\|im_(?:start|end)\|>")
        marker = "<__quoted_chatml__>"
        while marker in prompt:
            marker = "_" + marker

        def mark(value):
            if isinstance(value, str):
                return controls.sub(marker, value)
            if isinstance(value, list):
                return [mark(item) for item in value]
            if isinstance(value, dict):
                return {key: mark(item) for key, item in value.items()}
            return value

        # Match the template's view. JSON decoding can turn an escaped angle
        # bracket in a historical argument into a literal ChatML delimiter.
        source = template_messages(msg.text)
        messages, tools = mark(source), mark(msg.tools)
        if messages == source and tools == msg.tools:
            return boundaries
        rendered = self.encoder.render(messages, tools, msg.chat_template_kwargs or {})
        labels = re.findall(controls.pattern + "|" + marker, rendered)
        if len(labels) != len(boundaries):
            return []
        return [pos for pos, label in zip(boundaries, labels) if label != marker]

    def _tool_spans(self, msg, prompt, ids):
        tools = [m for m in msg.text if m.get("role") == "tool"]
        if not tools:
            return []
        opening, closing = "<tool_response>", "</tool_response>"
        if not isinstance(prompt, str) or opening not in prompt:
            return None
        markers = [self.tokenizer.encode(s, add_special_tokens=False) for s in (opening, closing)]
        if any(len(marker) != 1 for marker in markers):
            return None
        tokens = ids.numpy()
        starts, ends = [(tokens == marker[0]).nonzero()[0].tolist() for marker in markers]
        if len(starts) == len(ends) == len(tools):
            return [(a + 1, b) for a, b in zip(starts, ends)]

        # Literal delimiters can also occur in user or tool text. Locate the
        # template's wrappers in a marked rendering, never in the model input.
        tag = "__tool_body__"
        while tag in prompt:
            tag += "_"
        marked = []
        for message in msg.text:
            if message.get("role") == "tool":
                body = message.get("content") or ""
                edge = {"type": "text", "text": tag}
                content = [edge, *body, edge] if isinstance(body, list) else tag + body + tag
                message = {**message, "content": content}
            marked.append(message)
        rendered = self.encoder.render(marked, msg.tools, msg.chat_template_kwargs or {})
        parts = rendered.split(tag)
        result = []
        left = right = 0
        for before, body in zip(parts[::2], parts[1::2]):
            left += before.count(opening)
            right += before.count(closing) + body.count(closing)
            result.append((starts[left - 1] + 1, ends[right]))
            left += body.count(opening)
        return result

    def render_prompt(self, msg: TokenizeMsg) -> str:
        """The template/encoder half of ``tokenize``, exposed so the frontend can
        validate a request before committing an SSE stream and see where the
        model's output starts."""
        if not isinstance(msg.text, list):
            bos = self.tokenizer.bos_token
            if self.encoder.raw_prompt_bos and not msg.text.startswith(bos):
                return bos + msg.text
            return msg.text
        return self.encoder.render(msg.text, msg.tools, msg.chat_template_kwargs or {})

    def effort_profile(self) -> EffortProfile:
        return self.encoder.effort_profile()

    def thinking_profile(self) -> ThinkingProfile:
        return self.encoder.thinking_profile()


def text_content(content: Any) -> str:
    """A message content's text: text parts joined without a separator."""
    if isinstance(content, list):
        return "".join(part.get("text") or "" for part in content)
    return content or ""


def template_messages(messages: list[dict[str, Any]], *, preserve_text_parts: bool = False) -> list[dict[str, Any]]:
    """Normalize OpenAI-shaped message dicts for a chat template: flatten text
    content parts to a string and decode tool-call arguments from JSON."""
    return [_template_message(m, preserve_text_parts) for m in messages]


def _template_message(message: dict[str, Any], preserve_text_parts: bool) -> dict[str, Any]:
    m = dict(message)
    content = m.get("content")
    if not preserve_text_parts and isinstance(content, list) and all(part.get("type") == "text" for part in content):
        m["content"] = text_content(content)
    # Templates read different reasoning keys (reasoning_content: most; reasoning:
    # gemma4; thinking: gpt-oss) — accept any, emit both.
    reasoning = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
    if reasoning:
        m.setdefault("reasoning_content", reasoning)
        # gpt-oss's template raises when a tool-call assistant turn carries BOTH content and
        # thinking -- it renders one or the other. Visible text wins: dropping it would lose
        # what the user saw, and every other family reads `content` too.
        if not (m.get("tool_calls") and m.get("content")):
            m.setdefault("thinking", reasoning)
        if m.get("role") == "assistant" and m.get("content") is None:
            # gpt-oss templates concatenate message.content unconditionally.
            m["content"] = ""
    tool_calls = m.get("tool_calls")
    if tool_calls:
        rendered = []
        for tc in tool_calls:
            tc = dict(tc)
            fn = dict(tc.get("function") or {})
            arguments = fn.get("arguments")
            if isinstance(arguments, str):
                try:
                    fn["arguments"] = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            tc["function"] = fn
            rendered.append(tc)
        m["tool_calls"] = rendered
    return m


class ChatTemplateEncoder:
    """Renders through the checkpoint's Jinja chat template. Its effort vocabulary
    is probed from the template; out-of-vocabulary values quantize onto it."""

    owns_special_tokens = True
    # Strict templates (Qwen3.5) take a system message only at the start, so the
    # routes whose clients interleave them fold them into one.
    system_in_place = False
    # A Responses `reasoning` object without an effort asks to think, as for OpenAI's
    # reasoning models.
    bare_reasoning_thinks = True
    # A raw-string prompt (/v1/completions) is tokenized as given.
    raw_prompt_bos = False
    effort_budget: EffortBudget | None = None

    def __init__(self, tokenizer: PreTrainedTokenizerBase, model_path: str) -> None:
        self.tokenizer = tokenizer
        self._effort_profile: EffortProfile | None = None
        self._thinking_profile: ThinkingProfile | None = None
        self._effort_lock = threading.Lock()
        self._logged_effort_maps: set[tuple[Any, str | None]] = set()

    def render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
    ) -> str:
        """Sanitizes ``reasoning_effort`` first: every render path (worker, frontend
        validation, count_tokens) must quantize identically."""
        return self._render(messages, tools, self._sanitize_effort(chat_template_kwargs))

    def tool_results(self, messages):
        """Match Safety's source indices to the template's nonempty tool results."""
        indices = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        if any(b == a + 1 for a, b in zip(indices, indices[1:])):
            # Parallel replies can be sorted by call ID. Let the template decide,
            # including when an absent or duplicate ID preserves the input order.
            tag = "__tool_order__"
            prompt = self.render(messages, None, {})
            while tag in prompt:
                tag += "_"
            marked = list(messages)
            for i in indices:
                marked[i] = {**messages[i], "content": f"{tag}[{i}]"}
            order = re.findall(tag + r"\[(\d+)\]", self.render(marked, None, {}))
            indices = [int(i) for i in order]
        for i in indices:
            message = messages[i]
            body = _template_message(message, False).get("content")
            if not body:
                continue
            if isinstance(body, str) and body.isspace():
                # Some templates strip whitespace in tool results, others preserve it.
                empty = list(messages)
                empty[i] = {**message, "content": ""}
                if self.render(empty, None, {}) == self.render(messages, None, {}):
                    continue
            yield message

    def render_images(self, messages, tools, kwargs):
        prompt = self.render(messages, tools, kwargs)
        parts = image_parts(messages)
        # Some checkpoint Jinja templates sort a run of parallel tool replies by ID. Only
        # separate image-bearing replies can change the order of the pictures in that run.
        previous_tool_image = False
        for message in messages:
            if message.get("role") != "tool":
                previous_tool_image = False
            elif image_parts([message]):
                if previous_tool_image:
                    break
                previous_tool_image = True
        else:
            return prompt, parts

        # Render tags beside the real image parts to observe this template's order. Only the
        # unmodified rendering above is tokenized, preserving whitespace and control tokens.
        tag = "__image_order__"
        while tag in prompt:
            tag += "_"
        marked, index = [], 0
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                annotated = []
                for part in content:
                    annotated.append(part)
                    if part["type"] == "image":
                        annotated.append({"type": "text", "text": f"{tag}[{index}]"})
                        index += 1
                message = {**message, "content": annotated}
            marked.append(message)
        order = re.findall(tag + r"\[(\d+)\]", self.render(marked, tools, kwargs))
        return prompt, [parts[int(i)] for i in order]

    def _render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
    ) -> str:
        """Raw render, no effort sanitation — the probe needs unsupported values
        to actually reach the template so rejection is observable."""
        # Broadcast the effort in every spelling the ecosystem's templates read
        # (muse-glimmer grades ``reasoning_strength``; Jinja ignores undeclared
        # variables) -- the same rule the thinking toggles use. An explicit
        # caller-provided spelling wins over the broadcast.
        if "reasoning_effort" in chat_template_kwargs:
            chat_template_kwargs = dict(chat_template_kwargs)
            chat_template_kwargs.setdefault(
                "reasoning_strength", chat_template_kwargs["reasoning_effort"]
            )
        if tools is not None:
            chat_template_kwargs = {**chat_template_kwargs, "tools": tools}
        prompt = self.tokenizer.apply_chat_template(
            template_messages(messages),
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )
        assert isinstance(prompt, str)
        return prompt

    def effort_profile(self) -> EffortProfile:
        """The checkpoint's effort vocabulary, probed on first use and cached
        for the process lifetime."""
        with self._effort_lock:
            if self._effort_profile is None:
                self._effort_profile = probe_effort_profile(self._probe_render)
                logger.info(
                    "reasoning-effort profile: supported=%s default=%s",
                    sorted(self._effort_profile.supported) or "(none)",
                    self._effort_profile.default,
                )
            return self._effort_profile

    def thinking_profile(self) -> ThinkingProfile:
        """The checkpoint's thinking controls (toggle behavior + effort
        vocabulary), probed on first use and cached for the process lifetime.
        Feeds the /v1/cache/status gear derivation."""
        efforts = self.effort_profile()
        with self._effort_lock:
            if self._thinking_profile is None:
                self._thinking_profile = probe_thinking_profile(self._probe_render, efforts)
            return self._thinking_profile

    def _probe_render(
        self, kwargs: dict[str, Any], tools: list[dict[str, Any]] | None
    ) -> str:
        return self._render(_EFFORT_PROBE_MESSAGES, tools, kwargs)

    def _sanitize_effort(self, chat_template_kwargs: dict[str, Any]) -> dict[str, Any]:
        if "reasoning_effort" not in chat_template_kwargs:
            return chat_template_kwargs
        raw = chat_template_kwargs.get("reasoning_effort")
        mapped = quantize_effort(raw, self.effort_profile())
        if mapped == raw:
            return chat_template_kwargs
        # raw is client-controlled and may be unhashable (a JSON list/dict).
        key = (raw if isinstance(raw, str) else repr(raw), mapped)
        if key not in self._logged_effort_maps:
            self._logged_effort_maps.add(key)
            logger.info(
                "reasoning_effort %r is not supported by this checkpoint; using %s",
                raw,
                mapped if mapped is not None else "the template default",
            )
        sanitized = dict(chat_template_kwargs)
        if mapped is None:
            del sanitized["reasoning_effort"]
        else:
            sanitized["reasoning_effort"] = mapped
        return sanitized


class Dsv4Encoder(ChatTemplateEncoder):
    """DeepSeek-V4: the checkpoint's encoding/encoding_dsv4.py renders, its effort
    vocabulary probed through it as a template's would be."""

    owns_special_tokens = False
    # The official encoding opens every prompt with BOS (the tokenizer adds none): raw ones too.
    raw_prompt_bos = True

    def __init__(self, tokenizer: PreTrainedTokenizerBase, model_path: str) -> None:
        super().__init__(tokenizer, model_path)
        self._encoding = load_checkpoint_module(model_path, "encoding/encoding_dsv4.py")

    def render_images(self, messages, tools, kwargs):
        prompt, media = self._render(messages, tools, self._sanitize_effort(kwargs), with_images=True)
        return prompt, media["images"]

    def _render(self, messages, tools, chat_template_kwargs, *, with_images=False):
        # No effort filtering here: render() sanitized already, and the probe needs raw values.
        # Vision-Exp renders a separator between text blocks, including on text-only turns.
        messages = template_messages(messages, preserve_text_parts=hasattr(self._encoding, "process_image_messages"))
        messages = _deepseek_messages(messages, tools)
        options = {}
        if with_images:
            # Vision-Exp collects pixels before its text encoder sorts tool results. Merge and
            # sort the structured messages first so both traversals see the same tool order.
            for msg in messages:
                if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                    msg["content_blocks"] = msg["content"]
            messages = self._encoding.sort_tool_results_by_call_order(self._encoding.merge_tool_messages(messages))
            options["return_multi_modal_data"] = True
        return self._encoding.encode_messages(
            messages, thinking_mode=resolve_thinking_mode(chat_template_kwargs, tools),
            reasoning_effort=chat_template_kwargs.get("reasoning_effort"), **options,
        )


class Dsv41Encoder:
    """DeepSeek-V4.1: the checkpoint's encoding/encoding.py renders every prompt.

    Chat mode unless the request asks to think -- with a reasoning effort or an
    explicit enable; an explicit disable wins over both and tools never switch the
    mode (V4.1 calls tools in chat mode). The effort is the encoder's integer budget
    or one of its aliases, checked even where chat mode leaves it unrendered."""

    owns_special_tokens = False
    system_in_place = True
    bare_reasoning_thinks = False  # only an effort or an explicit enable switches mode
    raw_prompt_bos = True  # as Dsv4Encoder

    def __init__(self, tokenizer: PreTrainedTokenizerBase, model_path: str) -> None:
        self._encoding = load_checkpoint_module(model_path, "encoding/encoding.py")
        # The range the encoder's render_reasoning_effort accepts.
        self.effort_budget = EffortBudget(
            low=1,
            high=100,
            aliases=self._encoding.REASONING_EFFORT_MAPPINGS,
            default=self._encoding.DEFAULT_REASONING_EFFORT,
        )

    def render_images(self, messages, tools, kwargs):
        prompt, media = self.render(messages, tools, kwargs, return_multi_modal_data=True)
        return prompt, media["images"]

    def render(self, messages, tools, chat_template_kwargs, **options):
        effort = chat_template_kwargs.get("reasoning_effort")
        if effort is not None:
            self.effort_budget.check(effort)
        messages = [_dsv41_message(m) for m in messages]
        if tools and (not messages or messages[0].get("role") != "system"):
            # Tools render in the leading system prompt, never in a later system message.
            messages.insert(0, {"role": "system", "content": ""})
        return self._encoding.encode_messages(
            _deepseek_messages(messages, tools),
            thinking_mode=_dsv41_thinking_mode(chat_template_kwargs),
            reasoning_effort=effort,
            drop_thinking=chat_template_kwargs.get("drop_thinking", True), **options,
        )

    def effort_profile(self) -> EffortProfile:
        budget = self.effort_budget
        return EffortProfile(
            supported=frozenset(budget.aliases),
            default=budget.default,
            consumes_effort=True,
            validates=True,
            budget=budget,
        )

    def thinking_profile(self) -> ThinkingProfile:
        return ThinkingProfile(
            efforts=self.effort_profile(), toggleable=True, has_adaptive=False, default_state="off"
        )


def _dsv41_thinking_mode(chat_template_kwargs: dict[str, Any]) -> str:
    """Both spellings of each toggle count: the encoder's own thinking_mode values and
    the server's broadcast (enable_thinking + thinking_mode enabled/disabled)."""
    ctk = chat_template_kwargs
    mode = ctk.get("thinking_mode")
    if (
        mode in ("chat", "disabled")
        or ctk.get("enable_thinking") is False
        or ctk.get("thinking") is False
    ):
        return "chat"
    if (
        mode in ("thinking", "enabled")
        or ctk.get("enable_thinking")
        or ctk.get("thinking")
        or ctk.get("reasoning_effort") is not None
    ):
        return "thinking"
    return "chat"


def _dsv41_message(message: dict[str, Any]) -> dict[str, Any]:
    """A wire message in V4.1's terms: developer instructions are system messages, and
    reasoning arrives as reasoning_content under any key clients send. Content parts
    stay parts: the encoder joins text blocks itself."""
    m = dict(message)
    if m.get("role") == "developer":
        m["role"] = "system"
    reasoning = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
    if reasoning:
        m["reasoning_content"] = reasoning
    return m


def _deepseek_messages(messages: list[dict], tools: list[dict] | None) -> list[dict]:
    """Copies for the DeepSeek encoders: tool-call arguments as JSON-object strings and
    the tools on the system message."""
    rendered_messages = [dict(message) for message in messages]
    for message in rendered_messages:
        if message.get("tool_calls"):
            message["tool_calls"] = _dsv4_tool_calls(message["tool_calls"])
    if tools:
        _attach_tools_to_dsv4_messages(rendered_messages, tools)
    return rendered_messages


def _dsv4_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """The dsv4 encoder's contract is ``function.arguments`` = JSON-object STRING
    (it json.loads then iterates .items()); a dict (what ``template_messages``
    produces for Jinja templates) trips its bare-except fallback, which wraps the
    whole payload in a bogus parameter literally named ``arguments``. Re-serialize
    here. Copies each tool-call dict: the outer message copy is shallow, so these
    are shared with the caller."""
    rendered = []
    for tc in tool_calls:
        tc = dict(tc)
        fn = dict(tc.get("function") or {})
        fn["arguments"] = _dsv4_arguments_str(fn.get("arguments"))
        tc["function"] = fn
        rendered.append(tc)
    return rendered


def _dsv4_arguments_str(arguments: Any) -> str:
    """Missing/empty means no arguments (vLLM parity); anything else that is not
    a JSON object is rejected -- ValueError becomes a per-request "could not
    encode request" error, never a worker crash -- matching sglang's
    validate-then-400. A non-object would otherwise raise uncaught in the
    encoder's .items() or be wrapped as garbage."""
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        return "{}"
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    shown = f"{arguments!r:.200}"
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as err:
            raise ValueError(
                f"tool call function.arguments must be valid JSON, got {shown}"
            ) from err
        if isinstance(parsed, dict):
            return arguments
    raise ValueError(f"tool call function.arguments must be a JSON object, got {shown}")


def _attach_tools_to_dsv4_messages(messages: list[dict], tools: list[dict]) -> None:
    for message in messages:
        if message.get("role") == "system":
            message["tools"] = tools
            return
    messages.insert(0, {"role": "system", "content": "", "tools": tools})


_ENCODERS = {"chat_template": ChatTemplateEncoder, "dsv4": Dsv4Encoder, "dsv41": Dsv41Encoder,
             "qwen4": Qwen4Encoder}
