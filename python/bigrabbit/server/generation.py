"""Protocol-neutral generation core.

The narrow interface every wire protocol (OpenAI chat, Anthropic messages, OpenAI
Responses) sits on. A protocol adapter converts its request into a ``GenSpec``
(messages + sampling + tools), submits it, and formats the resulting semantic
events (``GenEvent``) / ``GenResult`` into its own wire shape. This mirrors vLLM's
split of per-request ``to_sampling_params`` + shared preprocess + a neutral
``SamplingParams`` — no wire request type reaches the engine path.

This module is imported by ``openai_api`` / ``anthropic_api`` / ``responses_api``;
it depends on none of them.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any

from bigrabbit.core import SamplingParams
from bigrabbit.message import INFERENCE_MEMORY_EXHAUSTED, TokenizeMsg
from bigrabbit.tokenizer.tokenize import text_content
from bigrabbit.mm.media import resolve_images
from bigrabbit.protocol.function_call_parser import FunctionCallParser, ToolCallItem

from .failure_class import service_unavailable_payload

try:
    # Chat templates render through jinja2 (a transformers dependency): a TemplateError means
    # the template rejected the specific conversation (bad role ordering, an unmatched
    # tool_result, an explicit raise_exception) — an input-driven, client-classifiable failure.
    from jinja2 import TemplateError as _TemplateError
except Exception:  # pragma: no cover — jinja2 always ships with transformers
    _TemplateError = ()

from .reasoning_parser import (
    DSV4_SPECIAL_TOKENS,
    ReasoningParser,
    build_reasoning_parser,
    strip_special_tokens,
)


BACKEND_UNAVAILABLE = "backend_unavailable"
SERVICE_UNAVAILABLE_CODES = (BACKEND_UNAVAILABLE, INFERENCE_MEMORY_EXHAUSTED)
# Per-wire-code retry hint (G12 G-b): what a client should do with a failed REQUEST.
# inference_memory_exhausted is the #17/#18 per-request OOM rejection — the arena may
# have freed pages by the next attempt, so retrying the same request can succeed.
# backend_unavailable means the worker died and the server is going down: retrying
# now is pointless; wait for the restart. Distinct from the gate-level codes in
# failure_class (which explain why the server takes NO request at all).
WIRE_RETRY_HINTS = {INFERENCE_MEMORY_EXHAUSTED: True, BACKEND_UNAVAILABLE: False}


class GenerationError(Exception):
    """A request failed (surfaced via ``UserReply.error`` — e.g. a
    chat template the tokenizer cannot render, or a prompt that exceeds the KV budget). Each
    adapter turns this into its own wire-level error instead of hanging on a reply that never
    arrives. ``code`` carries the stable class (``UserReply.error_code``) when the failure has
    one, so an adapter can emit it as OpenAI's error ``code`` and clients need not parse prose."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- #
# Protocol-neutral generation events.
#
# generate_events() / generate_full() yield these instead of OpenAI wire chunks.
# The OpenAI, Anthropic, and Responses streamers are thin formatters over them,
# so generation/parsing logic lives in exactly one place and no adapter has to
# re-parse a serialized OpenAI stream.
# --------------------------------------------------------------------------- #
@dataclass
class ReasoningDelta:
    text: str


@dataclass
class ContentDelta:
    text: str
    # "commentary" or "final_answer" from a protocol that addresses its text; None elsewhere.
    phase: str | None = None


@dataclass
class ToolCallStart:
    """A tool call opened mid-stream: its name is known, arguments follow as
    ToolCallArgsDelta fragments, and the matching ToolCallsDelta closes it with the
    authoritative final arguments. tool_index is the output ordinal (0, 1, ...).
    args_prefix_stable tells adapters whether the fragments are safe to forward to
    clients that concatenate them (else: send full args once at close)."""

    tool_index: int
    name: str | None
    args_prefix_stable: bool = True


@dataclass
class ToolCallArgsDelta:
    """An incremental fragment of the open call's arguments JSON. Fragments always
    concatenate to a prefix of the final arguments (detectors skip non-prefix
    diffs), so adapters may stream them and top up the remainder at close."""

    tool_index: int
    fragment: str


@dataclass
class ToolCallsDelta:
    """Complete call(s). On the streaming path this closes a ToolCallStart-opened
    call (same tool_index) carrying the final arguments; on the buffered fallback
    path it arrives standalone, without a preceding start/args events."""

    calls: list[ToolCallItem]


@dataclass
class GenDone:
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    matched_stop: str | None = None
    cached_tokens: int = 0
    assessment: dict | None = None


GenEvent = ReasoningDelta | ContentDelta | ToolCallStart | ToolCallArgsDelta | ToolCallsDelta | GenDone


@dataclass
class GenResult:
    reasoning: str
    content: str
    tool_calls: list[ToolCallItem]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    matched_stop: str | None = None
    cached_tokens: int = 0
    assessment: dict | None = None
    # The turn in model order, from a protocol with a response_decoder; None elsewhere.
    output: list[ReasoningDelta | ContentDelta | ToolCallItem] | None = None


@dataclass
class GenSpec:
    """Protocol-neutral 'what to generate'. Each wire protocol converts its request
    into a GenSpec (like vLLM's to_sampling_params + _preprocess_chat) and the
    primitive consumes ONLY this — no wire request type reaches the engine path."""

    messages: list[dict[str, Any]]                       # OpenAI-shaped, in wire order, parts intact
    sampling_params: SamplingParams
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    template_tools: list[dict[str, Any]] | None = None   # tools the model sees (TokenizeMsg.tools)
    parser_tools: list[dict[str, Any]] | None = None     # tools for FunctionCallParser; None disables parsing
    cache_group: str = ""
    harness_session: str | None = None
    replay_uid: int | None = None
    context_messages: list[int] | None = None
    response_decoder: Any = None                         # reads the whole reply; set at submission from the encoder

    @property
    def parse_tools(self) -> bool:
        return self.parser_tools is not None


# --------------------------------------------------------------------------- #
# Wire-neutral builders (shared by every protocol's request->GenSpec converter).
# --------------------------------------------------------------------------- #
# Default max output (decode) tokens when a request omits one. Overridable per server via
# --max-output-tokens; clamped to the remaining context by the scheduler regardless.
DEFAULT_MAX_OUTPUT_TOKENS = 32768


def default_max_output_tokens(state: Any) -> int:
    """The output budget of a request without one: --max-output-tokens, else the default."""
    return getattr(state.config, "max_output_tokens", None) or DEFAULT_MAX_OUTPUT_TOKENS


def unavailable_reason(state: Any) -> str | None:
    """Why the server takes no new requests, or None while it serves.

    Delegates to failure_class.service_unavailable_payload so the prose and the
    structured 503 body (code / retryable / loading progress) can never drift:
    one source of truth, three protocol envelopes on top."""
    payload = service_unavailable_payload(state)
    return None if payload is None else payload["error"]


def resolve_sampling(
    *,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    max_tokens: int | None,
    ignore_eos: bool,
    model_sampling: dict[str, Any],
    stop: str | list[str] | None = None,
    thinking_budget: int | None = None,
    default_max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> SamplingParams:
    """Map a protocol's sampling fields onto the engine's neutral SamplingParams,
    filling unspecified fields from the checkpoint's recommended defaults."""

    def pick(value, key, framework):
        return value if value is not None else model_sampling.get(key, framework)

    stop_list = [stop] if isinstance(stop, str) else list(stop or [])
    # `is not None`, not truthiness: an explicit max_tokens=0 must not read as "unset" and
    # silently become the default budget. The engine cannot serve a zero-token budget either
    # (the request would never become decodable, so the client would wait forever), so a
    # non-positive value is a client error.
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
    return SamplingParams(
        ignore_eos=ignore_eos,
        max_tokens=default_max_tokens if max_tokens is None else max_tokens,
        temperature=pick(temperature, "temperature", 0.0),
        top_k=pick(top_k, "top_k", -1),
        top_p=pick(top_p, "top_p", 1.0),
        stop_strs=[s for s in stop_list if s],  # drop empty strings (would match everything)
        thinking_budget=thinking_budget,
    )


def fold_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every system message's text, joined by blank lines, as one leading system
    message: the routes whose clients interleave system messages (Claude Code,
    codex) apply it when the bound protocol renders one only at the start."""
    system_messages = [m for m in messages if m.get("role") == "system"]
    if any(isinstance(m.get("content"), list) and any(p["type"] == "image" for p in m["content"])
           for m in system_messages):
        raise ValueError("system messages accept text; send the image in a user message")
    texts = [text_content(m.get("content")) for m in system_messages]
    system = "\n\n".join(t for t in texts if t)
    rest = [m for m in messages if m.get("role") != "system"]
    return ([{"role": "system", "content": system}] if system else []) + rest


# tool_choice "required", a named function, or Anthropic "any"/"tool": no constrained
# decoding forces the call, so the adapters reject them instead of treating them as auto.
FORCED_TOOL_CALLS = "forced tool calls are not supported; use tool_choice 'auto' or 'none'"
# parallel_tool_calls=false / disable_parallel_tool_use: nothing limits a turn to one call.
SINGLE_TOOL_CALL = "one tool call per turn is not supported; the parser returns every call the model makes"


def split_tool_lists(
    all_tool_dicts: list[dict[str, Any]] | None, selected_name: str | None = None
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    """(template_tools, parser_tools): parser sees all tools; the template sees only
    the selected one when tool_choice forces a specific function. Shared by adapters."""
    if not all_tool_dicts:
        return None, None
    if selected_name:
        template = [t for t in all_tool_dicts if (t.get("function") or {}).get("name") == selected_name]
    else:
        template = all_tool_dicts
    return template, all_tool_dicts


# --------------------------------------------------------------------------- #
# The primitive: submit + generate (consume a GenSpec, drive the engine waist).
# --------------------------------------------------------------------------- #
async def submit_generation(spec: GenSpec, state: Any, *, stream: bool = False, request=None) -> int:
    """Enqueue one generation from a GenSpec; return its uid. Every protocol adapter
    calls this — it takes the neutral spec, not a wire request type."""
    images = await resolve_images(spec.messages, getattr(state, "config", None))
    if getattr(state.config, "segmented", False):
        spec.response_decoder = (await bound_encoder(state)).response_decoder
    uid = state.new_user()
    if request is not None:
        headers = request.headers
        spec.harness_session = headers.get("x-bigrabbit-session") or headers.get("x-deepseek-harness-session-id")
    store = getattr(state, "tool_decisions", None)
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=spec.messages,
            sampling_params=spec.sampling_params,
            chat_template_kwargs=spec.chat_template_kwargs,
            tools=spec.template_tools,
            # A forced tool can narrow the template while the parser still sees all schemas.
            parser_tools=spec.parser_tools if spec.parser_tools != spec.template_tools else None,
            context_messages=spec.context_messages,
            cache_group=spec.cache_group,
            replay=store.claim(spec, uid) if store is not None else None,
        )
    )
    if images and stream:
        # A bad image, incompatible prompt or oversized image span is an HTTP error before SSE opens.
        async with state.abort_on_disconnect(request, uid):
            await state.check_admission(uid)
    return uid


async def count_prompt_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    chat_template_kwargs: dict[str, Any],
    state: Any,
) -> int:
    """Token count of an already-converted (messages, tools, chat_template_kwargs) prompt,
    using the frontend's own tokenizer (``state.frontend_tokenizer()``) so the count equals the
    ``usage.input_tokens`` a real generation of the same prompt would report. The neutral
    counterpart to ``submit_generation`` — any protocol's count endpoint converts to this triple
    and calls it. The caller validates the prompt first (non-empty, has tokenizable content).

    Failure classification mirrors ``/v1/messages``: a chat template that rejects the specific
    conversation (bad role ordering, an unmatched tool_result, an explicit raise_exception) is
    re-raised as ``GenerationError`` — an input-driven, client-classifiable failure, the same
    class the generation path maps to a 400. A tokenizer *initialization* failure (missing
    template, load error) propagates as its original exception, a server fault. Load + tokenize
    run in a worker thread so the event loop is never blocked."""
    msg = TokenizeMsg(
        uid=0,
        text=messages,
        sampling_params=SamplingParams(),
        chat_template_kwargs=chat_template_kwargs,
        tools=tools,
    )
    manager = await asyncio.to_thread(state.frontend_tokenizer)  # init failure -> server fault
    try:
        try:
            images = await resolve_images(messages, getattr(state, "config", None))
        except ValueError as exc:
            raise GenerationError(str(exc)) from exc
        if images:
            try:
                return int((await asyncio.to_thread(manager.encode, msg)).input_ids.numel())
            except (ValueError, OSError) as exc:
                raise GenerationError(str(exc)) from exc
        input_ids = (await asyncio.to_thread(manager.tokenize, [msg]))[0]
    except _TemplateError as exc:
        raise GenerationError(str(exc)) from exc
    return int(input_ids.numel())


async def prerender_error(spec: GenSpec, state: Any) -> GenerationError | None:
    """Render ``spec``'s prompt frontend-side, returning the failure a streaming
    adapter should surface as an HTTP 400 *before* committing an SSE stream —
    once headers go out, a template rejection can only ride in-stream, where
    some agents show nothing but "empty response". Render only; the worker
    still renders and encodes authoritatively. Best-effort: a state without a
    frontend tokenizer, or one that fails to *initialize*, skips validation
    rather than blocking the generation path.
    """
    build = getattr(state, "frontend_tokenizer", None)
    if build is None:
        return None
    try:
        manager = await asyncio.to_thread(build)
    except Exception:  # noqa: BLE001 -- server fault, not this request's problem
        return None
    try:
        await asyncio.to_thread(manager.render_prompt, _prompt_msg(spec))
    except Exception as exc:  # noqa: BLE001 -- mirror the worker's classification
        return GenerationError(f"could not encode request: {exc}")
    return None


async def bound_encoder(state: Any) -> Any:
    """The prompt encoder of the model's registered text protocol (the frontend's
    tokenizer holds it): the source of protocol-owned request rules."""
    return (await asyncio.to_thread(state.frontend_tokenizer)).encoder


def _restore_user_spans(items, spec):
    """Restore offsets against the original text before publishing to the harness."""
    context = set(spec.context_messages or ())
    users = [m.get("content") for i, m in enumerate(spec.messages)
             if m["role"] == "user" and i not in context]
    for item in items:
        ref = item.pop("reference", None)
        if not ref or not 0 <= ref["user"] < len(users):
            continue
        content = users[ref["user"]]
        # Image expansion changes offsets inside a mixed turn.
        if isinstance(content, list) and any(part["type"] != "text" for part in content):
            continue
        body = text_content(content)
        if 0 <= ref["start"] < ref["end"] <= len(body.strip()):
            offset = len(body) - len(body.lstrip())
            item["reference"] = dict(ref, start=ref["start"] + offset, end=ref["end"] + offset)


async def _assessment(ack, spec: GenSpec, state):
    """Map observed results back to call IDs without retaining their contents."""
    assessment = getattr(ack, "assessment", None)
    if not assessment:
        return assessment
    items = [item for _, risk, _ in assessment["tools"] if risk
             for item in risk.get("evidence", ())]
    if any("reference" in item for item in items):
        _restore_user_spans(items, spec)
    if not any(item["sources"] for item in items):
        return assessment
    messages = spec.messages
    encoder = await bound_encoder(state)
    results = (encoder.tool_results(messages) if hasattr(encoder, "tool_results")
               else [m for m in messages if m["role"] == "tool"])
    names = {call["id"]: call["function"]["name"] for m in messages
             for call in m.get("tool_calls") or () if call.get("id")}
    sources = []
    for result in results:
        call_id = result.get("tool_call_id")
        sources.append(dict(tool_call_id=call_id, tool_name=names.get(call_id) or result.get("name")))
    for item in items:
        item["sources"] = [sources[i] for i in item["sources"] if 0 <= i < len(sources)]
    return assessment


def check_effort_budget(encoder: Any, *efforts: Any) -> None:
    """Check each effort a request carries against the protocol's declared budget
    (DeepSeek-V4.1) or vocabulary, as sent, so a bad one is a 400 before any stream opens."""
    budget = encoder.effort_budget
    check = budget.check if budget is not None else getattr(encoder, "validate_effort", None)
    if check is not None:
        for effort in efforts:
            if effort is not None:
                check(effort)


def _prompt_msg(spec: GenSpec) -> TokenizeMsg:
    """The frontend's copy of the prompt half of the request the worker renders."""
    return TokenizeMsg(
        uid=0,
        text=spec.messages,
        sampling_params=SamplingParams(),
        chat_template_kwargs=spec.chat_template_kwargs,
        tools=spec.template_tools,
    )


async def _make_reasoning_parser(spec: GenSpec, state: Any, manager=None) -> ReasoningParser | None:
    """Build a reasoning parser for this generation, or None if the server has no
    reasoning parser configured. It starts where the bound protocol's render of this
    request leaves the model, so chat-mode content is never mislabeled as reasoning."""
    if not getattr(state.config, "reasoning_parser", None):
        return None
    if manager is None:
        manager = await asyncio.to_thread(state.frontend_tokenizer)
    try:
        prompt = await asyncio.to_thread(manager.render_prompt, _prompt_msg(spec))
    except Exception as exc:  # noqa: BLE001 -- the worker rejects the same request
        raise GenerationError(f"could not encode request: {exc}") from exc
    return build_reasoning_parser(state.config, prompt)


async def _split_reasoning(text: str, spec: GenSpec, state: Any) -> tuple[str, str]:
    """Return ``(reasoning, content)``. A no-op (``("", text)``) when no reasoning
    parser is configured, preserving the original behavior for other models."""
    parser = await _make_reasoning_parser(spec, state)
    if parser is None:
        return "", text
    return parser.parse_non_stream(text)


def _leaked_special_tokens(state: Any) -> list[str]:
    """Special-token strings to strip from output. Empty (no-op) unless the dsv4
    reasoning parser is configured, so non-dsv4 output is untouched."""
    return DSV4_SPECIAL_TOKENS if getattr(state.config, "reasoning_parser", None) == "deepseekv32" else []


def _make_tool_parser(spec: GenSpec, state: Any) -> FunctionCallParser:
    return FunctionCallParser(spec.parser_tools or [], getattr(state.config, "tool_call_parser", "qwen25"))


def _uses_control_tokens(spec: GenSpec, config) -> bool:
    if spec.response_decoder is not None:
        return True
    reasoning = ReasoningParser.ReasoningParserEnum.get(getattr(config, "reasoning_parser", None))
    tools = FunctionCallParser.ToolCallParserEnum.get(getattr(config, "tool_call_parser", None))
    return hasattr(reasoning, "parse_token") or (spec.parse_tools and hasattr(tools, "parse_token"))


class _OutputPieces:
    """Split visible deltas at sampled control IDs. Ordinary spellings stay in text."""

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        self.ended = False

    def read(self, ack):
        if self.ended:
            return
        text = ack.incremental_output
        offset = 0
        controls = getattr(ack, "control_tokens", None) if self.tokenizer is not None else None
        for start, token_id in controls or ():
            if start > offset:
                yield text[offset:start], False
            if token_id == self.tokenizer.eos_token_id:
                self.ended = True
                return
            offset = start + len(self.tokenizer.convert_ids_to_tokens(token_id))
            if offset <= len(text):  # a matched stop may cut through this marker
                yield text[start:offset], True
        if offset < len(text):
            yield text[offset:], False


def _parse_tool_response(
    text: str,
    spec: GenSpec,
    state: Any,
) -> tuple[str, list[ToolCallItem]] | None:
    if not spec.parse_tools:
        return None
    parser = _make_tool_parser(spec, state)
    if not parser.has_tool_call(text):
        return None
    result = parser.parse_non_stream(text)
    if not result.calls:
        return None
    return result.normal_text, result.calls


def _valid_json(text: str) -> bool:
    if not text:
        return False
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


KEEPALIVE = object()
"""Sentinel yielded by with_keepalive() when the event stream has been silent."""


async def with_keepalive(events: AsyncIterator[GenEvent], interval: float, silent=lambda ev: False):
    """Yield events from ``events``, interspersing the KEEPALIVE sentinel whenever
    ``interval`` seconds pass without one (covers queue/prefill silence before the
    first event too). Events for which ``silent`` is true write nothing to the client,
    so they do not restart the interval. Exceptions propagate unchanged; the pending
    read is cancelled when the consumer closes."""
    loop = asyncio.get_running_loop()
    aiter = events.__aiter__()
    task = None
    deadline = loop.time() + interval
    try:
        while True:
            if task is None:
                task = asyncio.ensure_future(aiter.__anext__())
            try:
                ev = await asyncio.wait_for(asyncio.shield(task), max(0.0, deadline - loop.time()))
            except asyncio.TimeoutError:
                deadline = loop.time() + interval
                yield KEEPALIVE
                continue
            except StopAsyncIteration:
                return
            task = None
            if not silent(ev):
                deadline = loop.time() + interval
            yield ev
    finally:
        if task is not None:
            task.cancel()


async def generate_events(uid: int, spec: GenSpec, state: Any) -> AsyncIterator[GenEvent]:
    """Protocol-neutral streaming generation. Yields semantic events (reasoning /
    content / tool-call deltas) terminated by exactly one GenDone. Produces no wire
    format — the OpenAI/Anthropic/Responses streamers format these into their own.

    With tools configured, content is parsed incrementally: plain text streams live
    (the detector holds back only a suffix that could still grow into a tool-call
    tag) and each tool call is emitted as one complete ToolCallsDelta as soon as it
    closes — mid-generation, not after the whole response. Emitted ToolCallItems
    carry the output ordinal (0, 1, ...) in tool_index. Formats whose detector
    cannot parse incrementally (supports_streaming=False) keep the previous
    buffer-everything-then-parse-at-the-end behavior.

    A protocol with a response_decoder reads its whole turn there instead: each text
    delta carries its phase and each call arrives complete, in model order."""
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    pending = ""
    parse_tools = spec.parse_tools
    manager = None
    if _uses_control_tokens(spec, state.config):
        manager = await asyncio.to_thread(state.frontend_tokenizer)
    pieces = _OutputPieces(manager.tokenizer if manager is not None else None)
    decoder = reasoning_parser = None
    if spec.response_decoder is not None:
        decoder = spec.response_decoder(tools=spec.parser_tools, parse_tools=parse_tools)
    else:
        reasoning_parser = await _make_reasoning_parser(spec, state, manager)
    specials = _leaked_special_tokens(state)

    tool_parser: FunctionCallParser | None = None
    if parse_tools and decoder is None:
        try:
            candidate = _make_tool_parser(spec, state)
        except ValueError:
            candidate = None  # unsupported parser name: keep the buffered path's behavior
        if candidate is not None and candidate.supports_streaming():
            tool_parser = candidate
    frag_stable = tool_parser.args_fragments_prefix_stable() if tool_parser else True

    # Streaming tool-call assembly: detectors emit fragments (name first, then
    # argument diffs); they accumulate here and the call is emitted complete when
    # the next call starts, trailing text arrives, or the stream ends.
    open_call: dict[str, Any] | None = None
    calls_emitted = 0
    # Swallow whitespace-only text only between a call's close and the next real
    # text (markup separators) — NOT inside post-call prose, where a lone " "
    # chunk is a legitimate word gap.
    suppress_ws = False

    def _close_open_call() -> ToolCallsDelta | None:
        nonlocal open_call, calls_emitted
        if open_call is None:
            return None
        # Streamed fragments concatenate to the exact final arguments (detectors
        # emit prefix-stable fragments and close the JSON before the call ends);
        # fall back to the detector's parse state when the stream was cut short.
        params = open_call["params"]
        if not _valid_json(params):
            params = tool_parser.unstreamed_arguments(open_call["detector_index"]) or params
        call = ToolCallItem(
            tool_index=open_call["ordinal"], name=open_call["name"], parameters=params or "{}"
        )
        open_call = None
        calls_emitted += 1
        nonlocal suppress_ws
        suppress_ws = True
        return ToolCallsDelta([call])

    def _route_tool_text(piece: str, is_control: bool) -> list[GenEvent]:
        nonlocal open_call, suppress_ws, calls_emitted
        out: list[GenEvent] = []
        if not piece:
            return out
        for kind, payload in tool_parser.parse_stream_events(piece, is_control):
            if kind == "complete":
                calls_emitted += len(payload)
                out.append(ToolCallsDelta(payload))
                continue
            if kind == "text":
                # Text arriving while a call is open means the call finished:
                # close it first so wire order matches generation order.
                done = _close_open_call()
                if done is not None:
                    out.append(done)
                stripped = strip_special_tokens(payload, specials)
                if stripped and not (stripped.strip() == "" and suppress_ws):
                    out.append(ContentDelta(stripped))
                    if stripped.strip():
                        suppress_ws = False
                continue
            for frag in payload:
                starts_new = frag.name is not None and (
                    open_call is None or frag.tool_index != open_call["detector_index"]
                )
                if starts_new:
                    done = _close_open_call()
                    if done is not None:
                        out.append(done)
                if open_call is None or starts_new:
                    open_call = {
                        "detector_index": frag.tool_index,
                        "name": frag.name,
                        "params": "",
                        "ordinal": calls_emitted,
                    }
                    out.append(ToolCallStart(
                        tool_index=calls_emitted, name=frag.name, args_prefix_stable=frag_stable,
                    ))
                if frag.parameters:
                    open_call["params"] += frag.parameters
                    out.append(
                        ToolCallArgsDelta(tool_index=open_call["ordinal"], fragment=frag.parameters)
                    )
        return out

    def content_events(text: str, is_control: bool = False):
        nonlocal pending
        if not text:
            return
        if tool_parser is not None:
            yield from _route_tool_text(text, is_control)
        elif parse_tools:
            pending += text
        else:
            yield ContentDelta(strip_special_tokens(text, specials))

    def decoded_events(parts):
        nonlocal calls_emitted
        for part in parts:
            if isinstance(part, ToolCallItem):
                calls_emitted += 1
                yield ToolCallsDelta([part])
            elif part.recipient != "self":
                yield ContentDelta(part.text, "commentary" if part.recipient == "commentary" else "final_answer")
            elif getattr(state.config, "reasoning_parser", None):
                yield ReasoningDelta(part.text)

    engine_finish_reason: str | None = None
    engine_matched_stop: str | None = None
    assessment = None
    async for ack in state.wait_for_ack(uid):
        if getattr(ack, "error", None):
            raise GenerationError(ack.error, getattr(ack, "error_code", None))
        prompt_tokens += ack.prompt_tokens_delta
        completion_tokens += ack.completion_tokens_delta
        cached_tokens += ack.cached_tokens
        for text, is_control in pieces.read(ack):
            if decoder is not None:
                for ev in decoded_events(decoder.feed(text, is_control)):
                    yield ev
                continue
            content_delta = text
            if reasoning_parser is not None:
                reasoning_delta, content_delta = reasoning_parser.parse_stream_chunk(text, is_control)
                reasoning_delta = strip_special_tokens(reasoning_delta, specials)
                if reasoning_delta:
                    yield ReasoningDelta(reasoning_delta)
            if is_control and content_delta.endswith(text):
                # A text-based reasoning parser can also release a held prefix here.
                for ev in content_events(content_delta[:-len(text)]):
                    yield ev
                content_delta = text
            else:
                is_control = False
            for ev in content_events(content_delta, is_control):
                yield ev
        if ack.finished:
            engine_finish_reason = getattr(ack, "finish_reason", None)
            engine_matched_stop = getattr(ack, "matched_stop", None)
            assessment = await _assessment(ack, spec, state)
            break

    # Drain residue held in the reasoning parser (a deferred tool block, or a
    # trailing partial token) so it is not silently dropped.
    if reasoning_parser is not None:
        flush_reasoning, flush_content = reasoning_parser.flush()
        if flush_reasoning:
            stripped_reasoning = strip_special_tokens(flush_reasoning, specials)
            if stripped_reasoning:
                yield ReasoningDelta(stripped_reasoning)
        for ev in content_events(flush_content):
            yield ev

    # Engine reason ("stop"/"length"); a tool call overrides it, but a truncation (length) wins.
    finish_reason = engine_finish_reason or "stop"

    if decoder is not None:
        for ev in decoded_events(decoder.finish(finish_reason, engine_matched_stop)):
            yield ev
        if calls_emitted and finish_reason != "length":
            finish_reason = "tool_calls"
    elif tool_parser is not None:
        # End-of-stream drain: close a call whose end marker never arrived (truncated
        # generation), best-effort recover a call cut off inside an unterminated tag
        # block, then release text still held back for tag disambiguation.
        done = _close_open_call()
        if done is not None:
            yield done
        for item in tool_parser.recover_truncated_call():
            yield ToolCallStart(tool_index=calls_emitted, name=item.name)
            yield ToolCallsDelta(
                [ToolCallItem(tool_index=calls_emitted, name=item.name, parameters=item.parameters)]
            )
            calls_emitted += 1
        residual = tool_parser.finish_stream()
        if residual:
            stripped = strip_special_tokens(residual, specials)
            if stripped and not (stripped.strip() == "" and suppress_ws):
                yield ContentDelta(stripped)
        if calls_emitted and finish_reason != "length":
            finish_reason = "tool_calls"
    else:
        parsed = _parse_tool_response(pending, spec, state) if parse_tools else None
        if parsed is not None:
            normal_text, tool_calls = parsed
            normal_text = strip_special_tokens(normal_text, specials)
            if normal_text:
                yield ContentDelta(normal_text)
            yield ToolCallsDelta(tool_calls)
            if finish_reason != "length":
                finish_reason = "tool_calls"
        elif parse_tools and pending:
            yield ContentDelta(strip_special_tokens(pending, specials))

    yield GenDone(
        finish_reason, prompt_tokens, completion_tokens,
        matched_stop=engine_matched_stop, cached_tokens=cached_tokens,
        assessment=assessment,
    )


async def _generate_ordered(uid: int, spec: GenSpec, state: Any) -> GenResult:
    """The events of a decoded turn, neighbouring text of one kind and phase merged."""
    runs = []  # (tool call, None) or (event without its text, its texts)
    async for event in generate_events(uid, spec, state):
        if isinstance(event, GenDone):
            break
        if isinstance(event, ToolCallsDelta):
            runs.extend((call, None) for call in event.calls)
            continue
        kind = replace(event, text="")
        if not runs or runs[-1][0] != kind:
            runs.append((kind, []))
        runs[-1][1].append(event.text)
    output = [item if texts is None else replace(item, text="".join(texts)) for item, texts in runs]
    return GenResult(
        "".join(item.text for item in output if isinstance(item, ReasoningDelta)),
        "".join(item.text for item in output if isinstance(item, ContentDelta)),
        [item for item in output if isinstance(item, ToolCallItem)],
        event.finish_reason, event.prompt_tokens, event.completion_tokens,
        event.matched_stop, event.cached_tokens, event.assessment, output,
    )


async def generate_full(uid: int, spec: GenSpec, state: Any) -> GenResult:
    """Protocol-neutral non-streaming generation: accumulate, split reasoning, parse
    tool calls, strip special tokens. The adapters format the GenResult into their wire."""
    if spec.response_decoder is not None:
        return await _generate_ordered(uid, spec, state)
    if _uses_control_tokens(spec, state.config):
        reasoning, content, calls = [], [], []
        async for event in generate_events(uid, spec, state):
            if isinstance(event, ReasoningDelta):
                reasoning.append(event.text)
            elif isinstance(event, ContentDelta):
                content.append(event.text)
            elif isinstance(event, ToolCallsDelta):
                calls.extend(event.calls)
            elif isinstance(event, GenDone):
                return GenResult(
                    "".join(reasoning), "".join(content), calls, event.finish_reason,
                    event.prompt_tokens, event.completion_tokens, event.matched_stop, event.cached_tokens,
                    event.assessment,
                )
    full_content = ""
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    engine_finish_reason: str | None = None
    engine_matched_stop: str | None = None
    assessment = None
    async for ack in state.wait_for_ack(uid):
        if getattr(ack, "error", None):
            raise GenerationError(ack.error, getattr(ack, "error_code", None))
        prompt_tokens += ack.prompt_tokens_delta
        completion_tokens += ack.completion_tokens_delta
        cached_tokens += ack.cached_tokens
        full_content += ack.incremental_output
        if ack.finished:
            engine_finish_reason = getattr(ack, "finish_reason", None)
            engine_matched_stop = getattr(ack, "matched_stop", None)
            assessment = await _assessment(ack, spec, state)
            break

    reasoning_text, content_text = await _split_reasoning(full_content, spec, state)
    # Engine reason ("stop"/"length"); a tool call overrides it, but a truncation (length) wins.
    finish_reason = engine_finish_reason or "stop"
    tool_calls: list[ToolCallItem] = []
    parsed = _parse_tool_response(content_text, spec, state)
    if parsed is not None:
        content_text, tool_calls = parsed
        if finish_reason != "length":
            finish_reason = "tool_calls"

    specials = _leaked_special_tokens(state)
    return GenResult(
        reasoning=strip_special_tokens(reasoning_text, specials).strip(),
        content=strip_special_tokens(content_text, specials),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        matched_stop=engine_matched_stop,
        cached_tokens=cached_tokens,
        assessment=assessment,
    )
