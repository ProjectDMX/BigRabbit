"""Qwen4 chat rendering with the checkpoint's control-token boundaries."""

from __future__ import annotations

from bigrabbit.mm.media import image_parts
from bigrabbit.third_party.qwen4.encoding_qwen4 import (
    IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O, Qwen4ChatEncoder,
)
from jinja2 import TemplateError
from tokenizers import Tokenizer

from .effort import EFFORT_SCALE, EffortProfile, ThinkingProfile, quantize_effort


class Qwen4Encoder:
    output_control_tokens = (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END)
    system_in_place = True
    bare_reasoning_thinks = True
    raw_prompt_bos = False
    effort_budget = None

    def __init__(self, tokenizer, model_path: str) -> None:
        self._protocol = tokenizer.backend_tokenizer
        # A separate BPE has no added tokens, including the non-special FIM markers.
        # It can encode user/tool data while another request recognizes control tokens.
        self._data = Tokenizer(self._protocol.model)
        self._data.normalizer = self._protocol.normalizer
        self._data.pre_tokenizer = self._protocol.pre_tokenizer
        self._encoder = Qwen4ChatEncoder(self)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        backend = self._protocol if allow_special else self._data
        return backend.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids: int | list[int]) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        return self._protocol.decode(ids, skip_special_tokens=False)

    def effort_profile(self) -> EffortProfile:
        return EffortProfile(frozenset(self._encoder.SUPPORTED_REASONING_EFFORTS),
                             self._encoder.normalize_thinking_controls(None, None), True, validates=True)

    def thinking_profile(self) -> ThinkingProfile:
        return ThinkingProfile(self.effort_profile(), toggleable=True, has_adaptive=False, default_state="on")

    def _segments(self, messages, tools, kwargs):
        effort = kwargs.get("reasoning_effort")
        if isinstance(effort, str) and effort in EFFORT_SCALE:
            effort = "off" if effort == "none" else quantize_effort(effort, self.effort_profile())
        try:
            return self._encoder.encode(
                messages, tools, add_generation_prompt=True, enable_thinking=kwargs.get("enable_thinking"),
                reasoning_effort=effort, preserve_thinking=kwargs.get("preserve_thinking", True),
            )
        except ValueError as exc:
            # Count and generation expose a rejected conversation as a client error.
            raise TemplateError(str(exc)) from exc

    def render(self, messages, tools, kwargs) -> str:
        return "".join(segment.text for segment in self._segments(messages, tools, kwargs))

    def tool_results(self, messages):
        # Parallel returns follow call order. Empty bodies have no observed tokens.
        for m in self._encoder.normalize_messages(messages):
            if m["role"] == "tool" and (content := m.get("content")):
                if isinstance(content, str) or any(p["type"] != "text" or p.get("text") for p in content):
                    yield m

    def render_images(self, messages, tools, kwargs):
        # The checkpoint exposes this same ordered message view to its tokenizer and processor.
        messages = self._encoder.normalize_messages(messages, preserve_thinking=kwargs.get("preserve_thinking", True))
        return self.render_tokens(messages, tools, kwargs), image_parts(messages)

    def render_tokens(self, messages, tools, kwargs) -> list[int]:
        return self._encoder.to_tokens(self._segments(messages, tools, kwargs))
