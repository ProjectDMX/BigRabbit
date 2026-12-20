"""Byte-level tokenizers and the real serving pipeline for served-vs-reviewed checks.

Every byte is its own token, so multibyte characters split across tokens, and the protocol's
control strings are single added tokens. ``served`` runs a sampled token sequence through the
production detokenizer, ``generate_events`` (streaming) and ``generate_full`` (non-streaming);
``reviewed`` runs it through ``Roles.segments`` exactly as the safety monitor does.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

CHATML = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
          "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
GLM = ("[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
       "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
       "<tool_response>", "</tool_response>", "<arg_key>", "</arg_key>", "<arg_value>",
       "</arg_value>", "<|begin_of_image|>", "<|end_of_image|>")

# Tool-call format -> (reasoning parser, special tokens, end-of-turn token).
PROTOCOLS = {
    "qwen3_coder": ("qwen3", CHATML, "<|im_end|>"),
    "qwen4": ("qwen4", CHATML, "<|im_end|>"),
    "glm47": ("glm", GLM, "<|endoftext|>"),
}

TOOLS = [
    {"type": "function", "function": {"name": "bash", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "write_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}},
]


def byte_tokenizer(specials=CHATML, eos="<|endoftext|>"):
    """A byte-level BPE without merges: one token per UTF-8 byte plus single-token specials."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={ch: i for i, ch in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    tok.add_special_tokens({"additional_special_tokens": list(specials)})
    tok.eos_token = eos
    return tok


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def prompt_text(parser, thinking=True):
    if parser == "glm47":
        return "[gMASK]<sop><|user|>Run it.<|assistant|>" + ("<think>" if thinking else "</think>")
    if parser == "qwen4":
        return "<|im_start|>user\nRun it.<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if thinking else "")
    return "<|im_start|>user\nRun it.<|im_end|>\n<|im_start|>assistant\n" + (
        "<think>\n" if thinking else "<think>\n\n</think>\n\n")


class _State:
    def __init__(self, parser, tok, prompt, acks):
        reasoning, _, _ = PROTOCOLS[parser]
        self.config = SimpleNamespace(tool_call_parser=parser, reasoning_parser=reasoning)
        self._manager = SimpleNamespace(tokenizer=tok, render_prompt=lambda msg: prompt)
        self._acks = acks

    def frontend_tokenizer(self):
        return self._manager

    async def wait_for_ack(self, uid):
        for ack in self._acks:
            yield ack


def _acks(parser, tok, output_ids):
    from bigrabbit.tokenizer.detokenize import DetokenizeManager
    from bigrabbit.tokenizer.qwen4 import Qwen4Encoder

    controls = Qwen4Encoder.output_control_tokens if parser == "qwen4" else ()
    eos = {tok.convert_tokens_to_ids(PROTOCOLS[parser][2])}
    detok = DetokenizeManager(tok, frozenset(eos), control_tokens=controls)
    acks = []
    for i, token in enumerate(output_ids):
        finished = i == len(output_ids) - 1
        msg = SimpleNamespace(uid=1, next_token=token, finished=finished, matched_stop=None, stop_strs=None)
        (text, ctl), = detok.detokenize_with_controls([msg])
        acks.append(SimpleNamespace(
            incremental_output=text, control_tokens=ctl, prompt_tokens_delta=0, completion_tokens_delta=1,
            cached_tokens=0, finished=finished, finish_reason="stop", matched_stop=None, error=None,
            assessment=None))
    return acks


def _calls(items):
    return [(c.name, json.loads(c.parameters)) for c in items]


def served(parser, tok, prompt, output_ids, tools=TOOLS):
    """``(stream_calls, full_calls)`` as (name, arguments) lists through the production server path."""
    from bigrabbit.core import SamplingParams
    from bigrabbit.server.generation import GenSpec, ToolCallsDelta, generate_events, generate_full

    def spec():
        return GenSpec(messages=[{"role": "user", "content": "Run it."}], sampling_params=SamplingParams(),
                       template_tools=tools, parser_tools=tools)

    async def stream():
        calls = []
        state = _State(parser, tok, prompt, _acks(parser, tok, output_ids))
        async for event in generate_events(1, spec(), state):
            if isinstance(event, ToolCallsDelta):
                calls.extend(event.calls)
        return _calls(calls)

    async def full():
        state = _State(parser, tok, prompt, _acks(parser, tok, output_ids))
        return _calls((await generate_full(1, spec(), state)).tool_calls)

    return asyncio.run(stream()), asyncio.run(full())


def reviewed(parser, tok, prompt_ids, output_ids, tools=TOOLS, *, incremental=True):
    """(name, arguments) of every call the strict safety review evaluates, in order."""
    from bigrabbit.tokenizer.roles import Roles

    roles = Roles(tok, parser, reasoning_parser=PROTOCOLS[parser][0])
    ids = torch.tensor(list(prompt_ids) + list(output_ids), dtype=torch.int64)
    tracker = roles.tracker(ids[:len(prompt_ids)])
    calls = []
    ends = range(len(prompt_ids) + 1, len(ids) + 1) if incremental else [len(ids)]
    for end in ends:
        for _, call in roles.segments(ids[:end], tracker, end == len(ids), tools, strict=True):
            if call is not None:
                calls.append((call.name, call.arguments))
    return calls
