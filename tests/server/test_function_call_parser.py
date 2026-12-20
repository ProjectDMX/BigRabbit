from __future__ import annotations

import json
from time import perf_counter

import pytest

from bigrabbit.protocol.function_call_parser import FunctionCallParser, SUPPORTED_TOOL_CALL_PARSERS


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]

OPENCODE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
            },
        },
    },
]


@pytest.mark.parametrize("parser_name", SUPPORTED_TOOL_CALL_PARSERS)
def test_supported_parser_names_instantiate(parser_name):
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream("plain text")

    assert result.normal_text == "plain text"
    assert result.calls == []


@pytest.mark.parametrize(
    ("parser_name", "text"),
    [
        (
            "qwen25",
            '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
        ),
    ],
)
def test_base_json_parsers_use_declared_tool_index(parser_name, text):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "other_tool",
                "parameters": {"type": "object"},
            },
        },
        TOOLS[0],
    ]
    parser = FunctionCallParser(tools, tool_call_parser=parser_name)

    result = parser.parse_non_stream(text)

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert result.calls[0].tool_index == 1


def test_base_json_parsers_forward_unknown_tools_by_default():
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")

    result = parser.parse_non_stream(
        '<tool_call>{"name":"not_declared","arguments":{"city":"Paris"}}</tool_call>'
    )

    assert len(result.calls) == 1
    assert result.calls[0].tool_index == -1
    assert result.calls[0].name == "not_declared"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
    ],
)
def test_parser_accepts_common_tagged_tool_call_shapes(text):
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")

    result = parser.parse_non_stream(text)

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize(
    ("parser_name", "text", "expected_name", "expected_args"),
    [
        (
            "qwen3_coder",
            "<tool_call><function=read><parameter=filePath>/tmp/test_calc.py</parameter></function></tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "glm47",
            "<tool_call>read<arg_key>filePath</arg_key><arg_value>/tmp/test_calc.py</arg_value></tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "deepseekv32",
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"read\">"
            "<｜DSML｜parameter name=\"filePath\" string=\"true\">/tmp/test_calc.py</｜DSML｜parameter>"
            "</｜DSML｜invoke></｜DSML｜function_calls>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "deepseekv32",
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\">"
            "<｜DSML｜parameter name=\"filePath\">/tmp/test_calc.py</｜DSML｜parameter>"
            "</｜DSML｜invoke></｜DSML｜tool_calls>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
    ],
)
def test_parser_accepts_family_specific_tool_call_shapes(
    parser_name, text, expected_name, expected_args
):
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream(text)

    assert result.normal_text in ("", "Need files.")
    assert len(result.calls) == 1
    assert result.calls[0].name == expected_name
    assert json.loads(result.calls[0].parameters) == expected_args


# --------------------------------------------------------------------------- #
# Streaming incremental parsing (parse_stream_chunk)
# --------------------------------------------------------------------------- #
def _feed(parser, chunks):
    """Feed chunks through the streaming parser; return (per-chunk normal texts, calls)."""
    texts, calls = [], []
    for chunk in chunks:
        normal, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(normal)
        calls.extend(chunk_calls)
    return texts, calls


@pytest.mark.parametrize("parser_name", ["qwen25", "glm47", "deepseekv32", "qwen3_coder"])
def test_streaming_plain_text_releases_per_chunk(parser_name):
    # A pure-text response must stream out chunk by chunk, not buffer to the end.
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)
    texts, calls = _feed(parser, ["Hello ", "world."])
    assert texts == ["Hello ", "world."]
    assert calls == []
    assert parser.finish_stream() == ""


def test_streaming_partial_tag_holdback_then_release():
    # Text held back as a suspected tag prefix must be released once disambiguated.
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")
    texts, _ = _feed(parser, ["Hi <", "there"])
    assert "".join(texts) + parser.finish_stream() == "Hi <there"


def test_dsv32_streaming_partial_prefix_not_dropped():
    # Regression: the non-tool branch used to clear the whole buffer but return only
    # the newest chunk, dropping text held back as a suspected partial bot_token.
    parser = FunctionCallParser(TOOLS, tool_call_parser="deepseekv32")
    texts, calls = _feed(parser, ["a<", "b"])
    assert "".join(texts) + parser.finish_stream() == "a<b"
    assert calls == []


def test_streaming_finish_stream_releases_held_tail():
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")
    texts, calls = _feed(parser, ["text <tool"])
    assert calls == []
    assert "".join(texts) + parser.finish_stream() == "text <tool"


def test_dsv32_streaming_multi_param_args_prefix_stable():
    # The DSML streaming state machine emits prefix-stable fragments (vLLM-style):
    # '{"key":"' at parameter open, escaped value chars, '"' at close, '}' at
    # invoke close — concatenation IS the final arguments JSON.
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv32")
    assert parser.args_fragments_prefix_stable() is True
    block = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="glob">\n'
        '<｜DSML｜parameter name="pattern" string="true">*.py</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="true">/src</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls>"
    )
    chunks = [block[i : i + 7] for i in range(0, len(block), 7)]
    _, calls = _feed(parser, chunks)
    named = [c for c in calls if c.name]
    assert len(named) == 1 and named[0].name == "glob"
    joined = "".join(c.parameters for c in calls if c.name is None)
    assert json.loads(joined) == {"pattern": "*.py", "path": "/src"}
    # multiple argument fragments streamed mid-call, not one blob at close
    assert sum(1 for c in calls if c.name is None) >= 4
    # detector parse state agrees (used as the truncation fallback)
    assert json.loads(parser.unstreamed_arguments(named[0].tool_index)) == {
        "pattern": "*.py",
        "path": "/src",
    }


def test_streaming_support_flags():
    # Every registered detector is incremental-safe (buffered fallback remains as
    # the escape hatch for future formats, exercised via monkeypatch in
    # test_streaming_model_matrix.py::test_non_streaming_detector_falls_back_to_buffered_parse).
    for name in SUPPORTED_TOOL_CALL_PARSERS:
        assert FunctionCallParser(TOOLS, tool_call_parser=name).supports_streaming() is True


BASH_TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}}}}]
RUN = 64 * 1024


def _spans(parser, body, closed):
    detector = FunctionCallParser(BASH_TOOLS, parser).detector
    before = perf_counter()
    calls = list(detector.field_spans(body, detector_tools(), closed=closed))
    return calls, perf_counter() - before


def detector_tools():
    return FunctionCallParser(BASH_TOOLS, "glm47").tools


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("body,complete", [
    ("bash<arg_key>" + "k" * RUN, False),
    ("bash" + "<arg_key>" * (RUN // 9), False),
    ("bash" + "<arg_key>a</arg_key>" * (RUN // 20), False),
    ("bash<arg_key>command</arg_key><arg_value>" + "<arg_key>" * (RUN // 9), False),
    ("bash" + "<arg_key>a</arg_key><arg_value>b</arg_value>" * (RUN // 44) + "<arg_key>", False),
    ("bash" + "<arg_key>a</arg_key><arg_value>b</arg_value>" * (RUN // 44), True),
], ids=["key", "openers", "keys", "value", "pairs", "complete"])
def test_glm_field_spans_are_linear(body, complete, closed):
    calls, elapsed = _spans("glm47", body, closed)
    assert elapsed < .1, f"{elapsed * 1000:.1f} ms"
    # Only a complete, well-formed call is attributed. The rest are malformed under review.
    assert [name for name, *_ in calls] == (["bash"] if complete and closed else [])


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("body", [
    "<function=bash>\n<parameter=command>\n" + "x" * RUN,
    "<function=bash>\n" + "<parameter=command>\n" * (RUN // 20),
    "<function=bash>\n" + "<parameter=a>\nb\n</parameter>\n" * (RUN // 28),
    "<function=bash>\n<parameter=command>\n" + "</function" * (RUN // 10),
    "<function=bash>\n" + "<parameter=" * (RUN // 11),
    "<function=" * (RUN // 10),
], ids=["value", "openers", "params", "closers", "names", "functions"])
def test_qwen3_field_spans_are_linear(body, closed):
    _, elapsed = _spans("qwen3_coder", body, closed)
    assert elapsed < .05, f"{elapsed * 1000:.1f} ms"


def _byte_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={ch: i for i, ch in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    tok.add_special_tokens({"additional_special_tokens": [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]})
    tok.eos_token = "<|endoftext|>"
    return tok


def test_long_call_decodes_each_token_once(monkeypatch):
    import torch
    from tokenizers.decoders import DecodeStream

    from bigrabbit.tokenizer import roles as roles_module

    tok = _byte_tokenizer()
    roles = roles_module.Roles(tok, "qwen3_coder", reasoning_parser="qwen3")
    prompt = tok.encode("<|im_start|>user\nRun it.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        add_special_tokens=False)
    content = "é" * 8000  # Two byte tokens per character
    body = f"\n<function=bash>\n<parameter=command>\n{content}\n</parameter>\n</function>\n"
    call = tok.encode(body, add_special_tokens=False)
    assert len(call) >= 16000
    output = tok.encode("<tool_call>", add_special_tokens=False) + call + tok.encode(
        "</tool_call><|im_end|>", add_special_tokens=False)
    steps = 0

    class Counting:
        def __init__(self):
            self.stream = DecodeStream()

        def step(self, tokenizer, token):
            nonlocal steps
            steps += 1
            return self.stream.step(tokenizer, token)

    monkeypatch.setattr(roles_module, "DecodeStream", Counting)
    reviewed, = list(roles.calls(call, 0, True, BASH_TOOLS))
    assert reviewed.arguments == {"command": content} and steps == len(call)

    # Strict review also proves the call is served as reviewed, from the same decoded pieces.
    ids = torch.tensor(prompt + output)
    steps = 0
    segments = list(roles.segments(ids, roles.tracker(ids[:len(prompt)]), True, BASH_TOOLS, strict=True))
    assert [c.arguments for _, c in segments if c is not None] == [{"command": content}]
    assert steps == len(call)
