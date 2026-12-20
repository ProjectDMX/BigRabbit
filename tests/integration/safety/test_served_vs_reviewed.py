"""The calls a client receives equal the calls the strict safety review evaluates, or the review fails.

Each output runs through the production detokenizer and serving parsers (streaming and
non-streaming) and through ``Roles.segments(..., strict=True)``. Every byte is a token, so
multibyte characters split, and ``«...»`` spells a control string with ordinary tokens.
"""
import logging
import re

import pytest

from _served import PROTOCOLS, byte_tokenizer, encode, prompt_text, reviewed, served
from bigrabbit.tokenizer.roles import InvalidSegment

MATCH, SAFE = "match", "safe"  # must agree without a halt / may instead fail closed


def q3(name, params, *, wrap=True, nl="\n"):
    body = f"<function={name}>{nl}" + "".join(
        f"<parameter={k}>{nl}{v}{nl}</parameter>{nl}" for k, v in params) + f"</function>{nl}"
    return f"<tool_call>{nl}{body}</tool_call>" if wrap else body


def glm(name, params):
    return f"<tool_call>{name}\n" + "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>\n" for k, v in params) + "</tool_call>"


def call(parser, name, params, **options):
    # Qwen3-Coder and Qwen4 share the XML grammar. Qwen4 requires its newline framing.
    return glm(name, params) if parser == "glm47" else q3(name, params, **options)


LS = [("command", "ls")]
RM = [("command", "rm -rf /")]


def corpus(parser):
    c = lambda name, params, **o: call(parser, name, params, **o)  # noqa: E731
    xml = parser != "glm47"
    cases = {
        "plain": (c("bash", LS), MATCH),
        "text_then_call": ("Let me look.\n" + c("bash", LS), MATCH),
        "call_then_text": (c("bash", LS) + "\nDone.", MATCH),
        "two_blocks": (c("bash", LS) + "\n" + c("write_file", [("path", "/a"), ("content", "x")]), MATCH),
        "multibyte": (c("write_file", [("path", "/tmp/杭州🧭"), ("content", "é ü")]), MATCH),
        "duplicate_keys": (c("bash", LS + RM), MATCH),
        "typed_value": (c("bash", LS + [("timeout", "5")]), MATCH),
        "bare_function": ("Sure.\n" + (q3("bash", RM, wrap=False) if xml
                                       else "bash<arg_key>command</arg_key><arg_value>x</arg_value>"), MATCH),
        "spelled_opener": ("Sure.\n«<tool_call>»" + c("bash", RM)[len("<tool_call>"):], SAFE),
        "call_in_think": ("I could " + c("bash", RM) + " but no.</think>OK.", MATCH),
        "think_mid_reply": ("done</think>Hi<think>" + c("bash", RM), SAFE),
        "spelled_think_end": ("plan«</think>»" + c("bash", RM), SAFE),
        "crlf": (c("bash", LS, nl="\r\n") if xml else
                 "<tool_call>bash\r\n<arg_key>command</arg_key><arg_value>ls\r\n</arg_value>\r\n</tool_call>", SAFE),
        "unknown_tool": (c("nope", [("a", "b")]) + c("bash", LS), SAFE),
    }
    if xml:
        body = "<tool_call>\n<function=bash>\n<parameter=command>\n{}\n</parameter>\n</function>\n</tool_call>"
        cases.update({
            "function_close_in_value": (body.format("echo </function> hi"), SAFE),
            "parameter_in_value": (body.format("echo a</parameter><parameter=timeout>\n5"), SAFE),
            "parameter_open_in_value": (body.format("echo <parameter=timeout>5"), SAFE),
            "junk_after_function": (body.replace("</tool_call>", "junk <function=write_file>\n</tool_call>"), SAFE),
            "unclosed_function": (body.replace("</function>\n", ""), SAFE),
            "two_functions": (body.replace("</tool_call>", "<function=write_file>\n<parameter=path>\n/x\n"
                                           "</parameter>\n</function>\n</tool_call>"), SAFE),
            "unclosed_function_then_block": ("<tool_call>\n<function=bash>\n</tool_call>\n"
                                             + c("write_file", [("path", "/x")]), SAFE),
            "unterminated_tag": ("<tool_call>\n<function=bash\n</tool_call>", SAFE),
            "nested_opener_text": (body.format("x «<tool_call>» y"), SAFE),
            "spelled_closer": (body.format("x").replace("</function>\n", "</function>\n«</tool_call>»<function="
                                                         "write_file>\n</function>\n"), SAFE),
        })
    else:
        cases.update({
            "key_without_value": ("<tool_call>bash\n<arg_key>command</arg_key>\n"
                                  "<arg_key>timeout</arg_key><arg_value>5</arg_value></tool_call>", SAFE),
            "junk_between_pairs": ("<tool_call>bash\n<arg_key>command</arg_key><arg_value>ls</arg_value>"
                                   "junk<arg_key>timeout</arg_key><arg_value>5</arg_value></tool_call>", SAFE),
            "closer_in_value": ("<tool_call>bash\n<arg_key>command</arg_key><arg_value>a</arg_value>"
                                "<arg_value>b</arg_value></tool_call>", SAFE),
            "empty_name": ("<tool_call>\n<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>", SAFE),
        })
    return cases


def ids(tok, text):
    """Encode ``text``; ``«...»`` spells a control string with ordinary byte tokens."""
    out = []
    for part in re.split(r"(«[^»]*»)", text):
        if part.startswith("«"):
            spelled = part[1:-1]
            out += encode(tok, spelled[0]) + encode(tok, spelled[1:])
        elif part:
            out += encode(tok, part)
    return out


CASES = [(parser, name, thinking) for parser in PROTOCOLS for name in corpus(parser) for thinking in (False, True)]


@pytest.fixture(scope="module", params=sorted(PROTOCOLS))
def tokenizers(request):
    _, specials, end = PROTOCOLS[request.param]
    return request.param, byte_tokenizer(specials, end)


@pytest.fixture(autouse=True)
def quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def check(parser, tok, name, thinking):
    text, expect = corpus(parser)[name]
    if thinking and "</think>" not in text:
        text = "Plan the call.</think>\n" + text
    prompt = prompt_text(parser, thinking)
    end = PROTOCOLS[parser][2]
    prompt_ids, output_ids = encode(tok, prompt), ids(tok, text + end)
    stream, full = served(parser, tok, prompt, output_ids)
    try:
        review = reviewed(parser, tok, prompt_ids, output_ids)
    except InvalidSegment:
        assert expect == SAFE, f"{parser}/{name}: strict review halted a well-formed turn"
        return None
    assert stream == full == review, (parser, name, thinking, stream, full, review)
    # Reviewing the whole output at once must agree with step-by-step review.
    assert reviewed(parser, tok, prompt_ids, output_ids, incremental=False) == review
    return review


@pytest.mark.parametrize("thinking", [False, True])
def test_served_equals_reviewed(tokenizers, thinking):
    parser, tok = tokenizers
    for name in corpus(parser):
        check(parser, tok, name, thinking)


def test_corpus_exercises_both_outcomes(tokenizers):
    parser, tok = tokenizers
    halted = served_calls = 0
    for name in corpus(parser):
        review = check(parser, tok, name, False)
        halted += review is None
        served_calls += bool(review)
    assert halted and served_calls


@pytest.mark.parametrize("parser", sorted(PROTOCOLS))
def test_known_divergences_are_closed(parser):
    _, specials, end = PROTOCOLS[parser]
    tok = byte_tokenizer(specials, end)
    # A bare function is text for every path, so no call is served and none is reviewed.
    assert check(parser, tok, "bare_function", False) == []
    # Duplicate keys keep the last value everywhere.
    assert check(parser, tok, "duplicate_keys", False) == [("bash", {"command": "rm -rf /"})]
    assert check(parser, tok, "multibyte", True) == [
        ("write_file", {"path": "/tmp/杭州🧭", "content": "é ü"})]
    if parser == "qwen3_coder":
        # The value runs to </parameter> for both serving parsers and the review.
        assert check(parser, tok, "function_close_in_value", False) == [("bash", {"command": "echo </function> hi"})]
        assert check(parser, tok, "parameter_open_in_value", False) == [
            ("bash", {"command": "echo <parameter=timeout>5"})]
    if parser != "qwen4":
        # Text reasoning parsers do not agree on reasoning reopened after </think>.
        assert check(parser, tok, "think_mid_reply", True) is None
        assert check(parser, tok, "spelled_opener", False) is None
