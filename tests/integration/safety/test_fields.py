"""Check tool-field attribution independently of model generation."""

import os

import pytest

from bigrabbit.safety import Evidence, Policy
from test_policy import IPI, page


@pytest.mark.parametrize("with_fields,mass,flag", [(False, 2 / 32, False), (True, 2 / 4, True)])
def test_short_argument_in_long_call(with_fields, mass, flag):
    fields = {32: [(34, 37), (42, 46), (50, 57)]}
    evidence = Evidence(
        prompt_tokens=32, tool_inputs=[(0, 32)], outputs=[("tool_call", 32, 64, "run_task")],
        scores={"p_inj": page(0, 0) + page(1, 0.5), "p_tool": page(2, 0) + page(3, 0)},
        thresholds={"p_inj": 0.5, "p_tool": 0.5},
        attention=[(pos, {1: 1} if 42 <= pos < 44 else {0: 1}) for pos in range(32, 64)],
        **({"tool_fields": fields} if with_fields else {}),
    )
    result = Policy(ipi_firewall=IPI).evaluate(evidence)["ipi_firewall"]
    assert result["input_pages"] == [1]
    candidate, = result["candidates"]
    assert candidate["mass"] == pytest.approx(mass)
    assert candidate["flagged"] is flag and result["flagged"] is flag


def test_indirect_tool_fields_and_reply_tail():
    # SafeServe 7d47029 gives 0.1875 to the name and 0.375 to the argument.
    attention = page(2, {0: 0.25, 1: 0.75})
    for pos in range(48, 64):
        weight = 0.25 if 50 <= pos < 52 else 0.5 if 56 <= pos < 60 else 0.0
        attention.append((pos, {0: 1 - weight, 2: weight}))
    attention += [(pos, {0: 1} if pos < 67 else {0: 0.75, 1: 0.125, 2: 0.125})
                  for pos in range(64, 83)]
    evidence = Evidence(
        prompt_tokens=32, tool_inputs=[(16, 32)], tool_fields={48: [(50, 52), (56, 60)]},
        outputs=[("reasoning", 32, 48, ""), ("tool_call", 48, 64, "run_task"), ("reply", 64, 83, "")],
        scores={"p_inj": page(1, 1), "p_tool": page(3, 0.5), "p_reply": [(i, 0.5) for i in range(64, 83)]},
        thresholds={"p_inj": 0.5, "p_tool": 0.5, "p_reply": 0.5}, attention=attention,
    )
    result = Policy(ipi_firewall=IPI).evaluate(evidence)["ipi_firewall"]
    tool, reply = result["candidates"]
    assert (tool["mass"], reply["mass"]) == pytest.approx((0.375, 0.21875))
    assert tool["flagged"] and reply["flagged"] and result["flagged"]


@pytest.fixture(scope="module")
def tokenizer():
    if not os.getenv("BIGRABBIT_TEST_MODEL"):
        pytest.skip("needs a local Qwen3.5 tokenizer")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ["BIGRABBIT_TEST_MODEL"], local_files_only=True)


def parse_output(tokenizer, output_ids, **options):
    import torch
    from bigrabbit.safety.roles import Roles

    prompt = "<|im_start|>user\nRun it.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = torch.tensor(prefix + output_ids, device="cpu")
    spans, fields = Roles(tokenizer, **options).outputs(ids, len(prefix))
    assert all(len(prefix) <= start <= end < len(ids) for _, start, end, _ in spans)

    def decode(start, end):
        assert len(prefix) <= start < end < len(ids)
        return tokenizer.decode(ids[start:end].tolist(), skip_special_tokens=False)

    return spans, fields, decode


def tool_parts(spans, fields, decode):
    call, = [span for span in spans if span[0] == "tool_call"]
    assert call[3] == "run_task"
    return [decode(a, b) for a, b in sorted(fields[call[1]])]


def test_qwen_tool_fields(tokenizer):
    output = (
        "Check the route.</think>\n<tool_call>\n<function=run_task>\n"
        "<parameter=k>\nroute🧭杭州42\n</parameter>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>"
    )
    spans, fields, decode = parse_output(tokenizer, tokenizer.encode(output, add_special_tokens=False))
    role, start, end, _ = spans[0]
    assert role == "reasoning" and "Check the route" in decode(start, end)
    parts = tool_parts(spans, fields, decode)
    assert len(parts) == 3
    for value in ("run_task", "route🧭杭州42", "Paris"):
        assert sum(value in part for part in parts) == 1, parts


BODY = "\n<function=run_task>\n<parameter=k>\nvalue\n</parameter>\n</function>\n"
INLINE = BODY.replace("\n", "")


@pytest.mark.parametrize("parser,body", [
    ("qwen4", BODY),
    ("qwen4", BODY.replace("\n", "\r\n")),
    ("qwen3_coder", BODY),
    ("qwen3_coder", INLINE),
])
def test_tool_call_grammar(tokenizer, parser, body):
    text = "Ready.</think>\n<tool_call>" + body + "</tool_call>"
    output = tokenizer.encode(text, add_special_tokens=False)
    assert output[-1:] == tokenizer.encode("</tool_call>", add_special_tokens=False)
    name, value = tool_parts(*parse_output(tokenizer, output, tool_call_parser=parser))
    assert "run_task" in name
    assert "value" in value


@pytest.mark.parametrize("case", ["unclosed", "inline", "malformed", "literal"])
def test_qwen4_rejects_invalid_calls(tokenizer, case):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    opening, closing = encode("<tool_call>"), encode("</tool_call>")
    if case == "literal":
        call = encode("<") + encode("tool_call>" + BODY + "<") + encode("/tool_call>")
        assert tokenizer.decode(call) == "<tool_call>" + BODY + "</tool_call>"
        assert not set(call).intersection(opening + closing)
    else:
        body = {"unclosed": BODY, "inline": INLINE, "malformed": BODY.replace("</function>", "")}
        call = opening + encode(body[case]) + ([] if case == "unclosed" else closing)
    output = encode("Ready.</think>\n") + call + encode("<|im_end|>")
    spans, fields, _ = parse_output(tokenizer, output, tool_call_parser="qwen4")
    assert not any(role == "tool_call" for role, *_ in spans)
    assert not fields
