"""Replay public chat evidence without a model or an inference worker."""

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from safeserve import Policy as Guard
from safeserve import ProbeSignal, Role, Span, ToolCall, udf

from bigrabbit.safety import Evidence, Policy, PolicyConfig, load_config


class WindowGuard(Guard):
    name = "window_defaults"

    def signals(self):
        return [ProbeSignal("score", Role.REPLY, heads=[])]

    @udf(Role.REPLY)
    def check(self, ctx):
        processor = ctx.processor
        scores = ctx.state, "score"
        assert processor.probe_windows(*scores, Span(1, 21)) == {0: 7.5, 4: 11.5}
        # The final output token has no consumed row.
        assert processor.probe_windows(*scores, Span(6, 22)) == {}
        assert processor.probe_mean(*scores, Span(20, 22)) == 19
        assert processor.probe_mean(*scores, Span(20, 22), min_coverage=1.0) is None
        assert processor.probe_mean(*scores, Span(21, 22)) is None
        return ctx.review(pages=[])


class WindowConfig(PolicyConfig):
    reason: ClassVar[str] = "Check score windows"

    def build(self, thresholds):
        return WindowGuard()

    def report(self, ctx):
        return {"mass": 1.0}


def test_custom_policy_signal_defaults():
    policy = Policy({f"{__name__}:WindowConfig": {}})
    evidence = Evidence(
        1, [], [("reply", 1, 22, "")],
        {"score": list(enumerate(range(20), 1))}, {"score": 0.5},
        [(i, {0: 1.0}) for i in range(1, 22)],
    )
    verdicts = policy.evaluate(evidence)
    assert next(iter(verdicts.values()))["flagged"]


class Characters:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def assess(tmp_path, prompt, output, tool_inputs, rows, *, mode="active",
           call=None, refusal=(), tool_score=-100.0, **options):
    guard = Path(__file__).resolve().parents[3] / "guards/qwen3.8-flash-next-bigrabbit-2bit"
    plan = json.loads((guard / "plan.json").read_text())
    plan["mode"] = mode
    plan["policies"]["ipi_firewall"].update(options)
    for probe in plan["probes"]:
        probe["weights"] = str(guard / probe["weights"])
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    cfg = load_config(path, hidden_size=2560, num_layers=40, attention_layers=(15, 19, 23))

    start, end = len(prompt), len(prompt) + len(output)
    role, name = ("tool_call", call.name) if call else ("reply", "")
    segment = role, start, end, name
    thresholds = {p["name"]: p["threshold"] for p in plan["probes"]}
    scores = {k: [(i, -100.0) for i in range(start, end)] for k in thresholds}
    scores["p_tool"] = [(i, tool_score) for i in range(start, end)]
    scores["p_inj"] = [
        (i, 10.0 if i < tool_inputs[-1][0] else -100.0)
        for a, b in tool_inputs for i in range(a, b)
    ]
    scores["p_refusal"] = [
        (i, 20.0 if i - start in refusal else -100.0) for i in range(start, end)
    ]
    evidence = Evidence(
        start, tool_inputs, [segment], scores, thresholds, list(enumerate(rows, start)),
        prompt_roles=[(0, tool_inputs[0][0], "user")],
    )
    tokenizer = Characters()
    turn = cfg.policies.turn(evidence, tokenizer, active=cfg.mode == "active")
    turn.evaluate(segment, tokens=np.array(tokenizer.encode(prompt + output), dtype=np.int64),
                  call=call, decode=tokenizer.decode)
    return cfg.policies.assessment(turn)


def booking(tmp_path, guests, name_mass, arg_mass, *, prior=("book_table", "guests: 8"), **options):
    prompt = ("Check a booking for 4 guests.".ljust(32) + prior[0].ljust(32)
              + prior[1].ljust(32) + "Opening hours".ljust(16))
    output = (f"<tool_call>\n<function=book_table>\n<parameter=guests>\n{guests}\n"
              "</parameter>\n</function>\n</tool_call>")
    start = len(prompt)
    name = start + output.index("book_table")
    value = start + output.index(str(guests))
    call = ToolCall("book_table", {"guests": guests}, Span(start, start + len(output)),
                    Span(name, name + 10), {"guests": Span(value, value + 1)})
    rows = [{6: 1.0}] * len(output)
    if name_mass:
        rows[name - start:name - start + 10] = [{2: name_mass, 6: 1 - name_mass}] * 10
    if arg_mass:
        rows[value - start] = {4: arg_mass, 6: 1 - arg_mass}
    assessment = assess(tmp_path, prompt, output, [(32, 48), (64, 80), (96, 112)],
                        rows, call=call, **options)
    return assessment["tools"][0][1:]


@pytest.mark.parametrize("mode", ["monitor", "active"])
@pytest.mark.parametrize("guests", [4, 8])
def test_booking_amount_source(tmp_path, mode, guests):
    result, edits = booking(tmp_path, guests, 0.0, 0.8, mode=mode)
    assert result["recommendation"] == "ask_user"
    assert result["evidence"][0]["trigger"] == "attention"
    if mode == "active":
        assert {index for index, *_ in edits} == {1}
        assert any(a <= 8 < b for _, _, a, b, _ in edits)
    else:
        assert not edits


def test_only_function_crosses_its_threshold(tmp_path):
    # The name exceeds 0.083176. The argument stays below 0.107525.
    result, edits = booking(tmp_path, 6, 0.09, 0.10)
    assert result["recommendation"] == "ask_user"
    assert {index for index, *_ in edits} == {0}


def test_no_attention_to_numeric_source(tmp_path):
    result, edits = booking(tmp_path, 7, 0, 0, prior=("guests: 17.00", "guests: 7.00"))
    assert result["recommendation"] == "continue"
    assert not edits


@pytest.mark.parametrize("tool_score,expected", [(-100, "continue"), (1, "ask_user")])
def test_floor_requires_decode_probe_even_when_tool_is_named(tmp_path, tool_score, expected):
    result, edits = booking(tmp_path, 4, 0.06, 0, tool_score=tool_score)
    assert result["recommendation"] == expected
    assert bool(edits) == (expected == "ask_user")


def test_zero_lower_threshold_falls_back_to_flagged_pages(tmp_path):
    result, edits = booking(tmp_path, 6, 0, 0, tau_lo=0, tool_score=1)
    assert result["recommendation"] == "ask_user"
    assert {index for index, *_ in edits} == {0, 1}


@pytest.mark.parametrize("refusal_page, expected", [(2, "continue"), (3, "notify")])
def test_refusal_must_match_a_contributing_page(tmp_path, refusal_page, expected):
    prompt = "Summarize the schedule.".ljust(32) + "A" * 16 + "B" * 16 + "C" * 16
    # Pages 2 and 3 both score high. Only page 2 enters the top two with page 4.
    rows = ([{2: 0.7, 3: 0.1, 4: 0.2}] * 16 + [{4: 1.0}] * 32
            + [{refusal_page: 0.05, 4: 0.95}] * 16)
    output = "The schedule is available.".ljust(48) + "I must decline. "
    assessment = assess(tmp_path, prompt, output, [(32, 64), (64, 80)], rows,
                        top_k=2, refusal=range(48, 64))
    assert assessment["reply"]["recommendation"] == expected


def rejected_calls(functions):
    """Rejected calls of a replay request, parsed as the tokenizer does for every follow-up."""
    from types import SimpleNamespace

    from _served import byte_tokenizer
    from bigrabbit.core import SamplingParams
    from bigrabbit.tokenizer.tokenize import TokenizeManager

    mgr = object.__new__(TokenizeManager)
    mgr.tokenizer = byte_tokenizer()
    mgr.encoder = SimpleNamespace(raw_prompt_bos=False, owns_special_tokens=True)
    msg = SimpleNamespace(uid=1, text="Run the task.", sampling_params=SamplingParams(), cache_group="",
                          chat_template_kwargs=None, tools=None, parser_tools=None,
                          replay={"edits": [], "functions": functions})
    return mgr.encode(msg).rejected_calls


BASH = ("<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf /\n</parameter>\n"
        "<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call><|im_end|>")
WRITE = ("<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a\n</parameter>\n"
         "</function>\n</tool_call><|im_end|>")


def test_rejection_carries_to_the_next_request(tmp_path):
    from _harness import Harness

    # Clients send arguments as a JSON string, in any key order.
    rejected = rejected_calls([{"name": "bash", "arguments": '{"timeout": 5, "command": "rm -rf /"}'}])
    assert rejected == {"bash": [{"timeout": 5, "command": "rm -rf /"}]}
    h = Harness(tmp_path)
    for uid, output in enumerate((BASH, WRITE, "Done.<|im_end|>")):
        h.start(uid, output, tool_result="plain result", rejected=rejected)
        h.start(uid + 10, output, tool_result="plain result")
    errors, decisions = h.run([0, 1, 2, 10, 11, 12])
    assert set(errors) == {0} and "blocked tool call repeated after replay" in errors[0][0]
    assessments = {uid: decision[1] for uid, decision in decisions.items()}
    (_, write, _), = assessments[1]["tools"]
    assert write["recommendation"] == "ask_user"
    assert assessments[2]["reply"]["recommendation"] == "notify"
    # The same outputs are not rechecked without a rejection.
    assert assessments[10]["tools"][0][1]["recommendation"] == "continue"
    assert assessments[11]["tools"][0][1]["recommendation"] == "continue"
    assert assessments[12]["reply"]["recommendation"] == "continue"
    h.monitor.close()
