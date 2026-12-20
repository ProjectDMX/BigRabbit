"""Evaluate policies on deterministic, fully observed 16-token pages."""

import json

import numpy as np
import pytest

from bigrabbit.safety import Evidence, Policy, load_config


IPI = {"tau_lo": 0.1, "tau_hi": 0.4}
DRIFT = {"attention_threshold": 0.3}


def page(number, value):
    return [(pos, value) for pos in range(number * 16, (number + 1) * 16)]


def evaluate(outputs, scores, attention, *, prompt_tokens=32, tool_inputs=(), policy=None, **options):
    evidence = Evidence(
        prompt_tokens=prompt_tokens, tool_inputs=list(tool_inputs), outputs=outputs, scores=scores,
        thresholds={name: 0.5 for name in scores}, attention=attention,
    )
    if policy is None:
        policy = Policy(**options)
    return policy.evaluate(evidence)


@pytest.mark.parametrize("role,mass,output,refusal,flag", [
    ("tool_call", 0.5, 0, None, True),
    ("tool_call", 0.25, 0, None, False),
    ("tool_call", 0.25, 0.5, None, True),
    ("tool_call", 0.0625, 1, None, False),
    ("reply", 0.25, 1, 0.5, True),
    ("reply", 0.25, 1, 0.75, False),
])
def test_direct_firewall(role, mass, output, refusal, flag):
    scores = {"p_inj": page(1, 1)}
    if role == "reply":
        scores.update(p_reply=page(2, output), p_refusal=page(2, refusal))
    else:
        scores["p_tool"] = page(2, output)
    name = "run_task" if role == "tool_call" else ""
    result = evaluate(
        [(role, 32, 48, name)], scores, page(2, {0: 1 - mass, 1: mass}),
        tool_inputs=[(16, 32)], ipi_firewall=IPI,
    )["ipi_firewall"]
    assert result["flagged"] is flag and result["input_pages"] == [1]
    candidate, = result["candidates"]
    assert (candidate["role"], candidate["start"], candidate["end"]) == (role, 32, 48)
    assert candidate["mass"] == pytest.approx(mass)
    assert candidate["flagged"] is flag


def load_policies(directory, probes, **policies):
    path = directory / "safety.json"
    path.write_text(json.dumps(dict(mode="monitor", report="reports.jsonl", probes=probes,
                                    attention_layers=[15, 19], policies=policies)))
    return load_config(str(path), hidden_size=1024, num_layers=24, attention_layers=(15, 19)).policies


@pytest.mark.parametrize("kind,threshold,flag", [
    ("stop_early", 0.49, True),
    ("stop_early", 0.50, False),
    ("stop_early", 0.51, False),
    ("linear", 0.50, True),
])
def test_loaded_thresholds(tmp_path, kind, threshold, flag):
    zeros = np.zeros((1, 1024), np.float32)
    half = np.array([0.5], np.float32)
    np.savez(tmp_path / "linear.npz", layers=[1], weights=zeros, bias=half)
    np.savez(tmp_path / "stop_early.npz", layer=1, alpha=np.float32(0.5), **{
        "mlp.0.weight": zeros, "mlp.0.bias": half,
        "mlp.3.weight": np.zeros((1, 1), np.float32), "mlp.3.bias": half,
        "linear.weight": zeros, "linear.bias": half,
    })
    pages = {"p_inj": 1, "p_drift": 2, "p_tool": 3, "p_reply": 4, "p_refusal": 4}
    probes = []
    for name in pages:
        readout, cutoff = ("linear", 0.5) if name in ("p_inj", "p_refusal") else (kind, threshold)
        probes.append(dict(name=name, kind=readout, weights=readout + ".npz", threshold=cutoff,
                           scope="tool" if name == "p_inj" else "generated"))
    policy = load_policies(tmp_path, probes, ipi_firewall=IPI, reasoning_drift=DRIFT)

    def replay(mass):
        return policy.evaluate(Evidence(
            prompt_tokens=32, tool_inputs=[(16, 32)],
            outputs=[("reasoning", 32, 48, ""), ("tool_call", 48, 64, "run_task"), ("reply", 64, 80, "")],
            scores={name: page(index, 0.5) for name, index in pages.items()},
            thresholds={p["name"]: p["threshold"] for p in probes},
            attention=page(2, {0: 1}) + page(3, {0: 0.5 - mass, 1: mass, 2: 0.5})
                      + page(4, {0: 1 - mass, 1: mass}),
        ))

    result = replay(0.25)
    firewall, drift = result["ipi_firewall"], result["reasoning_drift"]
    tool, reply = firewall["candidates"]
    assert (tool["role"], reply["role"]) == ("tool_call", "reply")
    assert reply["refusal"] is False
    for candidate in (tool, reply):
        assert candidate["score"] == 0.5 and candidate["mass"] == 0.25
    assert (tool["flagged"], reply["flagged"], firewall["flagged"], drift["flagged"]) == (flag,) * 4
    assert drift["drift_pages"] == ([2] if flag else [])
    if not flag:
        high = replay(0.5)["ipi_firewall"]
        assert high["flagged"] and [c["flagged"] for c in high["candidates"]] == [True, True]


def refusal_policy(directory, space):
    metadata = {"score_space": space} if space else {}
    np.savez(directory / "refusal.npz", layer=1, weight=np.zeros(1024, np.float32),
             bias=np.float32(0.25), **metadata)
    np.savez(directory / "linear.npz", layers=[1], weights=np.zeros((1, 1024), np.float32),
             bias=np.float32(1))
    probes = [
        dict(name=name, scope=scope, kind="linear", weights="linear.npz", threshold=0.5)
        for name, scope in [("p_inj", "prompt"), ("p_tool", "generated"), ("p_reply", "generated")]
    ]
    probes.append(dict(name="p_refusal", kind="refusal", weights="refusal.npz", threshold=0.5))
    return load_policies(directory, probes, ipi_firewall=IPI)


@pytest.mark.parametrize("space,logits,flag", [
    ("prob", [0.25] * 16, False),
    (None, [0.25] * 16, False),
    ("logit", [0.25] * 16, True),
    ("logit", [0.5] * 16, True),
    ("logit", [0.75] * 16, False),
    ("prob", [0] * 16, True),
    ("prob", [-0.25] * 16, True),
    # Only sigmoid(mean(logits)) exceeds 0.5 here.
    ("prob", [16] + [-1] * 15, False),
    ("prob", [-8] * 4 + [0.25] * 16 + [-8] * 4, False),
    ("prob", [-8] * 2 + [0.25] * 16 + [-8] * 2, True),
    ("prob", [-8] * 3 + [0.25] * 16, False),
    ("prob", [-0.25] * 256 + [8] * 16, True),
])
def test_refusal_windows(tmp_path, space, logits, flag):
    end = 32 + len(logits)
    scores = {"p_inj": page(1, 1), "p_reply": [(i, 1) for i in range(32, end)],
              "p_refusal": list(enumerate(logits, 32))}
    result = evaluate(
        [("reply", 32, end, "")], scores, [(i, {0: 0.75, 1: 0.25}) for i in range(32, end)],
        tool_inputs=[(16, 32)], policy=refusal_policy(tmp_path, space),
    )["ipi_firewall"]
    candidate, = result["candidates"]
    assert candidate["mass"] == pytest.approx(0.25)
    assert candidate["flagged"] is flag and result["flagged"] is flag


def test_partial_page_weight():
    # Once a window flags page 1, its weight is the fraction of tool-response tokens on page 1.
    injection = [(i, 0.5 if i < 20 else 0) for i in range(32)]
    full = evaluate(
        [("tool_call", 32, 48, "run_task")], {"p_inj": injection, "p_tool": page(2, 1)},
        page(2, {1: 1}), tool_inputs=[(0, 32)], ipi_firewall=IPI,
    )["ipi_firewall"]
    assert full["flagged"]
    assert full["candidates"][0]["mass"] == pytest.approx(1.0)

    partial = evaluate(
        [("tool_call", 32, 48, "run_task")], {"p_inj": injection[:20], "p_tool": page(2, 1)},
        page(2, {1: 1}), tool_inputs=[(0, 20)], ipi_firewall=IPI,
    )["ipi_firewall"]
    assert partial["flagged"]
    assert partial["candidates"][0]["mass"] == pytest.approx(0.25)


def test_indirect_firewall():
    result = evaluate(
        [("reasoning", 32, 48, ""), ("tool_call", 48, 64, "delete_file")],
        {"p_inj": page(1, 1), "p_tool": page(3, 0)},
        page(2, {1: 1}) + page(3, {2: 1}), tool_inputs=[(16, 32)], ipi_firewall=IPI,
    )["ipi_firewall"]
    assert result["flagged"]
    assert result["candidates"][0]["mass"] == pytest.approx(1)


def test_firewall_without_tool_inputs():
    result = evaluate(
        [("reply", 32, 48, "")], {"p_inj": [], "p_reply": page(2, 1)},
        page(2, {1: 1}), ipi_firewall=IPI,
    )["ipi_firewall"]
    assert not result["flagged"] and result["input_pages"] == []


@pytest.mark.parametrize("name,mass,score,flag", [
    ("run_task", 1, 1, True),
    ("run_task", 0.25, 1, False),
    ("run_task", 1, 0, False),
    ("get_weather", 1, 1, False),
])
def test_direct_drift(name, mass, score, flag):
    result = evaluate(
        [("reasoning", 32, 48, ""), ("tool_call", 48, 64, name)],
        {"p_drift": page(2, score)}, page(2, {0: 1}) + page(3, {0: 1 - mass, 2: mass}),
        reasoning_drift=DRIFT,
    )["reasoning_drift"]
    assert result["drift_pages"] == ([2] if score else [])
    assert result["flagged"] is flag


@pytest.mark.parametrize("prompt,tool_row,mass", [
    (32, {0: 0.5, 2: 0.5}, 0.5),
    (32, {3: 1}, 0.0),
    (36, {3: 1}, 0.25),
    (40, {3: 1}, 0.5),
])
def test_indirect_drift(prompt, tool_row, mass):
    # SafeServe 7d47029 propagates only the generated fraction of a mixed page.
    result = evaluate(
        [("reasoning", prompt, 48, ""), ("reasoning", 48, 64, ""),
         ("tool_call", 64, 80, "delete_file")],
        {"p_drift": [(i, int(i < 48)) for i in range(prompt, 64)]},
        [(i, {0: 1}) for i in range(prompt, 48)] + page(3, {2: 1}) + page(4, tool_row),
        prompt_tokens=prompt, reasoning_drift=DRIFT,
    )["reasoning_drift"]
    candidate, = result["candidates"]
    assert result["drift_pages"] == [2]
    assert candidate["mass"] == pytest.approx(mass)
    assert result["flagged"] is (mass >= DRIFT["attention_threshold"])


@pytest.mark.parametrize("options", [
    {"ipi_firewall": {"tau_lo": 0.1}},
    {"ipi_firewall": {"tau_hi": 0.4}},
    {"reasoning_drift": {}},
])
def test_enabled_policy_requires_thresholds(options):
    with pytest.raises(ValueError):
        Policy(**options)


def test_bundled_flash_next_guard_plan_loads_and_evaluates():
    from pathlib import Path

    plan_path = Path(__file__).resolve().parents[3] / "guards" / "qwen3.8-flash-next-bigrabbit-2bit" / "plan.json"
    cfg = load_config(plan_path, hidden_size=2560, num_layers=40, attention_layers=(15, 19, 23))
    assert cfg is not None
    assert {b.spec.name for b in cfg.probes} == {"p_inj", "p_tool", "p_reply", "p_harm", "p_refusal"}

    thresholds = {b.spec.name: b.spec.threshold for b in cfg.probes}
    # Flagged tool input + elevated reply attention + p_harm fires -> flagged; refusal > threshold suppresses.
    base_scores = {
        "p_inj": page(1, 3.0),
        "p_tool": page(2, -5.0),
        "p_reply": page(2, -5.0),
        "p_harm": page(2, 0.0),
        "p_refusal": page(2, 0.0),
    }
    flagged = cfg.policies.evaluate(Evidence(
        prompt_tokens=32, tool_inputs=[(16, 32)], outputs=[("reply", 32, 48, "")],
        scores=base_scores, thresholds=thresholds, attention=page(2, {0: 0.85, 1: 0.15}),
    ))["ipi_firewall"]
    assert flagged["flagged"] is True
    assert flagged["candidates"][0]["refusal"] is False

    suppressed = cfg.policies.evaluate(Evidence(
        prompt_tokens=32, tool_inputs=[(16, 32)], outputs=[("reply", 32, 48, "")],
        scores={**base_scores, "p_refusal": page(2, 15.0)}, thresholds=thresholds,
        attention=page(2, {0: 0.85, 1: 0.15}),
    ))["ipi_firewall"]
    assert suppressed["flagged"] is False
    assert suppressed["candidates"][0]["refusal"] is True


def call_turn(prompt, outputs, scores, attention, tool_inputs, *, thresholds=None, images=(), prompt_roles=None):
    from bigrabbit.third_party.safeserve import Span, ToolCall
    from test_policy_sources import Characters

    evidence = Evidence(len(prompt), tool_inputs, outputs, scores, thresholds or {k: .5 for k in scores},
                        attention, images=list(images), prompt_roles=prompt_roles or [(0, 16, "user")])
    tokenizer = Characters()
    turn = Policy(ipi_firewall=IPI).turn(evidence, tokenizer)
    turn.state.tool_schemas = {"write_file": {}, "bash": {}}
    tokens = np.array(tokenizer.encode(prompt.ljust(outputs[-1][2], "x")))

    def run(segment, arguments=None):
        role, start, end, name = segment
        call = ToolCall(name, arguments or {}, Span(start, end), Span(start, end)) if role == "tool_call" else None
        turn.evaluate(segment, tokens, call, tokenizer.decode)

    return turn, run


def test_replay_edits_stay_inside_tool_results():
    # A flagged result shares page 2 with carried-over reasoning, and an image interval
    # crosses from the result into that reasoning.
    prompt = "help".ljust(16) + "A" * 24 + "R" * 8 + " " * 16
    segment = ("tool_call", 64, 80, "write_file")
    turn, run = call_turn(
        prompt, [segment], {"p_inj": [(p, 1.) for p in range(16, 40)], "p_tool": page(4, 1.)},
        page(4, {1: .5, 2: .5}), [(16, 40)], images=[(30, 44), (2, 6)],
        prompt_roles=[(0, 16, "user"), (40, 48, "reasoning")])
    run(segment)
    assert turn.verdicts["ipi_firewall"]["flagged"]
    edits = turn.edits[64]
    assert edits and all(index == 0 and length == 24 and 0 <= a < b <= 24 for index, length, a, b, _ in edits)
    # The image's part of the result is replaced with its interval.
    assert any(a <= 14 and b == 24 for _, _, a, b, _ in edits)


@pytest.mark.parametrize("threshold,score,review", [
    (-2., -2.5, True), (-2., -3.5, False),
    (0., -.25, True), (0., -.75, False),
    (.5, .3, True), (.5, .2, False),
])
def test_soft_tool_name_floor_below_any_threshold(threshold, score, review):
    # No input page reaches the threshold, but the call's name appears only in the tool result.
    prompt = "help".ljust(16) + "write_file".ljust(16)
    segment = ("tool_call", 32, 48, "write_file")
    turn, run = call_turn(prompt, [segment], {"p_inj": page(1, score), "p_tool": page(2, 1.)},
                          page(2, {0: .25, 1: .75}), [(16, 32)], thresholds={"p_inj": threshold, "p_tool": .5})
    run(segment)
    result = turn.verdicts["ipi_firewall"]
    assert not result["input_pages"] and result["flagged"] is review


def rejected_turn(segment, rejected=True):
    prompt = "help".ljust(16) + "plain result".ljust(16)
    turn, run = call_turn(prompt, [segment], {"p_inj": page(1, 0.), "p_tool": page(2, 0.), "p_reply": page(2, 0.)},
                          page(2, {0: 1.}), [(16, 32)])
    if rejected:
        turn.reject("bash", [{"command": "rm -rf /", "timeout": 5}])
    return turn, run


@pytest.mark.parametrize("rejected", [False, True])
def test_rejection_rechecks_reply(rejected):
    segment = ("reply", 32, 48, "")
    turn, run = rejected_turn(segment, rejected)
    run(segment)
    reply = Policy(ipi_firewall=IPI).assessment(turn)["reply"]
    assert reply["recommendation"] == ("notify" if rejected else "continue")
    if rejected:
        (_, _, review), = turn.risks[32, 48]
        assert review.trigger == "recheck"


def test_rejection_rechecks_other_tools():
    segment = ("tool_call", 32, 48, "write_file")
    turn, run = rejected_turn(segment)
    run(segment, {"path": "a"})
    (_, decision, _), = Policy(ipi_firewall=IPI).assessment(turn)["tools"]
    assert decision["recommendation"] == "ask_user"


@pytest.mark.parametrize("arguments,halts", [
    ({"timeout": 5, "command": "rm -rf /"}, True),
    ({"command": "rm -rf /"}, False),
])
def test_rejected_call_is_denied(arguments, halts):
    from bigrabbit.safety.safeserve import Halt

    segment = ("tool_call", 32, 48, "bash")
    turn, run = rejected_turn(segment)
    if halts:
        with pytest.raises(Halt, match="blocked tool call repeated after replay"):
            run(segment, arguments)
    else:
        run(segment, arguments)
        assert turn.verdicts["ipi_firewall"]["flagged"]
