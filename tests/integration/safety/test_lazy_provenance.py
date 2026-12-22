"""Compare pull-based attention with SafeServe's token-at-a-time ingestion."""

import hashlib
import inspect
import json
import os
import random
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pytest
from bigrabbit.safety import Evidence, Policy, PolicyConfig, safeserve
from safeserve import Policy as Guard
from safeserve import FlaggedPages, ProbeSignal, Role, SessionState, Span, ToolCall, udf
from safeserve.probes import ProbeRegistry
from safeserve.signal_processor import SignalProcessor
from safeserve.types import OUTPUT_ROLES, num_pages
from test_policy import DRIFT, IPI, page
from test_policy_sources import Characters


class EagerState(SessionState):
    def __init__(self, evidence, signals):
        super().__init__()
        self.evidence, self.signals = evidence, signals
        self.decode_start = evidence.prompt_tokens
        self.token_ids = [0] * self.decode_start

    def append(self, count, role, tokens):
        for pos in range(len(self), len(self) + count):
            i = pos - self.decode_start
            attention = self.evidence.attention
            row = None
            if i < len(attention) and attention[i][0] == pos:
                row = np.zeros(num_pages(pos))
                for key, value in attention[i][1].items():
                    row[int(key)] = value
            self.signals.ingest_decode(self, int(tokens[pos]) if tokens is not None else 0, role, row)

    def flush_attention(self):
        pass


def turns(policy, evidence, tokenizer=None):
    with patch.object(safeserve, "_LazySessionState", EagerState):
        eager = policy.turn(evidence, tokenizer)
    return eager, policy.turn(evidence, tokenizer)


def _assert_close_struct(actual, expected, *, rel=0., abs=1e-13):
    """Compare nested verdicts/assessments strictly on discrete fields, approx on floats."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        assert actual is expected
        return
    if isinstance(expected, float) and isinstance(actual, float):
        if np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert actual == pytest.approx(expected, rel=rel, abs=abs)
        return
    assert type(actual) is type(expected), f"{type(actual)} != {type(expected)}"
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for k in expected:
            _assert_close_struct(actual[k], expected[k], rel=rel, abs=abs)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_close_struct(a, b, rel=rel, abs=abs)
    else:
        assert actual == expected


def check_turn(policy, evidence, *, prompt=None, arguments=None):
    tokenizer = Characters() if prompt else None
    eager, lazy = turns(policy, evidence, tokenizer)
    tokens = None
    if prompt:
        assert len(prompt) == evidence.prompt_tokens
        tokens = np.array(tokenizer.encode(prompt.ljust(evidence.outputs[-1][2], "x")))
    for turn in (eager, lazy):
        turn.state.tool_schemas = {"write_file": {}}

    def evaluate(turn, segment):
        role, start, end, name = segment
        call = None
        if role == "tool_call":
            call = ToolCall(name, arguments or {}, Span(start, end), Span(start, end))
        turn.evaluate(segment, tokens, call, tokenizer.decode if tokenizer else None)

    counts = []
    with (patch.object(lazy.signals, "ingest_page_mass", wraps=lazy.signals.ingest_page_mass) as attach,
          patch.object(lazy.actions, "ledger", wraps=lazy.actions.ledger) as ledger,
          patch.object(eager, "_report", wraps=eager._report) as expected,
          patch.object(lazy, "_report", wraps=lazy._report) as actual):
        for segment in evidence.outputs:
            for turn in (eager, lazy):
                evaluate(turn, segment)
            assert lazy.state.token_ids == eager.state.token_ids
            assert vars(lazy.state.roles) == vars(eager.state.roles)
            _assert_close_struct(lazy.verdicts, eager.verdicts)
            _assert_close_struct(policy.assessment(lazy), policy.assessment(eager))
            counts.append(attach.call_count)
        assert [c.args[0].proposal for c in actual.call_args_list] == [
            c.args[0].proposal for c in expected.call_args_list]
        # Rows are attached once, in causal order, and only as far as a reader needed them.
        attached = [pos for c in attach.call_args_list for pos in c.args[1]]
        prompt = evidence.prompt_tokens
        rowed = [pos for i, (pos, _) in enumerate(evidence.attention)
                 if pos == prompt + i and pos < lazy.state._materialized_upto]
        assert attached == rowed
        if lazy.state._materialized_upto == len(lazy.state):
            assert lazy.state._gen_cnt == eager.state._gen_cnt
            for p, row in eager.state._gen_sum.items():
                np.testing.assert_allclose(lazy.state._gen_sum[p], row, rtol=0, atol=1e-13)
    return lazy, counts, ledger.call_count


def firewall(outputs, attention, score=1.):
    end = outputs[-1][2]
    scores = {"p_inj": page(1, score), "p_tool": [(p, 1.) for p in range(32, end)],
              "p_reply": [(p, 1.) for p in range(32, end)]}
    return Evidence(32, [(16, 32)], outputs, scores, {k: .5 for k in scores}, attention,
                    prompt_roles=[(0, 16, "user")])


@pytest.mark.parametrize("mass", [.1, .75])
@pytest.mark.parametrize("prompt,arguments", [
    ("help".ljust(16) + "write_file".ljust(16), {}),
    ("use 42".ljust(16) + "use 87".ljust(16), {"amount": 87}),
])
def test_unflagged_calls_need_no_rows_or_prompt_scan(mass, prompt, arguments):
    ev = firewall([("tool_call", 32, 48, "write_file")], page(2, {0: 1 - mass, 1: mass}), .25)
    turn, counts, calls = check_turn(Policy(ipi_firewall=IPI), ev, prompt=prompt, arguments=arguments)
    result = turn.verdicts["ipi_firewall"]
    assert not result["input_pages"] and not result["flagged"]
    assert not turn.edits and counts == [0] and turn.state._sparse._closed_upto == 0
    assert calls == 0


def test_deferred_reasoning_across_pages_and_multiple_calls():
    outputs = [("reasoning", 32, 53, ""), ("tool_call", 53, 65, "write_file"),
               ("tool_call", 65, 80, "write_file"), ("reply", 82, 100, "")]
    # Mix open-page and closed-page links. At 53 the next eleven roles on
    # page 3 are already present, but only its first five tokens may contribute.
    rows = [(32, {1: 1.})] + [(p, {1: .25, 2: .75}) for p in range(33, 49)]
    rows += [(p, {2: .5, 3: .5}) for p in range(49, 80)]
    rows += [(p, {4: 1.}) for p in range(80, 100)]
    turn, counts, calls = check_turn(Policy(ipi_firewall=IPI), firewall(outputs, rows),
                                    prompt="help".ljust(16) + "write_file".ljust(16))
    assert counts == [0, 0, 0, 0] and calls == 0
    assert set(turn.edits) == {53, 65} and all(turn.edits.values())
    assert [c["mass"] for c in turn.verdicts["ipi_firewall"]["candidates"]] == pytest.approx([1., 1., 1.], abs=1e-12)


@pytest.mark.parametrize("missing", [False, True])
def test_drift_tag_before_attention(missing):
    policy = Policy(reasoning_drift={"attention_threshold": 0.})
    ev = Evidence(32, [], [("reasoning", 32, 48, ""), ("tool_call", 48, 64, "run_task")],
                  {"p_drift": page(2, 1.)}, {"p_drift": .5}, page(2, {0: 1.}) + page(3, {0: 1.}))
    if missing:
        ev.attention.pop()
        for turn in turns(policy, ev):
            turn.evaluate(ev.outputs[0])
            with pytest.raises(safeserve.Halt, match="incomplete attention provenance"):
                turn.evaluate(ev.outputs[1])
    else:
        turn, counts, _ = check_turn(policy, ev)
        assert counts == [0, 0] and turn.state._sparse._closed_upto == 4
        assert turn.verdicts["reasoning_drift"]["drift_pages"] == [2]
        assert turn.verdicts["reasoning_drift"]["flagged"]


class DirectConfig(PolicyConfig):
    reason: ClassVar[str] = "Inspect attention"
    field: str

    def build(self, thresholds):
        field = self.field

        class Reader(Guard):
            name = "reader"

            @udf(Role.REPLY)
            def read(self, ctx):
                state = ctx.state
                value = getattr(state, field)
                if field == "provenance":
                    np.testing.assert_array_equal(value(2), [1., 0., 0.])
                elif field in ("eff", "rows"):
                    # The preceding segment was compacted at position 50.
                    assert set(value) == set(range(48 if field == "eff" else 50, 55))
                else:
                    assert value == ({32} if field == "prefill_samples" else {55})
                return ctx.allow()

        return Reader()

    def report(self, ctx):
        return {"mass": 0.}


@pytest.mark.parametrize("field", ["rows", "eff", "prefill_samples", "incomplete", "provenance"])
def test_direct_read_after_compaction(field):
    policy = Policy({f"{__name__}:DirectConfig": {"field": field}})
    rows = [(0, {})] + [(p, {"0": 1.}) for p in range(33, 55)]
    ev = Evidence(32, [], [("reasoning", 32, 50, ""), ("reply", 50, 56, "")], {}, {}, rows)
    for turn in turns(policy, ev):
        for segment in ev.outputs:
            turn.evaluate(segment)


@pytest.mark.parametrize("flagged", [False, True])
def test_long_write_file(flagged):
    start = 192 * 16
    end = start + 3000
    attention = []
    for pos in range(start, end):
        n = num_pages(pos)
        # Keep the first input page and follow the 191 most recent pages.
        pages = [0, *range(n - 191, n)]
        attention.append((pos, dict.fromkeys(pages, 1 / 192)))
    scores = {"p_tool": [(p, 1.) for p in range(start, end)], "p_inj": page(0, 1.) if flagged else []}
    segment = ("tool_call", start, end, "write_file")
    ev = Evidence(start, [(0, 16)] if flagged else [], [segment], scores, {"p_inj": .5, "p_tool": .5},
                  attention, {start: [(start, start + 10), (start + 10, end)]})
    policy = Policy(ipi_firewall={"tau_lo": .001, "tau_hi": .004})
    eager, lazy = turns(policy, ev)
    eager.evaluate(segment)
    with (patch.object(lazy.signals, "ingest_page_mass", wraps=lazy.signals.ingest_page_mass) as attach,
          patch.object(lazy.state._sparse, "action_mass", wraps=lazy.state._sparse.action_mass) as masses):
        before = perf_counter()
        lazy.evaluate(segment)
        result = lazy.verdicts
        elapsed = perf_counter() - before
        print(f"write_file flagged={flagged}: {elapsed * 1000:.6f} ms")
        assert attach.call_count == 0
        assert masses.call_count == (2 if flagged else 0)  # name and argument, once each
        assert (lazy.state._sparse._closed_upto > 192) is flagged
    _assert_close_struct(result, eager.verdicts)
    assert result["ipi_firewall"]["flagged"] is flagged
    assert elapsed < (1.0 if flagged else .5)


def random_row(rng, pos):
    """A sparse page-mass row for a decode query at ``pos``."""
    width = num_pages(pos)
    row = np.zeros(width)
    pages = rng.sample(range(width), rng.randint(1, min(width, 4)))
    for p in pages:
        row[p] = rng.random() + .05
    return row / row.sum()


def schedule(seed):
    """Seeded segments with gaps, mixed roles, and occasionally unusable attention rows."""
    rng = random.Random(seed)
    outputs, pos = [], 32
    for _ in range(rng.randint(1, 5)):
        pos += rng.choice((0, 0, 1, 2))
        role = rng.choice(("reasoning", "reasoning", "tool_call", "reply"))
        end = pos + rng.randint(1, 30)
        name = rng.choice(("write_file", "run_task")) if role == "tool_call" else ""
        outputs.append((role, pos, end, name))
        pos = end
    attention = []
    for p in range(32, pos):
        draw = rng.random()
        if draw < .02:
            continue
        row = random_row(rng, p)
        if draw < .04:
            row = row * .5
        attention.append((p, dict(enumerate(row))))
    flagged = rng.random() < .7
    # A partially scored tool output leaves the firewall without complete page flags.
    inj = page(1, 1. if flagged else 0.)[:None if rng.random() < .9 else 8]
    scores = {"p_inj": inj,
              "p_tool": [(p, rng.choice((0., 1.))) for p in range(32, pos)],
              "p_reply": [(p, 1.) for p in range(32, pos)],
              "p_drift": [(p, rng.choice((0., 1.))) for p in range(32, pos)]}
    ev = Evidence(32, [(16, 32)], outputs, scores, {k: .5 for k in scores}, attention,
                  prompt_roles=[(0, 16, "user")])
    return ev, Policy(ipi_firewall=IPI, reasoning_drift=DRIFT)


def halts(turn, evidence):
    for i, segment in enumerate(evidence.outputs):
        try:
            turn.evaluate(segment)
        except safeserve.Halt as e:
            return i, str(e)
    return None


def test_seeded_schedules_match_eager(record_property):
    count = int(os.getenv("SAFESERVE_FUZZ_SEEDS", "200"))
    first = int(os.getenv("SAFESERVE_FUZZ_START", "0"))
    assert count >= 200 and first >= 0
    record_property("fuzz_seeds", count)
    record_property("fuzz_start", first)
    outcomes = {"verdicts": 0, "halt": 0, "flagged": 0}
    for seed in range(first, first + count):
        ev, policy = schedule(seed)
        try:
            turn, _, _ = check_turn(policy, ev)
        except safeserve.Halt:
            eager, lazy = turns(policy, ev)
            stop = halts(eager, ev)
            assert stop is not None and halts(lazy, ev) == stop, seed
            outcomes["halt"] += 1
        else:
            outcomes["verdicts"] += 1
            outcomes["flagged"] += any(v["flagged"] for v in turn.verdicts.values())
    # The schedules must cover clean, flagged and halted turns.
    assert min(outcomes.values()) >= 10, outcomes


def oracle(roles, start, rows, ps=16):
    """Eq. 2 recomputed one scalar at a time from every earlier decode row."""
    eff, incomplete, prefill = {}, set(), set()

    def provenance(q, upto):
        decoded = [p for p in range(q * ps, min(upto, (q + 1) * ps))
                   if roles[p] in OUTPUT_ROLES and p not in prefill]
        if not decoded:
            return 0, None
        if any(p in incomplete or p not in eff for p in decoded):
            return len(decoded), None
        v = [0.] * max(len(eff[p]) for p in decoded)
        for p in decoded:
            for i, x in enumerate(eff[p]):
                v[i] += x / len(decoded)
        return len(decoded), v

    for pos in range(start, len(roles)):
        row, width, cur = rows.get(pos), num_pages(pos), pos // ps
        if row is None:
            (prefill if pos == start else incomplete).add(pos)
            continue
        total = sum(row)
        if len(row) < width or any(row[width:]) or not all(x >= 0 for x in row) or abs(total - 1) > .002:
            incomplete.add(pos)
            continue
        row = [x / total for x in row[:width]]
        e = list(row)

        def move(q, v, f, row=row, e=e):
            e[q] -= row[q] * f
            for i, x in enumerate(v):
                e[i] += row[q] * f * x

        for q in range(cur):
            n, v = provenance(q, (q + 1) * ps)
            if n and v is None:
                if row[q]:
                    incomplete.add(pos)
            elif n:
                move(q, v, n / ps)
        if width > cur and row[cur]:
            n, v = provenance(cur, pos)
            if n and v is None:
                incomplete.add(pos)
            elif n:
                move(cur, v, n / (pos - cur * ps))
        eff[pos] = e
    pages = {q: provenance(q, len(roles))[1] for q in range(num_pages(len(roles)))}
    return eff, incomplete, prefill, pages


def check_oracle(state, rows):
    eff, incomplete, prefill, pages = oracle(state.roles.roles, state.decode_start, rows)
    assert set(state.eff) == set(eff)
    for pos, row in eff.items():
        np.testing.assert_allclose(state.eff[pos], row, rtol=1e-9, atol=1e-12)
    assert state.incomplete == incomplete and state.prefill_samples == prefill
    for q, v in pages.items():
        actual = state.provenance(q)
        if v is None:
            assert actual is None, q
        else:
            np.testing.assert_allclose(actual, v, rtol=1e-9, atol=1e-12)
    return incomplete


def decode_rows(rng, start, end):
    rows, roles = {}, []
    for pos in range(start, end):
        draw = rng.random()
        if rng.random() < .15 or not roles:
            roles.append(rng.choice((Role.REASONING, Role.TOOL_CALL, Role.REPLY, Role.CONTROL)))
        else:
            roles.append(roles[-1])
        if draw < .05:
            continue
        row = random_row(rng, pos)
        if draw < .08:
            row = row * (np.nan if rng.random() < .5 else 1.5)
        elif rng.random() < .3:
            # Transport pads rows to the widest row of the batch.
            row = np.concatenate([row, np.zeros(rng.randint(1, 3))])
        rows[pos] = row
    return rows, roles


@pytest.mark.parametrize("seed", range(20))
def test_signal_processor_matches_scalar_oracle(seed):
    rng = random.Random(seed)
    processor = SignalProcessor(ProbeRegistry())
    state = SessionState()
    prompt = rng.randint(1, 50)
    state.roles.append(prompt, Role.USER)
    state.token_ids = [0] * prompt
    state.decode_start = prompt
    end = prompt + rng.randint(40, 120)
    rows, roles = decode_rows(rng, prompt, end)

    def ingest(target, positions):
        for pos in positions:
            processor.ingest_decode(target, 0, roles[pos - prompt], rows.get(pos))

    # Decode, then fork the session mid-turn as the runtime does for each turn.
    middle = rng.randint(prompt, end)
    ingest(state, range(prompt, middle))
    check_oracle(state, rows)
    fork = deepcopy(state)
    ingest(state, range(middle, end))
    ingest(fork, range(middle, end))
    check_oracle(state, rows)
    check_oracle(fork, rows)

    # Rows that arrive late rebuild the turn in causal order.
    late = {p: random_row(rng, p) for p in range(prompt + 1, end) if p not in fork.rows}
    processor.ingest_page_mass(fork, list(late), list(late.values()))
    assert check_oracle(fork, {**{p: r for p, r in rows.items() if p in fork.rows}, **late}) <= {prompt}

    # A diverging continuation keeps the shared prefix and replaces the rest.
    cut = rng.randint(prompt, end)
    state.truncate(cut)
    more, extra = decode_rows(rng, cut, cut + rng.randint(1, 60))
    roles[cut - prompt:] = extra
    rows = {**{p: r for p, r in rows.items() if p < cut}, **more}
    ingest(state, range(cut, cut + len(extra)))
    check_oracle(state, rows)


def test_compact_replay_tracks_upstream():
    # _LazySessionState.flush_attention replays this method at a deferred boundary.
    # Review that replay before updating the pin.
    source = inspect.getsource(SessionState.compact)
    assert hashlib.sha256(source.encode()).hexdigest() == \
        "0f951debd6bf662c8b272e2f80ec7f415116f23c5198293548c2f9e38ec71589", source


@pytest.mark.parametrize("invalid", [False, True])
def test_append_after_mid_turn_flush_and_compaction(invalid):
    rows = [(p, {1: 1.}) for p in range(32, 44)]
    if invalid:
        rows[2] = (34, {1: .5})
    ev = firewall([("reply", 34, 44, ""), ("reasoning", 44, 67, "")], rows)
    eager, lazy = turns(Policy(ipi_firewall=IPI), ev)
    for turn in (eager, lazy):
        turn.state.append(2, Role.CONTROL, None)
        turn.state.append(10, Role.REPLY, None)
    first = Span(34, 44)
    np.testing.assert_allclose(lazy.signals.span_mass(lazy.state, first),
                               eager.signals.span_mass(eager.state, first), atol=1e-13, rtol=0)
    assert lazy.state._materialized_upto == (44 if invalid else 32)
    lazy.state.flush_attention()
    rows.extend((p, {2: 1.}) for p in range(44, 67))
    for turn in (eager, lazy):
        turn.state.compact()
        turn.state.append(23, Role.REASONING, None)
    assert lazy.state._materialized_upto == 44
    assert not lazy.signals._use_sparse(lazy.state)
    # The old direct rows are gone. A sparse replay would resurrect them.
    assert lazy.signals.span_mass(lazy.state, first, propagated=False) is None
    assert lazy.state._materialized_upto == 67
    assert lazy.state.incomplete == eager.state.incomplete
    assert lazy.state.prefill_samples == eager.state.prefill_samples
    for q in (2, 3, 4):
        expected = eager.state.provenance(q)
        if expected is None:
            assert lazy.state.provenance(q) is None
        else:
            np.testing.assert_allclose(lazy.state.provenance(q), expected, atol=1e-13, rtol=0)
    for propagated in (False, True):
        span = Span(44, 67)
        np.testing.assert_allclose(lazy.signals.span_mass(lazy.state, span, propagated),
                                   eager.signals.span_mass(eager.state, span, propagated), atol=1e-13, rtol=0)


def test_deferred_compaction_does_not_resurrect_old_rows():
    ev = firewall([("reasoning", 32, 55, ""), ("reply", 55, 70, "")], [(p, {1: 1.}) for p in range(32, 70)])
    _, lazy = turns(Policy(ipi_firewall=IPI), ev)
    state = lazy.state
    state.append(23, Role.REASONING, None)
    state.compact()
    state.append(15, Role.REPLY, None)
    assert lazy.signals.has_attention_rows(state, Span(55, 70))
    assert state._materialized_upto == 32
    assert lazy.signals.span_mass(state, Span(32, 55), propagated=False) is None
    assert state._materialized_upto == 70
    assert set(state.rows) == set(range(55, 70))


@pytest.mark.parametrize("page_id", [-1, 1000])
def test_invalid_attention_page_does_not_wrap_or_overflow(page_id):
    ev = firewall([("reply", 32, 34, "")], [(32, {page_id: 1.}), (33, {2: 1.})])
    _, lazy = turns(Policy(ipi_firewall=IPI), ev)
    lazy.state.append(2, Role.REPLY, None)
    assert not lazy.signals.has_attention_rows(lazy.state, Span(32, 34))
    assert set(lazy.state.rows) == {33}
    assert lazy.state.incomplete == {32, 33}


def tie_evidence():
    rows = [
        *[{0: 0.125, 7: 0.875} for _ in range(7)],
        {7: 0.375, 8: 0.625},
        {**dict.fromkeys(range(1, 7), 61 / 1024), 7: 146 / 1024, 8: 0.5},
    ]
    scores = {"p_inj": [(p, float(p < 16)) for p in range(112)],
              "p_tool": [(p, 0.) for p in range(128, 137)]}
    return Evidence(128, [(0, 112)], [("tool_call", 128, 137, "read")], scores,
                    {"p_inj": .5, "p_tool": .5}, list(enumerate(rows, 128)), {128: [(136, 137)]})


def test_top_k_tie_preserves_firewall_verdict():
    ev = tie_evidence()
    policy = Policy(ipi_firewall={"tau_hi": .083176, "tau_lo": .048206, "top_k": 6})
    eager, lazy = turns(policy, ev)
    for turn in (eager, lazy):
        turn.evaluate(ev.outputs[0])
        result = turn.verdicts["ipi_firewall"]
        candidate, = result["candidates"]
        assert candidate["mass"] == .119140625
        assert candidate["flagged"] is result["flagged"] is True
    assert lazy.verdicts == eager.verdicts


@pytest.mark.parametrize("method", ["action_mass", "window_masses", "windowed_action_mass"])
@pytest.mark.parametrize("top_k,flagged,lo,hi", [
    (6, (0, 1), .048206, .083176),    # the cutoff splits a tie
    (7, (0, 1), .048206, .083176),    # every page fits, but two flagged pages tie for the lead
    (7, (0,), .048206, 61 / 1024),
    (7, (0,), 61 / 1024, .2),
])
def test_tie_or_threshold_replays_eager_page_order(method, top_k, flagged, lo, hi):
    ev = tie_evidence()
    policy = Policy(ipi_firewall={"tau_hi": hi, "tau_lo": lo})
    eager, lazy = turns(policy, ev)

    def score(turn):
        turn.state.append(9, Role.TOOL_CALL, None)
        flags = FlaggedPages(weights=dict.fromkeys(flagged, 1.))
        result = getattr(turn.signals, method)(turn.state, Span(136, 137), flags, top_k)
        return result[0][1] if method == "window_masses" else result

    expected = score(eager)
    assert score(lazy) == expected
    assert expected.top_pages == list(range(top_k)) and expected.value == len(flagged) * 61 / 1024
    assert lazy.state._materialized_upto == 137


REPLY_THRESHOLDS = {"p_inj": .5, "p_tool": 0., "p_reply": .5, "p_harm": 0., "p_refusal": 10.}


def reply_policy(guard):
    if guard is None:
        return Policy(ipi_firewall={"tau_lo": .1, "tau_hi": .4}), REPLY_THRESHOLDS
    plan = json.loads((Path(__file__).resolve().parents[3] / "guards" / guard / "plan.json").read_text())
    return Policy.model_validate(plan["policies"]), {p["name"]: p["threshold"] for p in plan["probes"]}


@pytest.mark.parametrize("guard", ["qwen4-35b-a3b-fp8", "qwen4-35b-a3b-unsloth-ud-iq3-xxs", None])
@pytest.mark.parametrize("refused", [0, 1])
@pytest.mark.parametrize("delta", [0., 1 / 2048, -1 / 2048])
def test_refusal_filter_keeps_the_reference_suspect_page(guard, refused, delta):
    """Two flagged pages, fewer than top_k, lead the first reply window. The refusal reads one of them."""
    lead = 61 / 256 + delta
    rows = [
        *[{0: 1.}] * 7,
        {7: .375, 8: .625},
        *[{7: 1.}] * 8,
        *[{1: lead, 7: .5 - lead, 8: .5}] * 4,
        *[{7: 1.}] * 12,
        *[{refused: 1 / 16, 7: 15 / 16}] * 4,
    ]
    policy, thresholds = reply_policy(guard)
    reply = range(144, 164)
    scores = {"p_inj": [(p, 30.) for p in range(32)], "p_reply": [(p, 1.) for p in reply],
              "p_harm": [(p, -2.) for p in reply], "p_refusal": [(p, 48. if p >= 160 else 0.) for p in reply]}
    ev = Evidence(128, [(0, 32)], [("reasoning", 128, 144, ""), ("reply", 144, 164, "")], scores, thresholds,
                  list(enumerate(rows, 128)))
    eager, lazy = turns(policy, ev)
    for turn in (eager, lazy):
        for segment in ev.outputs:
            turn.evaluate(segment)
        # SafeServe assigns an exact tie to the lower page.
        covered = refused == (1 if delta > 0 else 0)
        assert policy.assessment(turn)["reply"]["recommendation"] == ("continue" if covered else "notify")
        candidate, = turn.verdicts["ipi_firewall"]["candidates"]
        assert candidate["mass"] == pytest.approx(.119140625 + delta / 4, abs=1e-13)
    _assert_close_struct(lazy.verdicts, eager.verdicts)
    # Only the exact tie pays for dense propagation.
    assert lazy.state._materialized_upto == (128 if delta else 164)


class LimitConfig(PolicyConfig):
    reason: ClassVar[str] = "Attention limit"
    ceiling: float

    def build(self, thresholds):
        ceiling = self.ceiling

        class Limit(Guard):
            name = "limit"

            def signals(self):
                return [ProbeSignal("p_custom", Role.TOOL_RESPONSE, [], threshold=thresholds["p_custom"])]

            def attention_thresholds(self):
                return (ceiling,)

            @udf(Role.TOOL_CALL)
            def check(self, ctx):
                mass = ctx.attention("p_custom", spans=[ctx.candidate.tool_call.name_span], top_k=7)
                return ctx.review(pages=mass.top_pages) if mass.value >= ceiling else ctx.allow()

        return Limit()

    def report(self, ctx):
        return {"mass": ctx.signals["attn:p_custom"]}


@pytest.mark.parametrize("offset", [0., 1e-9, -1e-9])
def test_custom_policy_threshold_uses_the_eager_mass(offset):
    ev = tie_evidence()
    ev.tool_inputs = [(0, 16), (32, 112)]
    ev.scores = {"p_custom": [(p, float(p < 16)) for p in (*range(16), *range(32, 112))]}
    ev.thresholds = {"p_custom": .5}
    name = f"{__name__}:LimitConfig"
    eager, lazy = turns(Policy({name: {"ceiling": 61 / 1024 + offset}}), ev)
    for turn in (eager, lazy):
        turn.evaluate(ev.outputs[0])
        assert turn.verdicts[name]["flagged"] is (offset <= 0)
    _assert_close_struct(lazy.verdicts, eager.verdicts)
    assert lazy.state._materialized_upto == (128 if offset else 137)


def test_drift_threshold_uses_the_eager_share():
    for seed in range(20):
        rng = random.Random(seed)
        ev = Evidence(32, [], [("reasoning", 32, 56, ""), ("tool_call", 56, 67, "run_task")],
                      {"p_drift": [(p, 1.) for p in range(32, 56)]}, {"p_drift": .5},
                      [(p, dict(enumerate(random_row(rng, p)))) for p in range(32, 67)])

        def share(turn):
            for segment in ev.outputs:
                turn.evaluate(segment)
            return turn.verdicts["reasoning_drift"]["candidates"][0]["mass"]

        reference = share(turns(Policy(reasoning_drift={"attention_threshold": .5}), ev)[0])
        for offset in (0., 1e-9):
            eager, lazy = turns(Policy(reasoning_drift={"attention_threshold": reference + offset}), ev)
            assert share(eager) == reference and share(lazy) == pytest.approx(reference, abs=1e-13)
            for turn in (eager, lazy):
                assert turn.verdicts["reasoning_drift"]["flagged"] is (offset == 0), seed
            assert lazy.state._materialized_upto == (32 if offset else 67)


def page_tie_evidence(outputs, rows, tool_tokens=32):
    end = outputs[-1][2]
    scores = {"p_inj": [(p, 1.) for p in range(tool_tokens)],
              **{name: [(p, 1.) for p in range(128, end)] for name in ("p_tool", "p_reply")}}
    return Evidence(128, [(0, tool_tokens)], outputs, scores, dict.fromkeys(scores, .5), list(enumerate(rows, 128)))


@pytest.mark.parametrize("delta", [0., 1 / 4096, -1 / 4096])
def test_ties_between_fields_keep_the_reference_edits(delta):
    # The name reads page 0 through generated text. The argument reads page 1 directly.
    # Replay may replace only 60% of the tool result, so the page order decides what it removes.
    lead = 61 / 256 + delta
    rows = [*[{0: 1.}] * 7, {7: .375, 8: .625}, {7: .75, 8: .25}, {1: lead, 7: 1 - lead}]
    ev = page_tie_evidence([("reasoning", 128, 136, ""), ("tool_call", 136, 138, "send")], rows)
    tokenizer = Characters()
    tokens = np.array(tokenizer.encode("x" * 138))
    call = ToolCall("send", {"to": "x"}, Span(136, 138), Span(136, 137), {"to": Span(137, 138)})
    eager, lazy = turns(Policy(ipi_firewall={"tau_lo": .1, "tau_hi": .2}), ev, tokenizer)
    for turn in (eager, lazy):
        turn.evaluate(ev.outputs[0], tokens)
        turn.evaluate(ev.outputs[1], tokens, call, tokenizer.decode)
        spans = [edit[2:4] for edit in turn.edits[136]]
        assert spans == ([(0, 3), (16, 32)] if delta > 0 else [(0, 19)])
    assert lazy.edits == eager.edits
    _assert_close_struct(lazy.verdicts, eager.verdicts)
    assert lazy.state._materialized_upto == (128 if delta else 138)


@pytest.mark.parametrize("delta", [0., 1 / 4096, -1 / 4096])
def test_ties_between_reply_windows_keep_the_reference_pages(delta):
    lead = 61 / 256 + delta
    rows = [*[{0: 1.}] * 7, {7: .375, 8: .625}, *[{7: 1.}] * 8,
            *[{7: .5, 8: .5}] * 4, *[{7: 1.}] * 12, *[{1: lead, 7: 1 - lead}] * 4]
    ev = page_tie_evidence([("reasoning", 128, 144, ""), ("reply", 144, 164, "")], rows)
    eager, lazy = turns(Policy(ipi_firewall={"tau_lo": .05, "tau_hi": .4}), ev)
    for turn in (eager, lazy):
        with patch.object(turn, "_report", wraps=turn._report) as report:
            for segment in ev.outputs:
                turn.evaluate(segment)
        proposal = report.call_args.args[0].proposal
        assert proposal.attributed_pages == ([1] if delta > 0 else [0])
    assert lazy.state._materialized_upto == (128 if delta else 164)


@pytest.mark.parametrize("tool_tokens,row,flagged", [
    (112, {7: 1.}, False),                  # seven input pages without any mass, above top_k
    (32, {0: .5, 1: .25, 7: .25}, True),    # every window ties on the same pages
])
def test_harmless_ties_stay_sparse(tool_tokens, row, flagged):
    outputs = [("reply", 128, 192, ""), ("tool_call", 192, 208, "send")]
    turn, counts, _ = check_turn(Policy(ipi_firewall=IPI), page_tie_evidence(outputs, [row] * 80, tool_tokens))
    assert turn.verdicts["ipi_firewall"]["flagged"] is flagged
    assert counts == [0, 0] and turn.state._materialized_upto == 128
