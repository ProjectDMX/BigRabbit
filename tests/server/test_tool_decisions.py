"""Tool decisions join reviewed calls to the published call IDs and fail closed when they cannot."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from bigrabbit.server.generation import ContentDelta, GenDone
from bigrabbit.server.tool_decisions import ResponseTools, ToolDecisions

ASK = dict(risk_score=0.75, reason="Review this tool call.", recommendation="ask_user", evidence=[])
OK = dict(risk_score=0.0, reason="No policy flagged this tool call.", recommendation="continue")
EDITS = [(0, 40, 3, 7, [9, 9]), (1, 12, 0, 2, [9])]


def spec(session="s1", messages=()):
    return SimpleNamespace(harness_session=session, replay_uid=None, messages=list(messages))


def finish(store, request_id, served, tools, *, reply=None, session="s1"):
    response = ResponseTools(request_id, store, spec(session))
    assessment = None if tools is None else dict(tools=tools, reply=reply)
    response.finish(assessment, served)
    return [call.decision for call in response.calls]


def test_exact_match_assigns_each_verdict():
    store = ToolDecisions()
    served = [("a", "bash"), ("b", "write_file"), ("c", "bash")]
    a, b, c = finish(store, "r1", served, [("bash", ASK, EDITS), ("write_file", OK, None), ("bash", None, None)])
    assert a["status"] == "assessed" and a["recommendation"] == "ask_user" and a["replay"] is True
    assert a["redacted_tokens"] == 4 + 2 and store.recent["a"].edits == EDITS
    assert b["status"] == "assessed" and b["recommendation"] == "continue" and "replay" not in b
    assert c["status"] == "unavailable" and c["recommendation"] == "continue" and c["risk_score"] is None


@pytest.mark.parametrize("reviewed", [
    [("bash", ASK, EDITS)],                                            # subset of the served calls
    [("bash", ASK, EDITS), ("write_file", OK, None), ("bash", OK, None)],  # superset
    [("write_file", OK, None), ("bash", ASK, EDITS)],                  # reordered
    [("bash", OK, None), ("bash", OK, None)],                          # wrong names, nothing flagged
    [],                                                                # served calls the review never saw
])
def test_mismatch_fails_closed(reviewed):
    store = ToolDecisions()
    decisions = finish(store, "r1", [("a", "bash"), ("b", "write_file")], reviewed)
    flagged = [risk["risk_score"] for _, risk, _ in reviewed if risk]
    for decision in decisions:
        assert decision["status"] == "assessed" and decision["recommendation"] == "ask_user"
        assert decision["risk_score"] == (max(flagged) if flagged else None)
        assert decision["evidence"] == [] and "replay" not in decision
    assert all(store.recent[c].edits is None for c in "ab")


def test_drift_review_without_tool_redactions():
    store = ToolDecisions()
    risk = dict(ASK, evidence=[dict(policy="reasoning_drift", trigger="reasoning_drift", sources=[])])
    decision, = finish(store, "r1", [("a", "lookup_label")], [("lookup_label", risk, [])])
    assert decision["recommendation"] == "ask_user"
    assert decision["evidence"] == risk["evidence"]
    # A rejection must still deny the repeated call even when no tool result needs editing.
    assert decision["replay"] and decision["redacted_tokens"] == 0
    assert asyncio.run(store.reject("a"))["status"] == "pending"


def test_unreviewed_turn_stays_unavailable():
    store = ToolDecisions()
    decision, = finish(store, "r1", [("a", "bash")], None)
    assert decision["status"] == "unavailable" and decision["recommendation"] == "continue"


def test_reply_and_notices_by_session():
    store = ToolDecisions()
    notify = dict(risk_score=0.5, reason="r", recommendation="notify")
    finish(store, "r1", [], [], reply=notify, session="s1")
    finish(store, "r2", [], [], reply=notify, session="s2")
    assert store.response("r1")["status"] == "assessed"
    assert [n["request_id"] for n in store.notices("s1")] == ["r1"]
    assert store.notices("s1") == [] and [n["request_id"] for n in store.notices("s2")] == ["r2"]
    with pytest.raises(HTTPException) as missing:
        store.response("r3")
    assert missing.value.status_code == 404


def test_early_stream_end_releases_lookups():
    store = ToolDecisions()
    response = ResponseTools("r1", store, spec())

    async def events():
        yield ContentDelta("hi")
        response.issue("a", "bash")
        raise ConnectionError("client left")

    async def run():
        with pytest.raises(ConnectionError):
            async for _ in response.observe(events()):
                pass
        loop = asyncio.get_running_loop()
        start = loop.time()
        decision = await store.lookup("a")
        assert loop.time() - start < 0.5
        return decision

    decision = asyncio.run(run())
    assert response.ready.is_set() and decision["status"] == "unavailable"


def test_lookup_waits_for_the_terminal_event():
    store = ToolDecisions()
    response = ResponseTools("r1", store, spec())

    async def events():
        response.issue("a", "bash")
        yield ContentDelta("x")
        await asyncio.sleep(0.05)
        yield GenDone("tool_calls", 1, 1, assessment=dict(tools=[("bash", ASK, None)], reply=None))

    async def consume():
        return [event async for event in response.observe(events())]

    async def run():
        consumer = asyncio.create_task(asyncio.wait_for(consume(), 5))
        await asyncio.sleep(0)
        decision = await store.lookup("a")
        await consumer
        return decision

    assert asyncio.run(run())["recommendation"] == "ask_user"


def test_claim_once_per_harness_session_and_settle():
    store = ToolDecisions()
    finish(store, "r1", [("a", "bash")], [("bash", ASK, EDITS)], session="s1")
    with pytest.raises(HTTPException) as unknown:
        asyncio.run(store.reject("nope"))
    assert unknown.value.status_code == 404
    assert asyncio.run(store.reject("a"))["status"] == "pending"
    assert asyncio.run(store.reject("a"))["status"] == "pending"
    messages = [{"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "no"}]
    assert store.claim(spec("s2", messages), 5) is None  # another harness session
    first = spec("s1", messages)
    claimed = store.claim(first, 7)
    assert claimed == dict(edits=sorted(EDITS), functions=[{"name": "bash", "arguments": "{}"}])
    assert first.replay_uid == 7 and store.recent["a"].decision["replay_status"] == "replaying"
    assert store.claim(spec("s1", messages), 8) is None  # bound once
    store.settle(7)  # failed admission: back to pending
    assert store.recent["a"].decision["replay_status"] == "pending"
    again = spec("s1", messages)
    assert store.claim(again, 9) is not None
    store.settle(9, "r9")
    assert store.recent["a"].decision["replay_status"] == "replayed"
    assert store.recent["a"].decision["replay_request_id"] == "r9"
    assert store.claim(spec("s1", messages), 10) is None


def test_halted_replay_and_unreviewed_reject():
    store = ToolDecisions()
    finish(store, "r1", [("a", "bash"), ("b", "bash")], [("bash", ASK, EDITS), ("bash", OK, None)])
    with pytest.raises(HTTPException) as ineligible:
        asyncio.run(store.reject("b"))
    assert ineligible.value.status_code == 409
    asyncio.run(store.reject("a"))
    messages = [{"role": "tool", "tool_call_id": "a", "content": "no"}]
    assert store.claim(spec("s1", messages), 3) is not None
    store.settle(3, halted=True)
    assert store.recent["a"].decision["replay_status"] == "halted"


def test_lru_eviction():
    store = ToolDecisions()
    served = [(f"c{i}", "bash") for i in range(1025)]
    decisions = finish(store, "r1", served, [("bash", OK, None)] * 1025)
    assert decisions[0]["status"] == "assessed" and len(store.recent) == 1024 and "c0" not in store.recent
    with pytest.raises(HTTPException) as evicted:
        asyncio.run(store.lookup("c0"))
    assert evicted.value.status_code == 404
    assert asyncio.run(store.lookup("c1024"))["status"] == "assessed"
