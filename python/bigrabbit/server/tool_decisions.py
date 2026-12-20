"""Join the ordered monitor output to the exact call IDs published on the wire."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass

from fastapi import HTTPException

from .generation import GenDone


@dataclass
class _Call:
    decision: dict
    ready: asyncio.Event
    session: str | None
    edits: list | None = None


class ToolDecisions:
    """Recent calls for this server process. No prompt, arguments or token scores."""

    def __init__(self):
        self.recent = OrderedDict()
        self.responses = OrderedDict()
        self.inflight = {}

    def register(self, call):
        self.recent[call.decision["tool_call_id"]] = call
        if len(self.recent) > 1024:
            self.recent.popitem(last=False)

    def record_reply(self, request_id, session, reply):
        decision = dict(request_id=request_id, status="assessed", **reply)
        self.responses[request_id] = (session, decision)
        if len(self.responses) > 1024:
            self.responses.popitem(last=False)

    def response(self, request_id):
        if request_id not in self.responses:
            raise HTTPException(404, "No reply assessment for this response")
        return self.responses[request_id][1]

    def notices(self, session):
        notices = []
        for key, (owner, decision) in self.responses.items():
            if owner == session and decision["recommendation"] == "notify":
                notices.append(decision)
                self.responses[key] = None, decision
        return notices

    async def lookup(self, call_id):
        if call_id not in self.recent:
            raise HTTPException(404, "Unknown or expired tool call")
        call = self.recent[call_id]
        decision, ready = call.decision, call.ready
        # A client can receive a tool block before the terminal generation event.
        if not ready.is_set():
            try:
                await asyncio.wait_for(ready.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass
        return decision

    async def reject(self, call_id):
        decision = await self.lookup(call_id)
        if not decision.get("replay"):
            raise HTTPException(409, "This call has no active review")
        status = decision.setdefault("replay_status", "pending")
        return dict(tool_call_id=call_id, request_id=decision["request_id"], status=status)

    def claim(self, spec, uid):
        """Bind each rejection once to the harness's next tool-result submission."""
        edits, rejected = [], set()
        for message in reversed(spec.messages):
            if message["role"] == "assistant":
                break
            if message["role"] != "tool":
                continue
            call = self.recent.get(message.get("tool_call_id"))
            if call is None or call.session != spec.harness_session:
                continue
            if call.decision.get("replay_status") == "pending":
                call.decision["replay_status"] = "replaying"
                self.inflight.setdefault(uid, []).append(call.decision)
                spec.replay_uid = uid
                rejected.add(call.decision["tool_call_id"])
                edits.extend(call.edits)
        if rejected:
            functions = [c["function"] for m in spec.messages for c in m.get("tool_calls", ())
                         if c.get("id") in rejected]
            return dict(edits=sorted(edits), functions=functions)

    def settle(self, uid, response_id=None, *, halted=False):
        for decision in self.inflight.pop(uid, ()):
            if halted:
                decision["replay_status"] = "halted"
            elif response_id is None:
                decision["replay_status"] = "pending"
            else:
                decision.update(replay_status="replayed", replay_request_id=response_id)


class ResponseTools:
    """Only this response's wire order is comparable to its worker's token spans."""

    def __init__(self, request_id, store, spec):
        self.spec = spec
        self.request_id = request_id
        self.store = store
        self.calls = []
        self.ready = asyncio.Event()

    def issue(self, call_id, name):
        if self.store is None:
            return
        decision = dict(request_id=self.request_id, tool_call_id=call_id, tool_name=name,
                        status="unavailable", risk_score=None, recommendation="continue",
                        reason="No matching assessment is available.")
        call = _Call(decision, self.ready, self.spec.harness_session)
        self.calls.append(call)
        self.store.register(call)

    async def observe(self, events):
        try:
            async for event in events:
                if isinstance(event, GenDone):
                    self.finish(event.assessment)
                yield event
        finally:
            # Errors and disconnects can end a stream after an ID went out but before GenDone.
            self.ready.set()

    def finish(self, assessment, calls=()):
        if self.spec.replay_uid is not None:
            self.store.settle(self.spec.replay_uid, self.request_id)
        if assessment and assessment["reply"] and self.store is not None:
            self.store.record_reply(self.request_id, self.spec.harness_session, assessment["reply"])
        assessments = list(assessment["tools"]) if assessment else []
        for call_id, name in calls:
            self.issue(call_id, name)
        if assessments and [a[0] for a in assessments] == [c.decision["tool_name"] for c in self.calls]:
            for call, (_, risk, edits) in zip(self.calls, assessments):
                if risk is not None:
                    call.decision.update(status="assessed", **risk)
                if edits is not None:
                    call.edits = edits
                    call.decision.update(replay=True, redacted_tokens=sum(b - a for _, _, a, b, _ in edits))
        elif assessment is not None and self.calls:
            # A reviewed turn whose served calls do not line up with the reviewed ones. Never
            # shift a verdict onto another call, and never let a served call run unreviewed:
            # each one asks the user, as a flagged call does.
            risks = [risk for _, risk, _ in assessments if risk is not None]
            for call in self.calls:
                call.decision.update(
                    status="assessed", risk_score=max((r["risk_score"] for r in risks), default=None),
                    recommendation="ask_user", evidence=[],
                    reason="The safety review of this turn could not be matched to this call. "
                           "Check it before it runs.")
        self.ready.set()
