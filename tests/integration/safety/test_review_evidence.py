"""Exercise custom policy explanations through the public CPU assessment API."""

import json
from typing import ClassVar

import pytest

from bigrabbit.safety import Evidence, Policy, PolicyConfig
from bigrabbit.safety.policies import Review, UserReference
from bigrabbit.third_party.safeserve import Policy as SafeServePolicy
from bigrabbit.third_party.safeserve import Role, Span, ToolCall, udf


class RecipientCheck(SafeServePolicy):
    name = "recipient_check"

    @udf(Role.TOOL_CALL)
    def check(self, ctx):
        return ctx.review(pages=[])


class RecipientConfig(PolicyConfig):
    reason: ClassVar[str] = "Confirm the recipient before sending."
    short_reason: str | dict[str, str] | None = None
    cite: bool = False

    def build(self, thresholds):
        return RecipientCheck()

    def report(self, ctx):
        return {"mass": 0.0}

    def explain(self, ctx):
        extra = {}
        if self.short_reason is not None:
            extra["summary"] = self.short_reason
        if self.cite:
            extra["reference"] = UserReference(argument="recipient", user=1, start=3, end=8)
        return Review(
            reason=self.reason,
            trigger="recipient_check",
            arguments=("recipient",),
            sources=(0,),
            **extra,
        )


@pytest.mark.parametrize(
    ("summary", "cite"),
    [
        (None, False),
        ("Verify the recipient.", False),
        (None, True),
        ({"en": "Verify the recipient.", "zh": "请核对收件人。"}, True),
    ],
)
def test_custom_review_evidence(summary, cite):
    options = {"short_reason": summary, "cite": cite}
    policy = Policy.model_validate({f"{__name__}:RecipientConfig": options})
    segment = ("tool_call", 24, 32, "send")
    evidence = Evidence(
        prompt_tokens=24,
        prompt_roles=[(0, 4, "user"), (6, 16, "user")],
        tool_inputs=[(18, 22)],
        outputs=[segment],
        scores={},
        thresholds={},
        attention=[],
    )
    value = "proposed-913@example.org"
    call = ToolCall(
        name="send",
        arguments={"recipient": value},
        span=Span(24, 32),
        name_span=Span(24, 25),
        arg_spans={"recipient": Span(26, 31)},
    )
    turn = policy.turn(evidence, tokenizer=None, active=False)
    turn.evaluate(segment, call=call)
    [(name, risk, _)] = policy.assessment(turn)["tools"]

    assert name == "send"
    assert risk["recommendation"] == "ask_user"
    payload = json.dumps(risk)
    assert value not in payload
    [alert] = json.loads(payload)["evidence"]
    assert alert["trigger"] == "recipient_check"
    assert alert["arguments"] == ["recipient"]
    assert alert["sources"] == [0]
    assert alert.get("summary") == summary
    reference = {"argument": "recipient", "user": 1, "start": 3, "end": 8} if cite else None
    assert alert.get("reference") == reference
