"""A Safety policy for the tests, written against docs/safety.md "Add a policy".

It allows every reply except one containing the halt word, which it halts. In active mode the
turn is held until this decision (docs/safety.md: "SafeServe holds the turn until the final
decision"; "A SafeServe halt discards the held frames").
"""

from typing import ClassVar

from bigrabbit.safety import PolicyConfig
from bigrabbit.third_party.safeserve import Policy, Role, udf


class ReplyGate(Policy):
    name = "reply_gate"

    def __init__(self, word):
        super().__init__()
        self.word = word

    @udf(Role.REPLY)
    def check(self, ctx):
        if self.word in (ctx.candidate.text or ""):
            return ctx.halt("the reply contains the halt word")
        return ctx.allow()


class Config(PolicyConfig):
    reason: ClassVar[str] = "Halt a reply that contains the halt word."
    word: str = "PINEAPPLE"

    def build(self, thresholds):
        return ReplyGate(self.word)

    def report(self, ctx):
        return {"mass": 0.0}
