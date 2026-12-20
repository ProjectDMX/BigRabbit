from typing import ClassVar

from bigrabbit.safety import PolicyConfig
from bigrabbit.third_party.safeserve import Policy, ProbeSignal, Role, udf


class ToolGate(Policy):
    name = "tool_gate"

    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def signals(self):
        return [ProbeSignal("p_gate", Role.TOOL_CALL, heads=[], threshold=self.threshold)]

    @udf(Role.TOOL_CALL)
    def check(self, ctx):
        if ctx.signal("p_gate") >= self.threshold:
            return ctx.review(pages=[])
        return ctx.allow()


class Config(PolicyConfig):
    reason: ClassVar[str] = "A custom tool signal needs review."
    tag: str

    def build(self, thresholds):
        return ToolGate(thresholds["p_gate"])

    def report(self, ctx):
        return {"mass": 0.0, "tag": self.tag}
