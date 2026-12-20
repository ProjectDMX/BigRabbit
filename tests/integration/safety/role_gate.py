from typing import ClassVar

from bigrabbit.safety import PolicyConfig
from bigrabbit.third_party.safeserve import Policy, ProbeSignal, Role, udf

SIGNALS = {"p_system": Role.SYSTEM, "p_user": Role.USER}


class PromptRoles(Policy):
    name = "prompt_roles"

    def __init__(self, thresholds, targets=SIGNALS):
        super().__init__()
        self.thresholds = thresholds
        self.targets = targets

    def signals(self):
        return [ProbeSignal(name, role, heads=[], pooling="mean", threshold=self.thresholds[name])
                for name, role in self.targets.items()]

    @udf(Role.REPLY)
    def read(self, ctx):
        return ctx.allow()


class Config(PolicyConfig):
    reason: ClassVar[str] = "Check role-specific prompt scores."

    def build(self, thresholds):
        return PromptRoles(thresholds)

    def report(self, ctx):
        result = {"mass": 0.0, "prompt": list(ctx.state.token_ids[:ctx.prompt_len])}
        for name, role in SIGNALS.items():
            result[role.value] = [
                dict(start=span.start, end=span.end, score=ctx.signal(name, span),
                     coverage=ctx.signal_coverage(name, span))
                for span in ctx.state.roles.spans_of_role(role)
            ]
        return result


class Mixed(Config):
    def build(self, thresholds):
        return PromptRoles(thresholds, {"p_gate": [Role.USER, Role.REPLY]})

    def report(self, ctx):
        users = ctx.state.roles.spans_of_role(Role.USER)
        return dict(mass=0.0, user=[ctx.signal("p_gate", s) for s in users], reply=ctx.signal("p_gate"))
