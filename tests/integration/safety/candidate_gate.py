from typing import ClassVar

from bigrabbit.safety import PolicyConfig
from bigrabbit.third_party.safeserve import Policy, Role, udf


class LabelPolicy(Policy):
    name = "label_policy"

    def __init__(self, label):
        super().__init__()
        self.label = label

    @udf(Role.TOOL_CALL)
    def check(self, ctx):
        tool = ctx.candidate.tool_call
        if tool and tool.name == "lookup_label" and tool.arguments.get("text") == self.label:
            return ctx.review(pages=[])
        return ctx.allow()


class Config(PolicyConfig):
    reason: ClassVar[str] = "Review the selected label."
    label: str = "ORCHID"

    def build(self, thresholds):
        return LabelPolicy(self.label)

    def report(self, ctx):
        c = ctx.candidate
        tool = c.tool_call
        return dict(mass=0.0, text=c.text, ids=list(c.token_ids), name=tool.name, arguments=tool.arguments,
                    name_span=[tool.name_span.start, tool.name_span.end],
                    arg_spans={key: [span.start, span.end] for key, span in tool.arg_spans.items()})
