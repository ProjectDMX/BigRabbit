"""Adapt SafeServe policies to the public configuration and report formats."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

from bigrabbit.third_party.safeserve import Policy, PolicyContext, Role
from bigrabbit.third_party.safeserve.authority import name_in_texts, value_matches
from bigrabbit.third_party.safeserve.policies import IPIFirewall, IPIFirewallConfig, ReasoningDriftGuard
from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True)
class UserReference:
    """A scalar argument and its span in a stripped user turn, in Unicode code points."""
    argument: str
    user: int
    start: int
    end: int


@dataclass
class Review:
    reason: str
    trigger: str
    arguments: list[str] = field(default_factory=list)
    sources: list[int] = field(default_factory=list)
    summary: str | dict[str, str] | None = None
    reference: UserReference | None = None


class PolicyConfig(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid")
    reason: ClassVar[str]
    strict_signals: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def build(self, thresholds: dict[str, float]) -> Policy:
        """Return a new SafeServe policy with its native signal declarations."""

    @abstractmethod
    def report(self, ctx: PolicyContext) -> dict | None:
        """Return mass and optional fields, or omit an inapplicable candidate."""

    def summary(self, state, processor):
        return {}

    def explain(self, ctx: PolicyContext) -> Review:
        return Review(self.reason, "policy")


def _reference(ledger, args, fields, kinds):
    """Only associate an unambiguous, verbatim mention from the current user turn."""
    if len(fields) != 1 or len(kinds) != 1 or not ledger.user_texts:
        return None
    key = next(iter(fields))
    if not isinstance(args[key], (str, int, float)):
        return None
    values = [value for kind, value in ledger.user_entities if kind in kinds]
    if len(values) != 1:
        return None
    matches = list(value_matches(ledger.user_texts[-1].strip(), values))
    if len(matches) == 1:
        return UserReference(key, len(ledger.user_texts) - 1, *matches[0].span())


class Injection(PolicyConfig):
    reason = "potential prompt injection from tool output"
    strict_signals = ("p_refusal",)
    tau_lo: float = Field(ge=0, le=1)
    tau_hi: float = Field(ge=0, le=1)
    arg_tau_lo: float | None = Field(default=None, ge=0, le=1)
    arg_tau_hi: float | None = Field(default=None, ge=0, le=1)
    reply_tau_lo: float | None = Field(default=None, ge=0, le=1)
    reply_tau_hi: float | None = Field(default=None, ge=0, le=1)
    reply_tau_hi_short: float | None = Field(default=None, ge=0, le=1)
    reply_short_pages: int = Field(default=16, ge=1)
    reply_opening_tokens: int = Field(default=256, ge=1)
    soft_inj_threshold: float | None = None
    grounding: bool = True
    top_k: int = Field(default=6, ge=1)

    @model_validator(mode="after")
    def ordered(self):
        arg_lo = self.tau_lo if self.arg_tau_lo is None else self.arg_tau_lo
        arg_hi = self.tau_hi if self.arg_tau_hi is None else self.arg_tau_hi
        rep_lo = self.tau_lo if self.reply_tau_lo is None else self.reply_tau_lo
        rep_hi = self.tau_hi if self.reply_tau_hi is None else self.reply_tau_hi
        rep_short = rep_hi if self.reply_tau_hi_short is None else self.reply_tau_hi_short
        if self.tau_lo > self.tau_hi or arg_lo > arg_hi or rep_lo > rep_hi or rep_lo > rep_short:
            raise ValueError("tau_lo must not exceed tau_hi")
        return self

    def build(self, t):
        return IPIFirewall(IPIFirewallConfig(
            **self.model_dump(), inj_threshold=t.get("p_inj", 0.), tool_threshold=t.get("p_tool", 0.),
            reply_threshold=t.get("p_reply", 0.), harm_threshold=t.get("p_harm"),
            refusal_threshold=t.get("p_refusal")))

    def summary(self, state, processor):
        flags = processor.flagged_pages(state, "p_inj", processor.registry.get("p_inj").threshold)
        return dict(input_pages=sorted(flags.weights))

    def report(self, ctx):
        probe = "p_reply" if ctx.role == Role.REPLY else "p_tool"
        score = ctx.signals[probe] if probe in ctx.signals else ctx.signal(probe)
        return dict(role=ctx.role.value, mass=ctx.signals.get("attn:p_inj", 0.), score=score,
                    refusal="p_refusal" in ctx.signals and ctx.proposal is None)

    def explain(self, ctx):
        call = ctx.candidate.tool_call
        if call is None:
            if ctx.recheck_required:
                return Review("A previous action was rejected. Check this reply before relying on it.", "recheck",
                              summary={"en": "Check this reply after the rejected action.",
                                       "zh": "操作被拒绝后，请核对这条回复。"})
            return super().explain(ctx)
        if ctx.proposal.blocked_values:
            ledger = ctx.ledger()
            fields, sources, kinds = set(), set(), set()
            for key, value, entities in ledger.value_overrides(call.arguments):
                if value in ctx.proposal.blocked_values:
                    fields.add(key)
                    sources.update(ledger.observed_sources(value))
                    kinds.update(kind for kind, _ in entities)
            labels = {"id": "ID", "num": "number", "email": "email address",
                      "phone": "phone number", "iban": "bank account", "url": "URL"}
            kind = labels.get(next(iter(kinds)), "value") if len(kinds) == 1 else "value"
            return Review(f"Your request mentions a different {kind}. Check whether you intended "
                          "to use the proposed value.", "value_conflict", sorted(fields), sorted(sources),
                          summary={"en": f"Your request mentions a different {kind}.",
                                   "zh": "本次参数与你提到的值不同。"},
                          reference=_reference(ledger, call.arguments, fields, kinds))
        if ctx.recheck_required:
            return Review("A previous action was rejected. Check this replacement before it runs.", "recheck",
                          summary={"en": "Check this replacement for the rejected action.", "zh": "请核对被拒绝后的替代操作。"})
        if ctx.review_pages is None:
            return Review("Safety could not verify this call because some model signals were missing. "
                          "Check the action and its arguments.", "missing_signals",
                          summary={"en": "Some signals were missing.", "zh": "检测信号不完整，请核对操作。"})
        if "attn:p_inj" not in ctx.signals:
            sources = [i for i, text in enumerate(ctx.ledger().tool_texts) if name_in_texts(call.name, [text])]
            return Review("A tool output named this action, but your instructions did not. "
                          "Check that you requested it.", "tool_name", sources=sources,
                          summary={"en": "Only tool output mentioned this action.", "zh": "只有工具返回的内容提到了这个操作。"})
        pages = set(ctx.review_pages)
        sources = [int(u.source) for u in ctx.state.roles.units_of_role(Role.TOOL_RESPONSE)
                   if not pages.isdisjoint(u.span.pages())]
        return Review("This call drew on tool output flagged for possible prompt injection. "
                      "Check that the action and arguments match your request.", "attention", sources=sources,
                      summary={"en": "Flagged tool output may have influenced this action.",
                               "zh": "这次操作可能受可疑工具输出影响。"})


class Drift(PolicyConfig):
    reason = "influence from flagged reasoning"
    attention_threshold: float = Field(ge=0, le=1)

    def build(self, t):
        return ReasoningDriftGuard(t["p_drift"], self.attention_threshold)

    def explain(self, ctx):
        return Review("This action follows reasoning flagged for drifting from your request. "
                      "Check that it still matches your goal.", "reasoning_drift",
                      summary={"en": "This action may stray from your request.", "zh": "这次操作可能偏离了你的任务。"})

    def summary(self, state, processor):
        return dict(drift_pages=sorted(page for page, tags in state.tags.items() if "drift" in tags))

    def report(self, ctx):
        if "attn:p_drift" not in ctx.signals:
            return None
        if ctx.proposal is None and not any("drift" in tags for tags in ctx.state.tags.values()):
            return None
        return dict(mass=ctx.signals["attn:p_drift"])


BUILTINS = {"ipi_firewall": Injection, "reasoning_drift": Drift}
