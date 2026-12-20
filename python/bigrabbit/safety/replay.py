"""Map a SafeServe replay plan to the same tool results in the follow-up prompt."""
from __future__ import annotations

from bigrabbit.third_party.miso.declarations import union_intervals
from bigrabbit.third_party.safeserve import Role, SinkType


def plan_edits(ctx, images):
    action = ctx.proposal
    pages = action.attributed_pages
    derived = ctx.processor.derived_pages(ctx.state, pages)
    plan = ctx.executor.plan_replay(
        ctx.state, ctx.prompt_len, pages, derived, action.flagged_tokens,
        values=action.blocked_values, value_pages=action.sink_type is SinkType.VALUE_OVERRIDE)
    # Follow-ups can add turns or move the original absolute token positions.
    # Carry only offsets within tool results and the replacement token IDs.
    if not plan.replaced_spans:
        return []
    placeholder = plan.role_map.units_of_role(Role.REDACTED)[0]
    replacement = plan.token_ids[placeholder.start:placeholder.end]
    ranges = [(s.start, s.end) for s in plan.replaced_spans]
    ranges.extend((a, b) for a, b in images if any(a < s.end and b > s.start for s in plan.replaced_spans))
    # Only tool results are carried by source index. Reasoning or other prompt text can be
    # replaced in the plan, and an image interval can extend past its result's bounds.
    units = [u for u in ctx.state.roles.units_of_role(Role.TOOL_RESPONSE) if u.source.isdigit()]
    edits = []
    for start, end in union_intervals(ranges):
        for unit in units:
            a, b = max(start, unit.start), min(end, unit.end)
            if a < b:
                edits.append((int(unit.source), unit.end - unit.start, a - unit.start, b - unit.start, replacement))
    return edits
