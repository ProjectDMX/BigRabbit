"""Map a SafeServe replay plan to the same tool results in the follow-up prompt."""
from __future__ import annotations

from safeserve import Role

from bigrabbit.third_party.miso.declarations import union_intervals


def plan_edits(ctx, images):
    action = ctx.proposal
    pages = action.attributed_pages
    derived = ctx.processor.derived_pages(ctx.state, pages)
    plan = ctx.executor.plan_replay(ctx.state, ctx.prompt_len, pages, derived_pages=derived,
                                    flagged_tokens=action.flagged_tokens)
    # Follow-ups can add turns or move the original absolute token positions.
    # Carry only offsets within tool results and the replacement token IDs.
    spans = plan.replaced_spans
    if not spans:
        return []
    placeholder = plan.role_map.units_of_role(Role.REDACTED)[0]
    replacement = plan.token_ids[placeholder.start:placeholder.end]
    # Expand images before clipping to tool results, including images that cross a role boundary.
    ranges = [(s.start, s.end) for s in spans]
    ranges.extend((a, b) for a, b in images if any(a < s.end and b > s.start for s in spans))
    units = [u for u in ctx.state.roles.units_of_role(Role.TOOL_RESPONSE) if u.source.isdigit()]
    edits = []
    for start, end in union_intervals(ranges):
        for unit in units:
            a, b = max(start, unit.start), min(end, unit.end)
            if a < b:
                edits.append((int(unit.source), unit.end - unit.start, a - unit.start, b - unit.start, replacement))
    return edits
