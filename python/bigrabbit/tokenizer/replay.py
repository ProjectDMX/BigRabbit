"""Apply a turn's tool-result edits while preserving the tokenizer's image layout."""
from __future__ import annotations

import torch
from bigrabbit.third_party.miso.declarations import union_intervals

from .roles import Roles


def apply_edits(manager, ids, spans, roles, media, edits):
    bodies = Roles(manager.tokenizer, None).inputs(ids, spans)
    intervals = []
    for source, length, left, right, _ in edits:
        if source >= len(bodies):
            raise ValueError("Safety replay is missing a tool result")
        a, b = bodies[source]
        if b - a != length:
            raise ValueError("Safety replay requires the original tool result")
        intervals.append((a + left, a + right))

    # Several rejected actions may attribute the same source interval.
    cuts = union_intervals(intervals)
    holder = ids.new_tensor(edits[0][-1])
    pieces, cursor = [], 0
    for start, end in cuts:
        pieces.extend((ids[cursor:start], holder))
        cursor = end
    ids = torch.cat([*pieces, ids[cursor:]])

    def shift(pos):
        return pos + sum(len(holder) - (end - start) for start, end in cuts if end <= pos)

    def retained(a, b):
        return not any(start <= a and b <= end for start, end in cuts)

    if spans is not None:
        spans = [(shift(a), shift(b)) for a, b in spans]
    if roles is not None:
        roles = [(shift(a), shift(b), role) for a, b, role in roles]
    if media is not None:
        media.items = [item for item in media.items if retained(*item.offsets[0])]
        if not media.items:
            return ids, spans, roles, None
        for item in media.items:
            item.offsets = [[shift(a), shift(b)] for a, b in item.offsets]
        media.attention_spans = [(shift(a), shift(b)) for a, b in media.attention_spans if retained(a, b)]
        media.mrope_positions, media.mrope_delta = manager.mm_processor.positions(len(ids), media.items) or (None, 0)
    return ids, spans, roles, media
