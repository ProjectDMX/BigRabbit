"""wave: the throughput-first resident wave policy's geometry.

Expert offload moves bytes per expert touched, not per row, so a prefill pass should serve as
many prompt rows as memory keeps. The scheduler's wave_loop admits every pending prompt into
the largest wave that fits and lets the requests generating at that moment decode along each
of its steps; the wave's shape is computed here, from memory alone, without a cost profile.
Riders get their next token only when the wave ends, so while requests generate a wave holds
the prompt rows the recent waves served in ``RIDER_GAP_SECONDS`` (one tile before any is
measured): each wave streams the experts once for as many rows as that wait allows, and only a
prompt longer than that streams through several waves.
"""


from __future__ import annotations

from dataclasses import dataclass

from bigrabbit.utils import align_ceil

RIDER_GAP_SECONDS = 100.0  # the longest a generating request waits for its next token


@dataclass(frozen=True)
class WaveLoan:
    """Extend a wave with spare runtime blocks. Without an arena, spill whole leading tiles."""

    local_rows: int
    tile: int
    state_bytes: int
    history_bytes: int

    def spill(self, rows: int) -> int:
        return min(rows, align_ceil(max(0, rows - self.local_rows), self.tile))


@dataclass(frozen=True)
class Geometry:
    """Rows per wave, rows per tile and layers per resident expert group."""

    wave_tokens: int
    tile_tokens: int
    group_layers: int
    loan: WaveLoan | None = None
    decode_rows: int = 0
    sampling_bytes: int = 0


def wave_geometry(room: int, base: float, per_row: float, retained: int, *, tile: int, page: int,
                  pending: int, decode_rows: int, rider_rows: int, group_layers: int,
                  min_tile: int = 0) -> Geometry | None:
    """The largest wave that fits: every pending row up to what the execution ``room`` keeps
    beside one tile and the riding decode rows (``base`` + rows * ``per_row`` is one forward's
    peak; each wave row and each riding row keeps ``retained`` bytes between layer groups). The fitted tile can fill
    the room by itself (Flash-Next: 8064 rows leave none), which would make every wave one
    tile: of the tile, its half and its quarter (page-aligned), the largest whose room beside
    holds two tiles of pending rows wins, so one expert pass serves many rows; when none does,
    the one that finishes the pending rows in the fewest waves, the larger on a tie. None when
    not even a page fits. With riders, at most ``rider_rows`` pending rows join."""
    if decode_rows:
        pending = min(pending, rider_rows)
    candidates = []
    sizes = [max(page, tile // divisor // page * page) for divisor in (1, 2, 4)]
    if 0 < min_tile <= tile:
        sizes.append(min_tile)
    for rows in dict.fromkeys(sizes):
        # The riders' rows also keep their state between groups.
        beside = room - base - (rows + decode_rows) * per_row - decode_rows * retained
        capacity = int(beside // retained) if retained else pending
        cap = capacity // page * page if retained else pending
        if min_tile and capacity >= min_tile:
            cap = max(cap, min_tile)
        if beside >= 0 and rows >= min_tile and cap >= (min_tile or page):
            candidates.append((rows, min(pending, cap)))
    if not candidates:
        return None
    for rows, cap in candidates:
        if cap >= min(pending, 2 * rows):
            return Geometry(cap, rows, group_layers)
    rows, cap = min(candidates, key=lambda c: (-(-pending // c[1]), -c[0]))
    return Geometry(cap, rows, group_layers)
