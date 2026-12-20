"""Page geometry and per-unit storage costs of the DeepSeek V4 KV tiers."""

from __future__ import annotations

from dataclasses import dataclass

from bigrabbit.kernel.triton.dsv4.kv_format import row_bytes

_FP32_BYTES = 4
_INT64_BYTES = 8


def dsv4_reserved_window_pages(max_running_req: int, radix: bool) -> int:
    """Window pages the sliding pool must always keep for the concurrent working set: each
    running request's decode transients (2 per req + dummy) plus, in radix mode, PER concurrent
    request one locked live-tail page AND a retained (soft-pinned) prompt-end window -- the
    window is 2 pages here because the retention gap page-aligns to a whole extra page at
    P==window==128, so a distinct follow-up per running request can re-lock 2 pages each.
    Shared by the engine's window-floor and the manager's prefill_chunk_budget so both
    reserve the same set."""
    return 2 * (max_running_req + 1) + (3 * max_running_req if radix else 0) + 1


def _tiers(group):
    return group.compressed + group.index


def _row_bytes(tier) -> int:
    return row_bytes(tier.format, tier.dim)


def _window_row_bytes(group) -> int:
    return row_bytes(group.window_format, group.head_dim)


def carry_bytes(tier) -> int:
    """One carry-ring slot of ``tier``: its fp32 ``kv`` and ``score`` halves."""
    return 2 * (1 + tier.overlap) * tier.dim * _FP32_BYTES


def dsv4_kv_unit_bytes(group, P: int = 128) -> int:
    """FULL-tier bytes per full-history token: compressed rows + the full->window mapping.
    These tiers scale with the full anchor, so the cost is independent of ``swa_ratio``. The
    window pool and its carry rings are NOT here -- see :func:`dsv4_window_unit_bytes`. This
    is the ``kv_bytes_per_token`` the cache-status slider divides the VRAM budget by."""
    per_page = P * _INT64_BYTES  # full_to_window map: one int64 slot per full token
    per_page += sum((P // tier.ratio) * _row_bytes(tier) for tier in _tiers(group))
    return -(-per_page // P)  # ceil to bytes/token (conservative slider max)


def dsv4_window_unit_bytes(group, P: int = 128) -> int:
    """WINDOW(swa)-tier bytes per window token: the sliding KV of every layer plus the carry
    rings (sized off the window pages). Independent of ``swa_ratio`` -- the ratio only sets
    how many window tokens exist. This is ``swa_bytes_per_token``."""
    per_page = len(group.layer_ids) * P * _window_row_bytes(group)
    per_page += sum(tier.carry * carry_bytes(tier) for tier in _tiers(group))
    return -(-per_page // P)  # ceil to bytes/window-token


@dataclass
class DSV4PoolSizes:
    """Window-tier slot counts for the budget anchor ``full_token``; every compressed tier has
    ``full_token // ratio`` rows and ``n_win_pages * carry`` carry slots."""

    P: int
    swa_ratio: float
    full_token: int  # num_pages * P  (the budget anchor)
    n_win_slots: int  # global window pool rows
    n_win_pages: int  # n_win_slots // P


def dsv4_pool_sizes(
    num_pages: int, swa_ratio: float, P: int = 128, n_win_pages: int | None = None
) -> DSV4PoolSizes:
    full_token = num_pages * P
    # Window tier: swa_ratio of full history rounded UP to a whole page count, OR the caller's
    # explicit page count (the working-set floor is applied exactly ONCE, by the caller, in pages;
    # never by inflating swa_ratio). Capped at the full history.
    if n_win_pages is None:
        raw = round(swa_ratio * full_token)
        n_win_pages = (raw + P - 1) // P
    n_win_pages = min(n_win_pages, num_pages)
    return DSV4PoolSizes(P=P, swa_ratio=swa_ratio, full_token=full_token,
                         n_win_slots=n_win_pages * P, n_win_pages=n_win_pages)
