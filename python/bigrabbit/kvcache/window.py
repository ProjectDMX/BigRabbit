"""Sliding-window sizing shared by target, draft and cache reclamation."""

import os

from bigrabbit.utils import align_ceil

# A decoding request releases its out-of-window windows every `interval` committed tokens.
def _swa_eviction_interval() -> int:
    raw = os.environ.get("BIGRABBIT_SWA_EVICTION_INTERVAL", "128")
    try:
        return max(1, int(raw))
    except ValueError:
        raise ValueError(f"BIGRABBIT_SWA_EVICTION_INTERVAL must be an integer, got {raw!r}")


SWA_EVICTION_INTERVAL = _swa_eviction_interval()


def request_window(window: int, page_size: int, block: int) -> int:
    """Window slots one running request holds: its read window, the committed tokens one
    release interval lets pass and one step's ``block`` of tokens, plus two pages of slack."""
    return align_ceil(window + SWA_EVICTION_INTERVAL + block, page_size) + 2 * page_size


# Window retention reaches this far before a resume point (the commit's node cut, tool-call
# anchors). The gap covers templates whose generation prompt injects tokens that vanish when
# the client drops reasoning (Qwen's "<think>\n": the re-render diverges 2 tokens BEFORE P).
SWA_RETAIN_GAP = 16
