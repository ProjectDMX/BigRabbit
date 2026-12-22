"""Speculative-commit gate: no score is ever computed on a rejected draft row.

BigRabbit runs native MTP (multi-token prediction) by default. A verify
forward for request ``r`` covers rows ``[s, s + n)``: row ``s`` is the last
committed token and rows ``s+1 .. s+n-1`` hold the ``n - 1`` draft tokens.
When the scheduler reads the round's outcome, DMI-BigRabbit-Integration calls
``sink.on_speculative_commit(r, s, n, a)`` with ``a = 1 + m`` (``m`` drafts
accepted). Rows ``[s, s + a)`` are final; rows ``[s + a, s + n)`` were computed
on rejected drafts and the next round recomputes those positions starting at
``s + a``.

The notice is delivered on the scheduler thread and races the ring: it can
arrive before or after the verify rows reach the consumer, and the next
round's rows can be delivered before this round's notice (overlap scheduling
launches a round before the previous outcome reaches the host). The ledger
handles every interleaving with one rule, applied before any probe sees a
row:

* A row is *committed* when it is not a draft: a prefill row, a one-row
  decode, or row ``s`` of a verify round. It is delivered at once.
* A draft row ``p`` of the round starting at ``s`` is delivered only after
  that round's notice arrived, and only if ``p < s + a``. Rows at or past
  ``s + a`` are discarded and counted (``rejected_rows``).
* Rows of a request are released in arrival order (one FIFO per request), so
  a request whose earlier round is still pending holds its later rows too.
  Stateful programs therefore see positions in the same order as without
  speculation, and never see a rejected draft.
* A round still unresolved when its request is finalized never committed (a
  round run ahead for a request that had already finished): its draft rows are
  dropped (``unresolved_rows``).

Rounds are matched by ``(request, start of the segment that produced the
row)``, not by arrival order. With per-HookPoint row selection a delivered
slice may begin after the segment start (an ``at_index`` or windowed
monitor), so the worker passes the segment's full token range, recorded with
the capture plan. Without a capture plan the slice is the whole segment.

The same gate applies request token windows (``set_windows``): rows outside
the request's windows are never scored, matching the capture-side filter.

Thread model: :meth:`commit` and :meth:`set_windows` may be called from any
thread; :meth:`admit`, :meth:`release` and :meth:`finish` run on the scoring
consumer. Everything is serialized by one short lock.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
import threading
from typing import Callable, Optional


def normalize_windows(windows):
    """Validate and merge ``[(start, end|None), ...]`` absolute half-open windows."""
    if windows is None:
        return None
    spans = []
    for item in windows:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("token windows must be [start, end] pairs")
        start, end = item
        if type(start) is not int or start < 0 or (
                end is not None and (type(end) is not int or end <= start)):
            raise ValueError("token windows require 0 <= start < end (or end=None)")
        spans.append((start, end))
    merged = []
    for start, end in sorted(spans, key=lambda x: x[0]):
        if merged and (merged[-1][1] is None or start <= merged[-1][1]):
            lo, hi = merged[-1]
            merged[-1] = (lo, None if hi is None or end is None else max(hi, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def clip_to_windows(start, end, windows):
    """Pieces of ``[start, end)`` inside ``windows`` (``None`` = no window)."""
    if windows is None:
        return [(start, end)] if start < end else []
    out = []
    for lo, hi in windows:
        a, b = max(start, lo), end if hi is None else min(end, hi)
        if a < b:
            out.append((a, b))
    return out


def intersect_intervals(spans, windows):
    """Intersection of two half-open interval lists (``None`` ends are open)."""
    out = []
    for a, b in spans:
        for lo, hi in windows:
            s = max(a, lo)
            if b is None and hi is None:
                e = None
            elif b is None:
                e = hi
            elif hi is None:
                e = b
            else:
                e = min(b, hi)
            if e is None or s < e:
                out.append((s, e))
    return tuple(out)


STAT_KEYS = ("notices", "proposed_rows", "accepted_rows", "rejected_rows", "rejected_slices",
             "held_slices", "held_rows", "released_slices", "unresolved_rows", "unresolved_slices",
             "window_clipped_rows", "range_mismatches", "conflicting_notices", "notices_evicted",
             "forgotten_held_requests")


class _Held:
    __slots__ = ("seg_start", "seg_end", "start", "end", "prompt_length", "payload")

    def __init__(self, seg_start, seg_end, start, end, prompt_length, payload):
        self.seg_start, self.seg_end = seg_start, seg_end
        self.start, self.end = start, end
        self.prompt_length, self.payload = prompt_length, payload


class SpeculativeLedger:
    """Per-request commit notices, held draft rows and token windows."""

    def __init__(self, *, speculative: bool = False, max_requests: int = 65536):
        if type(speculative) is not bool:
            raise ValueError("speculative must be a boolean")
        self.speculative = speculative
        self.max_requests = int(max_requests)
        self._lock = threading.Lock()
        self._notices: "OrderedDict[str, dict]" = OrderedDict()  # rid -> {start: (proposed_end, accepted_end)}
        self._held: dict = {}       # rid -> deque[_Held]
        self._wake: set = set()     # rids whose FIFO head may now resolve
        self._windows: dict = {}    # rid -> merged windows
        self.stats = Counter()

    # -- cheap test on the hot path ------------------------------------------
    @property
    def active(self) -> bool:
        return self.speculative or bool(self._windows)

    def pending(self) -> bool:
        return bool(self._wake)

    # -- producer side (any thread) ------------------------------------------
    def commit(self, rid, start, proposed, accepted) -> bool:
        """Record a round outcome. True when held rows may now be released."""
        if not isinstance(rid, str) or not rid:
            raise ValueError("request IDs must be nonempty strings")
        start, proposed, accepted = int(start), int(proposed), int(accepted)
        if start < 0 or proposed < 1 or not 1 <= accepted <= proposed:
            raise ValueError("speculative commit requires 1 <= accepted <= proposed and start >= 0")
        with self._lock:
            rounds = self._notices.get(rid)
            if rounds is None:
                rounds = self._notices[rid] = {}
                while len(self._notices) > self.max_requests:
                    self._notices.popitem(last=False)
                    self.stats["notices_evicted"] += 1
            previous = rounds.get(start)
            if previous is not None and previous != (start + proposed, start + accepted):
                self.stats["conflicting_notices"] += 1
            rounds[start] = (start + proposed, start + accepted)
            self.stats["notices"] += 1
            self.stats["proposed_rows"] += proposed
            self.stats["accepted_rows"] += accepted
            if rid in self._held:
                self._wake.add(rid)
                return True
            return False

    def set_windows(self, rid, windows) -> None:
        merged = normalize_windows(windows)
        with self._lock:
            if merged is None:
                self._windows.pop(rid, None)
            else:
                self._windows[rid] = merged

    def windows(self, rid):
        return self._windows.get(rid)

    def windows_snapshot(self):
        with self._lock:
            return dict(self._windows)

    # -- consumer side ---------------------------------------------------------
    def _decide(self, rid, seg_start, seg_end, start, end, prompt_length):
        """The committed end of ``[start, end)``, or None while undecidable."""
        if (not self.speculative or prompt_length is None or seg_start < prompt_length
                or seg_end - seg_start < 2 or end <= seg_start + 1):
            # Not a draft: prefill, one-row decode, or row s of a round.
            return end
        notice = self._notices.get(rid, {}).get(seg_start)
        if notice is None:
            return None
        proposed_end, accepted_end = notice
        if proposed_end != seg_end:
            self.stats["range_mismatches"] += 1
        return max(start, min(end, accepted_end))

    def _pieces(self, rid, entry_start, entry_end, committed_end):
        rejected = entry_end - committed_end
        if rejected > 0:
            self.stats["rejected_rows"] += rejected
            self.stats["rejected_slices"] += 1
        pieces = clip_to_windows(entry_start, committed_end, self._windows.get(rid))
        if self._windows.get(rid) is not None:
            kept = sum(b - a for a, b in pieces)
            self.stats["window_clipped_rows"] += (committed_end - entry_start) - kept
        return pieces

    def admit(self, rid, seg_start, seg_end, start, end, prompt_length,
              hold: Callable[[], object]):
        """Pieces of ``[start, end)`` to deliver now, or None when held.

        ``hold()`` is called (under the lock) only when the rows must be
        retained; it returns the payload that :meth:`release` hands back. The
        payload must stay readable until then: a copy, or views whose buffer is
        not reused while they exist.
        """
        with self._lock:
            queue = self._held.get(rid)
            committed = None if queue else self._decide(rid, seg_start, seg_end, start, end, prompt_length)
            if committed is None:
                if queue is None:
                    queue = self._held[rid] = deque()
                queue.append(_Held(seg_start, seg_end, start, end, prompt_length, hold()))
                self.stats["held_slices"] += 1
                self.stats["held_rows"] += end - start
                # A notice may already be present (FIFO hold behind an older round).
                self._wake.add(rid)
                return None
            return self._pieces(rid, start, end, committed)

    def release(self, rids=None):
        """``[(payload, pieces)]`` that became decidable, in per-request order."""
        out = []
        with self._lock:
            targets = list(self._wake) if rids is None else [r for r in rids if r in self._held]
            for rid in targets:
                self._wake.discard(rid)
                queue = self._held.get(rid)
                while queue:
                    head = queue[0]
                    committed = self._decide(rid, head.seg_start, head.seg_end, head.start,
                                             head.end, head.prompt_length)
                    if committed is None:
                        break
                    queue.popleft()
                    self.stats["released_slices"] += 1
                    out.append((head.payload, self._pieces(rid, head.start, head.end, committed)))
                if not queue:
                    self._held.pop(rid, None)
        return out

    def finish(self, rid):
        """Resolve every held row of a finished request (before its verdicts)."""
        out = []
        with self._lock:
            self._wake.discard(rid)
            queue = self._held.pop(rid, None) or ()
            for head in queue:
                committed = self._decide(rid, head.seg_start, head.seg_end, head.start,
                                         head.end, head.prompt_length)
                if committed is None:
                    # This round never committed: keep only its committed row s.
                    committed = max(head.start, min(head.end, head.seg_start + 1))
                    self.stats["unresolved_rows"] += head.end - committed
                    self.stats["unresolved_slices"] += 1
                    out.append((head.payload, clip_to_windows(head.start, committed,
                                                              self._windows.get(rid))))
                    continue
                self.stats["released_slices"] += 1
                out.append((head.payload, self._pieces(rid, head.start, head.end, committed)))
        return out

    def forget(self, rid) -> None:
        """Drop a released request's notices and windows."""
        with self._lock:
            self._notices.pop(rid, None)
            self._windows.pop(rid, None)
            self._wake.discard(rid)
            if self._held.pop(rid, None):
                self.stats["forgotten_held_requests"] += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {"speculative": self.speculative,
                    "held_requests": len(self._held),
                    "held_slices_now": sum(len(q) for q in self._held.values()),
                    "tracked_requests": len(self._notices),
                    "windowed_requests": len(self._windows),
                    **dict.fromkeys(STAT_KEYS, 0),
                    **{k: int(v) for k, v in self.stats.items()}}
