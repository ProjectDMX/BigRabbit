"""Row layouts of BigRabbit forwards (pure Python, no CUDA).

Every tensor a HookPoint observes in a BigRabbit forward is packed: the rows
of ``batch.reqs`` in order, each request contributing ``extend_len =
device_len - cached_len`` rows for the absolute positions ``[cached_len,
device_len)``.  That holds for an extend/prefill chunk, a decode row, a
native-MTP verify view (``[start - 1, start + kept)``), a wave tile's
request views and the decode rows a wave tile carries in front of it
(``compose_group_input``).  Rows past the real ones are execution padding:
``dummy_req`` rows of a padded decode graph (``batch.padded_reqs[size:]``)
and the zero rows a verify graph is padded with; they are never attributed.

``finish_layer_group_prefill`` with ``output_indices`` runs the final norm on
selected rows only: row ``j`` is request ``request_indices[j]``'s last row,
position ``device_len - 1``.  :func:`terminal_layout` describes that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

RequestId = Callable[[int], str]


@dataclass(frozen=True)
class SegmentLayout:
    """Request attribution of the rows one DMI step's HookPoints observe."""

    req_ids: Tuple[str, ...]
    uids: Tuple[int, ...]
    token_ranges: Tuple[Tuple[int, int], ...]
    dim0_offsets: Tuple[int, ...]
    # Rows that belong to requests; the tensors may hold more (padding).
    real_rows: int
    # Rows of the tensors the hooks observe (>= real_rows).
    exec_rows: int
    # Prompt length per request (for observe_request_context).
    prompt_lengths: Tuple[int, ...] = ()

    @property
    def num_reqs(self) -> int:
        return len(self.req_ids)

    def with_exec_rows(self, exec_rows: int) -> "SegmentLayout":
        if exec_rows < self.real_rows:
            raise ValueError(f"execution rows {exec_rows} < real rows {self.real_rows}")
        return SegmentLayout(self.req_ids, self.uids, self.token_ranges, self.dim0_offsets,
                             self.real_rows, int(exec_rows), self.prompt_lengths)


def _check_req(req) -> None:
    if int(req.uid) < 0:
        raise RuntimeError("a padding request (uid < 0) reached a captured layout")


def rows_layout(reqs: Sequence, request_id: RequestId) -> SegmentLayout:
    """Layout of a packed forward over ``reqs`` (one run per request)."""
    ids, uids, ranges, offsets, prompts = [], [], [], [], []
    row = 0
    seen = set()
    for req in reqs:
        _check_req(req)
        start, end = int(req.cached_len), int(req.device_len)
        if end <= start:
            raise RuntimeError(
                f"request {req.uid} has no rows to execute: [{start}, {end})")
        uid = int(req.uid)
        if uid in seen:
            raise RuntimeError(f"request {uid} appears twice in one forward")
        seen.add(uid)
        ids.append(request_id(uid))
        uids.append(uid)
        ranges.append((start, end))
        offsets.append(row)
        prompts.append(int(getattr(req, "prompt_len", -1)))
        row += end - start
    return SegmentLayout(tuple(ids), tuple(uids), tuple(ranges), tuple(offsets),
                         row, row, tuple(prompts))


def device_rows_layout(reqs: Sequence, starts: Sequence[int], lengths: Sequence[int],
                       request_id: RequestId) -> SegmentLayout:
    """Layout of a forward whose rows the device placed
    (``scheduler.query.build_device_query``): request ``i`` owns
    ``lengths[i]`` rows at absolute positions ``starts[i] + j``, packed in
    request order (the device ``query_indptr``).  This is how BigRabbit runs a
    native-MTP round launched before the previous round's outcome reached the
    host: the host lengths are only upper bounds and a request the previous
    round finished has no row (``lengths[i] == 0``)."""
    if not (len(reqs) == len(starts) == len(lengths)):
        raise RuntimeError("device query descriptors disagree with the batch")
    ids, uids, ranges, offsets, prompts = [], [], [], [], []
    row = 0
    for req, start, length in zip(reqs, starts, lengths):
        _check_req(req)
        start, length = int(start), int(length)
        if length < 0 or start < 0:
            raise RuntimeError(f"invalid device query for request {req.uid}: {start}+{length}")
        if length == 0:
            continue
        uid = int(req.uid)
        ids.append(request_id(uid))
        uids.append(uid)
        ranges.append((start, start + length))
        offsets.append(row)
        prompts.append(int(getattr(req, "prompt_len", -1)))
        row += length
    return SegmentLayout(tuple(ids), tuple(uids), tuple(ranges), tuple(offsets),
                         row, row, tuple(prompts))


def terminal_layout(reqs: Sequence, request_id: RequestId) -> SegmentLayout:
    """Layout of rows holding each request's last row only (row ``j`` is
    ``reqs[j]``'s position ``device_len - 1``)."""
    ids, uids, ranges, prompts = [], [], [], []
    seen = set()
    for req in reqs:
        _check_req(req)
        uid = int(req.uid)
        if uid in seen:
            raise RuntimeError(f"request {uid} appears twice in one forward")
        seen.add(uid)
        end = int(req.device_len)
        if end <= 0:
            raise RuntimeError(f"request {uid} has no last row")
        ids.append(request_id(uid))
        uids.append(uid)
        ranges.append((end - 1, end))
        prompts.append(int(getattr(req, "prompt_len", -1)))
    n = len(ids)
    return SegmentLayout(tuple(ids), tuple(uids), tuple(ranges), tuple(range(n)),
                         n, n, tuple(prompts))


@dataclass(frozen=True)
class Segment:
    """One DMI step: which hooks may fire and how their rows map to requests.

    ``layers`` is the half-open decoder-layer range whose per-layer hooks run
    in this forward; ``final`` says whether the model-wide final hooks run.
    ``graph`` is True when the forward replays a captured CUDA graph."""

    kind: str
    layout: SegmentLayout
    layers: Tuple[int, int]
    final: bool
    graph: bool = False
    verify: bool = False

    def includes(self, layer_no: int) -> bool:
        if layer_no < 0:
            return self.final
        return self.layers[0] <= layer_no < self.layers[1]


__all__ = ["Segment", "SegmentLayout", "device_rows_layout", "rows_layout",
           "terminal_layout"]
