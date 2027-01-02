"""Host copies of prefix-cache data and the copies that move them.

A *component* is one kind of cache storage described as tensor views whose first dimension is
a storage unit: a KV page, a window unit, or a state slot. Every view of a component is
indexed by the same unit, so a node's data for that component is just a set of units. On the
host a copy of ``n`` units is laid out view after view (``n`` rows of view 0, then of view 1,
...), possibly over several segments of the store, and node splits share one copy through spans.

``PrefixTransfer`` runs resolved copies on its own streams and reports completion by event;
it owns only its staging buffers, never the cache data, and never decides what to copy.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import Counter, deque
from copy import copy
from dataclasses import dataclass
from itertools import accumulate
from typing import Callable, List

import torch
from bigrabbit.kernel.pinned import alloc_pinned_tensor
from bigrabbit.kvcache.host_budget import (
    clamp_to_cgroup_memory, default_host_budget_bytes, explicit_disk_budget_bytes,
    explicit_host_budget_bytes,
)
from bigrabbit.kvcache.runtime_pool import upload
from bigrabbit.utils import cgroup_mem_headroom, cgroup_mem_limit, mem_available, mem_total

_ALIGN = 512
STAGING_BYTES = 8 << 20  # per copy direction; a starting point, not a tuned value


def host_budget_bytes(config, group=None) -> int:
    """--prefix-cache-host-gib, or omitted: the auto rule of host_budget.py applied to
    the host as a whole -- min(40% of the memory available after the weights, expert
    banks and host tables are loaded, 25% of the machine's RAM, 64 GiB) -- divided by
    the TP workers sharing this host, so the workers together stay inside the host's
    budget. An explicit value is per worker and used as given, never divided or
    clamped. The smallest over TP ranks, so every rank keeps the same data. Inside a
    memory-limited container the meminfo figures are clamped to the cgroup limit
    first (clamp_to_cgroup_memory): the host's /proc/meminfo cannot be trusted there,
    and the startup pinning allocation must fit what the container can actually use."""
    if config.prefix_cache_host_gib is not None:
        return explicit_host_budget_bytes(config.prefix_cache_host_gib)
    available, total = clamp_to_cgroup_memory(mem_available() or 0, mem_total(),
                                              cgroup_mem_headroom(), cgroup_mem_limit())
    budget = torch.tensor([default_host_budget_bytes(available, total,
                                                     max(config.tp_info.size, 1))])
    if group is not None:
        torch.distributed.all_reduce(budget, op=torch.distributed.ReduceOp.MIN, group=group)
    return int(budget.item())


def disk_budget_bytes(config) -> int:
    """--prefix-cache-disk-gib in bytes per worker; 0 disables the persistent disk tier."""
    gib = getattr(config, "prefix_cache_disk_gib", 0.0) or 0.0
    return explicit_disk_budget_bytes(gib) if gib > 0 else 0


def transfer_device_bytes(config) -> int:
    """GPU bytes the copy module takes when the host tier is on (charged to the KV budget)."""
    return 2 * STAGING_BYTES if config.prefix_cache_host_gib != 0 else 0


class HostStore:
    """Pinned host memory of one fixed budget. A copy takes the first free extent that holds it
    whole, otherwise it can be split between rows. Pinning the store once at startup
    avoids stalling the worker for hundreds of milliseconds on each new block."""

    def __init__(self, budget: int, *, buf: torch.Tensor | None = None) -> None:
        self.budget = budget
        self.buf = buf if buf is not None else alloc_pinned_tensor(budget, dtype=torch.uint8)
        # Sorted [offset, size]. Sizes stay multiples of _ALIGN, so b bytes fit iff b <= size.
        self.free_extents: List[List[int]] = [[0, budget // _ALIGN * _ALIGN]]
        self.used = 0

    def fits(self, rows: List[int], units: int) -> bool:
        return self._carve(rows, units) is not None

    def reserve(self, size: int, pause_bytes: int, copies) -> list[int] | None:
        """Park in a single extent only if the remaining layout holds the pause copies."""
        if size + pause_bytes > self.budget - self.used:
            return None
        grant = self.alloc([size], 1)
        if grant is None:
            return None
        # A large enough extent guarantees every copy fits without segmentation.
        # Otherwise replay the same allocations, sharing only the untouched buffer.
        if not self.fits([pause_bytes], 1):
            trial = copy(self)
            trial.free_extents = [ext.copy() for ext in self.free_extents]
            for rows, units, count in copies:
                for _ in range(count):
                    if trial.alloc(rows, units) is None:
                        self.free(grant)
                        return None
        return list(grant[0]) if grant else [0, 0]

    def alloc(self, rows: List[int], units: int, lease=None) -> List[tuple[int, int]] | None:
        """Segments (offset, bytes), in layout order, holding ``units`` rows of each size in
        ``rows``, view after view; no row spans two segments."""
        if lease is not None:
            # Parked requests already paid for their contiguous reservation.
            size = units * sum(rows)
            charge = aligned(size)
            if charge <= lease[1]:
                off = lease[0]
                lease[0] += charge
                lease[1] -= charge
                return [(off, size)] if size else []
        plan = self._carve(rows, units)
        if plan is None:
            return None
        segments, exhausted = [], False
        for ext, nbytes in plan:
            segments.append((ext[0], nbytes))
            size = aligned(nbytes)
            ext[0] += size
            ext[1] -= size
            self.used += size
            exhausted |= not ext[1]
        if exhausted:
            self.free_extents = [ext for ext in self.free_extents if ext[1]]
        return segments

    def free(self, segments: List[tuple[int, int]]) -> None:
        self.used -= sum(aligned(nbytes) for _, nbytes in segments)
        extents = sorted(self.free_extents + [[off, aligned(nbytes)] for off, nbytes in segments])
        merged = extents[:1]
        for ext in extents[1:]:
            if merged[-1][0] + merged[-1][1] == ext[0]:
                merged[-1][1] += ext[1]
            else:
                merged.append(ext)
        self.free_extents = merged

    def _carve(self, rows: List[int], units: int) -> list | None:
        """Plan without mutating the store. Both admission and eviction use this layout."""
        total = units * sum(rows)
        if not total:
            return []
        if total > self.budget - self.used:
            return None
        for ext in self.free_extents:
            if ext[1] >= total:
                return [(ext, total)]
        if units == 1 and len(rows) == 1:
            return None
        # Largest first keeps copies short. When row widths differ, a smaller first
        # piece can leave space for wide rows, or fill a previous gap with scales.
        free = sorted((size, i) for i, (_, size) in enumerate(self.free_extents))
        plan = self._split(rows, units, free.copy(), best_fit=False)
        if plan is not None or len(set(rows)) == 1:
            return plan
        return self._split(rows, units, free.copy(), best_fit=True) or self._split_pages(rows, units, free)

    def _split(self, rows, units, free, *, best_fit):
        plan, family, done = [], 0, 0
        while free:
            i = bisect_left(free, (rows[family],)) if best_fit else -1
            if i == len(free):
                break
            size, index = free.pop(i)
            take = 0
            while family < len(rows):
                width = rows[family]
                count = min(units - done, (size - take) // width)
                take += count * width
                done += count
                if done < units:
                    break
                family, done = family + 1, 0
            if not take:
                break
            plan.append((self.free_extents[index], take))
            if family == len(rows):
                return plan
            left = size - aligned(take)
            if best_fit and left:
                insort(free, (left, index))
        return None

    def _split_pages(self, rows, units, free):
        """Holes left by whole pages can hold the same mix of wide and narrow rows.
        Assign each width in that proportion, keeping adjacent writes together."""
        page = sum(rows)
        space = [(size // page, i) for size, i in free if size >= page]
        if sum(count for count, _ in space) < units:
            return None
        plan = self._by_width(rows, units, space)
        if plan is not None or page % _ALIGN == 0:
            return plan
        # Early quotas can end in the middle of a view. Try holes with
        # alignment slack first so the last pieces can fit exactly.
        padded = sorted(space, key=lambda item: aligned(item[0] * page) - item[0] * page, reverse=True)
        return self._by_width(rows, units, padded) if padded != space else None

    def _by_width(self, rows, units, space):
        quotas = {width: deque([i, n * count] for n, i in space)
                  for width, count in Counter(rows).items()}
        pieces = []
        for width in rows:
            quota, count = quotas[width], units
            while count:
                index, available = quota[0]
                take = min(count, available)
                count -= take
                quota[0][1] -= take
                if not quota[0][1]:
                    quota.popleft()
                if pieces and pieces[-1][0] == index:
                    pieces[-1][1] += take * width
                else:
                    pieces.append([index, take * width])

        # Separate pieces can need more padding than a whole page. Move a piece
        # that no longer fits to spare space without splitting its rows again.
        left = [size for _, size in self.free_extents]
        plan = []
        for index, size in pieces:
            charge = aligned(size)
            if left[index] < charge:
                index = max(range(len(left)), key=left.__getitem__)
                if left[index] < charge:
                    return None
            left[index] -= charge
            plan.append((self.free_extents[index], size))
        return plan


def aligned(nbytes: int) -> int:
    """The bytes the store takes for a copy of ``nbytes``."""
    return -(-nbytes // _ALIGN) * _ALIGN


@dataclass(eq=False)
class Component:
    """``views()`` returns the current tensor views (pools re-allocate on rebuild)."""

    name: str
    storage_kind: str  # paged | window | boundary_state | composite
    views: Callable[[], List[torch.Tensor]]
    residency: object | None = None

    def row_bytes(self) -> List[int]:
        return [v[0].numel() * v.element_size() for v in self.views()]

    def unit_bytes(self) -> int:
        return sum(self.row_bytes())


class HostCopy:
    """``units`` units of one component on the host; spans of split nodes share it."""

    def __init__(self, store: HostStore, comp: Component, units: int, lease=None) -> None:
        self.store, self.comp, self.units = store, comp, units
        self.rows = comp.row_bytes()
        self.view_starts = list(accumulate((units * row for row in self.rows), initial=0))
        self.nbytes = self.view_starts[-1]
        self.refs = 1
        self.segments = store.alloc(self.rows, units, lease)  # None: the store cannot hold it
        self.segment_starts = [0]  # logical offsets exclude padding between segments
        self.allocated_bytes = 0
        for _, nbytes in self.segments or ():
            self.segment_starts.append(self.segment_starts[-1] + nbytes)
            self.allocated_bytes += aligned(nbytes)
        self.on_free: Callable[[HostCopy], None] | None = None
        self.queued = self.ready = False
        self.event = None

    def spans(self, start: int, count: int) -> list[HostSpan]:
        return [HostSpan(self, start, count)]

    def view(self, family: int, start: int, count: int) -> list[torch.Tensor]:
        """Rows ``start`` .. ``start + count`` of view ``family``, one host tensor per segment."""
        pos = self.view_starts[family] + start * self.rows[family]
        end, out = pos + count * self.rows[family], []
        i = bisect_right(self.segment_starts, pos) - 1
        while pos < end:
            hi = min(end, self.segment_starts[i + 1])
            off = self.segments[i][0] + pos - self.segment_starts[i]
            out.append(self.store.buf[off : off + hi - pos])
            pos, i = hi, i + 1
        return out

    def row_offsets(self, unit: int) -> list[int]:
        """Store offset of row ``unit`` of each view; a row never spans two segments."""
        out, i = [], 0
        for base, row in zip(self.view_starts, self.rows):
            pos = base + unit * row
            if self.segment_starts[i + 1] <= pos:
                i = bisect_right(self.segment_starts, pos, i + 1) - 1
            out.append(self.segments[i][0] + pos - self.segment_starts[i])
        return out

    def release(self) -> None:
        self.refs -= 1
        if self.refs == 0 and self.segments is not None:
            self.store.free(self.segments)
            if self.on_free is not None:
                self.on_free(self)


@dataclass(frozen=True)
class HostSpan:
    copy: HostCopy
    start: int
    count: int

    def split(self, k: int) -> tuple[HostSpan, HostSpan]:
        self.copy.refs += 1
        return HostSpan(self.copy, self.start, k), HostSpan(self.copy, self.start + k, self.count - k)

    @property
    def nbytes(self) -> int:
        return self.count * sum(self.copy.rows)


class HostSeries:
    """A snapshot sharing existing host spans; no second allocation of active history."""

    def __init__(self, comp: Component, parts: list[HostSpan]):
        self.comp, self.parts, self.refs = comp, parts, 1
        self.units = sum(p.count for p in parts)
        self.rows = comp.row_bytes()
        self.nbytes = self.units * sum(self.rows)
        for part in parts:
            part.copy.refs += 1

    def release(self) -> None:
        self.refs -= 1
        if self.refs == 0:
            for part in self.parts:
                part.copy.release()

    def spans(self, start: int, count: int) -> list[HostSpan]:
        out, end, offset = [], start + count, 0
        for part in self.parts:
            lo, hi = max(start, offset), min(end, offset + part.count)
            if lo < hi:
                out.extend(part.copy.spans(part.start + lo - offset, hi - lo))
            offset += part.count
            if offset >= end:
                break
        return out


@dataclass(frozen=True)
class CopyTask:
    """Copy units ``index`` (GPU int64) of ``comp`` to/from host span ``span``."""

    comp: Component
    index: torch.Tensor
    span: HostSpan


class _CpuEvent:
    def query(self) -> bool:
        return True

    def elapsed_time(self, end) -> float:
        return 0.0


class _Job:
    def __init__(self, tasks, done, keep, *, cuda: bool = True) -> None:
        self.start, self.end = ((torch.cuda.Event(enable_timing=True) for _ in range(2))
                                if cuda else (_CpuEvent(), _CpuEvent()))
        self.done, self.keep = done, keep  # keep: tensors the copy reads until it finishes
        self.nbytes = sum(t.span.nbytes for t in tasks)
        self.bytes_by_comp: dict[str, int] = {}
        for t in tasks:
            self.bytes_by_comp[t.comp.name] = self.bytes_by_comp.get(t.comp.name, 0) + t.span.nbytes


class PrefixTransfer:
    """Host<->GPU copies on two side streams (restores never queue behind backups), each with
    a fixed staging buffer reused in stream order."""

    def __init__(self, device: torch.device, staging_bytes: int = STAGING_BYTES,
                 max_backup_jobs: int = 64) -> None:
        self.device = device
        self.max_backup_jobs = max_backup_jobs
        self._is_cuda = device.type == "cuda"
        self.streams = ({d: torch.cuda.Stream(device) for d in ("d2h", "h2d")}
                        if self._is_cuda else {})
        self.staging = {d: torch.empty(staging_bytes, dtype=torch.uint8, device=device)
                        for d in ("d2h", "h2d")}
        self.jobs = {d: deque() for d in ("d2h", "h2d")}
        self.stats = {"h2d_bytes": 0, "d2h_bytes": 0, "h2d_batches": 0, "d2h_batches": 0,
                      "h2d_time_ms": 0.0, "d2h_time_ms": 0.0}
        self.comp_bytes: dict[str, dict[str, int]] = {}

    @property
    def device_bytes(self) -> int:
        return sum(t.numel() for t in self.staging.values())

    @property
    def backup_full(self) -> bool:
        return len(self.jobs["d2h"]) >= self.max_backup_jobs

    @property
    def pending(self) -> bool:
        # A restore that only rebound tiered host addresses still owes its completion.
        return any(self.jobs.values())

    @property
    def inflight_bytes(self) -> int:
        return sum(j.nbytes for q in self.jobs.values() for j in q)

    def submit(self, direction: str, tasks: List[CopyTask], done: Callable[[], None],
               keep=()):
        """Run ``tasks`` after all work already queued on the current stream; ``done`` runs
        from ``poll`` once they completed."""
        expanded = []
        for task in tasks:
            offset = 0
            for span in task.span.copy.spans(task.span.start, task.span.count):
                idx = task.index[offset:offset + span.count]
                offset += span.count
                if direction == "d2h" and span.copy.queued:
                    continue
                item = CopyTask(task.comp, idx, span)
                if direction == "h2d" and task.comp.residency is not None:
                    expanded.extend(task.comp.residency.restore(item))
                else:
                    expanded.append(item)
        tasks = _merge_adjacent(expanded)
        copies = {t.span.copy for t in tasks} if direction == "d2h" else set()
        for copy in copies:
            copy.queued = True

        def completed():
            for copy in copies:
                copy.ready = True
            if direction == "h2d":
                for task in tasks:
                    if task.comp.residency is not None:
                        task.comp.residency.finish_restore(task.index)
            done()
        if self._is_cuda:
            # A shared runtime keeps page ids on the host.
            tasks = [t if t.index.is_cuda else CopyTask(t.comp, upload(t.index, self.device), t.span)
                     for t in tasks]
            stream = self.streams[direction]
            stream.wait_stream(torch.cuda.current_stream(self.device))
            job = _Job(tasks, completed, [*keep, *(t.index for t in tasks)], cuda=True)
            for copy in copies:
                copy.event = job.end
            with torch.cuda.stream(stream):
                job.start.record()
                for task in tasks:
                    for family, view in enumerate(task.comp.views()):
                        self._copy(direction, view, family, task)
                job.end.record()
        else:
            tasks = [CopyTask(t.comp, t.index.to(dtype=torch.int64, device=self.device), t.span)
                     for t in tasks]
            job = _Job(tasks, completed, [*keep, *(t.index for t in tasks)], cuda=False)
            for copy in copies:
                copy.event = job.end
            for task in tasks:
                for family, view in enumerate(task.comp.views()):
                    self._copy(direction, view, family, task)
        self.jobs[direction].append(job)
        return job.end

    def _copy(self, direction: str, view: torch.Tensor, family: int, task: CopyTask) -> None:
        stage = self.staging[direction]
        row = view[0].numel() * view.element_size()
        per = max(1, stage.numel() // row)
        assert row <= stage.numel(), "a storage row exceeds the staging buffer"
        n = task.index.numel()
        for lo in range(0, n, per):
            k = min(per, n - lo)
            idx = task.index[lo : lo + k]
            flat = stage[: k * row]
            buf = flat.view(view.dtype).view(k, *view.shape[1:])
            if direction == "d2h":
                torch.index_select(view, 0, idx, out=buf)
            at = 0
            for host in task.span.copy.view(family, task.span.start + lo, k):
                part = flat[at : at + host.numel()]
                if direction == "d2h":
                    host.copy_(part, non_blocking=self._is_cuda)
                else:
                    part.copy_(host, non_blocking=self._is_cuda)
                at += host.numel()
            if direction == "h2d":
                view.index_copy_(0, idx, buf)

    def poll(self, group=None, residency=None) -> None:
        """Finish completed copies in submission order; never waits. With a TP ``group``,
        only copies every rank has completed finish, so all ranks publish the same data."""
        ready = []
        for queue in self.jobs.values():
            n = 0
            while n < len(queue) and queue[n].end.query():
                n += 1
            ready.append(n)
        # Host allocation must see identical free ranges on every rank. Logical KV
        # pages retire their last references in the same vote as transfer completions.
        if residency is not None:
            ready.append(residency.ready_count())
        if group is not None:
            counts = torch.tensor(ready, dtype=torch.int64)
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.MIN, group=group)
            ready = counts.tolist()
        if residency is not None:
            residency.retire(ready.pop())
        for (direction, queue), n in zip(self.jobs.items(), ready):
            for _ in range(n):
                job = queue.popleft()
                self.stats[f"{direction}_bytes"] += job.nbytes
                self.stats[f"{direction}_batches"] += 1
                self.stats[f"{direction}_time_ms"] += job.start.elapsed_time(job.end)
                for name, n in job.bytes_by_comp.items():
                    per = self.comp_bytes.setdefault(name, {"h2d": 0, "d2h": 0})
                    per[direction] += n
                job.done()

    def drain(self, group=None) -> None:
        """Maintenance only: wait for this module's own copies, then finish them."""
        for stream in self.streams.values():
            stream.synchronize()
        self.poll(group)


def _merge_adjacent(tasks: List[CopyTask]) -> List[CopyTask]:
    """One task per run of consecutive units of one host copy (the pieces of a split node, in
    whatever order they were listed), so a fragmented path costs one copy per layer instead of
    one per piece and layer. Destinations are disjoint, so task order does not matter."""
    group: dict = {}
    for t in tasks:
        group.setdefault((t.comp, t.span.copy), len(group))
    out, runs = [], []
    for t in sorted(tasks, key=lambda t: (group[t.comp, t.span.copy], t.span.start)):
        p = out[-1] if out else None
        if (p is not None and p.comp is t.comp and p.span.copy is t.span.copy
                and p.span.start + p.span.count == t.span.start):
            out[-1] = CopyTask(t.comp, p.index, HostSpan(p.span.copy, p.span.start,
                                                         p.span.count + t.span.count))
            runs[-1].append(t.index)
        else:
            out.append(t)
            runs.append([t.index])
    return [CopyTask(t.comp, torch.cat(r) if len(r) > 1 else t.index, t.span)
            for t, r in zip(out, runs)]


def units_of(values: torch.Tensor, per_unit: int) -> torch.Tensor:
    """Unit index of each ``per_unit``-token unit of page-aligned ``values`` (GPU, int64)."""
    return torch.div(values[::per_unit].to(torch.int64), per_unit, rounding_mode="floor")


__all__ = ["Component", "CopyTask", "HostCopy", "HostSpan", "HostStore", "PrefixTransfer",
           "units_of"]
