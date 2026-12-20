"""Host-backed page payloads; logical pages and their index remain in the shared runtime."""
from __future__ import annotations

import numpy as np
import torch

from bigrabbit.kernel.pinned import alloc_pinned_tensor, device_ptr
from .prefix_store import Component, CopyTask, HostSeries, HostSpan
from .runtime_pool import Units, _Release, slot_rows, upload

HOST_PLACEMENTS = ("tiered", "overflow")
KV_PLACEMENTS = ("auto", "gpu", *HOST_PLACEMENTS)


class HostKV:
    """Own live pages' host references and track which payloads still occupy device memory."""

    def __init__(self, pool, runtime, banks, *, concurrent=True):
        self.concurrent = concurrent
        self.pool = pool
        self.backups: dict[int, HostSpan] = {}
        self.pending = []
        self._reads = torch.zeros(8, dtype=torch.int64, device=runtime.device)
        self.read_bytes = self._reads[:1]
        self.decode_reads, self.draft_reads = self._reads[1:3], self._reads[3:5]
        self.prefill_reads = self._reads[5:]
        self._read_host = alloc_pinned_tensor(self._reads.numel(), dtype=torch.int64)
        self._read_stream = torch.cuda.Stream(device=runtime.device)
        self._read_event = torch.cuda.Event()
        self._read_pending = False
        self._last_reads = [0] * self._reads.numel()
        self.rebuild(runtime, banks)

    def rebuild(self, runtime, banks) -> None:
        self._read_stream.synchronize()
        for span in self.backups.values():
            span.copy.release()
        self.drain()
        self.backups = {}
        self.runtime = runtime
        self.payload = Units(banks)
        self.payload.pin([0])
        self.gpu = {0}
        self.host_pages = 0
        self.promoted: set[int] = set()
        self.promoted_bytes = 0
        self.immutable = set()
        self.restoring = set()  # pages a restore still copies into
        self.families = len(self.pool.payload_views())
        self.addresses, bank = slot_rows(runtime, "kv_host_addresses",
            (self.families + 1, self.pool.payload_views()[0].shape[0]), torch.int64)
        self.banks = [bank]
        pages = self.addresses.shape[1]
        self.on_gpu = np.zeros(pages, dtype=bool)
        self.on_gpu[0] = True

    @property
    def page_bytes(self) -> int:
        """K/V payload and scale bytes of one page, on either side."""
        return sum(length for *_, length in self.payload.banks)

    @property
    def gpu_flags(self):
        return self.addresses[-1]

    def initialize_dummy(self) -> None:
        self.gpu_flags[0] = 1

    def allocated(self, ids, writable) -> None:
        self.gpu.update(int(p) for p in writable)
        self.on_gpu[np.asarray(ids, dtype=np.int64)] = False
        self.on_gpu[np.asarray(writable, dtype=np.int64)] = True
        idx = upload(torch.as_tensor(np.asarray(ids), dtype=torch.int64), self.runtime.device)
        self.gpu_flags.index_fill_(0, idx, 0)
        if len(writable):
            idx = upload(torch.as_tensor(np.asarray(writable), dtype=torch.int64), self.runtime.device)
            self.gpu_flags.index_fill_(0, idx, 1)

    def missing_pages(self, pages) -> list[int]:
        return list(dict.fromkeys(p for p in map(int, pages) if p not in self.backups))

    def backup(self, comp, indices, allocate):
        """A private/prefix snapshot references the same host pages as active attention."""
        pages = [int(p) for p in indices]
        missing = self.missing_pages(pages)
        if missing:
            copy = allocate(len(missing))
            if copy is None:
                return None
            self._bind(missing, [HostSpan(copy, i, 1) for i in range(len(missing))])
            copy.release()
        parts = []
        for page in pages:
            span = self.backups[page]
            if parts and parts[-1].copy is span.copy and parts[-1].start + parts[-1].count == span.start:
                prev = parts.pop()
                parts.append(HostSpan(prev.copy, prev.start, prev.count + 1))
            else:
                parts.append(span)
        return HostSeries(comp, parts)

    def _bind(self, pages, spans) -> None:
        if not pages:
            return
        addresses = []
        for page, span in zip(pages, spans, strict=True):
            previous = self.backups.get(page)
            if previous is not None:
                previous.copy.release()
            elif page not in self.gpu:
                self.host_pages += 1
            span.copy.refs += 1
            self.backups[page] = span
            base = device_ptr(span.copy.store.buf)
            addresses.append([base + off for off in span.copy.row_offsets(span.start)])
        idx = upload(torch.tensor(pages, dtype=torch.int64), self.runtime.device)
        values = upload(torch.tensor(addresses, dtype=torch.int64).T.contiguous(), self.runtime.device)
        self.addresses[:self.families].index_copy_(1, idx, values)

    def restore(self, task: CopyTask) -> list[CopyTask]:
        """Install host history at new logical pages; copy only writable tails back to GPU."""
        pages = [int(p) for p in task.index]
        spans = [HostSpan(task.span.copy, task.span.start + i, 1) for i in range(len(pages))]
        self._bind(pages, spans)
        out = []
        for i, page in enumerate(pages):
            if page in self.gpu:
                out.append(CopyTask(task.comp, task.index[i:i + 1], spans[i]))
                self.restoring.add(page)
            else:
                self.immutable.add(page)
        return out

    def promotion_pages(self, pages) -> list[int] | None:
        """Distinct missing pages, or None if their host copies are unavailable."""
        if not self.host_pages:
            return []
        missing = pages[~self.on_gpu[pages]]
        ids = list(dict.fromkeys(missing.tolist()))
        if any(p not in self.backups or not self.backups[p].copy.queued for p in ids):
            return None
        return ids

    def promote(self, pages: list[int], transfer) -> None:
        """Publish the acquired pages together, keeping their immutable host backups.
        An empty rank still submits a job so every rank retires the same round."""
        copies = {self.backups[p].copy for p in pages}
        stream = transfer.streams["h2d"]
        for copy in copies:
            copy.refs += 1
            if not copy.ready:
                stream.wait_event(copy.event)
        component = Component("paged_kv", "paged", self.pool.payload_views)
        tasks = [CopyTask(component, torch.tensor([p], dtype=torch.int64),
                          self.backups[p]) for p in pages]
        event = transfer.submit("h2d", tasks, lambda: [c.release() for c in copies])
        current = torch.cuda.current_stream(self.runtime.device)
        current.wait_event(event)
        self.runtime.stream.wait_event(event)
        idx = upload(torch.tensor(pages, dtype=torch.int64), self.runtime.device)
        self.gpu_flags.index_fill_(0, idx, 1)
        self.runtime.stream.wait_stream(current)
        self.gpu.update(pages)
        self.on_gpu[pages] = True
        self.host_pages -= len(pages)
        self.promoted.update(pages)
        self.promoted_bytes += len(pages) * self.page_bytes

    def release(self, ids) -> None:
        pages = [int(p) for p in ids]
        copying = {self.backups[p].copy for p in pages if p in self.backups
                   and self.backups[p].copy.queued and not self.backups[p].copy.ready}
        for copy in copying:
            # A returned page id can be reused without unmapping its block. Order those
            # future writes after the backup, as well as protecting physical reclamation.
            self.runtime.stream.wait_event(copy.event)
            torch.cuda.current_stream(self.runtime.device).wait_event(copy.event)
        resident = [p for p in pages if p in self.gpu]
        self.host_pages -= sum(p in self.backups and p not in self.gpu for p in pages)
        if resident:
            self.payload.release(resident)
        self.gpu.difference_update(pages)
        self.promoted.difference_update(pages)
        self.on_gpu[pages] = False
        self.immutable.difference_update(pages)
        self.restoring.difference_update(pages)
        copies = [self.backups.pop(p).copy for p in pages if p in self.backups]
        if copies:
            # The address table may still be read by a previously launched gather.
            event = _Release([self.runtime.stream, torch.cuda.current_stream(self.runtime.device)])
            self.pending.append((event, copies))

    def finish_restore(self, indices) -> None:
        # A restored writable tail is about to change; its old host prefix is not a backup
        # of the completed page it will eventually become. A complete page keeps its backup.
        for page in indices.cpu().tolist():
            self.restoring.discard(page)
            if page not in self.immutable:
                self.backups.pop(page).copy.release()

    def evict_completed(self, indices: list[int] | None = None) -> bool:
        """A full host store leaves unbacked pages resident alongside writable tails."""
        if indices is None:
            indices = list(self.gpu.intersection(self.immutable))
        pages = [p for p in indices if p in self.gpu and p not in self.restoring
                 and p in self.backups and self.backups[p].copy.queued]
        if not pages:
            return False
        current = torch.cuda.current_stream(self.runtime.device)
        for copy in {self.backups[p].copy for p in pages}:
            if not copy.ready:
                current.wait_event(copy.event)
        self._evict(pages)
        return True

    def evict_one(self, cold, alone):
        """With exclusive host reads, spill cold pages before the lone reader's pages."""
        for inactive in (True, False) if alone else (True,):
            for page in self.backups:
                if (page in self.gpu and (page in cold) == inactive and page in self.immutable
                        and self.evict_completed([page])):
                    return True
        return False

    def _evict(self, pages):
        # A launched gather and its attention must observe the same residency.
        current = torch.cuda.current_stream(self.runtime.device)
        current.wait_stream(self.runtime.stream)
        self.payload.release(pages)
        self.gpu.difference_update(pages)
        self.promoted.difference_update(pages)
        self.on_gpu[pages] = False
        self.host_pages += len(pages)
        idx = upload(torch.tensor(pages, dtype=torch.int64), self.runtime.device)
        self.gpu_flags.index_fill_(0, idx, 0)
        self.runtime.stream.wait_stream(current)

    def discard_unqueued(self) -> None:
        for page in list(self.backups):
            if not self.backups[page].copy.queued:
                self.backups.pop(page).copy.release()
                self.immutable.discard(page)

    def ready_count(self) -> int:
        for count, (event, _) in enumerate(self.pending):
            if not event.query():
                return count
        return len(self.pending)

    def retire(self, count: int) -> None:
        for _, copies in self.pending[:count]:
            for copy in copies:
                copy.release()
        del self.pending[:count]

    def drain(self) -> None:
        for event, _ in self.pending:
            event.synchronize()
        self.retire(len(self.pending))

    def finish_reads(self) -> None:
        # There may be no next status sample to publish the last attention step.
        with torch.cuda.stream(self.runtime.stream):
            self._last_reads = self._reads.tolist()
        self._read_pending = False

    def status(self) -> dict:
        if self._read_pending and self._read_event.query():
            self._last_reads = self._read_host.tolist()
            self._read_pending = False
        if not self._read_pending:
            # Observe on a side stream without making the scheduler wait for attention.
            self._read_stream.wait_stream(self.runtime.stream)
            with torch.cuda.stream(self._read_stream):
                self._read_host.copy_(self._reads, non_blocking=True)
                self._read_event.record()
            self._read_pending = True
        return dict(kv_gpu_payload_pages=len(self.gpu) - 1, kv_host_payload_pages=self.host_pages,
                    kv_host_payload_bytes=self.host_pages * self.page_bytes,
                    kv_host_read_bytes=self._last_reads[0],
                    kv_decode_requested_bytes=self._last_reads[1], kv_decode_read_bytes=self._last_reads[2],
                    kv_draft_requested_bytes=self._last_reads[3], kv_draft_read_bytes=self._last_reads[4],
                    kv_prefill_requested_bytes=self._last_reads[5], kv_prefill_read_bytes=self._last_reads[6],
                    kv_prefill_row_bytes=self._last_reads[7],
                    kv_gpu_promoted_pages=len(self.promoted), kv_promoted_bytes=self.promoted_bytes)
