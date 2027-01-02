"""Allocate request memory and coordinate prefix and suspended-state transfers."""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from functools import wraps
from typing import TYPE_CHECKING, Iterable, List, Tuple

import numpy as np
import torch

from bigrabbit.core import Batch, Ledger, Req
from bigrabbit.kvcache import window as swa
from bigrabbit.kvcache.disk_store import DiskStore, build_cache_fingerprint
from bigrabbit.kvcache.host_budget import default_prefix_cache_disk_dir
from bigrabbit.kvcache.prefix_policy import ANCHOR, INPUT, OUTPUT, POLICIES
from bigrabbit.kvcache.prefix_store import CopyTask, aligned, units_of
from bigrabbit.kvcache.radix_cache import CacheHandle, RadixCache, TreeNode
from bigrabbit.kvcache.runtime_pool import Claim, Units, upload
from bigrabbit.utils import align_ceil, align_down, div_ceil, init_logger

from .host_tier import HostTier, build_components

logger = init_logger(__name__)

if TYPE_CHECKING:
    from .admission import PendingReq

# A few contiguous row writes are cheaper than allocating and uploading two index
# vectors. Above this point, one batched advanced-index write avoids excessive launches.
_MAX_DIRECT_PAGE_TABLE_COPY_SEGMENTS = 8


def _fatal_backup_oom(backup):
    """A backup can already hold prefix locks or host pages without a completion event."""
    @wraps(backup)
    def submit(*args, **kwargs):
        try:
            return backup(*args, **kwargs)
        except torch.OutOfMemoryError as exc:
            raise RuntimeError("allocation failed during host cache backup") from exc

    return submit


@dataclass
class _DecodePageReservation:
    table_idx: int
    cached_len: int
    device_len: int
    first_page: int
    last_page: int
    allocated: torch.Tensor


@dataclass(eq=False)
class StateCapture:
    """A recurrent state the request should freeze on its way through ``target``: the forward
    takes the deepest position it can produce at or before it (``pos``) into ``slot``."""

    target: int
    purpose: str
    slot: int | None = None
    pos: int | None = None


class Transfer(Enum):
    """Only a capacity shortage can require another request to give way."""
    READY = auto()
    COPYING = auto()
    WAIT = auto()
    NO_ROOM = auto()


_ALL = lambda tokens: tokens  # bind a window slot to every claimed location


@dataclass
class _RestoreWait:
    since: float
    ready: int
    restored: int
    node: TreeNode | None = None


@dataclass
class PausedState:
    """The tree holds the committed prefix through start. Only its private tail,
    including any unpublished state and window, needs separate storage."""

    node: TreeNode | None
    window: torch.Tensor
    start: int
    copies: list
    saved: bool = False  # private tail only, the shared path can still be in flight


def _prefix_ids(req: Req | PendingReq, length: int) -> torch.Tensor:
    ids = req.input_ids[:length]
    image = getattr(req, "mm_input", None)
    return image.prefix_ids(ids) if image is not None else ids


class CacheManager:
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str,
                 linear_state_pool=None, swa_pool=None, sliding_window_size=None,
                 policy: str = "baseline", host_bytes: int = 0, host_required: bool = True,
                 draft_kv=None,
                 tp_group=None, page_units=None, require_prefix_data=False,
                 disk_bytes: int = 0, disk_dir: str | None = None,
                 disk_min_tokens: int = 1024, disk_required: bool = False,
                 model_fingerprint: dict | None = None, tp_rank: int = 0,
                 host_buf: torch.Tensor | None = None):
        device = page_table.device
        self.require_prefix_data = require_prefix_data
        # Page 0 is the runtime's dummy. The host chooses the lowest free IDs before
        # launching kernels, so the tree and a mirror of the table stay on the CPU.
        self.page_units = page_units
        self.index_device = torch.device("cpu") if page_units is not None else device
        self.page_size = page_size
        self._reset_pages(num_pages, page_table)
        self.linear_state_pool = linear_state_pool
        kv_pool = swa_pool
        self.residency = getattr(kv_pool, "residency", None)
        self.concurrent_host = self.residency is not None and self.residency.concurrent
        self._protect_history = bool(getattr(self.residency, "soft_pages", 0))
        self._yield_on_join = self.concurrent_host and not self._protect_history
        self.exclusive_host = self.residency is not None and not self.residency.concurrent
        self.host_reader = False
        if draft_kv is not None and draft_kv.swa_paged:
            swa_pool, sliding_window_size = draft_kv, draft_kv.window
            self.draft_block = draft_kv.layout.config.speculative_num_steps + 1
            self.anchor_windows = getattr(draft_kv.layout.config, "special_token_ckpt", False)
        elif draft_kv is not None and draft_kv.window:
            # The drafter reads the target's window slots: keep the longer window of the two.
            sliding_window_size = max(sliding_window_size, draft_kv.window)
        self.swa_pool = swa_pool
        self.sliding_window_size = sliding_window_size
        # swa_paged: the pool keeps window KV behind a full->window mapping with its own slots,
        # with or without prefix reuse; it gates the window slot lifecycle.
        self.swa_paged = swa_pool is not None and getattr(swa_pool, "swa_paged", False)
        # Shared runtime: the near-term room admissions keep for each resident -- a page of its
        # tokens, or as many as one physical block of its storage holds when that is more. A
        # window unit holds one page, as the host tier counts window copies.
        self.growth_tokens = page_size
        if page_units is not None:
            per_page = (_unit_bytes(page_units)
                        + (self.residency.page_bytes if self.residency is not None else 0)
                        + (_unit_bytes(swa_pool.slot_units) if self.swa_paged else 0))
            self.growth_tokens = max(page_size,
                                     page_units.blocks.granularity * page_size // per_page)
        # Output lengths of the last finished requests: admissions expect each request to
        # write about their mean past its prompt.
        self.outputs: deque[int] = deque(maxlen=32)
        if swa_pool is not None:
            self.prefill_chunk_budget = getattr(swa_pool, "prefill_chunk_budget", None)
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.reuse = type != "naive"
        # The prefix tree carries each component the pools hold: recurrent states when a state
        # pool exists, windows when the pool pages its window KV.
        self.state_cache = self.reuse and linear_state_pool is not None
        # Live GDN states come from the pool (not the table row) with a tree or a shared runtime.
        self.private_states = linear_state_pool is not None and (
            self.state_cache or page_units is not None)
        self.window_cache = self.reuse and self.swa_paged
        if self.state_cache:
            linear_state_pool.check_page_size(page_size)
        self.policy_name = policy
        self.policy = POLICIES[policy]()
        self.stats = dict.fromkeys((
            "checkpoint_created", "checkpoint_deduplicated", "checkpoint_pruned",
            "checkpoint_evicted", "gpu_checkpoint_peak", "host_checkpoint_peak",
            "gpu_reused_tokens", "host_reused_tokens", "host_evicted_bytes",
            "disk_reused_tokens", "disk_evicted_bytes",
            "recomputed_tokens", "capture_skipped"), 0)
        if host_bytes and not self.reuse and page_units is None:
            if host_required:
                raise ValueError("--prefix-cache-host-gib needs prefix reuse (--cache-type radix)")
            host_bytes = 0
        if disk_bytes and not self.reuse and page_units is None:
            if disk_required:
                raise ValueError("--prefix-cache-disk-gib needs prefix reuse (--cache-type radix)")
            disk_bytes = 0
        # A shared runtime also keeps paused requests on the host, with or without a tree.
        layout = dict(
            window=self.window_cache or (page_units is not None and self.swa_paged),
            state=self.state_cache or (page_units is not None and linear_state_pool is not None))
        try:
            self.components = build_components(
                kv_pool, linear_state_pool, draft_kv, window_pool=swa_pool, **layout,
                required=bool(host_bytes))
        except ValueError:
            if host_required:
                raise
            host_bytes = 0  # the automatic budget: this cache layout cannot move its data out
            self.components = build_components(
                kv_pool, linear_state_pool, draft_kv, window_pool=swa_pool, **layout,
                required=False)
        self.tp_group = tp_group  # CPU group when TP > 1: ranks agree on finished copies
        limit = align_ceil(sliding_window_size, page_size) if self.components["window"] else 0
        self.host = (HostTier(device, host_bytes, self.components, limit, tp_group, host_buf=host_buf)
                     if host_bytes else None)
        if disk_bytes and self.host is None:
            if disk_required:
                raise ValueError("--prefix-cache-disk-gib requires a nonzero host cache budget (--prefix-cache-host-gib)")
            disk_bytes = 0
        self._restore_wait: dict[int, _RestoreWait] = {}
        self._recomputing: dict[int, TreeNode] = {}
        self._backups_due = 0
        self.tree = self._make_tree()
        self._host_reuse: dict[int, int] = {}  # uid -> tokens its admission got from the host
        self._disk_wait: dict[int, int] = {}  # uid -> tokens staged from disk while restoring
        self._disk_reuse: dict[int, int] = {}  # uid -> tokens its admission got from disk
        self.disk: DiskStore | None = None
        if disk_bytes > 0:
            fingerprint = build_cache_fingerprint(
                self.components,
                self.page_size,
                sliding_window_size=self.sliding_window_size if self.window_cache else None,
                has_state=self.state_cache,
                model_fingerprint=model_fingerprint,
                tp_size=tp_group.size() if tp_group is not None else 1,
                tp_rank=tp_rank,
            )
            self.disk = DiskStore(
                disk_dir or default_prefix_cache_disk_dir(),
                disk_bytes,
                fingerprint,
                rank=tp_rank,
                min_tokens=disk_min_tokens,
            )
            if self.tree is not None:
                self.disk.load_into_tree(
                    self.tree,
                    self.components,
                    self.page_size,
                    tp_group=self.tp_group,
                    evict_cb=self._evict_disk,
                )
                self.stats["disk_evicted_bytes"] = self.disk.stats["disk_evicted_bytes"]
        self.empty = torch.empty(0, dtype=torch.int32, device=self.index_device)
        self._deferred_pages: list[torch.Tensor] | None = None
        self._deferred_windows: list[torch.Tensor] | None = None
        self._decode_page_reservations: dict[Req, _DecodePageReservation] = {}
        self.speculative_slots: list[int] | None = None  # shared runtime: claimed for one round
        self.speculative_ends: dict[int, int] = {}
        # An expert cache, or feed-forward weights, on the runtime's blocks: idle blocks are lent to
        # it on request events, as expert slots or whole layers, and recalled, before anything else
        # is given up, when claims need them.
        self.experts = None
        self.prefill_arena = None
        self._prefill_storage = {}
        self.lend_due = True
        self.backing_up = False  # a claim waits for copies that let cached data leave the GPU
        # Shared runtime: requests paused under memory pressure, kept on the host or recomputed.
        self.suspended: dict[Req, PausedState] = {}  # host copies held by paused requests
        self._leases: dict[int, list[int]] = {}  # parked uid -> [offset, bytes] still held for it
        self._residents: dict[int, Req] = {}  # current row owner per uid, including parked prompts
        self.runtime_stats = dict(expert_loans=0, expert_recalls=0, claim_ms=0.0,
                                  evicted_unbacked_tokens=0, evicted_unbacked_states=0)
        if self.residency is not None:
            self.runtime_stats.update(prefetch_layers=0, prefetch_bytes=0, prefill_double_buffer=0,
                                      prefill_single_buffer=0, prefill_sparse_fallback=0)
        self.last_runtime: dict | None = None  # the runtime part of the latest status()

    # ----- capability hooks (defaults; plugged-in pools may narrow them) -----
    supports_runtime_rebuild = True
    prefill_chunk_budget = None  # generic shared page pool: no per-model prefill chunk cap
    draft_block = 0  # tokens one draft round adds when the window pool is the drafter's
    anchor_windows = False  # a retained tool-call anchor may hold one more window

    @property
    def readout_chunk_budget(self) -> int:
        return self.page_units.blocks.limits["readout_tile_tokens"]

    def _make_tree(self) -> RadixCache | None:
        if not self.reuse:
            return None
        if self.device.type == "cuda":
            from bigrabbit.kernel.radix import load_radix_module

            load_radix_module()
        tree = RadixCache(
            self.index_device, self.page_size, self.policy, self.stats,
            window=self.sliding_window_size if self.window_cache else None,
            has_state=self.state_cache,
        )
        # On a shared runtime with a host tier, cached KV leaves the GPU only once copied out.
        tree.backed_eviction = self.page_units is not None and self.host is not None
        return tree

    def page_usage(self) -> tuple[int, int]:
        """(used_pages, total_pages): allocated, non-evictable pages over the pool total
        (active requests + protected prefix; evictable prefix-cache pages are excluded)."""
        if self.page_units is not None:  # page ids are address space; memory is in the runtime
            return 0, 0
        total = self.num_pages
        return total - len(self.free_slots) - self._evictable("kv") // self.page_size, total

    def _evictable(self, kind: str) -> int:
        return self.tree.evictable[kind] if self.tree is not None else 0

    def _publishes_prefix(self, req: PendingReq | Req) -> bool:
        # Readouts can borrow a generated prefix but must not move the next readout's boundary.
        return self.tree is not None and not req.sampling_params.prefill_only

    def match_req(self, req: PendingReq) -> CacheHandle:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        if self.tree is None:
            return CacheHandle(0, None, self.empty)
        keys = _prefix_ids(req, input_len - 1)

        def match(length):
            return self.tree.match(keys[:length], req.cache_group, reuse=True,
                                   require_data=self.require_prefix_data)

        handle = match(len(keys))
        image = getattr(req, "mm_input", None)
        if image is not None and image.attention_spans:
            # A shorter match can expose an older image boundary. Keep a complete host
            # restore target even when the GPU-ready fallback must move further back.
            while (safe := image.chunk_end(handle.restore_len, self.page_size)) < handle.restore_len:
                handle = match(safe)
            restore, restore_len = handle.restore, handle.restore_len
            while (safe := image.chunk_end(handle.cached_len, self.page_size)) < handle.cached_len:
                handle = match(safe)
            if restore is not None:
                handle.restore, handle.restore_len = restore, restore_len
        return handle

    @property
    def copies_inflight(self) -> bool:
        """Transfers or outstanding GPU reads still hold host storage."""
        return self.host is not None and (self.host.transfer.pending or
                                         self.residency is not None and bool(self.residency.pending))

    def outgrows(self, tokens: int) -> bool:
        """Whether KV of ``tokens`` positions needs more pages than the runtime has: a request
        holding it never fits, even alone (with tiered KV its history may live on the host)."""
        return self.residency is None and div_ceil(tokens, self.page_size) > self.num_pages

    @property
    def copies_due(self) -> bool:
        """Host copies running, or queued or held back for the copy budget this pass
        (``backing_up``): the memory they free comes back without anyone giving way."""
        return self.backing_up or self.copies_inflight

    @property
    def host_work(self) -> bool:
        """Only transfers, idle prefixes and weights that may fit again need another scheduling
        pass. Retired page references drain at idle without triggering an expert refill."""
        if self.lend_due and self.experts is not None and self.experts.lend_at_idle:
            return True
        if self.host is None:
            return False
        if self.host.transfer.pending:
            return True
        if self.disk is not None and (self.disk.has_pending_reads or self.disk.has_pending_writes):
            return True
        tree = self.tree
        return tree is not None and (tree.idle_pending or
                                     (not self._protect_history and tree.backed_eviction and bool(tree.unbacked_cold())))

    @property
    def available_size(self) -> int:
        # A shared runtime counts free page ids; whether memory backs them is settled when
        # pages are taken (``take``), which evicts or fails as a whole.
        return self._evictable("kv") + len(self.free_slots) * self.page_size

    @property
    def mamba_available_size(self) -> int:
        """Free state slots + unlocked tree states."""
        return self.linear_state_pool.num_free_slots + self._evictable("state")

    @property
    def swa_available_size(self) -> int:
        """Free window slots + unlocked live tree window tokens."""
        return self.swa_pool.swa_available_size() + self._evictable("window")

    @property
    def swa_capacity(self) -> int:
        page_size, pages = self.swa_pool.window_pages()
        return page_size * pages

    def _owned_window(self) -> int:
        """Window slots (tokens) requests hold apart from the tree."""
        tree = (self.tree.protected["window"] + self.tree.evictable["window"]
                if self.window_cache else 0)
        return self.swa_capacity - self.swa_pool.swa_available_size() - tree

    def decode_swa_reservation(self, reqs: Iterable[Req]) -> int:
        """SWA token slots needed by these requests' pending query rows this forward."""
        if not self.swa_paged:
            return 0
        ps = self.page_size
        total = 0
        reservations = getattr(self, "_decode_page_reservations", {})
        for req in reqs:
            first_page = div_ceil(req.cached_len, ps)
            last_page = div_ceil(req.device_len, ps)
            reservation = reservations.get(req) if reservations else None
            if self._reservation_matches(
                req, reservation, first_page=first_page, last_page=last_page
            ):
                continue
            total += (last_page - first_page) * ps
        return total

    def wave_window_growth(self, reqs: Iterable[Req]) -> int:
        """Window slots decoding requests may take before their next release while a layered
        wave runs without new admissions: the rest of a window not filled yet, then one release
        interval and one draft round (plus the retained window before an anchor drops), never
        more than each can still generate. Drafter pool only (it is sized per running request);
        a reused prefix holds at most one window."""
        if not self.draft_block:
            return 0
        window = self.sliding_window_size
        steady = swa.SWA_EVICTION_INTERVAL + self.draft_block + 2 * self.page_size
        if self.anchor_windows:
            steady += window + swa.SWA_RETAIN_GAP
        return sum(
            min(req.max_device_len - req.device_len + self.draft_block,
                window - min(req.device_len - req.swa_evicted_seqlen, window) + steady)
            for req in reqs)

    def decode_reserved_tokens_for(self, reqs: Iterable[Req]) -> int:
        """Full-token capacity already held for these runnable decode requests."""
        return sum(
            reservation.allocated.numel()
            for req in reqs
            if (reservation := self._decode_page_reservations.get(req)) is not None
        )

    def ensure_swa_slots(self, n: int) -> None:
        """Free window slots until >= ``n`` are available by evicting LRU tree windows."""
        while self.swa_pool.swa_available_size() < n:
            ev = self.tree.evict_window(n - self.swa_pool.swa_available_size())
            if ev.window.numel() == 0:
                break
            self._release(ev)

    def ensure_mamba_slots(self, n: int) -> None:
        """Free state slots until >= ``n`` are available by evicting LRU tree states."""
        while self.linear_state_pool.num_free_slots < n:
            ev = self.tree.evict_states(n - self.linear_state_pool.num_free_slots)
            if not ev.states:
                break
            self._release(ev)

    def _release(self, ev) -> None:
        """Return what the tree gave up to its pools."""
        try:
            self._free_swa(ev.window)
            self._free(ev.kv)
            if ev.states:
                self.linear_state_pool.free(ev.states)
        except torch.OutOfMemoryError as exc:
            raise RuntimeError("allocation failed while releasing evicted prefix data") from exc

    def plan_captures(self, req: PendingReq, handle: CacheHandle, *,
                      start: int | None = None) -> List[StateCapture]:
        """The states a freshly admitted request should freeze during its prefill."""
        if not self.state_cache or not self._publishes_prefix(req):
            return []
        start = handle.cached_len if start is None else start
        targets = self.policy.checkpoint_positions(req.prompt_len, start, handle.matched_len)
        return [StateCapture(target, purpose) for target, purpose in targets]

    def status(self) -> dict:
        """The public ``prefix_cache`` status object (host-side counters only, no sync)."""
        states = self.tree.state_count if self.tree is not None else 0
        active = self._own_states() if self.state_cache else 0
        out = {"enabled": False, "policy": self.policy_name, "gpu_checkpoint_count": states,
               "active_state_count": active, "host_budget_bytes": 0,
               "host_allocated_bytes": 0, "host_used_bytes": 0, "host_inflight_bytes": 0,
               "transfer_device_bytes": 0, "host_checkpoint_count": 0, "restore_wait_ms": 0.0,
               "h2d_bytes": 0, "d2h_bytes": 0, "h2d_batches": 0, "d2h_batches": 0,
               "h2d_time_ms": 0.0, "d2h_time_ms": 0.0,
               "disk_enabled": False, "disk_dir": None, "disk_budget_bytes": 0,
               "disk_used_bytes": 0, "disk_inflight_bytes": 0, "disk_checkpoint_count": 0,
               "disk_written_bytes": 0, "disk_read_bytes": 0, "disk_hits": 0,
               "disk_rejected_files": 0, **self.stats}
        if self.host is not None:
            out.update(self.host.status())
            if self.tree is not None:
                out["host_checkpoint_count"] = self.tree.host_states
        if self.disk is not None:
            out.update(self.disk.status())
            out["disk_evicted_bytes"] = max(
                out.get("disk_evicted_bytes", 0), self.disk.stats["disk_evicted_bytes"]
            )
            if self.tree is not None:
                out["disk_checkpoint_count"] = self.tree.disk_states
        if self.page_units is not None:
            cold_pages = self._tree_pages(unlocked=True) if self.residency is not None else None
            out["runtime"] = dict(self.page_units.blocks.status(), **self.runtime_stats,
                                  evictable_bytes=self._evictable_bytes(cold_pages))
            if self.experts is not None:
                out["runtime"].update(
                    self.experts.loan_status(),
                    prefill_borrowed_bytes=self.prefill_arena.borrowed if self.prefill_arena else 0,
                    prefill_borrowed_peak_bytes=self.prefill_arena.peak if self.prefill_arena else 0)
            if self.residency is not None:
                reading = self.host_reader
                if self.concurrent_host:
                    reading = any(not self.history_on_gpu(req) for uid, req in self._residents.items()
                                  if uid not in self._leases and req not in self.suspended)
                out["runtime"].update(self.residency.status(), kv_host_reader=reading)
            if self.host is not None:
                out["runtime"].update(self._host_split(cold_pages))
            self.last_runtime = out["runtime"]
        if self.swa_paged:
            # Physical slots: free, held by the tree (locked by request handles or window
            # copies, else evictable), and the rest owned by running requests. Copies in
            # flight are a share of the locked and request slots, not extra ones.
            slots, free = self.swa_capacity, self.swa_pool.swa_available_size()
            locked, unlocked = ((self.tree.protected["window"], self.tree.evictable["window"])
                                if self.window_cache else (0, 0))
            out["window_slots"] = dict(
                total=slots, free=free, tree_locked=locked, tree_evictable=unlocked,
                request_owned=self._owned_window(),
                copy_inflight=self.host.window_inflight if self.host is not None else 0)
        comps = self.components
        held = (self.page_units.blocks.held_bytes if self.page_units is not None
                else lambda views: sum(_storage_bytes(v) for v in views))
        out["components"] = [
            {"name": c.name, "storage_kind": c.storage_kind,
             "device_allocated_bytes": held(c.views()),
             **(self.host.component_status(c) if self.host is not None else
                {"host_used_bytes": 0, "h2d_bytes": 0, "d2h_bytes": 0})}
            for c in (*comps["paged"], comps["window"], comps["state"]) if c is not None]
        return out

    def start_restore(self, req: PendingReq, handle: CacheHandle, growth: int | None, table) -> Transfer:
        """Leave room for the same row and checkpoints as admission. Once restored,
        the request locks the prefix and cannot evict it to finish its first claim."""
        if self.host is None or (handle.restore is None and not self.exclusive_host):
            return Transfer.READY
        uid = req.uid
        start = handle.restore_len if handle.restore is not None else handle.cached_len
        captures = self.plan_captures(req, handle, start=start)
        states = int(self.private_states) + len(self.landing(captures, start, req.input_len, start))
        if handle.restore is not None:
            result = self._restore_prefix(uid, handle.restore, growth, states, table)
        else:
            pages = units_of(handle.get_matched_indices(), self.page_size).numpy()
            self.lock(handle)
            try:
                ready = self._promote_history(pages, (growth or 0) + 1, states, table)
            finally:
                self.unlock(handle)
            result = Transfer.READY if ready or growth is None else Transfer.NO_ROOM
        if result is not Transfer.READY:
            wait = self._restore_wait.get(uid)
            if wait is None:
                wait = _RestoreWait(time.monotonic(), handle.cached_len, handle.restore_len)
                self._restore_wait[uid] = wait
            # A restore can finish between the capacity check and admission. Keep
            # its idle-offload hold while the reader waits for its next turn.
            target = handle.restore or handle.node
            if wait.node is not target:
                if wait.node is not None:
                    self.tree.wait(wait.node, -1)
                wait.node = target
                self.tree.wait(target, 1)
        return result

    def _start_disk_restore(self, uid: int, node: TreeNode) -> Transfer:
        plan = self.tree.plan_disk_restore(node)
        if plan is None:
            return Transfer.COPYING
        tokens = sum(n.length for n, _, _ in plan.kv)
        win_tokens = sum(n.length for n, _, _ in plan.window)
        if (tokens > self.available_size
                or (plan.window and win_tokens > self.swa_available_size)
                or (plan.state is not None and self.mamba_available_size < 1)):
            self.tree.finish_disk_restore(plan, success=False)
            return Transfer.READY

        comps = self.components
        paged = comps["paged"]
        win_comp = comps.get("window")
        state_comp = comps.get("state")

        need_bytes = (
            sum(units * sum(c.row_bytes()) for _, units, _ in plan.kv for c in paged)
            + (sum(units * sum(win_comp.row_bytes()) for _, units, _ in plan.window)
               if win_comp is not None else 0)
            + (sum(state_comp.row_bytes()) if plan.state is not None and state_comp is not None else 0)
        )
        if need_bytes > self.host.store.budget:
            self.tree.finish_disk_restore(plan, success=False)
            return Transfer.READY

        if self.host.store.budget - self.host.store.used < need_bytes:
            self._make_host_room([need_bytes], 1, reach=2, restore_targets={node})

        alloc_ok = True
        for _, units, _ in plan.kv:
            copies = []
            for c in paged:
                copy = self.host.allocate_raw(c, units)
                if copy is None:
                    self._make_host_room(c.row_bytes(), units, reach=2, restore_targets={node})
                    copy = self.host.allocate_raw(c, units)
                if copy is None:
                    alloc_ok = False
                    break
                copies.append(copy)
            if not alloc_ok:
                for c in copies:
                    c.release()
                break
            plan.host_kv.append(copies)

        if alloc_ok and win_comp is not None:
            for _, units, _ in plan.window:
                copy = self.host.allocate_raw(win_comp, units)
                if copy is None:
                    self._make_host_room(win_comp.row_bytes(), units, reach=2, restore_targets={node})
                    copy = self.host.allocate_raw(win_comp, units)
                if copy is None:
                    alloc_ok = False
                    break
                plan.host_window.append([copy])

        if alloc_ok and plan.state is not None and state_comp is not None:
            copy = self.host.allocate_raw(state_comp, 1)
            if copy is None:
                self._make_host_room(state_comp.row_bytes(), 1, reach=2, restore_targets={node})
                copy = self.host.allocate_raw(state_comp, 1)
            if copy is None:
                alloc_ok = False
            else:
                plan.host_state = [copy]

        if not alloc_ok:
            self.tree.finish_disk_restore(plan, success=False)
            return Transfer.READY

        self._disk_wait[uid] = max(self._disk_wait.get(uid, 0), plan.tokens)
        self.disk.start_read(plan)
        return Transfer.COPYING

    def _restore_prefix(self, uid: int, node: TreeNode, growth: int | None, states: int, table) -> Transfer:
        if node.busy:
            return Transfer.COPYING
        if self.disk is not None:
            disk_kv, disk_win, disk_state = self.tree.disk_missing(node)
            if disk_kv or disk_win or disk_state:
                return self._start_disk_restore(uid, node)
        if (plan := self.tree.plan_restore(node)) is None:
            return Transfer.COPYING
        tokens = sum(n.length for n, _ in plan.kv)
        win_tokens = sum(n.length for n, _ in plan.window)
        if (tokens > self.available_size or plan.window and win_tokens > self.swa_available_size
                or plan.state and self.mamba_available_size < 1):
            self.tree.abandon(plan)
            return Transfer.READY
        if not self.host.credit(plan.window_tokens):
            self.tree.abandon(plan)
            return Transfer.WAIT

        pages = tokens // self.page_size
        if self.page_units is not None:
            window = (lambda t: torch.cat(plan.locations(t)[1])) if plan.window else None
            args = dict(states=int(plan.state), window=window, growth=growth,
                        reclaim_prefix=(uid, plan.handle) if self._protect_history else None)
            payload = 0 if self.concurrent_host else None
            fits = self._admission_room(pages, window, int(plan.state) + states, table, payload,
                                        (growth or 0) + 1, 0)
            got = self.claim(pages, payload_pages=payload, **args) if fits else None
            if got is None and self.exclusive_host and growth is None:
                got = self.claim(pages, payload_pages=0, **args)
            if got is None:
                self.tree.abandon(plan)
                return Transfer.NO_ROOM if growth is not None else Transfer.READY
            locs, slot = got[0], got[1][0] if plan.state else None
            values, windows = plan.locations(locs)
        else:
            locs = self._page_to_token(self._allocate(pages)) if pages else self.empty
            values, windows = plan.locations(locs)
            if windows:
                self.ensure_swa_slots(win_tokens)
                self.swa_pool.alloc_swa(torch.cat(windows))
            slot = self._alloc_state() if plan.state else None
        self.host.complete(units_of(locs, self.page_size))
        units = self._prefix_units(values, windows, slot)
        tasks = [CopyTask(comp, idx, span)
                 for (comp, idx), span in zip(units, plan.host_spans(), strict=True)]
        self.host.submit("h2d", tasks, plan.window_tokens,
                         lambda: self.tree.finish_restore(plan, values, slot))
        return Transfer.COPYING

    def _promote_history(self, pages, growth: int, states: int = 0, table=None) -> bool:
        tier = self.residency
        missing = tier.promotion_pages(pages)
        if self._agree(missing == []):
            return True
        # Capacity estimates depend on local CUDA events. Agree before reclaiming
        # anything, and commit a copy only after all ranks hold their destinations.
        fits = missing is not None and self._room(
            0, None, states, table, 0, growth, 0, extra_payload=missing)
        if not self._agree(fits):
            return False
        plan = [(tier.payload, missing)]
        while deficit := self.page_units.blocks.acquire_or_shortfall(plan):
            if not (self._recall_experts(deficit) or self._evict_any(self.page_size)):
                break
        held = deficit == 0
        if not self._agree(held):
            if held:
                tier.payload.release(missing)
            return False
        tier.promote(missing, self.host.transfer)
        return True

    def promote_history(self, req: Req, growth: int = 0) -> bool:
        """Bring an admitted request's immutable history back before it resumes, if it fits."""
        if self.residency is None:
            return True
        pages = self.rows[req.table_idx, :req.cached_len:self.page_size].numpy() // self.page_size
        return self._promote_history(pages, growth)

    def history_on_gpu(self, req: Req) -> bool:
        """Whether the request's already computed KV can be read without host transfers."""
        if self.residency is None or not self.residency.host_pages:
            return True
        pages = self.rows[req.table_idx, :req.cached_len:self.page_size].numpy() // self.page_size
        return bool(self.residency.on_gpu[pages].all())

    def gpu_history(self, reqs) -> set[int]:
        """Request ids whose history is GPU-backed on every tensor-parallel rank."""
        if not self.exclusive_host:
            return {r.uid for r in reqs}
        reqs = sorted(reqs, key=lambda r: r.uid)
        ready = [self.history_on_gpu(r) for r in reqs]
        if self.tp_group is not None and reqs:
            flags = torch.tensor(ready, dtype=torch.int64)
            torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MIN,
                                         group=self.tp_group)
            ready = flags.tolist()
        return {r.uid for r, ok in zip(reqs, ready) if ok}

    @property
    def headroom(self) -> int:
        """Output tokens a request is expected to write: the recent mean, at least 512."""
        return max(512, sum(self.outputs) // len(self.outputs)) if self.outputs else 512

    def record_output(self, tokens: int) -> None:
        self.outputs.append(tokens)

    def next_pages(self, end: int, left: int, prompt: int) -> int:
        """Pages a request at position ``end``, ``left`` tokens short of its limit, takes next:
        once its prompt is in, the rest of ``headroom`` output tokens; at least its next
        ``growth_tokens``. Admissions keep this room for every request already resident."""
        ps = self.page_size
        expected = prompt + self.headroom - end if end >= prompt else 0
        tokens = min(max(expected, self.growth_tokens), left)
        return div_ceil(end + tokens, ps) - div_ceil(end, ps)

    def _finish_wait(self, uid: int) -> _RestoreWait | None:
        held = self._recomputing.pop(uid, None)
        if held is not None:
            self.unhold(held)
        wait = self._restore_wait.pop(uid, None)
        if wait is not None and wait.node is not None:
            self.tree.wait(wait.node, -1)
        return wait

    def cancel_pending(self, uid: int) -> None:
        self._finish_wait(uid)
        self._disk_wait.pop(uid, None)
        self._disk_reuse.pop(uid, None)
        self.end_lease(uid)

    def admitted(self, req: PendingReq, handle: CacheHandle) -> None:
        """Once the matched prefix is locked, retire its wait and charge reuse once."""
        wait = self._finish_wait(req.uid)
        disk_wait = self._disk_wait.pop(req.uid, 0)
        if wait is not None:
            self.host.restore_wait_ms += (time.monotonic() - wait.since) * 1000
            if req.paused is None and not req.readmitted:
                host = max(0, min(handle.cached_len, wait.restored) - wait.ready)
                self._host_reuse[req.uid] = host
                if disk_wait:
                    self._disk_reuse[req.uid] = min(disk_wait, host)

    def count_reuse(self, uid: int, cached: int) -> None:
        host = self._host_reuse.pop(uid, 0)
        disk = self._disk_reuse.pop(uid, 0)
        self.stats["host_reused_tokens"] += host
        self.stats["disk_reused_tokens"] += disk
        self.stats["gpu_reused_tokens"] += cached - host

    def _alloc_state(self) -> int | None:
        if self.page_units is not None:
            got = self.claim(states=1)
            return got[1][0] if got is not None else None
        self.ensure_mamba_slots(1)
        pool = self.linear_state_pool
        return pool.alloc(1)[0] if pool.num_free_slots else None

    def prepare_prefill_snapshots(self, reqs: List[Req]) -> None:
        """Give every capture this chunk passes a slot; the state pool says where inside the
        extend a capture lands (at or before its target)."""
        self.stats["recomputed_tokens"] += sum(req.extend_len for req in reqs)
        for req in reqs:
            for c in self.landing(req.state_captures, req.cached_len, req.device_len,
                                  req.cache_handle.cached_len):
                c.slot = self._alloc_state()
                self.stats["capture_skipped"] += c.slot is None

    def landing(self, captures, start: int, end: int, reused: int) -> list:
        """The captures an extend over [start, end) produces a state for that have no slot yet
        (past the ``reused`` prefix, on a page)."""
        if not self.state_cache:
            return []
        pool = self.linear_state_pool
        return [c for c in captures if c.slot is None and start <= c.target < end
                and (pos := pool.capture_position(start, c.target)) > reused
                and pos % self.page_size == 0]

    def snapshot_toolcall_anchor(self, reqs: List[Req]) -> None:
        """Freeze a reusable tool-call prefix before the next decode advances live state."""
        if not self.state_cache:
            return
        pool = self.linear_state_pool
        for req in reqs:
            anchor = req.toolcall_anchor_len
            if (anchor is None or any(c.purpose == ANCHOR for c in req.state_captures)
                    or anchor % self.page_size != 0 or not pool.can_export(req, anchor)):
                continue
            slot = self._alloc_state()
            if slot is not None:
                capture = StateCapture(anchor, ANCHOR, slot)
                req.state_captures.append(capture)
                pool.export(req, anchor, slot)
                capture.pos = anchor

    def commit_toolcall_anchor(self, req: Req) -> None:
        """Keep the frozen decode prefix, never the failed step's live state or tail."""
        if any(c.purpose == ANCHOR and c.pos is not None for c in req.state_captures):
            self._commit_req(req, finished=False)

    def begin_linear_records(self, batch: Batch) -> None:
        """ReplaySSM: a prefill leaves a complete state, so its request restarts its records."""
        pool = self.linear_state_pool
        if pool is not None and pool.replay is not None:
            pool.replay.begin_prefill(batch.prefill_reqs)

    def _release_captures(self, req: Req, *, keep_future: bool = False) -> None:
        """Free the request's frozen states that were not published; ``keep_future`` keeps
        the captures its prefill has not reached yet, without their slots (a restore claims
        them again)."""
        future = [c for c in req.state_captures if keep_future and c.target >= req.cached_len]
        for c in req.state_captures:
            if c.slot is not None:
                self.linear_state_pool.free(c.slot)
                c.slot = None
        req.state_captures[:] = future

    def maybe_free_swa_out_of_window(self, reqs: List[Req], *, force: bool = False) -> None:
        """Proactively release each decoding request's now-out-of-window SWA slots, bounding its
        swa footprint to ~one window so a smaller-than-full swa pool (swa_full_tokens_ratio<1)
        stays viable. Mirrors sglang ``ScheduleBatch.maybe_evict_swa``: run every ``interval``
        committed tokens of a request (``force``: now, under pool pressure) -- counting tokens,
        not forwards, keeps a speculative round's several tokens inside the same bound; skip a
        request's first decode step (its extend forward may still be in-flight under overlap);
        free its OWN slots above the reused prefix and drop its lock on the reused prefix's
        window below the same frontier (other holders keep theirs); and keep a
        ``window + page_size`` margin so the freed slots are out-of-window for every in-flight
        forward."""
        if not self.swa_paged:
            return
        window = self.sliding_window_size
        for req in reqs:
            if req.decode_batch_idx < 1:
                continue                       # overlap guard: extend forward may still be running
            if not force and req.cached_len < req.swa_next_reclaim:
                continue
            req.swa_next_reclaim = req.cached_len + swa.SWA_EVICTION_INTERVAL
            floor = req.cache_handle.cached_len   # reused prefix -> its swa is tree-owned, not ours
            threshold = (req.device_len - 1) - window - self.page_size
            if req.toolcall_anchor_len is not None:
                # Keep the window ending at the anchor resumable: a client-side rewrite of the
                # echoed tool call forks after the anchor, and a resume there needs
                # [anchor - window, anchor) live. The finish-insert then adopts (rather than
                # tombstones) these never-evicted slots; they stay unlocked, so real pool
                # pressure can still reclaim them (same soft retention as the prompt-end pin).
                cap = req.toolcall_anchor_len - window - swa.SWA_RETAIN_GAP
                if threshold - cap > window + swa.SWA_RETAIN_GAP:
                    # The decode ran on far past the anchor (a tool call is normally within
                    # tens of tokens of the end). Holding the cap would grow this request's
                    # live swa without bound ("SWA pool exhausted" is unhandled) -- drop the
                    # anchor and let normal eviction resume. This bound is what the
                    # anchor-retention term in _swa_per_req_swa_floor sizes the pool for.
                    req.toolcall_anchor_len = None
                else:
                    threshold = min(threshold, cap)
            new_evicted = align_down(threshold, self.page_size)
            if self.window_cache:
                self.tree.advance_window(req.cache_handle, new_evicted)
            start = max(req.swa_evicted_seqlen, floor)
            if new_evicted > start:
                self._free_swa(self.rows[req.table_idx, start:new_evicted])
                req.swa_evicted_seqlen = new_evicted

    def free_swa_out_of_window_extend(self, reqs: List[Req], *, before: int | None = None) -> None:
        """Prefill sibling of ``maybe_free_swa_out_of_window``: before allocating a chunk, return
        each request's now-out-of-window SWA slots so a chunked prompt's live swa stays ~one window
        regardless of prompt length (else a prompt longer than the swa pool exhausts alloc_swa).
        Runs on EVERY prefill batch -- no eviction-interval cadence, since a long prompt would
        overflow the pool before a cadence fires. The frontier is based on ``cached_len`` (the
        pre-chunk, already-forwarded length; the chunk ``[cached_len, device_len)`` is allocated by
        the following ``allocate_paged``, not here), so only positions prior chunks consumed are
        freed, floored at the tree-owned reused prefix. Overlap-safe by the same scheduler stream
        gate + ``window + page_size`` margin the decode driver relies on; ``free_swa`` is idempotent
        over the sentinel, so re-freeing an earlier chunk's range is a no-op. The pool is always
        sized > one window (see the swa-pool floor), so a chunk can always make forward progress.
        ``before`` frees less: only below it."""
        if not self.swa_paged:
            return
        window = self.sliding_window_size
        for req in reqs:
            floor = req.cache_handle.cached_len   # reused prefix -> its swa is tree-owned, not ours
            frontier = req.cached_len - window - self.page_size
            new_evicted = align_down(frontier if before is None else min(before, frontier),
                                     self.page_size)
            if self.window_cache and req.sampling_params.prefill_only:
                self.tree.advance_window(req.cache_handle, new_evicted)
            start = max(req.swa_evicted_seqlen, floor)
            if new_evicted > start:
                self._free_swa(self.rows[req.table_idx, start:new_evicted])
                req.swa_evicted_seqlen = new_evicted

    def lock(self, handle: CacheHandle) -> None:
        if handle.node is not None:
            self.tree.lock(handle)

    def unlock(self, handle: CacheHandle) -> None:
        if handle.node is not None:
            self.tree.unlock(handle)
            self._release(self.tree.take_released())

    def _free_swa(self, indices: torch.Tensor) -> None:
        """Free the swa-pool slots bound to ``indices`` (full-pool slots); each must still hold
        a binding the caller owns."""
        if self.swa_paged and len(indices) > 0:
            if self._deferred_windows is None:
                self.swa_pool.free_swa(indices)
            else:
                self._deferred_windows.append(indices.clone())

    def _allocation_start(self, req: Req) -> int:
        # An earlier speculative window can still own pages beyond the known prefix.
        return div_ceil(max(req.cached_len, self.speculative_ends.get(req.table_idx, 0)),
                        self.page_size)

    def allocate_paged(self, reqs: List[Req], *, speculative: bool = False) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = self._allocation_start(req)
            last_page = div_ceil(req.device_len, self.page_size)
            reservation = self._decode_page_reservations.pop(req, None)
            if speculative or req.table_idx in self.speculative_ends:
                self.speculative_ends[req.table_idx] = max(
                    self.speculative_ends.get(req.table_idx, 0), req.device_len)
            if self._reservation_matches(
                req, reservation, first_page=first_page, last_page=last_page
            ):
                continue
            if reservation is not None:
                self._free_decode_reservation(reservation)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            try:
                if self._allocate_paged_rows(needed_pages, allocation_info) is None:
                    raise RuntimeError("shared runtime: a batch ran rows nobody reserved")
            except torch.OutOfMemoryError as exc:
                raise RuntimeError("allocation failed while binding page table rows") from exc

    def reserve_next_decode(self, reqs: List[Req]) -> None:
        """Reserve the next query pages while the current decode graph is running.

        The current graph reads only through ``cached_len``. The rows reserved here start at
        that exclusive boundary, so their page-table writes can run on the scheduler stream
        while the graph consumes the earlier row prefix on the engine stream.
        """
        if self.device.type != "cuda":
            return
        for req in reqs:
            self.cancel_decode_reservation(req)
        self.reserve([req for req in reqs if req.can_decode])

    def reserve(self, reqs: List[Req]) -> bool:
        """Take the pages (and their window slots) of each request's pending rows
        ``[cached_len, device_len)`` ahead of the batch that runs them, which then reuses
        them; all or nothing. With a shared runtime False means memory is short now."""
        info = []
        for req in reqs:
            first_page = self._allocation_start(req)
            last_page = div_ceil(req.device_len, self.page_size)
            if self._reservation_matches(req, self._decode_page_reservations.get(req),
                                         first_page=first_page, last_page=last_page):
                continue
            self.cancel_decode_reservation(req)
            if last_page > first_page:
                info.append((req, first_page, last_page))
        if not info:
            return True
        allocated = self._allocate_paged_rows(
            sum(last - first for _, first, last in info),
            [(req.table_idx, first, last) for req, first, last in info])
        if allocated is None:
            return False
        self._record_reservations(info, allocated)
        return True

    def hold_rows(self, req: Req, tokens: torch.Tensor) -> None:
        """Point a request's pending rows at pages a claim already took, as a reservation the
        batch that runs them reuses."""
        self._residents[req.uid] = req
        info = [(req, div_ceil(req.cached_len, self.page_size),
                 div_ceil(req.device_len, self.page_size))]
        if len(tokens):
            self._write_rows(tokens, [(req.table_idx, info[0][1], info[0][2])])
            self._record_reservations(info, tokens)

    def hold_unrun(self, reqs: List[Req]) -> None:
        """Preparing a batch took its requests' pending rows, but the batch did not run: keep
        them reserved for the next turn. A request with a draft round in flight still owns its
        own through ``speculative_ends``."""
        info, pages = [], []
        for req in reqs:
            if req.table_idx not in self.speculative_ends:
                self._residents[req.uid] = req
                first, end = (div_ceil(n, self.page_size) for n in (req.cached_len, req.device_len))
                if end > first:
                    info.append((req, first, end))
                    pages.append(self.rows[req.table_idx, first * self.page_size:end * self.page_size])
        if info:
            # The table already points at these pages. Copy them all before transferring ownership.
            self._record_reservations(info, torch.cat(pages))

    def _record_reservations(self, info, allocated: torch.Tensor) -> None:
        offset = 0
        for req, first_page, last_page in info:
            length = (last_page - first_page) * self.page_size
            self._decode_page_reservations[req] = _DecodePageReservation(
                table_idx=req.table_idx,
                cached_len=req.cached_len,
                device_len=req.device_len,
                first_page=first_page,
                last_page=last_page,
                allocated=allocated[offset : offset + length],
            )
            offset += length

    def limit_speculation(self, lengths):
        pool = self.linear_state_pool
        if pool is None:
            return lengths
        if self.page_units is not None and pool.replay is None:
            return lengths  # the round's scratch states come with its pages (reserve_round)
        available = self.mamba_available_size if self.state_cache else pool.num_free_slots
        return pool.limit_speculation(lengths, available)

    def begin_speculation(self, reqs, views, lengths, *, draft=True, firsts=None, previous=None):
        pool = self.linear_state_pool
        if pool is None:
            return None
        if self.page_units is not None and pool.replay is None:
            state = pool.begin_speculation(reqs, views, lengths, draft=draft, slots=self.speculative_slots,
                                           firsts=firsts, previous=previous)
            self.speculative_slots = None
            return state
        if self.state_cache:
            self.ensure_mamba_slots(pool.speculative_size(lengths))
        return pool.begin_speculation(reqs, views, lengths, draft=draft, firsts=firsts, previous=previous)

    def reserve_round(self, views: List[Req], states: int, *, prefill_bytes: int = 0) -> bool:
        """Shared runtime: an SD round's draft pages (the views' pending rows, with their
        window slots) and its ``states`` scratch states in one claim; False, with nothing
        taken, when they do not fit. ``start`` runs the views and uses the states."""
        self.drop_speculative_slots()
        info = []
        for req in views:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                info.append((req, first_page, last_page))
        got = self.claim(sum(last - first for _, first, last in info),
                         window=_ALL if self.swa_paged else None, states=states,
                         prefill_bytes=prefill_bytes)
        if got is None:
            return False
        allocated, self.speculative_slots, _ = got
        if info:
            self._record_reservations(info, allocated)
            self._write_rows(allocated, [(r.table_idx, first, last) for r, first, last in info])
        return True

    def drop_speculative_slots(self) -> None:
        """Give back scratch states claimed for a round that does not run."""
        if self.speculative_slots:
            self.linear_state_pool.free(self.speculative_slots)
        self.speculative_slots = None

    def release_speculative(self, req: Req, allocated_len: int) -> None:
        """Return whole provisional pages beyond the committed target KV."""
        allocated_len = max(allocated_len, self.speculative_ends.pop(req.table_idx, 0))
        start = div_ceil(req.cached_len, self.page_size) * self.page_size
        end = div_ceil(allocated_len, self.page_size) * self.page_size
        pages = self.rows[req.table_idx, start:end]
        self._free_swa(pages)
        self._free(pages)

    def _allocate_paged_rows(
        self, needed_pages: int, allocation_info: List[Tuple[int, int, int]]
    ) -> torch.Tensor | None:
        if self.page_units is None:
            allocated = self._page_to_token(self._allocate(needed_pages))
            self._bind_swa(allocated)
        else:  # None: the runtime cannot back them now, nothing taken
            got = self.claim(needed_pages, window=_ALL if self.swa_paged else None)
            if got is None:
                return None
            allocated = got[0]
        self._write_rows(allocated, allocation_info)
        return allocated

    def _write_rows(self, allocated: torch.Tensor, allocation_info) -> None:
        on_device = allocated
        if self.page_units is not None:
            _write_page_table(self.rows, allocated, allocation_info, self.page_size)
            on_device = upload(allocated, self.device)
        _write_page_table(self.page_table, on_device, allocation_info, self.page_size)

    def write_row(self, table_idx: int, start: int, values: torch.Tensor) -> None:
        """Point ``page_table[table_idx, start:]`` at ``values`` (page ids on the index device)."""
        end = start + len(values)
        if self.page_units is not None:
            self.rows[table_idx, start:end] = values
            values = upload(values, self.device)
        self.page_table[table_idx, start:end].copy_(values)

    def _bind_swa(self, allocated: torch.Tensor) -> None:
        if not self.swa_paged or allocated.numel() == 0:
            return
        # Each newly-allocated full token needs a swa-pool slot (where its SWA-layer KV is
        # written; read back via the full->swa mapping). radix reuses the existing prefix's
        # live slots and evicts tree swa if the pool is short; naive has no tree.
        if self.window_cache:
            self.ensure_swa_slots(len(allocated))
        self.swa_pool.alloc_swa(allocated)

    @staticmethod
    def _reservation_matches(
        req: Req,
        reservation: _DecodePageReservation | None,
        *,
        first_page: int,
        last_page: int,
    ) -> bool:
        return (
            reservation is not None
            and reservation.table_idx == req.table_idx
            and reservation.cached_len == req.cached_len
            and reservation.device_len == req.device_len
            and reservation.first_page == first_page
            and reservation.last_page == last_page
        )

    def _free_decode_reservation(
        self, reservation: _DecodePageReservation
    ) -> None:
        if self.swa_paged:
            self._free_swa(reservation.allocated)
        self._free(reservation.allocated)

    def cancel_decode_reservation(self, req: Req) -> None:
        reservation = self._decode_page_reservations.pop(req, None)
        if reservation is not None:
            self._free_decode_reservation(reservation)

    def cache_req(self, req: Req, *, finished: bool, live_state: bool = True) -> None:
        if not finished and self.draft_block:
            # The drafter's pool is sized per running request, but a layered wave can prefill
            # far more than one window and decode's own release skips a request's first step:
            # return what lies a window before the first resume point now. Holding it would
            # also stop the commit at a shared node whose window another request released.
            bounds = self._commit_boundaries(req, finished=False)
            if bounds:
                self.free_swa_out_of_window_extend(
                    [req], before=bounds[0][0] - self.sliding_window_size - swa.SWA_RETAIN_GAP)
        self._commit_req(req, finished=finished, live_state=live_state)

    def _commit_req(self, req: Req, *, finished: bool, live_state: bool = True,
                    pause: bool = False) -> None:
        """Publish the request's committed prefix; on finish also release what it owns.

        The tree may already hold part of the prefix: the request's own pages for it are
        duplicates and go back to the pools, and an unfinished request's row is re-pointed at
        the tree's pages because the next allocation hands the duplicates to someone else."""
        self.cancel_decode_reservation(req)
        old = req.cache_handle
        if not self._publishes_prefix(req):
            if finished:
                self.unlock(old)
                self._free_tail(req, old.cached_len)
                self._free_req_slots(req)
            return
        boundaries = self._commit_boundaries(req, finished=finished, live_state=live_state,
                                             pause=pause)
        if not boundaries and not finished:
            self._release_captures(req, keep_future=True)
            return  # nothing new is resumable yet; the request keeps its handle
        pages = self.rows[req.table_idx, : req.cached_len]
        keys = _prefix_ids(req, req.cached_len)
        free_upto, published, ends = old.cached_len, [], []
        for pos, capture, purpose in boundaries:
            slot = capture.slot if capture is not None else (
                req.linear_slot_idx if purpose == OUTPUT else None)
            matched, freed, taken, node = self.tree.insert(
                keys[:pos], pages[:pos], group=req.cache_group, state=slot,
                purpose=purpose, update_after=free_upto, prompt_len=req.prompt_len,
                window_freed_before=req.swa_evicted_seqlen)
            self._free_swa(freed.window)
            self._free(freed.kv)
            if taken and capture is not None:
                capture.slot = None
            elif taken:
                req.linear_slot_idx = None
            if node is None:
                # A copy is still filling the tree there: what was published before it is
                # re-pointed below, the request keeps its own pages from there on.
                free_upto = max(free_upto, matched)
                break
            if self.require_prefix_data and not req.aborted and req.prefix_data is not None:
                node.attach(req.prefix_data, pos)
            if slot is not None:
                published.append(node)
            ends.append(node)
            free_upto = max(free_upto, pos)
        req.round_states.extend(published)
        self.unlock(old)
        if finished:
            if published:
                self._prune_round(req, published[-1])
            self._free_tail(req, free_upto)
            self._free_req_slots(req)
            if self.window_cache:
                self._retain_prompt_window(req)
            self._backup(req, ends)
            return
        if self.window_cache:
            # Locks are node-granular: cut a node boundary a window back so the request's lock
            # pins only the trailing window it still reads, not the whole chunk.
            keep_from = align_down(
                max(free_upto - self.sliding_window_size - swa.SWA_RETAIN_GAP, 0), self.page_size)
            if keep_from > 0:
                self.tree.match(keys[:keep_from], req.cache_group)
        # Re-point and lock all the tree now holds of the committed prefix, not just its
        # resumable part: the duplicates freed above were the request's pages for all of it.
        handle = self.tree.published(keys[:free_upto], req.cache_group)
        if self._protect_history and old.matched_len > handle.cached_len:
            # A pause can publish only part of the match seen at admission.
            handle.matched_len = old.matched_len
        if handle.cached_len > old.cached_len:
            self.write_row(req.table_idx, old.cached_len, handle.kv_indices[old.cached_len :])
        req.cache_handle = handle
        self.lock(handle)
        self._release_captures(req, keep_future=True)
        self._backup(req, ends)

    def _prefix_units(self, values, windows, state):
        """Resolve a plan in tree order: paged components, window, then checkpoint."""
        units = []
        for value in values:
            indices = units_of(value, self.page_size)
            units.extend((c, indices) for c in self.components["paged"])
        units.extend((self.components["window"], self.swa_pool.window_units(v)) for v in windows)
        if state is not None:
            index = torch.tensor([state], dtype=torch.int64, device=self.device)
            units.append((self.components["state"], index))
        return units

    def _host_copies(self, units, *, reach=2, lease=None) -> list | None:
        """Reserve all destinations before scheduling any transfer."""
        host, copies = self.host, []
        for comp, indices in units:
            copy = host.allocate(comp, indices, lease)
            if copy is None:
                self._make_host_room(comp.row_bytes(), host.backup_units(comp, indices), reach)
                copy = host.allocate(comp, indices, lease)
            if copy is None:
                self._discard_copies(copies)
                return None
            copies.append(copy)
        return copies

    def _host_restore_targets(self, extra: set[TreeNode] | None = None) -> set[TreeNode] | None:
        if self._protect_history:
            targets = {w.node for w in self._restore_wait.values() if w.node is not None}
            if extra:
                targets |= extra
            return targets
        return extra

    def _evict_host(self, enough, reach: int, *, restore_targets: set[TreeNode] | None = None) -> None:
        # A longer prompt moves the state lock. Keep the reader's original
        # branch in the normal resume order, without pinning it like a restore.
        active = {r.round_states[0] for r in self._residents.values()} if self._protect_history else ()
        self.tree.evict_host(enough, reach, tiered=self.residency is not None,
                             restore_targets=self._host_restore_targets(restore_targets),
                             active_entries=active)

    def _evict_disk(self, enough) -> None:
        if self.tree is None or self.disk is None:
            return
        self.tree.evict_disk(enough)
        self._release(self.tree.take_released())

    def _poll_disk(self) -> None:
        if self.disk is None or self.tree is None:
            return
        done_reads = self.disk.poll(self.tree, self.components, self._evict_disk)
        self.stats["disk_evicted_bytes"] = self.disk.stats["disk_evicted_bytes"]
        for plan, _, exc in done_reads:
            if exc is not None:
                logger.warning_rank0(f"Disk prefix restore failed ({exc}); falling back to prefill")
                self.tree.finish_disk_restore(plan, success=False)
                for n, _, _ in plan.kv:
                    self.tree.drop_disk_node(n)
                for n, _, _ in plan.window:
                    self.tree.drop_disk_node(n)
                if plan.state is not None:
                    self.tree.drop_disk_node(plan.state[0])
                self._release(self.tree.take_released())
                self.disk._sync_deleted_nodes(self.tree)
                self.disk._sync_dirty_nodes(self.tree, self.components)
            else:
                for copies in plan.host_kv:
                    for c in copies:
                        c.queued = c.ready = True
                for copies in plan.host_window:
                    for c in copies:
                        c.queued = c.ready = True
                if plan.host_state is not None:
                    for c in plan.host_state:
                        c.queued = c.ready = True
                self.tree.finish_disk_restore(plan, success=True)

    def _make_host_room(self, rows: list[int], units: int, reach: int,
                        *, restore_targets: set[TreeNode] | None = None) -> None:
        def enough():
            return self.host.store.fits(rows, units)

        self._retire_host_pages()
        if self.disk is not None:
            self._poll_disk()
        # The eviction counter samples the store around this whole cycle, not inside
        # _evict_host: eviction only unlinks tree entries, and the unlinked nodes keep
        # the last host-copy references until they are released here -- or until their
        # deferred page frees flush with the next retire below -- so the bytes the
        # eviction reclaims land in store.used only after the release, not during it
        # (PR #32 review: sampling inside _evict_host missed the evicted KV payload).
        before = self.host.store.used if self.host is not None else 0
        flushed_disk = False
        while self.tree is not None and not enough():
            self._evict_host(enough, reach, restore_targets=restore_targets)
            released = self.tree.take_released()
            self._release(released)
            if not enough() and self.disk is not None and self.disk.has_pending_writes and not flushed_disk:
                flushed_disk = True
                self.disk.flush(self.tree, self.components, self._evict_disk)
                self._poll_disk()
                continue
            if self.residency is None or not released.kv.numel():
                break
            self._retire_host_pages()
        if self.host is not None:
            self.stats["host_evicted_bytes"] += max(0, before - self.host.store.used)

    def _retire_host_pages(self) -> None:
        # A page freed earlier in this batch can still own the last host reference.
        if self.residency is not None:
            self._flush_frees()
            self.residency.drain()
            # Committing a batch can retire one checkpoint and back up its
            # successor before the next poll processes the idle GPU copy.
            if self._protect_history and self.tree is not None and self.tree.idle_pending:
                self._offload_idle()

    def _discard_copies(self, copies) -> None:
        for copy in copies:
            copy.release()
        if self.residency is not None:
            self.residency.discard_unqueued()

    def _can_backup(self, need, *, reach, lease):
        """Skip eviction when even the upper bound cannot fit the transfer."""
        store = self.host.store
        budget = store.budget + (lease[1] if lease else 0)
        if need > budget - store.used:
            self._retire_host_pages()
        free = budget - store.used
        if need <= free:
            return True
        if need > budget or self.tree is None:
            return False
        return need - free <= self.tree.host_freeable_bytes(reach, restore_targets=self._host_restore_targets())

    @_fatal_backup_oom
    def _backup_nodes(self, nodes, *, needed=False, reach=2, lease=None) -> list:
        """Queue missing data shallowest first. Return only ends the host cannot hold."""
        host, full = self.host, []
        for node in nodes:
            if not needed and host.transfer.backup_full:
                break
            if (plan := self.tree.plan_backup(node)) is None:
                continue
            # Asked before sizing: every short claim plans all cold nodes again.
            if not host.credit(plan.window_tokens):
                self.tree.abandon(plan)
                self._backups_due += 1
                continue
            units = self._prefix_units([n.value for n, _ in plan.kv],
                                       [n.value for n, _ in plan.window],
                                       node.state if plan.state else None)
            need = sum(host.backup_bytes(c, idx) for c, idx in units)
            if not self._can_backup(need, reach=reach, lease=lease):
                self.tree.abandon(plan)
                full.append(node)
                continue
            copies = self._host_copies(units, reach=reach, lease=lease)
            if copies is None:
                self.tree.abandon(plan)
                full.append(node)
                continue
            if self.residency is not None:
                # A request may end on the last writer, before a decode boundary.
                for prefix, _ in plan.kv:
                    host.complete(units_of(prefix.value, self.page_size))

            def finish(plan=plan, copies=copies):
                width = len(self.components["paged"])
                end = width * len(plan.kv)
                kv = [copies[i:i + width] for i in range(0, end, width)]
                windows = [[c] for c in copies[end:end + len(plan.window)]]
                self.tree.finish_backup(plan, kv, windows, copies[-1:] if plan.state else None)
                if self.disk is not None and self.tree._attached(plan.node):
                    self.disk.enqueue_node(plan.node, self.tree, self.components, self._evict_disk)

            self._backups_due += 1
            host.submit("d2h", host.tasks(units, copies), plan.window_tokens, finish)
        return full

    def _backup(self, req: Req, ends) -> None:
        """A parked prompt's data is needed even with a full copy queue."""
        if self.host is not None:
            self._backup_nodes([n for n in ends if not n.is_root()], needed=req.uid in self._leases,
                               **self._writes(req))

    def _writes(self, req: Req) -> dict:
        """Parks write out of reserved space and may only evict level 3 data."""
        lease = self._leases.get(req.uid)
        return dict(reach=3 if lease is not None else 2, lease=lease)

    def _park_writes(self) -> dict:
        """id -> ``_writes`` of each checkpoint a parked prompt that holds its room published:
        a GPU reclaim's backup of one comes out of that room, which counts it. Other data on
        its path -- windows its resume does not read, what it matched -- is cached data as any
        prompt leaves, backed up from free room."""
        return {id(n): self._writes(req) for req in self._gpu_parks() for n in req.round_states[1:]}

    def _gpu_parks(self) -> list:
        """Leased prompts that still have a GPU row."""
        return [self._residents[uid] for uid in self._leases if uid in self._residents]

    def _offload_idle(self) -> None:
        self.tree.offload_idle(keep_kv=self._protect_history or (self._yield_on_join and len(self._residents) <= 1))
        released = self.tree.take_released()
        self._release(released)
        # Freed runtime blocks go to the experts now, not at the next request event.
        self.lend_due |= bool(released.kv.numel() or released.states)

    def poll(self) -> None:
        """Publish completed transfers and offload idle, backed prefixes."""
        if self.host is not None:
            self._poll_disk()
            self.host.poll(self.residency)
            if self.tree is not None:
                self._offload_idle()
                # Leave the next window budget to a pending transfer before idle backups.
                if self.host.window_wanted:
                    self.host.window_wanted = False
                elif not self._protect_history:
                    self.lend_due |= self._evict_unbacked(self.page_size, idle=True)

    @_fatal_backup_oom
    def _backup_pages(self, req: Req, start: int, length: int):
        if self.host.transfer.backup_full:
            self.host.drain()
        ps = self.page_size
        lo, end = align_down(start, ps), align_down(length, ps)
        indices = units_of(self.rows[req.table_idx, lo:end], ps).tolist()
        self.host.complete(indices)
        for comp in self.components["paged"]:
            if comp.residency is None:
                continue
            missing = comp.residency.missing_pages(indices)
            writes = self._writes(req)
            lease = writes["lease"]
            store, size = self.host.store, comp.residency.page_bytes
            need = len(missing) * size
            reserved = lease[1] if lease else 0
            if need > max(store.budget - store.used, reserved) and self._can_backup(need, **writes):
                self._make_host_room(comp.row_bytes(), len(missing), writes["reach"])
            # Shared copies can survive eviction. Only charge whole pages that
            # fit after eviction, in either the lease or the free store.
            count = min(len(missing), max(store.budget - store.used, reserved) // size)
            count = self._rank_min(count)
            if count:
                units = [(comp, torch.tensor(missing[:count], dtype=torch.int64))]
                copies = self._host_copies(units, **writes)
                if self._agree(copies is not None):
                    self.host.submit("d2h", self.host.tasks(units, copies), 0, copies[0].release)
                elif copies is not None:
                    self._discard_copies(copies)
        return indices

    def queue_tile_backup(self, req: Req) -> None:
        if not self.concurrent_host or self.host is None:
            return
        if self.host.transfer.backup_full:
            self.host.poll(self.residency)
        if not self.host.transfer.backup_full:
            # Commit deduplicates the matched prefix and backs up any pages still
            # missing. Copy only the new suffix early so it cannot pin a duplicate.
            start = req.cached_len
            if self._protect_history:
                start = max(start, req.cache_handle.matched_len)
            if start < req.device_len:
                self._backup_pages(req, start, req.device_len)

    def _yield_history(self) -> None:
        """Release backed payloads together, leaving page IDs and indexes valid."""
        self.residency.evict_completed()
        self.lend_due = True

    def backup_completed(self, req: Req, length: int, start: int = 0) -> None:
        """A single reader keeps a device copy, including across prefix hits."""
        if self.residency is None or self.host is None:
            return
        # A chunk can outlive its GPU pages before commit. Back up its recomputed
        # prefix separately so dropping it can release the whole allocation.
        if self._protect_history:
            handle = req.cache_handle
            if max(start, handle.cached_len) < handle.matched_len < length:
                self._backup_pages(req, start, handle.matched_len)
                start = handle.matched_len
        indices = self._backup_pages(req, start, length)
        if self._yield_on_join and len(self._residents) > 1:
            self.residency.evict_completed(indices)
            self.lend_due |= bool(indices)

    # ----- paused requests (shared runtime) -----
    def try_suspend(self, req: Req, *, retry: bool = False) -> Transfer:
        """Freeze a drained request once, then try to save its shared path and tail."""
        if not retry:
            self.cancel_decode_reservation(req)
            if self.linear_state_pool is not None:
                self.linear_state_pool.materialize(req)
        if self.host is None:
            return Transfer.NO_ROOM
        self._commit_req(req, finished=False, pause=True)
        start, whole = req.cache_handle.cached_len, align_down(req.cached_len, self.page_size)
        if (self._publishes_prefix(req) and start < whole
                and self.tree.copying(_prefix_ids(req, whole), req.cache_group)):
            return Transfer.WAIT
        units, window = self._tail_units(req, start)
        if not self.host.credit(len(window), save=True):
            return Transfer.WAIT
        writes = self._writes(req)
        node = req.cache_handle.node
        if start:
            self.hold(node)
        refused = start and self._backup_nodes([node], needed=True, **writes)
        copies = None if refused else self._host_copies(units, **writes)
        if not self._agree(copies is not None):
            if copies:
                self._discard_copies(copies)
            if start:
                self.unhold(node)
            return Transfer.NO_ROOM
        state = PausedState(node, window, start, copies, saved=not units)
        self.suspended[req] = state
        if units:
            self.host.submit("d2h", self.host.tasks(units, copies), len(window),
                             lambda: setattr(state, "saved", True))
        return Transfer.COPYING

    def paused_saved(self, req: Req) -> Transfer:
        """GPU ownership ends only after both the private tail and the shared path land."""
        state = self.suspended[req]
        if not state.saved:
            return Transfer.COPYING
        done = not state.start or self.tree.backed(state.node)
        if not done and self._agree(not self._backup_nodes(
                [state.node], needed=True, **self._writes(req))):
            return Transfer.COPYING
        self.end_lease(req.uid)
        return Transfer.READY if done else Transfer.NO_ROOM

    def ledger(self) -> Ledger:
        """Bytes of the shared pool by holder; zeros without one."""
        if self.page_units is None:
            return Ledger(0, 0, 0, 0.0)
        blocks, experts = self.page_units.blocks, self.experts
        pool, free = blocks.total_bytes, len(blocks.free) * blocks.granularity
        expert = experts.resident_bytes if experts is not None else 0
        return Ledger(
            pool_bytes=pool, request_bytes=pool - free - expert - self._evictable_bytes(),
            floor_bytes=experts.owned_bytes if experts is not None else 0,
            slot_bytes=experts.slot_bytes if experts is not None else 0.0)

    def lease_park(self, uid: int, size: int) -> bool:
        """Take the ``size`` bytes of host room parking a prompt writes at most (``park_size``),
        evicting only level 3 data, and leaving free what pausing the requests on the GPU would
        write (``pause_reserve``). The prompt's host writes come out of it (``_writes``); what is
        left goes back once its pause's copies are all in (``paused_saved``) or it stops being
        parked (``end_lease``). False, holding nothing, when the host cannot give it, or when
        asked again for more than it took (its prompt matched again, shorter)."""
        lease = self._leases.get(uid)
        if lease is not None:
            if lease[1] >= size:
                return True
            self.end_lease(uid)
            return False
        self.poll()  # finished copies first: what they release counts
        store = self.host.store
        pause = self.pause_reserve()
        if self.tree is not None:
            # Same accounting as _make_host_room: the release below, not the eviction's
            # unlink, is where evicted pages give their host bytes back.
            before = store.used
            self._evict_host(lambda: store.budget - store.used >= size + pause and store.fits([size], 1),
                             reach=3)
            self._release(self.tree.take_released())
            if (store.budget - store.used < size + pause or not store.fits([size], 1)) and (
                    self.disk is not None and self.disk.has_pending_writes):
                self.disk.flush(self.tree, self.components, self._evict_disk)
                self._poll_disk()
                self._evict_host(lambda: store.budget - store.used >= size + pause and store.fits([size], 1),
                                 reach=3)
                self._release(self.tree.take_released())
            self.stats["host_evicted_bytes"] += max(0, before - store.used)
        grant = store.reserve(size, pause, self._pause_copies())
        if not self._agree(grant is not None):
            if grant is not None and grant[1]:
                store.free([tuple(grant)])
            return False
        self._leases[uid] = grant
        return True

    def end_lease(self, uid: int) -> None:
        lease = self._leases.pop(uid, None)
        if lease is not None and lease[1]:
            self.host.store.free([tuple(lease)])

    def _locked_copies(self):
        """Shared prefix writes, once per node even when several requests hold it."""
        if self.tree is None:
            return
        nodes, windows, states = self.tree.locked_unbacked()
        for kv in nodes:
            indices = units_of(kv, self.page_size)
            for comp in self.components["paged"]:
                if missing := self.host.backup_units(comp, indices):
                    yield comp, missing, 1
        for tokens in windows:
            yield self.components["window"], tokens // self.page_size, 1
        if states:
            yield self.components["state"], 1, states

    def pause_reserve(self) -> int:
        """Byte budget before fragmentation. Private pages may be saved separately."""
        comps, ps = self.components, self.page_size
        parked, parked_window, parked_states = self._parked()
        pages = self.num_pages - len(self.free_slots)
        if self.tree is not None:
            pages -= self.tree.kv_tokens // ps
        out = sum(count * aligned(units * comp.unit_bytes())
                  for comp, units, count in self._locked_copies())
        for comp in comps["paged"]:
            own = pages - len(parked)
            if comp.residency is not None:
                backed = comp.residency.backups.keys()
                own = pages - len(backed - self._tree_pages()) - len(parked - backed)
            out += max(own, 0) * aligned(comp.unit_bytes())
        if self.swa_paged and comps["window"] is not None:
            own = self._owned_window() // ps - parked_window
            out += max(own, 0) * aligned(comps["window"].unit_bytes())
        if comps["state"] is not None:
            own = self._own_states() - parked_states
            out += max(own, 0) * aligned(comps["state"].unit_bytes())
        return out

    def _pause_copies(self):
        """On a fragmented store, replay the actual grouping of each private tail."""
        for comp, units, count in self._locked_copies():
            yield comp.row_bytes(), units, count
        # Requests that drain together are saved in arrival order.
        for req in sorted(self._residents.values(), key=lambda r: r.arrival):
            if req.uid in self._leases:
                continue
            # Earlier admissions in this batch have rows, but no committed tokens yet.
            end = max(req.cached_len, req.max_device_len - req.output_len)
            start = req.cache_handle.cached_len
            # Suspension publishes full pages and checkpoints before saving the tail.
            stops = (self._commit_boundaries(req, finished=False, pause=True, end=end)
                     if self._publishes_prefix(req) else [])
            for stop, _, purpose in [*stops, (end, None, OUTPUT)]:
                if stop <= start:
                    continue
                tail, _ = self._tail_units(req, start, end=stop)
                for comp, indices in tail:
                    if comp is self.components["state"] and purpose is None:
                        continue
                    if missing := self.host.backup_units(comp, indices):
                        yield comp.row_bytes(), missing, 1
                start = stop

    def _own_states(self) -> int:
        """Live states requests hold apart from the tree."""
        pool = self.linear_state_pool
        return (pool.num_slots - pool.padding_slot - 1 - pool.num_free_slots
                - (self.tree.state_count if self.tree is not None else 0))

    def _parked(self):
        """What the parked prompts on the GPU hold apart from the tree: page ids, window units
        and live states."""
        ps, pages, window, states = self.page_size, set(), 0, 0
        for req in self._gpu_parks():
            # The sampled token may already have advanced device_len past the grant.
            end = req.max_device_len - req.output_len
            row = self.rows[req.table_idx, req.cache_handle.cached_len: div_ceil(end, ps) * ps]
            pages |= set(units_of(row, ps).tolist())
            if self.swa_paged:
                window += int((self.swa_pool.window_units(row) > 0).sum())
            states += ((req.linear_slot_idx is not None)
                       + sum(c.slot is not None for c in req.state_captures))
        return pages, window, states

    def paused_bytes(self, tokens: int, ends: int) -> int:
        """Host bytes a request paused at ``tokens`` writes at most with none of it on the host:
        its pages, and for each of its ``ends`` resume points (prefill checkpoints, its end) a
        state and the window it resumes with; each unit rounded up as the host store allocates
        it (a copy of several units is never larger)."""
        comps, ps = self.components, self.page_size
        units = [(div_ceil(tokens, ps), comp) for comp in comps["paged"]]
        if comps["window"] is not None:
            units.append((ends * div_ceil(min(tokens, self.sliding_window_size + ps), ps),
                          comps["window"]))
        if comps["state"] is not None:
            units.append((ends, comps["state"]))
        return sum(n * aligned(comp.unit_bytes()) for n, comp in units)

    def park_size(self, req: PendingReq, handle: CacheHandle) -> int:
        """Host bytes parking ``req`` writes at most: its history, with its prefill checkpoints
        and its end as resume points (``paused_bytes``), less the pages and window units its
        match ``handle`` already has on the host (that path is held while the park is decided
        and locked once the prompt is admitted)."""
        ps, comps = self.page_size, self.components
        size = self.paused_bytes(req.input_len, len(self.plan_captures(req, handle)) + 1)
        end = align_down(req.input_len, ps)  # its pause publishes up to here
        first = (max(end - align_ceil(self.sliding_window_size, ps), 0)
                 if comps["window"] is not None else end)  # the window it resumes with
        path, node = [], handle.restore or handle.node
        while node is not None and not node.is_root():
            path.append(node)
            node = node.parent
        pos = 0
        for node in reversed(path):
            for comp in comps["paged"]:
                missing = 0 if node.host is not None else (
                    self.host.backup_units(comp, units_of(node.value, ps)))
                size -= (node.length // ps - missing) * aligned(comp.unit_bytes())
            if node.host_window is not None and pos + node.length > first:
                size -= ((pos + node.length - max(pos, first)) // ps
                         * aligned(comps["window"].unit_bytes()))
            pos += node.length
        return size

    def _evictable_bytes(self, cold_pages: set[int] | None = None) -> int:
        """Bytes of cached prefix data no request holds (KV, GDN checkpoints, window slots):
        claims reclaim it for any component. Logical bytes, not whole physical blocks."""
        pages = self._evictable("kv") // self.page_size * _unit_bytes(self.page_units)
        if self.residency is not None:
            # tiered K/V payload lives outside page_units; a cold page's GPU copy is reclaimable
            if cold_pages is None:
                cold_pages = self._tree_pages(unlocked=True)
            pages += len(cold_pages & self.residency.gpu) * self.residency.page_bytes
        states = self._evictable("state") * _unit_bytes(
            getattr(self.linear_state_pool, "units", None))
        windows = (self._evictable("window") // self.page_size
                   * _unit_bytes(self.swa_pool.slot_units) if self.swa_paged else 0)
        return pages + states + windows

    def _tree_pages(self, unlocked: bool = False) -> set[int]:
        """Pages of the cached prefixes, or only of those no request holds."""
        pages = set()
        if self.tree is not None:
            for kv in self.tree.gpu_kv(unlocked):
                pages.update(units_of(kv, self.page_size).tolist())
        return pages

    def drop_cached(self) -> None:
        """Release every unlocked cached prefix from the GPU, so the next claims, taking the
        lowest free ids, lay a request out packed."""
        while self._evict_any(1 << 62):  # any amount: everything unlocked goes
            pass

    def release_paused(self, req: Req, *, keep_future: bool = False) -> None:
        """Give back a paused request's GPU data, as a finish would, without publishing it."""
        self._host_reuse.pop(req.uid, None)
        self.cancel_decode_reservation(req)
        self.unlock(req.cache_handle)
        self._free_tail(req, req.cache_handle.cached_len)
        self._free_req_slots(req, keep_future=keep_future)

    def restored(self, req: Req) -> bool:
        return req not in self.suspended

    def restore_paused(self, req: Req, table,
                       growth: int | None = None, host: bool = False, rest: int = 0) -> Transfer:
        """Take a new table row, fresh storage for a paused request's saved state and the
        pages of its next step in one claim, then start restoring its data. A lack of copy
        credit is temporary and must never displace a younger resident.
        With tiered KV only the writable tail and next step need device payload.
        A prompt paused mid-prefill also takes the states its checkpoints land in, and beside the
        residents needs room for ``rest`` more pages of its prompt."""
        state = self.suspended[req]
        c, ps = req.cached_len, self.page_size
        published, window = self._restore_window(state, c)
        if not self.host.credit(len(window)):
            return Transfer.WAIT
        history = div_ceil(c, ps)
        step = div_ceil(req.device_len, ps) - history
        landing = self.landing(req.state_captures, c, req.prompt_len, c - 1)
        args = dict(window=(lambda tokens: torch.cat([tokens[window], tokens[history * ps:]]))
                    if self.swa_paged else None,
                    states=int(self.private_states) + len(landing), table=table, growth=growth,
                    rest=rest)
        got = None if host or self.concurrent_host else self.claim(history + step, **args)
        if self.concurrent_host or (got is None and self.exclusive_host and growth is None):
            got = self.claim(history + step, payload_pages=int(c % ps != 0) + step, **args)
        if got is None:
            return Transfer.NO_ROOM
        tokens, slots, req.table_idx = got
        self._residents[req.uid] = req
        self.write_row(req.table_idx, 0, tokens)
        self.host.complete(units_of(tokens[:align_down(c, ps)], ps))  # all but a partial page
        if step:
            self._record_reservations([(req, history, history + step)], tokens[history * ps:])
        live = int(self.private_states)
        req.linear_slot_idx = slots[0] if live else None
        for capture, slot in zip(landing, slots[live:]):
            capture.slot = slot
        if slots and self.linear_state_pool.replay is not None:
            self.linear_state_pool.replay.restart([req], [c])
        matched = req.cache_handle.matched_len if self._protect_history else 0
        req.cache_handle = CacheHandle(0, None, self.empty, matched_len=matched)
        req.swa_evicted_seqlen = int(window[0]) if len(window) else c

        self.host.submit("h2d", self._restore_tasks(req, state, published), len(window),
                         lambda: self.discard_paused(req))
        return Transfer.COPYING

    def _restore_window(self, state: PausedState, c: int):
        """The window a restore of ``state`` (``c`` tokens) copies and binds: of the last
        ``sliding_window_size`` positions, which its resume reads, the part before ``start``
        from its held path (``(tokens, host span)`` of each node, root side first), and the
        positions of all of it, that part's then its tail's. A pause that published only up to
        a reader's node keeps the rest of the window in its tail; the tree's windows below that
        may be freed."""
        published = []
        if self.components["window"] is not None:
            need = state.start - max(align_down(c - self.sliding_window_size, self.page_size), 0)
            published = self.tree.window_host(state.node, need) if need > 0 else []
        first = state.start - sum(n for n, _ in published)
        return published, torch.cat([torch.arange(first, state.start), state.window])

    def _restore_tasks(self, req: Req, state: PausedState, published: list) -> list:
        """Copies that fill a restored request's new row: its held path from the tree's host
        copies (its KV, and the window ending there: ``published``), then its tail; ending on a
        page, its live state is the path end's checkpoint."""
        ps, comps, row = self.page_size, self.components, self.rows[req.table_idx]
        tasks, pos = [], 0
        for spans in self.tree.path_host(state.node) if state.start else []:
            idx = units_of(row[pos: pos + spans[0].count * ps], ps)
            tasks += [CopyTask(comp, idx, span) for comp, span in zip(comps["paged"], spans)]
            pos += spans[0].count * ps
        pos = state.start
        for n, span in reversed(published):
            pos -= n
            tasks.append(CopyTask(comps["window"], self.swa_pool.window_units(row[pos: pos + n]),
                                  span))
        tasks += self.host.tasks(self._tail_units(req, state.start)[0], state.copies)
        if comps["state"] is not None and state.start == req.cached_len:
            tasks.append(CopyTask(comps["state"], torch.tensor([req.linear_slot_idx]),
                                  state.node.host_state[0]))
        return tasks

    def discard_paused(self, req: Req, *, keep_held: bool = False) -> None:
        state = self.suspended.pop(req)
        for copy in state.copies:
            copy.release()
        if state.start and not keep_held:
            self.unhold(state.node)

    def hold_recompute(self, req: Req) -> None:
        """Transfer the prefix hold to the queue, or take it before dropping GPU ownership."""
        if req in self.suspended:
            state = self.suspended[req]
            if state.start:
                self._recomputing[req.uid] = state.node
            self.discard_paused(req, keep_held=True)
        elif self.host is not None and req.cache_handle.cached_len:
            self.hold(req.cache_handle.node)
            self._recomputing[req.uid] = req.cache_handle.node
        self.end_lease(req.uid)

    def hold(self, node: TreeNode) -> None:
        self.tree.hold(node, 1)

    def unhold(self, node: TreeNode) -> None:
        """Its prefix is no longer held for a request (restored, admitted again, or gone); an
        end nothing can resume from goes with the hold."""
        self.tree.hold(node, -1)
        self._release(self.tree.take_released())

    def _host_split(self, cold_pages: set[int] | None) -> dict:
        """Count each host unit once. Active K/V includes pages locked for a backup.
        Paused and parked requests own their remaining tails, prefix paths and reserved
        space. Everything else is cold."""
        # A host unit several pages or paused requests share is counted once, by its first owner.
        active, counted = 0, set()
        if cold_pages is not None:
            counted = {(id(span.copy), span.start)
                       for page, span in self.residency.backups.items() if page not in cold_pages}
            active = len(counted) * self.residency.page_bytes
        spans = [span for state in self.suspended.values() for copy in state.copies
                 for span in copy.spans(0, copy.units)]
        if self.tree is not None:
            parks = [r.cache_handle.node for r in self._gpu_parks()
                     if r.cache_handle.node is not None]
            spans += [base for span in self.tree.held_spans(parks)
                      for base in span.copy.spans(span.start, span.count)]
        paused = sum(size for _, size in self._leases.values())
        for part in spans:
            units = {(id(part.copy), part.start + i) for i in range(part.count)} - counted
            counted |= units
            paused += len(units) * sum(part.copy.rows)
        cold = max(self.host.store.used - active - paused, 0)
        return dict(host_active_kv_bytes=active, host_paused_bytes=paused, host_cold_bytes=cold)

    def _tail_units(self, req: Req, start: int, *, end: int | None = None):
        """(component, unit indices) of a paused request's tail past the ``start`` tokens the
        tree holds for it -- its pages from there (the last partial one), its live state when
        it does not end there and is still its own (a save that failed after publishing it
        leaves it in the tree), the part of its trailing window from there -- and that
        window's positions. The tree holds the window before ``start``."""
        ps, comps = self.page_size, self.components
        c = req.cached_len if end is None else end
        row = self.rows[req.table_idx]
        units = ([(comp, units_of(row[start: div_ceil(c, ps) * ps], ps))
                  for comp in comps["paged"]] if c > start else [])
        window = self.empty
        if comps["window"] is not None:
            first = max(align_down(c - self.sliding_window_size - ps, ps), start)
            bound = self.swa_pool.window_units(row[first:c])  # one per page
            pages = torch.nonzero(bound > 0).flatten()
            window = (pages[:, None] * ps + torch.arange(ps)).flatten() + first
            if len(pages):
                units.append((comps["window"], bound[bound > 0]))
        if comps["state"] is not None and c > start and req.linear_slot_idx is not None:
            units.append((comps["state"], torch.tensor([req.linear_slot_idx])))
        return units, window

    def _prune_round(self, req: Req, deepest) -> None:
        """Let the policy drop the states this finished round replaced above ``deepest``. The
        state the round restored from is its prompt-end point unless it froze a deeper one."""
        restored, *published = req.round_states
        # A paused round's checkpoints may be on the host only: still this round's.
        kept = {n for n in published if n.state is not None or n.host_state is not None}
        # Recomputing a paused answer can start past the original prompt.
        if deepest.prompt_end is not None:
            kept.add(deepest.prompt_end)
        elif restored is not None and not any(n.purpose == INPUT for n in kept):
            kept.add(restored)
        self.tree.drop_states(self.policy.prune_after_commit(
            kept, self.tree.state_chain(deepest)))
        self._release(self.tree.take_released())

    def _commit_boundaries(self, req: Req, *, finished: bool, live_state: bool = True,
                           pause: bool = False, end: int | None = None):
        """(position, capture, purpose) of each resumable boundary this commit publishes, in
        order; a finished request's own live state comes last as the round's committed end. A
        pause publishes all its whole pages: its live state there when it ends on a page."""
        end = req.cached_len if end is None else end
        whole = align_down(end, self.page_size)
        if not self.state_cache:
            # Its prompt's end -- the page a next round that drops the answer forks at, before
            # the prompt's last token -- is the INPUT point (``RadixCache._resume_points``).
            # A tree that keeps windows publishes it only while the request still holds the
            # window of the page before it: an end there is taken to have that window.
            fork = align_down(req.prompt_len - 1, self.page_size)
            held = not self.window_cache or req.swa_evicted_seqlen <= fork - self.page_size
            out = ([(fork, None, INPUT)] if end == req.prompt_len and 0 < fork and held
                   else [])
            return out + ([(whole, None, None)] if whole > (out[-1][0] if out else 0) else [])
        out = []
        for capture in req.state_captures:
            if capture.slot is None:
                continue
            pos = capture.pos
            if pos is None and req.cached_len <= capture.target < end:
                # Preview an admitted prefill before the forward sets its capture position.
                pos = self.linear_state_pool.capture_position(req.cached_len, capture.target)
            if pos is not None and 0 < pos <= end and pos % self.page_size == 0:
                out.append((pos, capture, capture.purpose))
        out.sort(key=lambda b: b[0])
        if (finished or pause) and live_state and 0 < whole == end:
            if finished:  # a pause materialized its state once, when it began (``pause``)
                self.linear_state_pool.materialize(req)
            out.append((end, None, OUTPUT))
        elif pause and whole > (out[-1][0] if out else 0):
            out.append((whole, None, None))
        return out

    def _retain_prompt_window(self, req: Req) -> None:
        """Soft-pin the prompt-end window after finish: decode never re-stamps the prompt path,
        so it would be the first window victim, yet a follow-up turn that drops reasoning
        diverges right at the prompt end. Re-stamp the path, its head oldest; it stays unlocked.
        The head's windows are not dropped here: other resume points on a shared path still
        need them, and window pressure evicts the head first anyway."""
        prompt_len = align_down(req.prompt_len, self.page_size)
        if prompt_len > 0:
            self.tree.match(_prefix_ids(req, prompt_len), req.cache_group)

    def _padded_tail(self, req: Req, start: int) -> torch.Tensor:
        """The request's OWN slice [start, page_ceil(cached_len)) of the page table. A finish
        frees through the page-CEIL bound, not cached_len: allocate_paged allocates (and, when
        swa_paged, charges swa for) whole pages, so the padding [cached_len, page_ceil) belongs
        to the finishing request. ``start`` is page-aligned (a match/insert boundary), so the
        full-pool page bases derived via ``[::page_size]`` are identical to the unpadded slice."""
        end = div_ceil(req.cached_len, self.page_size) * self.page_size
        return self.rows[req.table_idx, start:end]

    def _free_tail(self, req: Req, start: int) -> None:
        """Free the request's own pages from ``start``; its window only where still bound."""
        tail = self._padded_tail(req, start)
        self._free_swa(tail[max(0, req.swa_evicted_seqlen - start):])
        self._free(tail)

    def _free_req_slots(self, req: Req, *, keep_future: bool = False) -> None:
        """Return remaining private state; donated public states belong to the cache."""
        self._residents.pop(req.uid, None)
        self._release_captures(req, keep_future=keep_future)
        if req.linear_slot_idx is not None:
            self.linear_state_pool.free(req.linear_slot_idx)
        req.linear_slot_idx = None

    def drain(self) -> None:
        """Retire the last reader and its outstanding copies when the engine goes idle."""
        self.host_reader = False
        if self.host is None:
            return
        if self.host.transfer.pending:
            self.host.drain()
        if self.disk is not None and self.tree is not None:
            self.disk.flush(self.tree, self.components, self._evict_disk)
            self._poll_disk()
        if self.tree is not None:
            self._release(self.tree.take_released())
        self._retire_host_pages()
        if self.residency is not None:
            self.residency.finish_reads()

    def flush_disk(self) -> None:
        """Drain host transfers and flush all pending persistent disk writes/reads."""
        self.drain()

    def close(self) -> None:
        """Flush and shut down the persistent disk store cleanly."""
        self.drain()
        if self.disk is not None:
            self.disk.close(self.tree, self.components, self._evict_disk)

    def check_integrity(self) -> None:
        self.drain()
        cache_pages = 0
        if self.tree is not None:
            tree = self.tree
            tree.check_integrity()
            cache_pages = tree.kv_tokens // self.page_size
            if self.state_cache:
                # free + tree-held states can never exceed the usable pool; running requests
                # hold the remainder.
                pool = self.linear_state_pool
                held = tree.evictable["state"] + tree.protected["state"]
                assert pool.num_free_slots + held <= pool.num_slots - 1, (
                    f"state-slot leak: free({pool.num_free_slots}) + tree({held}) > "
                    f"capacity({pool.num_slots - 1})"
                )
            if self.window_cache:
                # Idle-only: no request holds a window slot, so free + tree must equal the
                # capacity exactly, excluding the component's reserved page.
                held = tree.evictable["window"] + tree.protected["window"]
                cap = self.swa_capacity
                assert self.swa_pool.swa_available_size() + held == cap, (
                    f"window-slot leak/double-free: free({self.swa_pool.swa_available_size()}) + "
                    f"tree({held}) != capacity({cap})"
                )
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            assert torch.all(self.free_slots % self.page_size == 0)

    def rebuild(self, num_pages: int, page_table: torch.Tensor, page_units=None) -> None:
        """Re-point the page table and reset page accounting + prefix tree IN PLACE (onto a
        shared runtime's new ``page_units``, whose pools come back empty).

        Idle-only: assumes no request holds a live handle.
        """
        device = page_table.device
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_units = page_units
        self._reset_pages(num_pages, page_table)
        self._prefill_storage.clear()
        self._decode_page_reservations.clear()
        self.speculative_slots = None
        if self.host is not None:
            # Same layout and components: host data stays reusable; GPU copies come back by
            # restore into the new pools.
            if self.tree is not None:
                self.tree.drop_gpu()
        else:
            self.tree = self._make_tree()
        # The discarded tree owned donated states; rebuild is idle-only, so reclaim the whole
        # state free-list (else those slots leak -> admission hangs).
        if self.state_cache and page_units is None:
            self.linear_state_pool.reclaim_all_slots()

    def _reset_pages(self, num_pages: int, page_table: torch.Tensor) -> None:
        """Every page free (with a shared runtime, page 0 is the dummy page)."""
        if self.page_units is None:
            self.free_slots = torch.arange(
                num_pages, dtype=torch.int32, device=page_table.device) * self.page_size
            self.rows = page_table
        else:
            self.free_slots = torch.arange(num_pages, 0, -1, dtype=torch.int32) * self.page_size
            self.rows = torch.zeros(page_table.shape, dtype=page_table.dtype)

    @contextmanager
    def lazy_free_region(self):
        """Batch row returns until commit, or until their host space is needed."""
        self._deferred_pages, self._deferred_windows = [], []
        try:
            yield
        finally:
            self._flush_frees()
            self._deferred_pages = self._deferred_windows = None

    def _flush_frees(self) -> None:
        if self._deferred_windows:
            self.swa_pool.free_swa(torch.cat(self._deferred_windows))
            self._deferred_windows.clear()
        if self._deferred_pages:
            self._return_pages(torch.cat(self._deferred_pages))
            self._deferred_pages.clear()

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)) and self.tree is not None:
            ev = self.tree.evict_kv((needed_pages - free_pages) * self.page_size)
            self._free_swa(ev.window)
            if ev.states:
                self.linear_state_pool.free(ev.states)
            self.free_slots = torch.cat([self.free_slots, ev.kv[:: self.page_size]])
        assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    def claim(self, pages: int = 0, *, window=None, states: int = 0, table=None,
              payload_pages: int | None = None, growth: int | None = None, rest: int = 0,
              reclaim_prefix: tuple[int, CacheHandle] | None = None, prefill_bytes: int = 0):
        """Shared runtime: one operation's units, held together or not at all -- ``pages``
        pages (as token locations), window slots for the locations ``window(tokens)`` names,
        ``states`` GDN state slots, and ``table``'s next row with its records.
        Cached prefix data is evicted while they do not fit, and every TP rank must hold them
        before any is recorded as taken. With ``growth`` (an admission: pages the resident
        requests' next tokens may take), every rank must also find room for them beside the
        claim first, and for ``rest`` more pages of the claimant's own input (``_room``);
        nothing is taken for them. Prefill holds its extra activation blocks in the
        same claim as the pages. Returns (tokens, slots, row), or None."""
        begin = time.perf_counter()
        try:
            workspace = self._prefill_blocks(prefill_bytes)
            if (growth is not None or prefill_bytes) and not self._admission_room(
                    pages, window, states, table, payload_pages, growth, rest, workspace=workspace):
                return None
            if prefill_bytes:  # Re-lending is collective even if only one rank needed extra blocks.
                self.lend_due = True
            joining = self._yield_on_join and table is not None and bool(self._residents)
            got = self._claim(pages, window, states, table, payload_pages, reclaim_prefix,
                              yield_first=joining and growth is not None, workspace=workspace)
            if got is not None and joining:
                self._yield_history()
            return got
        finally:  # time on the scheduler thread spent taking memory, evictions included
            self.runtime_stats["claim_ms"] += (time.perf_counter() - begin) * 1e3

    def _admission_room(self, pages, window, states, table, payload_pages, growth, rest, *, workspace=0):
        def fits():
            return self._agree((growth is None and not workspace) or self._room(
                pages, window, states, table, payload_pages, growth or 0, rest,
                workspace=workspace, reclaim_history=self._protect_history))

        if fits():
            return True
        if not self._yield_on_join:
            return False
        # A locked prefix can give up its payload without giving up its page IDs.
        self._yield_history()
        return fits()

    def _room(self, pages, window, states, table, payload_pages, growth, rest,
              *, workspace=0, extra_payload=(), reclaim_history=False) -> bool:
        """Whether a claim of these units fits now with ``growth`` pages after it (each with its
        window slots and payload) and ``rest`` pages of input after those; read only. Ids are
        the ones claims take, lowest first. When blocks are short, the cached data eviction
        could release counts as released: its ids serve in place, chunks only it held are free."""
        row = table.peek() if table is not None else None
        if table is not None and row is None:
            return False
        ps, n = self.page_size, pages + growth + rest
        ids = self.free_slots[max(len(self.free_slots) - n, 0):].numpy()[::-1] // ps
        want = {self.page_units: (n, ids)}  # units -> (how many, free ids lowest first)
        if self.residency is not None:  # a claim writes its last pages, growth and rest all
            count = pages if payload_pages is None else payload_pages
            want[self.residency.payload] = (
                count + growth + rest + len(extra_payload),
                np.concatenate([ids[:count], ids[pages:], np.asarray(extra_payload, dtype=np.int64)]))
        if self.swa_paged:
            # The slots a claim binds depend on positions only. Of the rest of an input a finite
            # window holds just its trailing window: older slots go before each next chunk.
            k = div_ceil((len(window(torch.arange(pages * ps))) if window is not None else 0)
                         + growth * ps + min(rest * ps, self.sliding_window_size + ps), ps)
            slots = self.swa_pool.next_slots(min(k, self.swa_pool.swa_available_size() // ps))
            want[self.swa_pool.slot_units] = (k, slots.numpy())
        if states:
            pool = self.linear_state_pool
            want[pool.units] = (states, np.asarray(pool.peek(min(states, pool.num_free_slots)),
                                                   dtype=np.int64))
        if table is not None:
            for units in table.row_units:
                want[units] = (1, np.asarray([row]))
        blocks = self.page_units.blocks
        if all(len(free) == k for k, free in want.values()):
            plan = {units: free for units, (_, free) in want.items()}
            cold = self._lent()
            if blocks.fits(plan, cold, workspace=workspace):
                return True
            # Only a page claim can reclaim history. Wave state and per-layer
            # staging are acquired separately, from spare blocks and expert loans.
            if reclaim_history:
                cold[self.residency.payload] = self.residency.reclaimable()
                if blocks.fits(plan, cold, workspace=workspace):
                    return True
        if workspace:  # a larger wave may displace expert loans, never another request's prefix
            return False
        if self.tree is None or not any(self.tree.evictable.values()):
            return False
        cold, plan = self._cold(), {}
        for units, (k, free) in want.items():
            both = np.concatenate([free, cold.get(units, free[:0])])
            if len(both) < k:
                return False
            plan[units] = np.partition(both, k - 1)[:k] if k else both[:0]
        if reclaim_history:
            payload = self.residency.payload
            cold[payload] = np.union1d(cold[payload], self.residency.reclaimable())
        return blocks.fits(plan, cold)

    def _lent(self) -> dict:
        """Units -> ids of the expert slots lent from the runtime, which claims recall."""
        if self.experts is None or not self.experts.lent_slots:
            return {}
        return self.experts.lent_units()

    def _recall_experts(self, deficit: int) -> bool:
        """A local recall changes only expert banks. Ranks agree on the resulting claim."""
        if self.experts is None or not self.experts.lent_slots:
            return False
        self.runtime_stats[f"{self.experts.loan_kind}_recalls"] += self.experts.recall_blocks(deficit)
        return True

    def fit_wave(self, loan, prefix, size, alignment, states, table, prefill_bytes):
        """Largest aligned extension that can retain its tiles beside writable KV and history."""
        ps = self.page_size
        start = len(prefix)
        history_ids = prefix[:align_down(start, ps):ps].numpy() // ps
        g = self.page_units.blocks.granularity

        def pages(n):
            return div_ceil(start + n, ps) - div_ceil(start, ps)

        # Protect the original wave's rows before spending spare blocks on
        # lookahead. The final allocation uses the exact union of host pages.
        def activation_blocks(n):
            if self.prefill_arena is None:
                return div_ceil(loan.spill(n) * loan.state_bytes, g)
            return self._prefill_blocks(prefill_bytes(n))

        def staging_blocks():
            layer = np.count_nonzero(~self.residency.on_gpu[history_ids]) * ps * loan.history_bytes
            if not layer:
                return 0
            minimum = align_down(start + loan.local_rows, alignment) - start
            activations = activation_blocks(minimum)
            for count in (2, 1):
                need = div_ceil(count * layer, g)
                if self._room(pages(minimum), None, states, table, None, 0, 0, workspace=activations + need):
                    return need
            return 0

        def workspace(n):
            return activation_blocks(n) + history

        def fits(n):
            return self._room(pages(n), None, states, table, None, 0, 0, workspace=workspace(n))

        # Only eager offload can release history to grow a wave.
        history = staging_blocks()
        if self._yield_on_join and not self._agree(fits(size)):
            self._yield_history()
            history = staging_blocks()
        if not fits(size):
            lo, hi = (start + loan.local_rows) // alignment, div_ceil(start + size, alignment)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if fits(mid * alignment - start):
                    lo = mid
                else:
                    hi = mid
            size = lo * alignment - start
        size = self._rank_min(size)
        if size > loan.local_rows and not self._protect_history:
            # Return the bulk in one operation before the page claim, not one block per retry.
            per_page = _unit_bytes(self.page_units) + self.residency.page_bytes
            need = pages(size) * per_page + workspace(size) * g
            if need > self.page_units.blocks.spare * g:
                self._recall_prefill(need)
            self.lend_due = True
        return size

    def _recall_prefill(self, nbytes: int) -> bool:
        blocks = self.page_units.blocks
        short = nbytes - blocks.spare * blocks.granularity
        if self.experts is None or not self.experts.recall(
                max(1, div_ceil(short, self.experts.expert_row_bytes))):
            return False
        self.runtime_stats["expert_recalls"] += 1
        self.lend_due = True
        return True

    def prefill_capacity(self, layer_bytes: int, maximum: int) -> int:
        """Choose a depth after all current-wave and rider storage has been claimed."""
        blocks = self.page_units.blocks
        depth = 0
        if layer_bytes:
            lent = self._lent()
            for count in range(maximum, 0, -1):
                need = div_ceil(count * layer_bytes, blocks.granularity)
                if blocks.fits({}, lent, workspace=need):
                    depth = count
                    break
        return self._rank_min(depth)

    def _prefill_blocks(self, need: int) -> int:
        """Additional blocks required beyond those already held for this batch."""
        if not need:
            return 0
        arena = self.prefill_arena
        short = arena.live + need - arena.size - arena.borrowed
        return div_ceil(max(0, short), self.page_units.blocks.granularity)

    @contextmanager
    def prefill_storage(self, name: str, nbytes: int):
        """Borrow whole runtime blocks for the duration of one prefill wave."""
        blocks = self.page_units.blocks
        g = blocks.granularity
        if name not in self._prefill_storage:
            region = blocks.region(name, blocks.capacity_bytes)
            self._prefill_storage[name] = Units([(region, 0, g, g)])
        units = self._prefill_storage[name]
        if nbytes > blocks.total_bytes:
            raise RuntimeError(f"{name} exceeds the runtime pool")
        ids = np.arange(div_ceil(nbytes, g))
        while not units.acquire(ids):
            if not self._recall_prefill(len(ids) * g):
                raise RuntimeError(f"not enough free blocks for {name}")
        try:
            yield units.banks[0][0].tensor((nbytes,), (1,), torch.uint8)
        finally:
            units.release(ids)
            self.lend_due = True

    def lend(self, keep_pages: int) -> None:
        """Return blocks beyond the residents' expected growth to the expert cache."""
        if self.experts is None or not self.lend_due:
            return
        per_page = _unit_bytes(self.page_units) + (
            self.residency.page_bytes if self.residency is not None else 0)
        # Bound remapping until the last reply drains. Decode routes fill the slots.
        step = None
        if self.concurrent_host and self._residents:
            step = div_ceil(256 << 20, self.experts.expert_row_bytes)
        count = self._rank_min(self.experts.available_loan_slots(keep_pages * per_page, limit=step))
        self.lend_due = step is not None and count == step
        got = self.experts.lend(count, fill=step is None) if count else 0
        if not self._agree(got == count):  # another TP rank could not: take nothing
            self.experts.recall(got)
        elif got:
            self.runtime_stats[f"{self.experts.loan_kind}_loans"] += 1

    def _cold(self) -> dict:
        """Units -> ids of the cached data eviction could release now; read only."""
        ev = self.tree.reclaimable()
        pages = units_of(ev.kv, self.page_size).numpy()
        out = {self.page_units: pages, **self._lent()}
        if self.residency is not None:
            gpu = np.fromiter(self.residency.gpu, dtype=np.int64)
            out[self.residency.payload] = pages[np.isin(pages, gpu)]
        if len(ev.window):
            slots = self.swa_pool.window_units(ev.window).numpy()
            out[self.swa_pool.slot_units] = slots[slots > 0]
        if ev.states:
            out[self.linear_state_pool.units] = np.asarray(ev.states, dtype=np.int64)
        return out

    def _histories(self, joining):
        ps = self.page_size
        for uid, req in self._residents.items():
            if uid not in self._leases and req not in self.suspended:
                yield self.rows[req.table_idx, :req.cached_len:ps].numpy() // ps
        # Restores can overlap. Count a retry once, even before its row exists.
        pending = {uid: w.node for uid, w in self._restore_wait.items()}
        if joining is not None:
            uid, handle = joining
            pending[uid] = handle.node
        for node in pending.values():
            if node is not None and (path := self.tree.path_kv(node)):
                yield np.concatenate([units_of(part, ps).numpy() for part in path])

    def _claim(self, pages, window, states, table, payload_pages, reclaim_prefix, *, yield_first, workspace):
        pool, ps, out = self.linear_state_pool, self.page_size, {}
        blocks = self.page_units.blocks

        def build():
            claim = Claim()
            if workspace:
                units = self.prefill_arena.extension
                claim.add(units, np.arange(units.held, units.held + workspace))
            ids = self.free_slots[len(self.free_slots) - pages:] if pages else self.empty
            if len(ids) < pages:
                return None
            tokens = self._page_to_token(ids)
            claim.add(self.page_units, ids.numpy() // ps, lambda _: self._pop_pages(pages))
            if self.residency is not None:
                page_ids = ids.numpy() // ps
                count = pages if payload_pages is None else payload_pages
                writable = page_ids[-count:] if count else page_ids[:0]
                claim.add(self.residency.payload, writable,
                          lambda _: self.residency.allocated(page_ids, writable))
            if window is not None:
                locs = window(tokens).to(torch.int64)
                slots = self.swa_pool.next_slots(len(locs) // ps)
                if slots is None:
                    return None
                claim.add(self.swa_pool.slot_units, slots.numpy(),
                          lambda _: self.swa_pool.bind_slots(locs, slots))
            state = pool.peek(states) if states else []
            if state is None:
                return None
            if states:
                claim.add(pool.units, state, pool.take)
            row = table.peek() if table is not None else None
            if table is not None:
                if row is None:
                    return None
                for units in table.row_units:
                    claim.add(units, [row])
                claim.add(None, [row], lambda _: table.take(row))
            out.update(tokens=tokens, slots=state, row=row)
            return claim

        # Only prefix eviction frees logical IDs. For physical pressure on admission,
        # release the history this second reader would displace before recalling experts.
        yielded = False
        cold = None
        while True:
            claim = build()
            if claim is not None:
                deficit = blocks.acquire_or_shortfall(claim.plan)
                if not deficit:
                    break
                if yield_first:
                    yield_first = False
                    yielded = self.residency.evict_completed()
                    if yielded:
                        continue
                if self._protect_history:
                    keep = dict(claim.plan)[self.residency.payload]
                    if self.residency.reclaim(self._histories(reclaim_prefix), keep, deficit,
                                              protected=False):
                        yielded = True
                        continue
                if workspace and workspace > blocks.spare:
                    if self._recall_prefill(workspace * blocks.granularity):
                        continue
                if self._recall_experts(deficit):
                    continue
                if self._yield_on_join and self.residency.evict_completed():
                    yielded = True
                    continue
            if self._evict_any(ps):
                continue
            if self._protect_history and claim is not None:
                if self.residency.reclaim(self._histories(reclaim_prefix), keep, deficit, protected=True):
                    yielded = True
                    continue
            if self.exclusive_host and claim is not None:
                if cold is None:
                    cold = self._tree_pages(unlocked=True)
                    if reclaim_prefix is not None:
                        cold.update(units_of(reclaim_prefix[1].get_matched_indices(), ps).tolist())
                if self.residency.evict_one(cold, self.host_reader):
                    continue
            claim = None
            break
        # Agree on both the claim and whether any rank should lend released blocks.
        failed, relend, ready = 0, 1, 2
        result = self._rank_min(failed if claim is None else relend if yielded else ready)
        if result != ready and self.concurrent_host:
            self.lend_due = True
        if result == failed:
            if claim is not None:  # another TP rank could not: release, record nothing
                claim.release()
            return None
        try:
            claim.commit()
        except torch.OutOfMemoryError as exc:
            raise RuntimeError("allocation failed while committing shared cache ownership") from exc
        return out["tokens"], out["slots"], out["row"]

    def _pop_pages(self, pages: int) -> None:
        self.free_slots = self.free_slots[: len(self.free_slots) - pages]

    def _rank_min(self, value: int) -> int:
        """Each rank must admit the same work, even when local free space differs."""
        if self.tp_group is None:
            return value
        flag = torch.tensor([value], dtype=torch.int64)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=self.tp_group)
        return int(flag.item())

    def _agree(self, ok: bool) -> bool:
        return bool(self._rank_min(int(ok)))

    def _evict_any(self, tokens: int) -> bool:
        """Release one batch of unlocked cached prefix data; False when nothing is left now.
        Cached KV, states and windows without a host copy are copied out first; only what the
        host cannot hold even after its own eviction goes without one, and is counted."""
        if self.tree is None:
            return False
        kinds = [(self.tree.evict_kv, tokens), (self.tree.evict_states, 1)]
        if self.swa_paged:
            kinds.append((self.tree.evict_window, tokens))
        for evict, amount in kinds:
            ev = evict(amount)
            if ev.kv.numel() or ev.window.numel() or ev.states:
                self._release(ev)
                return True
        return self._evict_unbacked(tokens)

    def _evict_unbacked(self, tokens: int, *, idle: bool = False) -> bool:
        """Copy out the unlocked cached data that has no host copy; release, without one, only
        what the host cannot hold even after its own eviction (counted). False when nothing
        was released."""
        if not self.tree.backed_eviction or not (cold := self.tree.unbacked_cold()):
            return False
        parks = self._park_writes()
        due = self._backups_due
        full = self._backup_nodes([n for n in cold if id(n) not in parks], needed=True)
        for node in cold:
            if id(node) in parks:
                full += self._backup_nodes([node], needed=True, **parks[id(node)])
        # A refused backup frees no capacity later. Only queued or deferred copies do.
        self.backing_up |= self._backups_due > due
        if idle:
            # Dropping a missing link above held host data forces recomputation.
            # A real claim may still reclaim its GPU pages.
            full = [n for n in full if not n.held or n.host is not None]
        if not full:
            return False
        self.tree.uncopied = set(full)
        try:
            ev = self.tree.evict_kv(tokens)
            if not ev.kv.numel():
                ev = self.tree.evict_states(1)
            if not (ev.kv.numel() or ev.states) and self.swa_paged:
                ev = self.tree.evict_window(tokens)
        finally:
            self.tree.uncopied = set()
        self.runtime_stats["evicted_unbacked_tokens"] += int(ev.kv.numel() + ev.window.numel())
        self.runtime_stats["evicted_unbacked_states"] += len(ev.states)
        self._release(ev)
        return bool(ev.kv.numel() or ev.window.numel() or ev.states)

    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            pages = indices[::self.page_size]
            if self._deferred_pages is None:
                self._return_pages(pages)
            else:
                # Commit can repoint the page table view before the batch finishes.
                self._deferred_pages.append(pages.clone())

    def _return_pages(self, pages: torch.Tensor) -> None:
        if self.page_units is None:
            self.free_slots = torch.cat([self.free_slots, pages])
            return
        if self.residency is not None:
            self.residency.release(pages.numpy() // self.page_size)
        # Kept descending, the lowest page next (claims take the tail): live pages pack into
        # the fewest blocks. Inserted in place of a full sort: returns happen every step.
        free, back = self.free_slots.numpy()[::-1], np.sort(pages.numpy())
        self.free_slots = torch.from_numpy(
            np.insert(free, np.searchsorted(free, back), back)[::-1].copy())
        self.page_units.release(pages.numpy() // self.page_size)

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        if self.page_size == 1:
            return pages
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=pages.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)
    if len(allocation_info) <= _MAX_DIRECT_PAGE_TABLE_COPY_SEGMENTS:
        offset = 0
        for table_idx, first_page, last_page in allocation_info:
            first_pos, last_pos = first_page * page_size, last_page * page_size
            length = last_pos - first_pos
            page_table[table_idx, first_pos:last_pos].copy_(
                allocated[offset : offset + length]
            )
            offset += length
        assert offset == needed_tokens, "Mismatch in allocated tokens and copied tokens."
        return

    # Pinned only when there is a device to copy to asynchronously; CPU-only runs (unit tests,
    # a CPU CI runner) would otherwise raise instead of just doing a plain host allocation.
    pin = torch.cuda.is_available()
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=pin)
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=pin)
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])
        offset += length
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)
    assert allocated.dtype == page_table.dtype, (
        f"allocated dtype {allocated.dtype} != page_table dtype {page_table.dtype}"
    )
    page_table[table_idxs, offsets] = allocated


def _unit_bytes(units) -> int:
    """Bytes one unit of a shared-runtime unit kind takes across its banks; 0 without one."""
    return sum(length for *_, length in units.banks) if units else 0


def _storage_bytes(view: torch.Tensor) -> int:
    return view.numel() * view.element_size()
