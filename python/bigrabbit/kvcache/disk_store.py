"""Persistent L3 disk-backed prefix cache store.

Mirrors the component-level storage model of ``HostStore`` (``paged``, ``window``, and
``boundary_state``) on POSIX filesystems so cached radix prefixes survive engine restarts
and host-tier eviction.

Design invariants:
- Opt-in only (disabled when ``budget == 0``).
- Model/revision/layout fingerprint is validated via ``manifest.json`` on startup; any
  mismatch rejects and clears incompatible cached files so inference falls back cleanly.
- All file writes are atomic (write temp file in same directory + ``os.replace``).
- Background writer and reader threads perform file I/O off the scheduler hot path without
  mutating ``RadixCache`` or ``HostStore`` directly; completions are applied on the
  scheduler thread in ``poll()`` / ``flush()``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import msgpack
import torch

from bigrabbit.utils import init_logger

if TYPE_CHECKING:
    from bigrabbit.kvcache.prefix_store import Component, HostCopy, HostSpan
    from bigrabbit.kvcache.radix_cache import RadixCache, TreeNode

logger = init_logger(__name__)

MANIFEST_VERSION = 1
META_VERSION = 1


def _atomic_write_bytes(target: Path, data: bytes | bytearray | memoryview, *, fsync: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_host_spans_atomic(target: Path, spans: list[HostSpan], rows: list[int], expected_units: int) -> int:
    """Write ``spans`` in canonical view-major order to ``target`` atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid4().hex[:8]}")
    written = 0
    expected_bytes = expected_units * sum(rows)
    try:
        with open(tmp, "wb") as f:
            for family, row_bytes in enumerate(rows):
                if row_bytes <= 0:
                    continue
                for span in spans:
                    for base in span.copy.spans(span.start, span.count):
                        for chunk in base.copy.view(family, base.start, base.count):
                            arr = chunk.numpy()
                            f.write(arr)
                            written += int(arr.nbytes)
            if written != expected_bytes:
                raise IOError(f"disk cache write size mismatch for {target}: {written} != {expected_bytes}")
            f.flush()
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return written


def _read_disk_span_into_copy(span: DiskSpan, dst_copy: HostCopy) -> int:
    """Read ``span`` directly into ``dst_copy``'s ``HostStore`` buffer."""
    entry = span.entry
    if not entry.path.is_file():
        raise FileNotFoundError(entry.path)
    actual_size = entry.path.stat().st_size
    if actual_size != entry.nbytes:
        raise IOError(f"corrupted disk blob {entry.path}: size {actual_size} != {entry.nbytes}")
    total_read = 0
    view_offset = 0
    with open(entry.path, "rb") as f:
        for family, row_bytes in enumerate(entry.rows):
            if row_bytes > 0 and span.count > 0:
                f.seek(view_offset + span.start * row_bytes)
                for dst in dst_copy.view(family, 0, span.count):
                    arr = dst.numpy()
                    need = dst.numel()
                    n = f.readinto(arr)
                    if n != need:
                        raise EOFError(f"short read on {entry.path}: {n} != {need}")
                    total_read += int(n)
            view_offset += entry.units * row_bytes
    return total_read


def _node_hash(group: str, prefix_tokens: torch.Tensor) -> str:
    h = hashlib.sha256()
    g_bytes = group.encode("utf-8")
    h.update(len(g_bytes).to_bytes(4, "little"))
    h.update(g_bytes)
    arr = prefix_tokens.to(torch.int64).cpu().contiguous().numpy()
    h.update(len(arr).to_bytes(8, "little"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _path_prefix_tokens(node: TreeNode) -> torch.Tensor:
    parts = []
    cur = node
    while cur is not None and not cur.is_root():
        parts.append(cur.key.to(torch.int64).cpu())
        cur = cur.parent
    if not parts:
        return torch.empty(0, dtype=torch.int64)
    parts.reverse()
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def model_fingerprint_from_config(config) -> dict:
    """Build a JSON-serializable model/revision/architecture fingerprint from ``EngineConfig``."""
    model_path = getattr(config, "model_path", None)
    resolved_path = os.path.realpath(model_path) if model_path and os.path.exists(model_path) else model_path
    tp_info = getattr(config, "tp_info", None)
    fp: dict = {
        "model_path": resolved_path,
        "dtype": str(getattr(config, "dtype", None)),
        "kv_dtype": str(getattr(config, "kv_dtype", "auto")),
        "tp_size": int(getattr(tp_info, "size", 1)) if tp_info is not None else 1,
        "tp_rank": int(getattr(tp_info, "rank", 0)) if tp_info is not None else 0,
    }
    revision = None
    try:
        hf = getattr(config, "hf_config", None)
        if hf is not None:
            revision = getattr(hf, "_commit_hash", None)
    except Exception:
        hf = None
    if revision is None and resolved_path and os.path.exists(resolved_path):
        cfg_file = os.path.join(resolved_path, "config.json") if os.path.isdir(resolved_path) else resolved_path
        try:
            st = os.stat(cfg_file)
            if os.path.isdir(resolved_path):
                with open(cfg_file, "rb") as f:
                    revision = f"sha256:{hashlib.sha256(f.read()).hexdigest()[:16]}"
            else:
                revision = f"stat:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            pass
    fp["revision"] = revision

    try:
        mc = getattr(config, "model_config", None)
    except Exception:
        mc = None
    if mc is not None:
        fp["model_type"] = getattr(mc, "model_type", None)
        fp["vocab_size"] = getattr(mc, "vocab_size", None)
        fp["hidden_size"] = getattr(mc, "hidden_size", None)
        fp["num_layers"] = getattr(mc, "num_layers", None)
        rotary = getattr(mc, "rotary_config", None)
        if rotary is not None:
            fp["rotary"] = {
                "head_dim": getattr(rotary, "head_dim", None),
                "rotary_dim": getattr(rotary, "rotary_dim", None),
                "base": getattr(rotary, "base", None),
                "scaling": getattr(rotary, "scaling", None),
            }
    return fp


def build_cache_fingerprint(
    components: dict,
    page_size: int,
    *,
    sliding_window_size: int | None = None,
    has_state: bool = False,
    model_fingerprint: dict | None = None,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> dict:
    """Build the full persistent-cache compatibility fingerprint (model + tensor ABI)."""
    comp_sigs = []
    for comp in (*components["paged"], components.get("window"), components.get("state")):
        if comp is None:
            continue
        views = comp.views()
        comp_sigs.append({
            "name": comp.name,
            "storage_kind": comp.storage_kind,
            "row_bytes": [int(r) for r in comp.row_bytes()],
            "views": [[list(v.shape[1:]), str(v.dtype)] for v in views],
        })
    fp = {
        "format_version": MANIFEST_VERSION,
        "page_size": int(page_size),
        "has_window": components.get("window") is not None,
        "sliding_window_size": int(sliding_window_size) if sliding_window_size is not None else None,
        "has_state": bool(has_state),
        "tp_size": int(tp_size),
        "tp_rank": int(tp_rank),
        "components": comp_sigs,
    }
    if model_fingerprint:
        fp["model"] = dict(model_fingerprint)
    return fp


class DiskEntry:
    """One serialized component blob on disk; spans of split nodes share it via refcount."""

    def __init__(
        self,
        entry_id: str,
        comp_name: str,
        units: int,
        rows: tuple[int, ...],
        path: Path,
        *,
        refs: int = 1,
        on_free: Callable[[DiskEntry], None] | None = None,
    ) -> None:
        self.entry_id = entry_id
        self.comp_name = comp_name
        self.units = units
        self.rows = tuple(int(r) for r in rows)
        self.nbytes = int(units) * sum(self.rows)
        self.path = path
        self.refs = refs
        self.on_free = on_free

    def release(self) -> None:
        self.refs -= 1
        if self.refs == 0 and self.on_free is not None:
            self.on_free(self)


@dataclass(frozen=True)
class DiskSpan:
    """Slice of ``count`` storage units starting at ``start`` within a ``DiskEntry``."""

    entry: DiskEntry
    start: int
    count: int

    def split(self, k: int) -> tuple[DiskSpan, DiskSpan]:
        self.entry.refs += 1
        return (
            DiskSpan(self.entry, self.start, k),
            DiskSpan(self.entry, self.start + k, self.count - k),
        )

    @property
    def nbytes(self) -> int:
        return self.count * sum(self.entry.rows)

    def release(self) -> None:
        self.entry.release()


def _span_to_meta(comp_name: str, span: DiskSpan) -> dict:
    return {
        "eid": span.entry.entry_id,
        "comp": comp_name,
        "start": int(span.start),
        "count": int(span.count),
        "units": int(span.entry.units),
        "rows": list(span.entry.rows),
        "nbytes": int(span.entry.nbytes),
    }


def _meta_of_node(
    node: TreeNode,
    *,
    node_id: str,
    parent_id: str,
    prompt_end_id: str | None,
    components: dict,
) -> dict:
    paged = components["paged"]
    win_comp = components.get("window")
    state_comp = components.get("state")
    return {
        "v": META_VERSION,
        "node_id": node_id,
        "parent_id": parent_id,
        "group": getattr(node, "disk_group", ""),
        "key_dtype": "int32" if node.key.dtype == torch.int32 else "int64",
        "key_bytes": node.key.cpu().contiguous().numpy().tobytes(),
        "length": int(node.length),
        "purpose": node.purpose,
        "prompt_end_id": prompt_end_id,
        "tic": int(node.tic),
        "disk": ([_span_to_meta(c.name, s) for c, s in zip(paged, node.disk, strict=True)]
                 if node.disk is not None else None),
        "disk_window": ([_span_to_meta(win_comp.name, s) for s in node.disk_window]
                        if node.disk_window is not None and win_comp is not None else None),
        "disk_state": ([_span_to_meta(state_comp.name, s) for s in node.disk_state]
                       if node.disk_state is not None and state_comp is not None else None),
    }


@dataclass(eq=False)
class DiskRestorePlan:
    """In-flight Disk -> Host staging plan for one target node."""

    node: TreeNode
    kv: list[tuple[TreeNode, int, list[DiskSpan]]]
    window: list[tuple[TreeNode, int, DiskSpan]]
    state: tuple[TreeNode, DiskSpan] | None
    marked: list[tuple[TreeNode, int]]
    host_kv: list[list[HostCopy]]
    host_window: list[list[HostCopy]]
    host_state: list[HostCopy] | None
    tokens: int


class DiskStore:
    """Persistent disk store for radix prefix-cache nodes and their components."""

    def __init__(
        self,
        root_dir: str | Path,
        budget: int,
        fingerprint: dict,
        *,
        rank: int = 0,
        min_tokens: int = 1024,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.rank = int(rank)
        self.rank_dir = self.root_dir / f"rank_{self.rank}"
        self.blobs_dir = self.rank_dir / "blobs"
        self.nodes_dir = self.rank_dir / "nodes"
        self.manifest_path = self.rank_dir / "manifest.json"
        self.budget = int(budget)
        self.min_tokens = int(min_tokens)
        self.fingerprint = fingerprint
        self.used = 0
        self._entries: dict[str, DiskEntry] = {}
        self.stats = {
            "disk_written_bytes": 0,
            "disk_read_bytes": 0,
            "disk_evicted_bytes": 0,
            "disk_hits": 0,
            "disk_rejected_files": 0,
        }

        self._lock = threading.Lock()
        self._write_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefix-disk-write")
        self._read_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefix-disk-read")
        self._pending_write_futures: set[Future] = set()
        self._pending_read_futures: set[Future] = set()
        self._pending_nodes: set[int] = set()
        self._inflight_write_bytes = 0
        self._completed_writes: deque = deque()
        self._failed_writes: deque = deque()
        self._completed_reads: deque = deque()
        self._closed = False

        self._validate_or_reset_manifest()

    def _clean_tmp_files(self) -> None:
        for d in (self.rank_dir, self.blobs_dir, self.nodes_dir):
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if ".tmp." in p.name:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _wipe_contents(self) -> int:
        removed = 0
        for d in (self.blobs_dir, self.nodes_dir):
            if not d.is_dir():
                continue
            for p in d.iterdir():
                try:
                    if p.is_file() or p.is_symlink():
                        p.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    pass
        return removed

    def _validate_or_reset_manifest(self) -> None:
        self.rank_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        self._clean_tmp_files()

        valid = False
        if self.manifest_path.is_file():
            try:
                doc = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                valid = (
                    isinstance(doc, dict)
                    and doc.get("version") == MANIFEST_VERSION
                    and doc.get("fingerprint") == self.fingerprint
                )
            except Exception as exc:
                logger.warning_rank0(f"Disk prefix cache manifest unreadable ({exc}); clearing cache")
        if not valid:
            if self.manifest_path.exists():
                logger.warning_rank0("Disk prefix cache fingerprint mismatch; clearing incompatible entries")
            removed = self._wipe_contents()
            self.stats["disk_rejected_files"] += removed
            _atomic_write_bytes(
                self.manifest_path,
                json.dumps({"version": MANIFEST_VERSION, "fingerprint": self.fingerprint}, sort_keys=True).encode("utf-8"),
                fsync=True,
            )

    def _on_entry_freed(self, entry: DiskEntry) -> None:
        self._entries.pop(entry.entry_id, None)
        self.used = max(0, self.used - entry.nbytes)
        try:
            entry.path.unlink(missing_ok=True)
        except OSError:
            pass

    @property
    def has_pending_writes(self) -> bool:
        with self._lock:
            return bool(self._pending_write_futures or self._completed_writes or self._failed_writes)

    @property
    def has_pending_reads(self) -> bool:
        with self._lock:
            return bool(self._pending_read_futures or self._completed_reads)

    @property
    def inflight_bytes(self) -> int:
        with self._lock:
            return self._inflight_write_bytes

    def is_writing(self, node: TreeNode) -> bool:
        return id(node) in self._pending_nodes

    def load_into_tree(
        self,
        tree: RadixCache,
        components: dict,
        page_size: int,
        tp_group=None,
        evict_cb: Callable[[Callable[[], bool]], None] | None = None,
    ) -> int:
        """Scan persisted ``.meta`` files and reconstruct disk-backed ``TreeNode``s in ``tree``."""
        from bigrabbit.kvcache.radix_cache import TreeNode

        paged = components["paged"]
        win_comp = components.get("window")
        state_comp = components.get("state")
        comp_rows = {c.name: c.row_bytes() for c in (*paged, win_comp, state_comp) if c is not None}

        records: dict[str, dict] = {}
        bad_meta_paths: list[Path] = []
        for meta_path in sorted(self.nodes_dir.glob("*.meta")):
            try:
                raw = msgpack.unpackb(meta_path.read_bytes(), raw=False)
                if not isinstance(raw, dict) or raw.get("v") != META_VERSION:
                    raise ValueError("unsupported meta version")
                node_id = str(raw["node_id"])
                if not isinstance(raw["parent_id"], str):
                    raise ValueError("bad parent_id")
                key_dtype = raw["key_dtype"]
                if key_dtype not in ("int32", "int64"):
                    raise ValueError(f"bad key_dtype {key_dtype}")
                length = int(raw["length"])
                if length <= 0 or length % page_size != 0:
                    raise ValueError(f"unaligned length {length}")
                key_bytes = raw["key_bytes"]
                itemsize = 4 if key_dtype == "int32" else 8
                if len(key_bytes) != length * itemsize:
                    raise ValueError("key_bytes length mismatch")
                units = length // page_size

                def _validate_spans(recs, expected_comps, expected_units=units):
                    if recs is None:
                        return True
                    if len(recs) != len(expected_comps):
                        return False
                    for r, c in zip(recs, expected_comps):
                        if c is None or r.get("comp") != c.name:
                            return False
                        if [int(x) for x in r.get("rows", ())] != [int(x) for x in comp_rows[c.name]]:
                            return False
                        blob = self.blobs_dir / f"{r['eid']}.bin"
                        exp_nbytes = int(r["units"]) * sum(comp_rows[c.name])
                        if int(r["nbytes"]) != exp_nbytes or not blob.is_file() or blob.stat().st_size != exp_nbytes:
                            return False
                        if int(r["start"]) < 0 or int(r["count"]) <= 0 or int(r["start"]) + int(r["count"]) > int(r["units"]):
                            return False
                        if c is not state_comp and int(r["count"]) != expected_units:
                            return False
                        if c is state_comp and int(r["count"]) != 1:
                            return False
                    return True

                if raw.get("disk") is None or not _validate_spans(raw.get("disk"), paged):
                    raise ValueError("invalid disk kv spans")
                if not _validate_spans(raw.get("disk_window"), [win_comp] if win_comp else []):
                    raise ValueError("invalid disk window spans")
                if not _validate_spans(raw.get("disk_state"), [state_comp] if state_comp else []):
                    raise ValueError("invalid disk state spans")
                if tree.has_state and raw.get("disk_state") is None and not any(
                    r.get("parent_id") == node_id for r in records.values()
                ):
                    pass  # checked after tree linking via _reclaim_dead
                records[node_id] = raw
            except Exception:
                bad_meta_paths.append(meta_path)

        for p in bad_meta_paths:
            self.stats["disk_rejected_files"] += 1
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

        # Keep only nodes whose ancestor chain back to root is intact.
        children_by_parent: dict[str, list[str]] = {}
        for nid, rec in records.items():
            children_by_parent.setdefault(str(rec["parent_id"]), []).append(nid)

        reachable: list[dict] = []
        queue = deque(children_by_parent.get("", []))
        while queue:
            nid = queue.popleft()
            rec = records.get(nid)
            if rec is None:
                continue
            reachable.append(rec)
            queue.extend(children_by_parent.get(nid, []))

        reachable_ids = {str(r["node_id"]) for r in reachable}
        for nid in list(records.keys()):
            if nid not in reachable_ids:
                self.stats["disk_rejected_files"] += 1
                try:
                    (self.nodes_dir / f"{nid}.meta").unlink(missing_ok=True)
                except OSError:
                    pass

        if tp_group is not None:
            all_ids = [None] * tp_group.size()
            torch.distributed.all_gather_object(all_ids, reachable_ids, group=tp_group)
            common = set.intersection(*all_ids) if all_ids else set()
            reachable = [r for r in reachable if str(r["node_id"]) in common]
            # Re-filter reachability in case a parent was missing on another rank.
            common_children: dict[str, list[str]] = {}
            by_id = {str(r["node_id"]): r for r in reachable}
            for r in reachable:
                common_children.setdefault(str(r["parent_id"]), []).append(str(r["node_id"]))
            filtered: list[dict] = []
            q = deque(common_children.get("", []))
            while q:
                nid = q.popleft()
                if nid in by_id:
                    filtered.append(by_id[nid])
                    q.extend(common_children.get(nid, []))
            reachable = filtered

        def _get_or_create_entry(span_rec: dict) -> DiskEntry:
            eid = str(span_rec["eid"])
            entry = self._entries.get(eid)
            if entry is None:
                entry = DiskEntry(
                    eid,
                    str(span_rec["comp"]),
                    int(span_rec["units"]),
                    tuple(int(x) for x in span_rec["rows"]),
                    self.blobs_dir / f"{eid}.bin",
                    refs=0,
                    on_free=self._on_entry_freed,
                )
                self._entries[eid] = entry
                self.used += entry.nbytes
            entry.refs += 1
            return entry

        def _make_spans(recs: list[dict] | None) -> list[DiskSpan] | None:
            if recs is None:
                return None
            out = []
            for r in recs:
                entry = _get_or_create_entry(r)
                out.append(DiskSpan(entry, int(r["start"]), int(r["count"])))
            return out

        created_nodes: dict[str, TreeNode] = {}
        for rec in reachable:
            nid = str(rec["node_id"])
            pid = str(rec["parent_id"])
            group = str(rec.get("group", ""))
            dtype = torch.int32 if rec["key_dtype"] == "int32" else torch.int64
            key = torch.frombuffer(bytearray(rec["key_bytes"]), dtype=dtype).clone().to(tree.device)
            parent = tree._root(group) if pid == "" else created_nodes[pid]
            node = TreeNode(key, None, 0)
            node.window_freed = True
            node.purpose = rec.get("purpose")
            node.disk_node_id = nid
            node.disk_group = group
            node.disk = _make_spans(rec["disk"])
            node.disk_window = _make_spans(rec.get("disk_window"))
            node.disk_state = _make_spans(rec.get("disk_state"))
            if node.disk_state is not None:
                tree.disk_states += 1
            tree._link(node, parent)
            created_nodes[nid] = node

        # Restore prompt_end links and preserve LRU tic order across restarts.
        for rec in reachable:
            pe_id = rec.get("prompt_end_id")
            if pe_id and pe_id in created_nodes:
                created_nodes[str(rec["node_id"])].prompt_end = created_nodes[pe_id]

        # Re-assign monotonic tics matching saved LRU order so new writes sort newer.
        tic_by_id = {str(r["node_id"]): int(r.get("tic", 0)) for r in reachable}
        for nid, node in sorted(created_nodes.items(), key=lambda item: tic_by_id.get(item[0], 0)):
            node.tic = tree._tick()
            if node.disk_state is not None:
                node.state_tic = node.tic

        # Prune any dead leaves (e.g. missing state/window).
        for node in sorted(created_nodes.values(), key=lambda n: -len(tree._path(n))):
            if tree._attached(node):
                tree._reclaim_dead(node, tree._released)
        tree.take_released()

        # Remove orphaned blobs not referenced by any surviving node.
        for blob in list(self.blobs_dir.glob("*.bin")):
            eid = blob.stem
            if eid not in self._entries:
                self.stats["disk_rejected_files"] += 1
                try:
                    blob.unlink(missing_ok=True)
                except OSError:
                    pass

        self._sync_deleted_nodes(tree)

        if self.used > self.budget and evict_cb is not None:
            before = self.used
            evict_cb(lambda: self.used <= self.budget)
            self.stats["disk_evicted_bytes"] += max(0, before - self.used)
            self._sync_deleted_nodes(tree)

        return sum(1 for n in created_nodes.values() if tree._attached(n))

    def _group_of_node(self, tree: RadixCache, node: TreeNode) -> str:
        cur = node
        while cur.parent is not None:
            cur = cur.parent
        for group, root in tree.roots.items():
            if root is cur:
                return group
        return getattr(node, "disk_group", "")

    def _plan_node_writes(
        self,
        node: TreeNode,
        tree: RadixCache,
        components: dict,
        evict_cb: Callable[[Callable[[], bool]], None] | None,
    ) -> list[dict]:
        """Collect unpersisted ancestors + ``node`` along root->node path if eligible."""
        path = tree._path(node)
        if not path:
            return []
        prefix_len = sum(n.length for n in path)
        if prefix_len < self.min_tokens:
            return []

        paged = components["paged"]
        win_comp = components.get("window")
        state_comp = components.get("state")
        group = self._group_of_node(tree, node)

        # Ensure every ancestor has host or disk data before persisting descendants.
        for anc in path:
            if anc.host is None and anc.disk is None:
                return []
            if len(anc.host or ()) != len(paged) and anc.disk is None:
                return []

        jobs = []
        prefix_parts: list[torch.Tensor] = []
        parent_id = ""
        for anc in path:
            prefix_parts.append(anc.key.to(torch.int64).cpu())
            full_prefix = prefix_parts[0] if len(prefix_parts) == 1 else torch.cat(prefix_parts)
            anc_id = _node_hash(group, full_prefix)

            if self.is_writing(anc):
                parent_id = anc_id
                continue

            need_kv = anc.host is not None and anc.disk is None
            need_win = anc.host_window is not None and anc.disk_window is None and win_comp is not None
            need_state = anc.host_state is not None and anc.disk_state is None and state_comp is not None
            if not (need_kv or need_win or need_state):
                if anc.disk_node_id is None:
                    anc.disk_node_id = anc_id
                anc.disk_group = group
                parent_id = anc_id
                continue

            specs: list[tuple[str, str, list[HostSpan], list[int], int]] = []
            need_bytes = 0
            units = anc.length // tree.page_size
            if need_kv:
                for comp, span in zip(paged, anc.host, strict=True):
                    rows = comp.row_bytes()
                    specs.append(("disk", comp.name, [span], rows, units))
                    need_bytes += units * sum(rows)
            if need_win:
                rows = win_comp.row_bytes()
                specs.append(("disk_window", win_comp.name, list(anc.host_window), rows, units))
                need_bytes += units * sum(rows)
            if need_state:
                rows = state_comp.row_bytes()
                specs.append(("disk_state", state_comp.name, list(anc.host_state), rows, 1))
                need_bytes += sum(rows)

            if need_bytes > self.budget:
                return jobs

            if self.used + self._inflight_write_bytes + need_bytes > self.budget:
                if evict_cb is not None:
                    before = self.used
                    evict_cb(lambda nb=need_bytes: self.used + self._inflight_write_bytes + nb <= self.budget)
                    self.stats["disk_evicted_bytes"] += max(0, before - self.used)
                if self.used + self._inflight_write_bytes + need_bytes > self.budget:
                    return jobs

            # Pin underlying HostCopy objects on the scheduler thread before handing to worker.
            pinned_copies: list[HostCopy] = []
            for _, _, spans, _, _ in specs:
                for span in spans:
                    for base in span.copy.spans(span.start, span.count):
                        base.copy.refs += 1
                        pinned_copies.append(base.copy)

            prompt_end_id = None
            if anc.prompt_end is not None and not anc.prompt_end.is_root():
                prompt_end_id = anc.prompt_end.disk_node_id or _node_hash(
                    group, _path_prefix_tokens(anc.prompt_end))

            anc.disk_group = group
            jobs.append({
                "node": anc,
                "node_id": anc_id,
                "parent_id": parent_id,
                "group": group,
                "key_dtype": "int32" if anc.key.dtype == torch.int32 else "int64",
                "key_bytes": anc.key.cpu().contiguous().numpy().tobytes(),
                "length": int(anc.length),
                "units": int(units),
                "purpose": anc.purpose,
                "prompt_end_id": prompt_end_id,
                "tic": int(anc.tic),
                "specs": specs,
                "pinned_copies": pinned_copies,
                "need_bytes": need_bytes,
                "existing_disk": [_span_to_meta(c.name, s) for c, s in zip(paged, anc.disk)] if (not need_kv and anc.disk is not None) else None,
                "existing_win": [_span_to_meta(win_comp.name, s) for s in anc.disk_window] if (not need_win and anc.disk_window is not None and win_comp is not None) else None,
                "existing_state": [_span_to_meta(state_comp.name, s) for s in anc.disk_state] if (not need_state and anc.disk_state is not None and state_comp is not None) else None,
            })
            parent_id = anc_id
        return jobs

    def _run_write_job(self, job: dict) -> None:
        created_blobs: list[Path] = []
        try:
            by_attr: dict[str, list[dict]] = {}
            for attr, comp_name, spans, rows, units in job["specs"]:
                eid = uuid4().hex
                blob_path = self.blobs_dir / f"{eid}.bin"
                nbytes = _write_host_spans_atomic(blob_path, spans, rows, units)
                created_blobs.append(blob_path)
                by_attr.setdefault(attr, []).append({
                    "eid": eid,
                    "comp": comp_name,
                    "start": 0,
                    "count": units,
                    "units": units,
                    "rows": list(rows),
                    "nbytes": nbytes,
                    "path": blob_path,
                })
            meta = {
                "v": META_VERSION,
                "node_id": job["node_id"],
                "parent_id": job["parent_id"],
                "group": job["group"],
                "key_dtype": job["key_dtype"],
                "key_bytes": job["key_bytes"],
                "length": job["length"],
                "purpose": job["purpose"],
                "prompt_end_id": job["prompt_end_id"],
                "tic": job["tic"],
                "disk": by_attr.get("disk", job["existing_disk"]),
                "disk_window": by_attr.get("disk_window", job["existing_win"]),
                "disk_state": by_attr.get("disk_state", job["existing_state"]),
            }
            meta_bytes = msgpack.packb(
                {
                    **meta,
                    **{
                        k: ([{kk: vv for kk, vv in item.items() if kk != "path"} for item in v]
                            if v is not None else None)
                        for k, v in (("disk", meta["disk"]), ("disk_window", meta["disk_window"]),
                                     ("disk_state", meta["disk_state"]))
                    },
                },
                use_bin_type=True,
            )
            _atomic_write_bytes(self.nodes_dir / f"{job['node_id']}.meta", meta_bytes)
            with self._lock:
                self._completed_writes.append((job, by_attr))
        except BaseException as exc:
            for p in created_blobs:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            with self._lock:
                self._failed_writes.append((job, exc))

    def enqueue_node(
        self,
        node: TreeNode,
        tree: RadixCache,
        components: dict,
        evict_cb: Callable[[Callable[[], bool]], None] | None = None,
    ) -> bool:
        """Schedule asynchronous write-back of ``node`` (and unpersisted ancestors) to disk."""
        if self._closed or self.budget <= 0:
            return False
        jobs = self._plan_node_writes(node, tree, components, evict_cb)
        if not jobs:
            return False
        for job in jobs:
            self._pending_nodes.add(id(job["node"]))
            with self._lock:
                self._inflight_write_bytes += job["need_bytes"]
            fut = self._write_executor.submit(self._run_write_job, job)
            with self._lock:
                self._pending_write_futures.add(fut)
            fut.add_done_callback(lambda f: self._discard_future(self._pending_write_futures, f))
        return True

    def spill_node_sync(
        self,
        node: TreeNode,
        tree: RadixCache,
        components: dict,
        evict_cb: Callable[[Callable[[], bool]], None] | None = None,
    ) -> bool:
        """Ensure ``node`` is persisted to disk synchronously before its host RAM is freed."""
        if self._closed or self.budget <= 0:
            return False
        if self.enqueue_node(node, tree, components, evict_cb):
            self.flush(tree, components, evict_cb)
            return True
        if self.is_writing(node):
            self.flush(tree, components, evict_cb)
            return True
        return False

    def _discard_future(self, target_set: set[Future], fut: Future) -> None:
        with self._lock:
            target_set.discard(fut)

    def start_read(self, plan: DiskRestorePlan) -> None:
        """Submit asynchronous disk -> host read for ``plan``."""
        def _run():
            read_bytes = 0
            try:
                for (_, _, disk_spans), host_copies in zip(plan.kv, plan.host_kv, strict=True):
                    for span, hcopy in zip(disk_spans, host_copies, strict=True):
                        read_bytes += _read_disk_span_into_copy(span, hcopy)
                for (_, _, span), host_copies in zip(plan.window, plan.host_window, strict=True):
                    read_bytes += _read_disk_span_into_copy(span, host_copies[0])
                if plan.state is not None and plan.host_state is not None:
                    _, span = plan.state
                    read_bytes += _read_disk_span_into_copy(span, plan.host_state[0])
                with self._lock:
                    self._completed_reads.append((plan, read_bytes, None))
            except BaseException as exc:
                with self._lock:
                    self._completed_reads.append((plan, read_bytes, exc))

        fut = self._read_executor.submit(_run)
        with self._lock:
            self._pending_read_futures.add(fut)
        fut.add_done_callback(lambda f: self._discard_future(self._pending_read_futures, f))

    def _attach_written_entries(
        self,
        tree: RadixCache,
        components: dict,
        job: dict,
        by_attr: dict[str, list[dict]],
    ) -> None:
        node: TreeNode = job["node"]
        if not tree._attached(node):
            for attr_list in by_attr.values():
                for rec in attr_list:
                    try:
                        rec["path"].unlink(missing_ok=True)
                    except OSError:
                        pass
            try:
                (self.nodes_dir / f"{job['node_id']}.meta").unlink(missing_ok=True)
            except OSError:
                pass
            return

        entries_by_attr: dict[str, list[DiskEntry]] = {}
        for attr, recs in by_attr.items():
            entries = []
            for rec in recs:
                entry = DiskEntry(
                    rec["eid"],
                    rec["comp"],
                    rec["units"],
                    tuple(rec["rows"]),
                    rec["path"],
                    refs=1,
                    on_free=self._on_entry_freed,
                )
                self._entries[entry.entry_id] = entry
                self.used += entry.nbytes
                self.stats["disk_written_bytes"] += entry.nbytes
                entries.append(entry)
            entries_by_attr[attr] = entries

        units = job["units"]
        pieces = tree._pieces(node, units)
        for attr in ("disk", "disk_window"):
            entries = entries_by_attr.get(attr)
            if not entries:
                continue
            for e in entries:
                e.refs += len(pieces) - 1
            for piece, start, count in pieces:
                setattr(piece, attr, [DiskSpan(e, start, count) for e in entries])
                piece.disk_group = job["group"]
        state_entries = entries_by_attr.get("disk_state")
        if state_entries:
            node.disk_state = [DiskSpan(e, 0, 1) for e in state_entries]
            tree.disk_states += 1

        if len(pieces) > 1:
            for piece, _, _ in pieces:
                piece.disk_dirty = True
            tree.dirty_disk_nodes.update(p for p, _, _ in pieces)
        else:
            node.disk_node_id = job["node_id"]
            node.disk_dirty = False

    def _sync_deleted_nodes(self, tree: RadixCache) -> None:
        while tree.deleted_disk_nodes:
            nid = tree.deleted_disk_nodes.pop()
            try:
                (self.nodes_dir / f"{nid}.meta").unlink(missing_ok=True)
            except OSError:
                pass

    def _sync_dirty_nodes(self, tree: RadixCache, components: dict) -> None:
        if not tree.dirty_disk_nodes:
            return
        dirty = list(tree.dirty_disk_nodes)
        tree.dirty_disk_nodes.clear()
        for node in dirty:
            node.disk_dirty = False
            if not tree._attached(node) or (node.disk is None and node.disk_window is None and node.disk_state is None):
                if node.disk_node_id is not None:
                    try:
                        (self.nodes_dir / f"{node.disk_node_id}.meta").unlink(missing_ok=True)
                    except OSError:
                        pass
                    node.disk_node_id = None
                continue
            group = self._group_of_node(tree, node)
            node.disk_group = group
            nid = _node_hash(group, _path_prefix_tokens(node))
            if node.disk_node_id is not None and node.disk_node_id != nid:
                try:
                    (self.nodes_dir / f"{node.disk_node_id}.meta").unlink(missing_ok=True)
                except OSError:
                    pass
            node.disk_node_id = nid
            parent_id = ""
            if node.parent is not None and not node.parent.is_root():
                parent_id = node.parent.disk_node_id or _node_hash(group, _path_prefix_tokens(node.parent))
            prompt_end_id = None
            if node.prompt_end is not None and not node.prompt_end.is_root():
                prompt_end_id = node.prompt_end.disk_node_id or _node_hash(
                    group, _path_prefix_tokens(node.prompt_end))
            meta = _meta_of_node(
                node,
                node_id=nid,
                parent_id=parent_id,
                prompt_end_id=prompt_end_id,
                components=components,
            )
            _atomic_write_bytes(
                self.nodes_dir / f"{nid}.meta",
                msgpack.packb(meta, use_bin_type=True),
            )

    def poll(
        self,
        tree: RadixCache,
        components: dict,
        evict_cb: Callable[[Callable[[], bool]], None] | None = None,
    ) -> list[tuple[DiskRestorePlan, int, BaseException | None]]:
        """Apply completed background writes/reads on the scheduler thread."""
        with self._lock:
            done_writes = list(self._completed_writes)
            self._completed_writes.clear()
            failed_writes = list(self._failed_writes)
            self._failed_writes.clear()
            done_reads = list(self._completed_reads)
            self._completed_reads.clear()

        for job, exc in failed_writes:
            logger.warning_rank0(f"Disk prefix write failed for {job['node_id']}: {exc}")
            self._pending_nodes.discard(id(job["node"]))
            with self._lock:
                self._inflight_write_bytes = max(0, self._inflight_write_bytes - job["need_bytes"])
            for copy in job["pinned_copies"]:
                copy.release()

        for job, by_attr in done_writes:
            self._pending_nodes.discard(id(job["node"]))
            with self._lock:
                self._inflight_write_bytes = max(0, self._inflight_write_bytes - job["need_bytes"])
            for copy in job["pinned_copies"]:
                copy.release()
            self._attach_written_entries(tree, components, job, by_attr)

        if (done_writes or failed_writes) and self.used > self.budget and evict_cb is not None:
            before = self.used
            evict_cb(lambda: self.used <= self.budget)
            self.stats["disk_evicted_bytes"] += max(0, before - self.used)

        self._sync_deleted_nodes(tree)
        self._sync_dirty_nodes(tree, components)

        for _, read_bytes, exc in done_reads:
            if exc is None:
                self.stats["disk_read_bytes"] += read_bytes
                self.stats["disk_hits"] += 1
            else:
                self.stats["disk_rejected_files"] += 1
        return done_reads

    def flush(
        self,
        tree: RadixCache | None = None,
        components: dict | None = None,
        evict_cb: Callable[[Callable[[], bool]], None] | None = None,
    ) -> list[tuple[DiskRestorePlan, int, BaseException | None]]:
        """Wait for all pending background writes and reads to finish and commit them."""
        while True:
            with self._lock:
                futs = list(self._pending_write_futures) + list(self._pending_read_futures)
            if not futs:
                break
            for fut in futs:
                fut.result()
        if tree is not None and components is not None:
            return self.poll(tree, components, evict_cb)
        return []

    def close(
        self,
        tree: RadixCache | None = None,
        components: dict | None = None,
        evict_cb: Callable[[Callable[[], bool]], None] | None = None,
    ) -> None:
        if self._closed:
            return
        try:
            self.flush(tree, components, evict_cb)
        finally:
            self._closed = True
            self._write_executor.shutdown(wait=True)
            self._read_executor.shutdown(wait=True)

    def status(self) -> dict:
        return {
            "disk_enabled": True,
            "disk_dir": str(self.root_dir),
            "disk_budget_bytes": self.budget,
            "disk_used_bytes": self.used,
            "disk_inflight_bytes": self.inflight_bytes,
            **self.stats,
        }


__all__ = [
    "DiskEntry",
    "DiskRestorePlan",
    "DiskSpan",
    "DiskStore",
    "build_cache_fingerprint",
    "model_fingerprint_from_config",
]
