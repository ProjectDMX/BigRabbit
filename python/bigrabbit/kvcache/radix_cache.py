"""One prefix tree for every cache layout, over GPU and host copies.

A node is a run of committed tokens. Its paged KV lives at ``value``: full-pool locations that
every paged tensor family (attention KV, draft history KV, DSV4 compressed rows) indexes the same
way. Two optional components ride on the same nodes:

* window: sliding-window KV reached through the pool's full->window mapping. ``window_freed``
  marks a node whose GPU window KV is gone (its full KV survives). A position is resumable for
  the window only with ``window`` live tokens behind it, or a path with no freed node back to
  root. ``window_ref`` locks just the trailing window; a request's handle records the nodes it
  locked so it can let go of the oldest ones as its own position moves on.
* state: a recurrent state slot belonging to the node's END position, with its own lock count.
  Splitting never creates a state; it stays on the node that still ends at its position.

Each kind of data may also have a host copy (``host``, ``host_window``, ``host_state``: spans of
``prefix_store.HostCopy``), alone or next to the GPU copy. GPU data stays prefix-closed: it
leaves for the host leafward and comes back rootward. A position is *ready* when every
component is on the GPU there, *restorable* when each is on the GPU or the host.

Leaves that are not restorable hold nothing reusable and are reclaimed whenever eviction exposes
them. Locks protect GPU data; ``busy`` counts the copies reading or filling a node.
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Protocol, Tuple

import torch
from bigrabbit.kvcache.prefix_policy import ANCHOR, INPUT, OUTPUT
from bigrabbit.utils import align_ceil, align_down

KEY_FN = Callable[[torch.Tensor], Any]

# A match/insert event's clock value is multiplied by this so the event can stamp its path with
# depth offsets that decrease toward the root without colliding with the next event: LRU then
# reclaims near-root nodes of one path first.
_EVENT_STRIDE = 1 << 24


class PrefixData(Protocol):
    """Data sharing a KV prefix's lifetime. All coordinates are logical tokens."""

    def segment(self, start: int, end: int) -> PrefixData | None:
        """Retain this range independently, or return None if it is incomplete."""
        ...

    def split(self, pos: int) -> tuple[PrefixData, PrefixData]: ...


class TreeNode:
    def __init__(self, key: torch.Tensor, value: torch.Tensor | None, tic: int) -> None:
        self.key = key
        self.value = value
        self.data: PrefixData | None = None
        self.parent: TreeNode | None = None
        self.children: Dict[Any, TreeNode] = {}
        self.tic = tic
        self.ref = 0
        self.window_freed = False
        self.window_ref = 0
        self.state: int | None = None
        self.state_ref = 0
        self.purpose: str | None = None  # why the state is kept (prefix_policy)
        self.prompt_end: TreeNode | None = None
        self.state_tic = 0               # the state's last real reuse
        self.state_doomed = False        # dropped once its last lock goes
        self.host: list | None = None         # host spans of the paged components
        self.host_window: list | None = None  # host spans of the window component
        self.host_state: list | None = None   # host spans of the state component
        self.disk: list | None = None         # disk spans of the paged components
        self.disk_window: list | None = None  # disk spans of the window component
        self.disk_state: list | None = None   # disk spans of the state component
        self.disk_node_id: str | None = None
        self.disk_group: str = ""
        self.disk_dirty: bool = False
        self.busy = 0                         # copies reading or filling this node
        self.waiters = 0  # prefix restore consumers: skip idle offload, not pressure eviction
        self.held = 0  # requests in flight away from the GPU whose prefix runs through here

    @property
    def length(self) -> int:
        return len(self.key)

    def is_root(self) -> bool:
        return self.parent is None

    def is_leaf(self) -> bool:
        return not self.children

    def attach(self, data: PrefixData, end: int) -> None:
        node = self
        while not node.is_root() and node.data is None:
            start = end - node.length
            node.data = data.segment(start, end)
            node, end = node.parent, start

    def match_len(self, ids: torch.Tensor) -> int:
        from bigrabbit.kernel import fast_compare_key

        if self.key.dtype != ids.dtype:  # a text prefix shared with a 64-bit image key
            return fast_compare_key(self.key.long(), ids.long())
        return fast_compare_key(self.key, ids)

    def __lt__(self, other: TreeNode) -> bool:
        return self.tic < other.tic


@dataclass(eq=False)
class CacheHandle:
    """A matched (or committed) prefix: the lock target and the reusable KV locations."""

    cached_len: int
    node: TreeNode | None
    kv_indices: torch.Tensor
    state: int | None = None         # state slot to restore the request's live state from
    matched_len: int = 0             # tokens shared with the tree, past what is resumable
    restore: TreeNode | None = None  # deeper resume point whose missing data is on the host
    restore_len: int = 0
    # set by lock: the (node, units, start position) window locks it holds, oldest first
    window_ranges: deque | None = None
    state_locked: bool = False

    def get_matched_indices(self) -> torch.Tensor:
        return self.kv_indices

    def prefix_parts(self) -> list[PrefixData]:
        """Return the matched prefix in token order. The producer owns its representation."""
        node, parts = self.node, []
        while node is not None and not node.is_root():
            assert node.data is not None
            parts.append(node.data)
            node = node.parent
        parts.reverse()
        return parts


class Evicted(NamedTuple):
    kv: torch.Tensor      # full-pool locations to free
    window: torch.Tensor  # full-pool locations whose window slots to free
    states: List[int]     # state slots to free


@dataclass(eq=False)
class CopyPlan:
    """Data to move for one resume point: ``(node, units)`` of paged KV and window, and
    whether the point's state moves. ``handle`` locks the path while the copy runs."""

    node: TreeNode
    kv: List[Tuple[TreeNode, int]]
    window: List[Tuple[TreeNode, int]]
    state: bool
    handle: CacheHandle
    # every node this plan marked busy, with its units then (a split later moves part of a
    # node's range to new parents, which inherit the mark)
    marked: List[Tuple[TreeNode, int]] = field(default_factory=list)
    window_tokens: int = 0  # window slots the copy holds: the live ones it locks, plus targets

    def locations(self, tokens: torch.Tensor):
        """Assign newly claimed rows to missing KV and reuse existing rows for windows."""
        values = list(tokens.split([n.length for n, _ in self.kv]))
        new = {n: v for (n, _), v in zip(self.kv, values)}
        return values, [new.get(n, n.value) for n, _ in self.window]

    def host_spans(self):
        """Sources of a restore, in component order."""
        for node, _ in self.kv:
            yield from node.host
        for node, _ in self.window:
            yield from node.host_window
        if self.state:
            yield from self.node.host_state


def _key_fn(page_size: int) -> KEY_FN:
    if page_size == 1:
        return lambda x: x[0].item()
    return lambda x: tuple(x[:page_size].tolist())


class RadixCache:
    def __init__(self, device: torch.device, page_size: int, policy, stats: dict, *,
                 window: int | None = None, has_state: bool = False) -> None:
        self.device = device
        self.page_size = page_size
        self.policy = policy
        self.stats = stats  # cumulative counters, owned by the manager across rebuilds
        # With a host tier on a shared runtime, KV and states leave the GPU only once their host
        # copy exists.
        self.backed_eviction = False
        self.uncopied: set = set()  # nodes the host cannot hold: they may leave without a copy
        self.window = window
        self.has_state = has_state
        self.key_fn = _key_fn(page_size)
        # int32 like the page table, so an empty result never promotes a concatenation.
        self.empty = torch.empty(0, dtype=torch.int32, device=device)
        self.roots: Dict[str, TreeNode] = {}
        self.evictable = dict.fromkeys(("kv", "window", "state"), 0)
        self.protected = dict.fromkeys(("kv", "window", "state"), 0)
        self.host_states = 0
        self.disk_states = 0
        self.deleted_disk_nodes: list[str] = []
        self.dirty_disk_nodes: set[TreeNode] = set()
        self._clk = 0
        self._released = Evicted([], [], [])  # GPU data dropped outside an eviction call
        self._idle: set[TreeNode] = set()  # unlocked nodes with host data; offload_idle drops

    # ---------------------------------------------------------------- match / insert
    def match(self, ids: torch.Tensor, group: str = "", *, reuse: bool = False,
              require_data: bool = False) -> CacheHandle:
        """Deepest ready position on the matched path, and the deepest restorable one, stamping
        the walked path. ``reuse`` marks the returned state as really reused (not ancestors)."""
        if group not in self.roots:
            # A read-only lookup must not register a permanent root for an unused group.
            return CacheHandle(0, TreeNode(self.empty, self.empty, 0), self.empty)
        path = self._walk(ids, group)
        ready, ready_pos, restorable, restorable_pos, pos = -1, 0, -1, 0, 0
        on_gpu = on_host = True
        runs = {"gpu": [0, False], "host": [0, False]}  # live window run, freed node seen
        for i, node in enumerate(path):
            if require_data and node.data is None:
                break
            pos += node.length
            on_gpu = on_gpu and node.value is not None
            on_host = on_host and (node.value is not None or node.host is not None or node.disk is not None)
            if not on_host:
                break
            gpu_window = node.value is not None and not node.window_freed
            ok = {}
            for tier, has_window, has_state in (
                ("gpu", gpu_window, node.state is not None),
                ("host", gpu_window or node.host_window is not None or node.disk_window is not None,
                 node.state is not None or node.host_state is not None or node.disk_state is not None),
            ):
                run = runs[tier]
                if has_window:
                    run[0] += node.length
                else:
                    run[:] = [0, True]
                ok[tier] = ((self.window is None or not run[1] or run[0] >= self.window)
                            and (not self.has_state or has_state))
            if on_gpu and ok["gpu"]:
                ready, ready_pos = i, pos
            if ok["host"]:
                restorable, restorable_pos = i, pos
        self._stamp(path[-1] if path else self._root(group))
        restore = path[restorable] if restorable > ready else None
        if ready < 0:
            return CacheHandle(0, self._root(group), self.empty, matched_len=pos,
                               restore=restore, restore_len=restorable_pos)
        node = path[ready]
        if reuse and node.state is not None:
            node.state_tic = self._tick()
        kv = torch.cat([n.value for n in path[: ready + 1]])
        return CacheHandle(ready_pos, node, kv, state=node.state, matched_len=pos,
                           restore=restore, restore_len=restorable_pos)

    def published(self, ids: torch.Tensor, group: str = "") -> CacheHandle:
        """The tree's GPU copy of ``ids`` as far as it goes, resumable there or not: what a
        request that just committed ``ids`` reads from now on and must keep locked."""
        path, pos = [], 0
        for node in self._walk(ids, group):
            if node.value is None:
                break
            path.append(node)
            pos += node.length
        if not path:
            return CacheHandle(0, self._root(group), self.empty)
        return CacheHandle(pos, path[-1], torch.cat([n.value for n in path]),
                           state=path[-1].state)

    def insert(self, ids: torch.Tensor, kv: torch.Tensor, *, group: str = "",
               state: int | None = None, purpose: str | None = None, update_after: int = 0,
               window_freed_before: int = 0, prompt_len: int | None = None) -> Tuple[int, Evicted, bool, TreeNode]:
        """Insert the committed page-aligned prefix of ``ids`` with locations ``kv``.

        ``update_after`` is the request's reused-prefix length: matched nodes past it carry the
        request's own fresh locations, which become duplicates to free -- unless the node lacks
        that data on the GPU (window freed, or only a host copy) and the request holds it, in
        which case the node adopts the request's locations. Positions below
        ``window_freed_before`` had their window freed by the request, so a new suffix there is
        inserted window-freed. ``state`` is donated to the end node when that node has none.
        Publishing stops early at a node a copy is still filling with the GPU data the caller
        would give up: the caller keeps its own pages from there. Returns (matched length
        before insertion -- where it stopped, if it stopped early --, the caller's duplicate
        locations to free: all of them from the paged pools, those whose window the caller still
        held from the window pool, whether ``state`` was taken, the end node or None if it
        stopped early)."""
        n = align_down(len(ids), self.page_size)
        ids, kv = ids[:n], kv[:n]
        # An output can start from an earlier output if the new turn is shorter
        # than a page. A pause during decode must not move the prompt boundary.
        prompt = None
        limit = update_after if prompt_len is None else prompt_len - 1
        freed = Evicted([], [], [])
        node, total = self._root(group), 0
        while total < n:
            child = node.children.get(self.key_fn(ids[total:]))
            if child is None:
                break
            m = align_down(child.match_len(ids[total:]), self.page_size)
            if m == 0:
                break
            # The node cannot take the caller's GPU data now (a reader or a copy uses it) yet
            # lacks some of it (no GPU copy, or a freed window the caller still holds live):
            # stop, so the caller keeps its own pages instead of freeing what it still reads.
            lacks = child.value is None or (
                self.window is not None and child.window_freed
                and window_freed_before < total + m)
            if update_after < total + m and (child.ref > 0 or child.busy) and lacks:
                return total, self._evicted(freed), False, None
            partial = m < child.length
            if partial:
                child = self._split(child, m)
            seg = kv[total : total + m]
            if update_after < total + m:
                if lacks:
                    child = self._adopt(child, seg, total, window_freed_before, freed)
                else:
                    self._duplicate(seg, total, window_freed_before, freed)
            total += m
            node = child
            if purpose == OUTPUT and total < n and total <= limit and node.purpose is not None:
                prompt = node
            if partial:
                break
        if total < n:
            suffix_ids, suffix_kv = ids[total:], kv[total:].clone()
            if self.window is not None:
                head = max(0, min(window_freed_before, n) - total)
                # Never a window-freed leaf: the request keeps at least its last page live.
                head = min(head, max(0, len(suffix_ids) - self.page_size))
                if head > 0:
                    node = self._add_child(node, suffix_ids[:head], suffix_kv[:head], freed=True)
                    suffix_ids, suffix_kv = suffix_ids[head:], suffix_kv[head:]
            if len(suffix_ids):
                node = self._add_child(node, suffix_ids, suffix_kv, freed=False)
        taken = False
        if state is not None and not node.is_root():
            # Deduplicating the state still publishes a new turn boundary.
            node.prompt_end = prompt
            if node.state is not None:
                self.stats["checkpoint_deduplicated"] += 1
                if purpose == ANCHOR:
                    node.purpose = ANCHOR
                    node.state_doomed = False
            else:
                node.state, node.purpose, node.state_tic = state, purpose, self._tick()
                node.state_doomed = False
                self._account("state", 1, locked=node.state_ref > 0)
                taken = True
                if node.host_state is None:
                    self.stats["checkpoint_created"] += 1
                self.stats["gpu_checkpoint_peak"] = max(
                    self.stats["gpu_checkpoint_peak"], self.state_count)
        elif purpose is not None and not self.has_state and not node.is_root():
            node.purpose = purpose  # without states, the prompt end is marked alone
        return total, self._evicted(freed), taken, node

    def _duplicate(self, seg: torch.Tensor, total: int, freed_before: int, freed: Evicted) -> None:
        """The caller's copy of [total, total + len(seg)) goes back; its window only from where
        the caller had not freed it yet."""
        freed.kv.append(seg.clone())
        if self.window is not None:
            freed.window.append(seg[max(0, freed_before - total):].clone())

    def _adopt(self, child: TreeNode, seg: torch.Tensor, total: int, freed_before: int,
               freed: Evicted) -> TreeNode:
        """Give ``child`` the request's GPU copy of what it lacks on the GPU (its window, or
        everything when only the host has it), where the request still holds it."""
        assert child.window_ref == 0, "a window-freed node cannot hold a window lock"
        end = total + child.length
        live = self.window is None or freed_before <= total  # request's window covers it all
        if not live and freed_before < end:
            # The request's freed frontier falls inside: the head keeps its GPU copy, or takes
            # the request's (window freed) when only the host has it -- else the request's
            # published prefix would stop at the head while the tail holds its pages.
            start = freed_before - total
            head = self._split(child, start)
            if head.value is None:
                head.value = seg[:start].clone()
                self._account("kv", start, locked=False)
            else:
                freed.kv.append(seg[:start].clone())
            seg, live = seg[start:], True
        if child.value is not None:
            freed.kv.append(child.value)  # its window was already gone
        else:
            self._account("kv", child.length, locked=False)
        child.value = seg.clone()
        child.window_freed = not live
        if child.host is not None:  # no copy or lock will end that marks it idle
            self._idle.add(child)
        child.tic = self._tick()
        if self.window is not None and live:
            self._account("window", child.length, locked=False)
        return child

    def _add_child(self, parent: TreeNode, ids: torch.Tensor, kv: torch.Tensor, *,
                   freed: bool) -> TreeNode:
        child = TreeNode(ids, kv, self._tick())
        self._link(child, parent)
        child.window_freed = freed
        self._account("kv", child.length, locked=False)
        if self.window is not None and not freed:
            self._account("window", child.length, locked=False)
        return child

    # ---------------------------------------------------------------- locking
    def lock(self, handle: CacheHandle, *, window: bool = True) -> None:
        """Protect the handle's path KV, its state and (``window``) the window ending at it."""
        node = handle.node
        if node.state is not None:
            if node.state_ref == 0:
                self._move("state", 1, to_protected=True)
            node.state_ref += 1
            handle.state_locked = True
        cur = node
        while not cur.is_root():
            if cur.ref == 0:
                self._move("kv", self._gpu_len(cur), to_protected=True)
            cur.ref += 1
            cur = cur.parent
        if window and self.window is not None:
            handle.window_ranges = self._lock_window(node, handle.cached_len)

    def _lock_window(self, node: TreeNode, end: int) -> deque:
        """Lock the live window nodes that end at ``node`` (position ``end``), cut where the
        window begins so nothing older is held."""
        out = deque()
        for node in self._window_nodes(node):
            if not node.window_freed:
                self._hold_window(node)
                out.appendleft((node, node.length // self.page_size, end - node.length))
            end -= node.length
        return out

    def _hold_window(self, node: TreeNode) -> None:
        if node.window_ref == 0:
            self._move("window", node.length, to_protected=True)
        node.window_ref += 1

    def advance_window(self, handle: CacheHandle, keep_from: int) -> None:
        """Release the handle's window locks before position ``keep_from``: its request has
        moved past them. Other holders keep their own locks."""
        ranges = handle.window_ranges
        while ranges:
            node, units, start = self._oldest(ranges)
            end = start + units * self.page_size
            if end <= keep_from:
                ranges.popleft()
                self._unlock_window(node)
                continue
            cut = align_down(keep_from - start, self.page_size)
            if cut > 0:
                self._unlock_window(self._split(node, cut))
                ranges[0] = (node, units - cut // self.page_size, start + cut)
            return

    def _oldest(self, ranges: deque) -> Tuple[TreeNode, int, int]:
        """The oldest locked range; a node split since locking expands into its pieces."""
        node, units, start = ranges[0]
        if node.length != units * self.page_size:
            ranges.popleft()
            for piece, first, count in self._pieces(node, units):
                ranges.appendleft((piece, count, start + first * self.page_size))
        return ranges[0]

    def _unlock_window(self, node: TreeNode) -> None:
        node.window_ref -= 1
        if node.window_ref == 0:
            self._move("window", node.length, to_protected=False)

    def unlock(self, handle: CacheHandle) -> None:
        """Unlocked, backed nodes become idle once the last restore waiter leaves."""
        node = handle.node
        if handle.state_locked:
            node.state_ref -= 1
            if node.state_ref == 0 and node.state is not None:
                self._move("state", 1, to_protected=False)
                if node.host_state is not None:
                    self._idle.add(node)
            self._drop_if_doomed(node)
            handle.state_locked = False
        ranges, handle.window_ranges = handle.window_ranges, None
        while ranges:
            self._unlock_window(self._oldest(ranges)[0])
            ranges.popleft()
        cur = node
        while not cur.is_root():
            cur.ref -= 1
            assert cur.ref >= 0
            if cur.ref == 0:
                self._move("kv", self._gpu_len(cur), to_protected=False)
                if cur.host is not None:
                    self._idle.add(cur)
            cur = cur.parent

    # ---------------------------------------------------------------- GPU eviction
    def evict_kv(self, num_tokens: int) -> Evicted:
        """Drop unlocked GPU copies leaf first. Losing an unbacked page also removes its
        unreachable descendants, except host data held for requests still in the queue."""
        out = Evicted([], [], [])
        freed = 0

        def eligible(n: TreeNode) -> bool:
            return (n.value is not None and n.ref == 0 and not n.busy and self._takes(n)
                    and ((n.host is not None or n.disk is not None) and self._copied(n) or self._may_drop(n))
                    and all(c.value is None for c in n.children.values()))

        heap, push = self._queue([n for n in self._nodes() if eligible(n)],
                                 lambda n: self.policy.eviction_key(n, "kv"))
        while freed < num_tokens and heap:
            node = heapq.heappop(heap)[2]
            if not (self._attached(node) and eligible(node)):
                continue
            freed += node.length
            if node.host is not None or node.disk is not None or node.held:
                self._offload(node, out)
                survivor, cascaded = self._reclaim_dead(node, out)
            else:
                self._remove_branch(node, out)
                survivor, cascaded = self._reclaim_dead(node.parent, out)
            freed += cascaded
            # The nearest node this exposed (an offloaded node stays, so look past it) competes
            # right away.
            exposed = survivor.parent if survivor is node else survivor
            if not exposed.is_root() and eligible(exposed):
                push(exposed)
        return self._evicted(out)

    def evict_window(self, num_tokens: int) -> Evicted:
        """Free GPU window KV from unlocked live windows, inner nodes included."""
        return self._evict_component(
            num_tokens, "window",
            lambda n: n.value is not None and not n.window_freed and n.window_ref == 0
            and (n.host_window is not None or n.disk_window is not None or self._may_drop(n)),
            lambda n: n.length, self._drop_window)

    def evict_states(self, num: int) -> Evicted:
        """Free GPU state slots from unlocked states, inner nodes included."""
        return self._evict_component(
            num, "state", lambda n: n.state is not None and n.state_ref == 0 and not n.busy
            and (n.host_state is not None or n.disk_state is not None or self._may_drop(n)),
            lambda n: 1, self._drop_gpu_state)

    def _evict_component(self, amount: int, kind: str, eligible, size, drop) -> Evicted:
        out = Evicted([], [], [])
        cands = [n for n in self._nodes() if eligible(n) and self._takes(n)]
        freed = 0
        for node in sorted(cands, key=lambda n: self.policy.eviction_key(n, kind)):
            if freed >= amount:
                break
            if not (self._attached(node) and eligible(node)):
                continue
            freed += size(node)
            drop(node, out)
            self._reclaim_dead(node, out)
        return self._evicted(out)

    # ---------------------------------------------------------------- host tier
    def evict_host(self, enough: Callable[[], bool], reach: int = 2, *, tiered: bool = False,
                   restore_targets: set[TreeNode] | None = None, active_entries=()) -> None:
        """Release host copies in the policy's order until ``enough()`` (the host store can
        place the request: shared copies free memory only with their last span), from the
        levels ``reach`` allows (``_host_eviction``). Paged host KV goes only where the GPU still
        has it or no descendant needs it, and never at reach 3: every node lies on the path of
        some resume point, which reads that KV.

        With restore_targets, reclaim superseded checkpoints before current resume
        points and active entries. Pending restores go last. None preserves the policy's original order."""
        evictable, priority = self._host_eviction(reach, restore_targets, active_entries)
        kv = reach == 2

        def is_host_leaf(n: TreeNode) -> bool:
            return all(c.value is None and c.host is None for c in n.children.values())

        def paged(n: TreeNode) -> bool:
            if not kv or not n.host:
                return False
            if tiered:
                # Logical rows can still read the very same host copy. Retire both
                # references together, preserving the KV path to every descendant.
                return is_host_leaf(n) and (n.value is None or self._copied(n))
            return n.value is not None or is_host_leaf(n)

        def eligible(n: TreeNode) -> bool:
            return evictable(n) and bool(n.host_window or n.host_state or paged(n))

        heap, push = self._queue([n for n in self._nodes() if eligible(n)], priority)
        while heap and not enough():
            node = heapq.heappop(heap)[2]
            if not (self._attached(node) and eligible(node)):
                continue
            if node.ref:  # only an obsolete state can be released on a live KV path
                self._drop_host_state(node)
                continue
            if tiered and paged(node) and node.value is not None:
                if node.disk is not None:
                    self._offload(node, self._released)
                    node.host_window = _release(node.host_window)
                    self._drop_host_state(node)
                    node.host = _release(node.host)
                    self._reclaim_dead(node, self._released)
                else:
                    self._remove(node, self._released)
                    self._reclaim_dead(node.parent, self._released)
                return  # return logical rows before checking whether another victim is needed
            node.host_window = _release(node.host_window)
            self._drop_host_state(node)
            if not kv or (tiered and node.value is not None):
                continue
            if node.host is not None and (node.value is not None or node.disk is not None):
                node.host = _release(node.host)
                if node.is_leaf() and not self._resumable_end(node):
                    self._remove(node, self._released)
                    node = node.parent
                else:
                    if not node.parent.is_root() and eligible(node.parent):
                        push(node.parent)
                    continue
            elif node.host is not None and is_host_leaf(node):
                if node.disk is not None or not node.is_leaf():
                    node.host = _release(node.host)
                    if node.is_leaf() and not self._resumable_end(node):
                        self._remove(node, self._released)
                        node = node.parent
                    else:
                        if not node.parent.is_root() and eligible(node.parent):
                            push(node.parent)
                        continue
                else:
                    self._remove(node, self._released)
                    node = node.parent
            survivor, _ = self._reclaim_dead(node, self._released)
            if not survivor.is_root() and eligible(survivor):  # a removal exposed its parent
                push(survivor)

    def plan_restore(self, node: TreeNode) -> CopyPlan | None:
        """Lock ``node``'s path and list what comes back from the host to make it ready; None
        while another copy works on any of it."""
        trailing = [(n, n.length // self.page_size) for n in self._window_nodes(node)]
        window = [(n, units) for n, units in trailing if n.value is None or n.window_freed]
        kv = [(n, n.length // self.page_size) for n in self._path(node) if n.value is None]
        state = self.has_state and node.state is None
        nodes = list(dict.fromkeys([n for n, _ in kv + window] + ([node] if state else [])))
        if any(n.busy for n in nodes):
            return None
        # A restore keeps the window part already on the GPU until the rest arrives: the resume
        # point needs it whichever components come back.
        live = [(n, units) for n, units in trailing if n.value is not None and not n.window_freed]
        return self._plan(node, kv, window, state, nodes, live)

    def finish_restore(self, plan: CopyPlan, kv: List[torch.Tensor], state: int | None) -> None:
        """Publish restored locations onto whatever nodes now cover each planned range."""
        ps = self.page_size
        for (n, units), value in zip(plan.kv, kv, strict=True):
            for piece, start, count in self._pieces(n, units):
                piece.value, piece.window_freed = value[start * ps : (start + count) * ps], True
                self._account("kv", piece.length, locked=True)
        for n, units in plan.window:
            for piece, _, _ in self._pieces(n, units):
                piece.window_freed = False
                self._account("window", piece.length, locked=False)
        if plan.state:
            plan.node.state = state
            self._account("state", 1, locked=False)
            self.stats["gpu_checkpoint_peak"] = max(
                self.stats["gpu_checkpoint_peak"], self.state_count)
        self._end_plan(plan)

    def _unbacked(self, node: TreeNode):
        """The path KV nodes, window nodes and state of ``node`` with GPU data and no host copy."""
        window = [n for n in self._window_nodes(node)
                  if n.value is not None and not n.window_freed and n.host_window is None]
        kv = [n for n in self._path(node) if n.value is not None and n.host is None]
        return kv, window, self.has_state and node.state is not None and node.host_state is None

    def locked_unbacked(self) -> Tuple[List[torch.Tensor], List[int], int]:
        """The KV locations of each node, the window tokens of each node, and the states, that
        requests lock on the GPU and the host does not hold yet: what pausing them would still
        write of the tree, a copy per node (a skipped backup leaves some; one in flight has its
        bytes already)."""
        kv = [n.value for n in self._nodes()
              if n.ref and not n.busy and n.value is not None and n.host is None]
        window = [n.length for n in self._nodes() if n.window_ref and not n.busy
                  and not n.window_freed and n.host_window is None]
        states = sum(1 for n in self._nodes() if n.state_ref and not n.busy
                     and n.state is not None and n.host_state is None)
        return kv, window, states

    def backed(self, node: TreeNode) -> bool:
        """Whether the host holds all ``node``'s resume reads: its path KV, window and state."""
        kv, window, state = self._unbacked(node)
        return not (kv or window or state)

    def plan_backup(self, node: TreeNode) -> CopyPlan | None:
        """Lock ``node``'s path and list its GPU data that has no host copy yet; None for a
        node that has left the tree (its copies would attach to nothing)."""
        if not self._attached(node):
            return None
        kv, window, state = self._unbacked(node)
        kv, window = ([(n, n.length // self.page_size) for n in ns if self._may_back_up(n)]
                      for ns in (kv, window))
        state = state and self._may_back_up(node)
        nodes = list(dict.fromkeys([n for n, _ in kv + window] + ([node] if state else [])))
        if not nodes:
            return None
        return self._plan(node, kv, window, state, nodes, window)

    def finish_backup(self, plan: CopyPlan, kv: list, window: list, state: list | None) -> None:
        """Attach the finished host copies; a node split meanwhile shares its copy's spans."""
        from .prefix_store import HostSpan

        for (n, units), copies in zip(plan.kv, kv, strict=True):
            self._attach(n, units, copies, "host")
        for (n, units), copies in zip(plan.window, window, strict=True):
            self._attach(n, units, copies, "host_window")
        if state is not None:
            plan.node.host_state = [HostSpan(c, 0, 1) for c in state]
            self.host_states += 1
            self.stats["host_checkpoint_peak"] = max(
                self.stats["host_checkpoint_peak"], self.host_states)
        self._end_plan(plan)
        self._idle.update(n for n, _ in plan.marked)

    @property
    def idle_pending(self) -> bool:
        return bool(self._idle)

    def wait(self, node: TreeNode, count: int) -> None:
        """The last consumer leaving a restore makes its unlocked path idle again."""
        for n in self._path(node):
            n.waiters += count
            if not n.waiters:
                self._idle.add(n)

    def offload_idle(self, *, keep_kv: bool = False) -> None:
        """Return unlocked state slots. KV can stay evictable until a capacity claim."""
        idle, self._idle = self._idle, set()
        for node in sorted(idle, key=lambda n: -len(self._path(n))):
            if not self._attached(node) or node.busy or node.waiters:
                continue
            if node.state is not None and node.host_state is not None and node.state_ref == 0:
                self._drop_gpu_state(node, self._released)
            while not keep_kv and self._offloadable(node):
                self._offload(node, self._released)
                node = node.parent

    def _offloadable(self, node: TreeNode) -> bool:
        """Unlocked backed KV, with every resumable checkpoint preserved and no GPU copy below."""
        return (not node.is_root() and node.value is not None and node.host is not None
                and node.ref == 0 and not node.busy and not node.waiters and self._copied(node)
                and all(c.value is None for c in node.children.values()))

    def _copied(self, node: TreeNode) -> bool:
        """Whether the host or disk holds ``node``'s GPU state and window too (a window fragment without
        its own checkpoint needs no copy): leaving the GPU then loses nothing."""
        return ((node.state is None or node.host_state is not None or node.disk_state is not None)
                and (self.window is None or node.window_freed or node.host_window is not None
                     or node.disk_window is not None or not self._resumable_end(node)))

    def drop_gpu(self) -> None:
        """Idle GPU re-allocation: forget every GPU copy (its locations are about to become
        invalid) and keep only what the host or disk still holds."""
        for node in sorted(self._nodes(), key=lambda n: -len(self._path(n))):  # leaves first
            node.value, node.window_freed, node.window_ref = None, True, 0
            if node.state is not None:
                node.state = None
                if node.host_state is None and node.disk_state is None:
                    node.purpose = None
            if node.is_leaf() and not self._resumable_end(node):
                self._remove(node, Evicted([], [], []))
        self.evictable = dict.fromkeys(self.evictable, 0)
        self.protected = dict.fromkeys(self.protected, 0)

    def evict_disk(self, enough: Callable[[], bool]) -> None:
        """Release disk copies in LRU order until ``enough()``."""
        def is_disk_leaf(n: TreeNode) -> bool:
            return all(c.value is None and c.host is None and c.disk is None
                       for c in n.children.values())

        def eligible(n: TreeNode) -> bool:
            if n.busy or n.held or n.waiters:
                return False
            has_kv = bool(n.disk and (n.value is not None or n.host is not None or is_disk_leaf(n)))
            return bool(n.disk_window or n.disk_state or has_kv)

        heap, push = self._queue([n for n in self._nodes() if eligible(n)],
                                 lambda n: self.policy.eviction_key(n, "host"))
        while heap and not enough():
            node = heapq.heappop(heap)[2]
            if not (self._attached(node) and eligible(node)):
                continue
            had_meta = node.disk_node_id is not None
            if node.disk_window is not None:
                node.disk_window = _release(node.disk_window)
                node.disk_dirty = True
            if node.disk_state is not None:
                self._drop_disk_state(node)
            if node.disk is not None and (node.value is not None or node.host is not None):
                node.disk = _release(node.disk)
                if node.disk_node_id is not None:
                    self.deleted_disk_nodes.append(node.disk_node_id)
                    node.disk_node_id = None
                node.disk_dirty = False
                self.dirty_disk_nodes.discard(node)
                if not node.parent.is_root() and eligible(node.parent):
                    push(node.parent)
                continue
            if node.disk is not None and is_disk_leaf(node):
                if node.is_leaf():
                    self._remove(node, self._released)
                    node = node.parent
                else:
                    node.disk = _release(node.disk)
                    if node.disk_node_id is not None:
                        self.deleted_disk_nodes.append(node.disk_node_id)
                        node.disk_node_id = None
                    node.disk_dirty = False
                    self.dirty_disk_nodes.discard(node)
                    if not node.parent.is_root() and eligible(node.parent):
                        push(node.parent)
                    continue
            elif node.disk_dirty and had_meta:
                self.dirty_disk_nodes.add(node)
            survivor, _ = self._reclaim_dead(node, self._released)
            if not survivor.is_root() and eligible(survivor):
                push(survivor)

    def disk_missing(self, node: TreeNode):
        """Missing host/GPU data along ``node`` that exists on disk."""
        window = [n for n in self._window_nodes(node)
                  if (n.value is None or n.window_freed) and n.host_window is None
                  and n.disk_window is not None]
        kv = [n for n in self._path(node) if n.value is None and n.host is None and n.disk is not None]
        state = (self.has_state and node.state is None and node.host_state is None
                 and node.disk_state is not None)
        return kv, window, state

    def plan_disk_restore(self, node: TreeNode):
        """Lock ``node``'s path and list what comes back from disk to host RAM; None while busy."""
        from .disk_store import DiskRestorePlan

        kv_nodes, win_nodes, need_state = self.disk_missing(node)
        if not (kv_nodes or win_nodes or need_state):
            return None
        all_nodes = list(dict.fromkeys(kv_nodes + win_nodes + ([node] if need_state else [])))
        if any(n.busy for n in all_nodes):
            return None
        marked = [(n, n.length // self.page_size) for n in all_nodes]
        for n in all_nodes:
            n.busy += 1
        kv = [(n, n.length // self.page_size, list(n.disk)) for n in kv_nodes]
        window = [(n, n.length // self.page_size, n.disk_window[0]) for n in win_nodes]
        state = (node, node.disk_state[0]) if need_state else None
        tokens = sum(n.length for n in kv_nodes)
        return DiskRestorePlan(
            node=node, kv=kv, window=window, state=state, marked=marked,
            host_kv=[], host_window=[], host_state=None, tokens=tokens,
        )

    def finish_disk_restore(self, plan, *, success: bool = True) -> None:
        """Attach loaded HostCopy objects (or release them on failure) and clear busy marks."""
        if success:
            for (n, units, _), copies in zip(plan.kv, plan.host_kv, strict=True):
                self._attach(n, units, copies, "host")
            for (n, units, _), copies in zip(plan.window, plan.host_window, strict=True):
                self._attach(n, units, copies, "host_window")
            if plan.state is not None and plan.host_state is not None:
                from .prefix_store import HostSpan
                plan.node.host_state = [HostSpan(c, 0, 1) for c in plan.host_state]
                self.host_states += 1
                self.stats["host_checkpoint_peak"] = max(
                    self.stats["host_checkpoint_peak"], self.host_states)
        else:
            for copies in plan.host_kv:
                for c in copies:
                    c.release()
            for copies in plan.host_window:
                for c in copies:
                    c.release()
            if plan.host_state is not None:
                for c in plan.host_state:
                    c.release()
        pieces = [p for n, units in plan.marked for p, _, _ in self._pieces(n, units)]
        for p in pieces:
            p.busy -= 1
            if success and self._attached(p) and (p.host is not None or p.host_state is not None):
                self._idle.add(p)
            self._drop_if_doomed(p)

    def drop_disk_node(self, node: TreeNode) -> None:
        """Invalidate corrupted disk references on ``node`` and prune unresumable leaves."""
        if not self._attached(node):
            return
        if node.disk_node_id is not None:
            self.deleted_disk_nodes.append(node.disk_node_id)
            node.disk_node_id = None
        node.disk_dirty = False
        self.dirty_disk_nodes.discard(node)
        self._drop_disk_state(node, count=False)
        node.disk = _release(node.disk)
        node.disk_window = _release(node.disk_window)
        if node.value is None and node.host is None and not node.busy and not node.held and not node.ref:
            # Unbacked branch is no longer readable from disk; drop unreachable subtree.
            below = [node]
            for cur in below:
                below.extend(cur.children.values())
            if all(cur.value is None and cur.host is None and not cur.busy and not cur.held and not cur.ref
                   for cur in below):
                parent = node.parent
                self._remove_branch(node, self._released)
                self._reclaim_dead(parent, self._released)
                return
        self._reclaim_dead(node, self._released)

    def abandon(self, plan: CopyPlan) -> None:
        self._end_plan(plan)

    def _plan(self, node, kv, window, state, nodes, live) -> CopyPlan:
        """``live``: the live window nodes the copy locks (a backup's sources, the GPU part of
        a restored window); KV and state copies lock none."""
        marked = [(n, n.length // self.page_size) for n in nodes]
        for n in nodes:
            n.busy += 1
        handle = CacheHandle(0, node, self.empty)
        self.lock(handle, window=False)
        handle.window_ranges = deque((n, units, 0) for n, units in reversed(live))
        for n, _, _ in handle.window_ranges:
            self._hold_window(n)
        targets = sum(units for n, units in window if n.value is None or n.window_freed)
        tokens = (sum(units for _, units in live) + targets) * self.page_size
        return CopyPlan(node, kv, window, state, handle, marked, tokens)

    def _end_plan(self, plan: CopyPlan) -> None:
        """Take back only this plan's marks; other plans may still use the same nodes."""
        pieces = [p for n, units in plan.marked for p, _, _ in self._pieces(n, units)]
        for p in pieces:
            p.busy -= 1
        self.unlock(plan.handle)
        for p in pieces:
            self._drop_if_doomed(p)

    def host_freeable_bytes(self, reach: int = 2, *, restore_targets: set[TreeNode] | None = None) -> int:
        """Upper bound before trying eviction. Only count copies whose spans all sit
        on eligible nodes. Shared page history can still have other readers."""
        evictable, _ = self._host_eviction(reach, restore_targets)
        spans: Dict[Any, int] = {}
        for n in self._nodes():
            if evictable(n):
                paged = n.host if not n.ref and reach == 2 else None
                window = n.host_window if not n.ref else None
                for s in (*(paged or ()), *(window or ()), *(n.host_state or ())):
                    spans[s.copy] = spans.get(s.copy, 0) + 1
        # Several snapshots can refer to the same allocation. Its padding is freed too.
        copies = {part.copy for c, k in spans.items() if k == c.refs
                  for part in c.spans(0, c.units)}
        return sum(copy.allocated_bytes for copy in copies)

    def _attach(self, node: TreeNode, units: int, copies: list, attr: str) -> None:
        from .prefix_store import HostSpan

        pieces = self._pieces(node, units)
        for c in copies:
            c.refs += len(pieces) - 1  # one reference per span
        for piece, start, count in pieces:
            setattr(piece, attr, [HostSpan(c, start, count) for c in copies])

    def _pieces(self, node: TreeNode, units: int) -> List[Tuple[TreeNode, int, int]]:
        """The nodes that now cover what was ``node``'s ``units`` units when a copy was planned:
        a split keeps ``node`` as the tail and puts the head on new parents. Yields
        (node, first unit, units), tail first."""
        out = []
        while units > 0:
            own = node.length // self.page_size
            units -= own
            out.append((node, units, own))
            node = node.parent
        return out

    # ---------------------------------------------------------------- pruning
    def state_chain(self, node: TreeNode) -> List[TreeNode]:
        """State nodes above ``node`` on its unbranched path (stopping at the first branch)."""
        out, cur = [], node.parent
        while cur is not None and not cur.is_root() and len(cur.children) == 1:
            if cur.state is not None or cur.host_state is not None or cur.disk_state is not None:
                out.append(cur)
            cur = cur.parent
        return out

    def drop_states(self, nodes: List[TreeNode]) -> None:
        """Drop these states from both tiers now, or when their last lock goes."""
        for node in nodes:
            if node.state_doomed:
                continue
            self.stats["checkpoint_pruned"] += 1
            node.state_doomed = True
            self._drop_if_doomed(node)

    def _drop_if_doomed(self, node: TreeNode) -> None:
        """Carry out a pruning decision once no lock or copy uses the state."""
        if node.state_doomed and node.state_ref == 0 and not node.busy and not node.held:
            if node.state is not None:
                self._drop_gpu_state(node, self._released, count=False)
            self._drop_host_state(node, count=False)
            self._drop_disk_state(node, count=False)
            node.state_doomed = False

    def take_released(self) -> Evicted:
        out, self._released = self._released, Evicted([], [], [])
        return self._evicted(out)

    # ---------------------------------------------------------------- accounting / checks
    def check_integrity(self) -> None:
        for n in self._nodes():
            assert n.ref >= n.window_ref >= 0 and n.state_ref >= 0 and n.waiters >= 0
            if n.window_freed:
                assert n.window_ref == 0, "a window-freed node cannot hold a window lock"
            assert n.value is not None or n.window_freed, "a host-only node has no GPU window"

    @property
    def kv_tokens(self) -> int:
        return self.evictable["kv"] + self.protected["kv"]

    @property
    def state_count(self) -> int:
        return self.evictable["state"] + self.protected["state"]

    # ---------------------------------------------------------------- helpers
    def _root(self, group: str) -> TreeNode:
        root = self.roots.get(group)
        if root is None:
            root = self.roots[group] = TreeNode(self.empty, self.empty, 0)
            root.ref = 1  # never evicted
        return root

    def copying(self, ids: torch.Tensor, group: str = "") -> bool:
        """Whether a copy works on a node of the path ``ids`` follows."""
        return any(n.busy for n in self._walk(ids, group))

    def _walk(self, ids: torch.Tensor, group: str) -> List[TreeNode]:
        node, pos, path = self._root(group), 0, []
        while pos < len(ids):
            child = node.children.get(self.key_fn(ids[pos:]))
            if child is None:
                break
            m = align_down(child.match_len(ids[pos:]), self.page_size)
            if m == 0:
                break
            if m < child.length:
                path.append(self._split(child, m))
                break
            path.append(child)
            node, pos = child, pos + m
        return path

    def _path(self, node: TreeNode) -> List[TreeNode]:
        out = []
        while not node.is_root():
            out.append(node)
            node = node.parent
        return out[::-1]

    def _window_nodes(self, node: TreeNode, tokens: int | None = None) -> List[TreeNode]:
        """The nodes holding the window that ends at ``node`` (its last ``tokens``; default
        all of it), the oldest cut where it begins."""
        out, covered = [], 0
        tokens = self.window if tokens is None else tokens
        while self.window is not None and not node.is_root() and covered < tokens:
            need = align_ceil(tokens - covered, self.page_size)
            if node.length > need:
                self._split(node, node.length - need)
            out.append(node)
            covered += node.length
            node = node.parent
        return out

    def _split(self, node: TreeNode, pos: int) -> TreeNode:
        """Cut ``node`` at ``pos``; returns the new prefix node. Locks, the window state, host
        copies and ``busy`` cover both halves; the window-lock boundary moves to the root-side
        half; the state stays."""
        assert 0 < pos < node.length
        parent = node.parent
        del parent.children[self.key_fn(node.key)]
        value = None if node.value is None else node.value[:pos]
        head = TreeNode(node.key[:pos], value, node.tic)
        if node.data is not None:
            head.data, node.data = node.data.split(pos)
        head.ref, head.busy, head.held = node.ref, node.busy, node.held
        head.waiters = node.waiters
        head.window_freed, head.window_ref = node.window_freed, node.window_ref
        head.disk_group = node.disk_group
        units = pos // self.page_size
        for attr in ("host", "host_window", "disk", "disk_window"):
            spans = getattr(node, attr)
            if spans is not None:
                halves = [s.split(units) for s in spans]
                setattr(head, attr, [h for h, _ in halves])
                setattr(node, attr, [t for _, t in halves])
        if node.disk is not None or node.disk_window is not None or node.disk_state is not None:
            head.disk_dirty = node.disk_dirty = True
            self.dirty_disk_nodes.add(head)
            self.dirty_disk_nodes.add(node)
        self._link(head, parent)
        node.key = node.key[pos:]
        if node.value is not None:
            node.value = node.value[pos:]
        self._link(node, head)
        return head

    def _link(self, child: TreeNode, parent: TreeNode) -> None:
        child.parent = parent
        parent.children[self.key_fn(child.key)] = child

    def _unlink(self, node: TreeNode) -> None:
        del node.parent.children[self.key_fn(node.key)]

    def _attached(self, node: TreeNode) -> bool:
        return node.parent is not None and (
            node.parent.children.get(self.key_fn(node.key)) is node)

    def _gpu_len(self, node: TreeNode) -> int:
        return node.length if node.value is not None else 0

    def _host_eviction(self, reach: int, restore_targets: set[TreeNode] | None, active_entries=()):
        """Share eligibility between host capacity estimates and actual eviction."""
        soft = restore_targets is not None
        ends = self._resume_points() if soft or reach > 2 else set()
        targets = {pos for target in restore_targets or () for pos in self._resume_span(target)}

        def evictable(n: TreeNode) -> bool:
            if n.busy or n.held:
                return False
            if not n.ref:
                return reach == 2 or id(n) not in ends
            # A reader of a descendant locks the KV path, not this state.
            # Waiters on descendants also do not need this state.
            return (soft and n.host_state is not None and n.state is None and not n.state_ref
                    and id(n) not in ends and id(n) not in targets)

        def priority(n: TreeNode):
            level = 2 if id(n) in targets else int(id(n) in ends or n in active_entries)
            return level, self.policy.eviction_key(n, "host")

        return evictable, priority

    def held_spans(self, ends=()) -> list:
        """The host spans of every node held for a request in flight, or on the path to one of
        ``ends``."""
        on = {id(n) for end in ends for n in self._path(end)}
        return [s for n in self._nodes() if n.held or id(n) in on
                for s in (*(n.host or ()), *(n.host_window or ()), *(n.host_state or ()))]

    def path_kv(self, node: TreeNode) -> list[torch.Tensor]:
        """Existing KV locations on the path, including during a state-only restore."""
        return [n.value for n in self._path(node) if n.value is not None and self._attached(n)]

    def path_host(self, node: TreeNode) -> list:
        """Each node's paged host spans along the path to ``node``, root side first."""
        return [n.host for n in self._path(node)]

    def window_host(self, node: TreeNode, tokens: int) -> list:
        """(tokens, host window span) of each node holding the last ``tokens`` of the window
        ending at ``node``, root side first."""
        return [(n.length, n.host_window[0]) for n in reversed(self._window_nodes(node, tokens))]

    def hold(self, node: TreeNode, count: int) -> None:
        """Count a request in flight away from the GPU in (``count`` 1) or out (-1) of the
        path to ``node``: level 1, which no eviction or pruning takes (a pruning decision waits
        for the hold to go; so does removing an end nothing can resume from, as a pause off a
        page publishes, ``take_released``)."""
        gap = None
        for n in self._path(node):
            n.held += count
            self._drop_if_doomed(n)
            if gap is None and not n.held and n.value is None and n.host is None:
                gap = n
        if gap is not None:
            # Pressure took unbacked GPU KV above held host spans. A new commit may
            # have filled that gap in the meantime; otherwise the branch is unreachable.
            self._remove_branch(gap, self._released)
            node = gap.parent
        if count < 0 and self._attached(node):
            self._reclaim_dead(node, self._released)

    def _resume_points(self) -> set[int]:
        """Ids of each session's resume points (level 2): its latest end, a leaf, and its
        latest round's prompt end. A short turn may reuse a previous output without
        crossing another input checkpoint. Include the window above each point. The KV of their paths
        stays too: level 3 eviction takes no paged host KV (``evict_host``)."""
        kept = set()
        for leaf in self._nodes():
            if not leaf.is_leaf():
                continue
            prompt_end = leaf
            if leaf.prompt_end is not None and leaf.prompt_end.purpose is not None:
                prompt_end = leaf.prompt_end
            else:
                while not prompt_end.is_root() and prompt_end.purpose != INPUT:
                    prompt_end = prompt_end.parent
            for node in (leaf, prompt_end):
                kept.update(self._resume_span(node))
        return kept

    def _resume_span(self, node: TreeNode):
        """Only the endpoint and its live window need state or window copies."""
        covered = 0
        while not node.is_root():
            yield id(node)
            covered += node.length
            if self.window is None or covered >= self.window:
                break
            node = node.parent

    def _resumable_end(self, node: TreeNode) -> bool:
        if node.value is None and node.host is None and node.disk is None:
            return False
        if self.has_state and node.state is None and node.host_state is None and node.disk_state is None:
            return False
        gpu_window = node.value is not None and not node.window_freed
        return (self.window is None or gpu_window or node.host_window is not None
                or node.disk_window is not None)

    def _offload(self, node: TreeNode, out: Evicted) -> None:
        """Release GPU data while retaining the node and its held host descendants."""
        out.kv.append(node.value)
        self._account("kv", -node.length, locked=False)
        if self.window is not None and not node.window_freed:
            self._drop_window(node, out)
        node.window_freed = True
        if node.state is not None:
            self._drop_gpu_state(node, out)
        node.value = None

    def _remove_branch(self, node: TreeNode, out: Evicted) -> None:
        below = [node]
        for n in below:
            below.extend(n.children.values())
        for n in reversed(below):
            self._remove(n, out)

    def _remove(self, node: TreeNode, out: Evicted) -> int:
        """Unlink an unlocked leaf and hand back everything it holds."""
        if node.value is not None:
            out.kv.append(node.value)
            self._account("kv", -node.length, locked=False)
            if self.window is not None and not node.window_freed:
                self._drop_window(node, out)
        if node.state is not None:
            self._drop_gpu_state(node, out)
        self._drop_host_state(node)
        self._drop_disk_state(node)
        node.host = _release(node.host)
        node.host_window = _release(node.host_window)
        node.disk = _release(node.disk)
        node.disk_window = _release(node.disk_window)
        node.disk_dirty = False
        self.dirty_disk_nodes.discard(node)
        if node.disk_node_id is not None:
            self.deleted_disk_nodes.append(node.disk_node_id)
            node.disk_node_id = None
        self._unlink(node)
        return node.length

    def _reclaim_dead(self, node: TreeNode, out: Evicted) -> Tuple[TreeNode, int]:
        """Remove the non-restorable unlocked leaves a removal exposed, walking up. Returns the
        surviving ancestor and the tokens removed."""
        freed = 0
        while (node.is_leaf() and node.ref == 0 and not node.is_root() and not node.busy
               and not node.held and not self._resumable_end(node)):
            parent = node.parent
            freed += self._remove(node, out)
            node = parent
        return node, freed

    def _drop_window(self, node: TreeNode, out: Evicted) -> None:
        out.window.append(node.value)
        node.window_freed = True
        self._account("window", -node.length, locked=False)

    def _drop_gpu_state(self, node: TreeNode, out: Evicted, count: bool = True) -> None:
        """Drop the GPU copy of a state; the state is gone once no host or disk copy remains."""
        out.states.append(node.state)
        node.state = None
        self._account("state", -1, locked=False)
        if node.host_state is None and node.disk_state is None:
            self.stats["checkpoint_evicted"] += count
            node.purpose, node.state_doomed = None, False

    def _drop_host_state(self, node: TreeNode, count: bool = True) -> None:
        if node.host_state is None:
            return
        node.host_state = _release(node.host_state)
        self.host_states -= 1
        if node.state is None and node.disk_state is None:
            self.stats["checkpoint_evicted"] += count
            node.purpose, node.state_doomed = None, False

    def _drop_disk_state(self, node: TreeNode, count: bool = True) -> None:
        if node.disk_state is None:
            return
        node.disk_state = _release(node.disk_state)
        self.disk_states -= 1
        if node.state is None and node.host_state is None:
            self.stats["checkpoint_evicted"] += count
            node.purpose, node.state_doomed = None, False
        if node.disk is not None or node.disk_window is not None:
            node.disk_dirty = True
            self.dirty_disk_nodes.add(node)

    def _evicted(self, out: Evicted) -> Evicted:
        cat = lambda xs: torch.cat(xs) if xs else self.empty
        return Evicted(cat(out.kv), cat(out.window), out.states)

    def _account(self, kind: str, amount: int, *, locked: bool) -> None:
        (self.protected if locked else self.evictable)[kind] += amount

    def _move(self, kind: str, amount: int, *, to_protected: bool) -> None:
        sign = 1 if to_protected else -1
        self.protected[kind] += sign * amount
        self.evictable[kind] -= sign * amount

    @staticmethod
    def _queue(nodes: List[TreeNode], key: Callable):
        """Eviction candidates as a heap by the policy's key, and a function adding one."""
        seq = itertools.count()  # ties keep tree order
        entry = lambda n: (key(n), next(seq), n)
        heap = [entry(n) for n in nodes]
        heapq.heapify(heap)
        return heap, lambda n: heapq.heappush(heap, entry(n))

    def reclaimable(self) -> Evicted:
        """Read only: the GPU data eviction could release now, in any order. Paged KV of nodes no
        request or copy holds (nothing below them is held either), unlocked live windows and
        unlocked states no copy reads."""
        out = Evicted([], [], [])
        for n in self._nodes():
            if n.value is not None and n.ref == 0:
                out.kv.append(n.value)
            if (n.value is not None and self.window is not None and not n.window_freed
                    and n.window_ref == 0):
                out.window.append(n.value)
            if n.state is not None and n.state_ref == 0 and not n.busy:
                out.states.append(n.state)
        return self._evicted(out)

    def _takes(self, n: TreeNode) -> bool:
        """While ``uncopied`` lists the data the host refused, eviction takes only that: other
        data leaves the GPU its own way (a restore that just landed stays for its request)."""
        return not self.uncopied or n in self.uncopied

    def _may_drop(self, n: TreeNode) -> bool:
        """Whether ``n``'s GPU data may go without a host copy. A hold keeps host copies, not
        GPU memory: a request queued to be recomputed may hold data the host cannot take."""
        return not self.backed_eviction or n in self.uncopied

    def _may_back_up(self, n: TreeNode) -> bool:
        """Whether ``n`` may get a host copy now, the one test every backup path reads: no
        copy works on it. A parked prompt's prefix is backed up as any other."""
        return not n.busy

    def unbacked_cold(self) -> List[TreeNode]:
        """Cached prefix ends no request holds whose GPU KV, recurrent state or live window
        has no host copy yet."""
        return [n for n in self._nodes() if self._may_back_up(n) and (
            (n.value is not None and n.ref == 0 and n.host is None
             and all(c.value is None for c in n.children.values()))
            or (n.state is not None and n.state_ref == 0 and n.host_state is None)
            or (self.window is not None and n.value is not None and not n.window_freed
                and n.window_ref == 0 and n.host_window is None))]

    def gpu_kv(self, unlocked: bool = False) -> List[torch.Tensor]:
        """GPU locations of the cached prefixes, or only of those no request holds."""
        return [n.value for n in self._nodes() if n.value is not None and not (unlocked and n.ref)]

    def _nodes(self) -> List[TreeNode]:
        out, stack = [], list(self.roots.values())
        while stack:
            n = stack.pop()
            if not n.is_root():
                out.append(n)
            stack.extend(n.children.values())
        return out

    def _stamp(self, node: TreeNode) -> None:
        self._clk += 1
        base, off = self._clk * _EVENT_STRIDE, 0
        while not node.is_root():
            node.tic = base - off
            off += 1
            node = node.parent

    def _tick(self) -> int:
        self._clk += 1
        return self._clk * _EVENT_STRIDE


def _release(spans: list | None) -> None:
    for s in spans or ():
        if hasattr(s, "copy"):
            s.copy.release()
        else:
            s.release()
    return None



__all__ = ["RadixCache", "CacheHandle", "CopyPlan", "Evicted", "TreeNode"]
