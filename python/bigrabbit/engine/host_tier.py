"""Host storage, copy credits and transfer completion for one worker."""
from __future__ import annotations

from bigrabbit.kvcache.prefix_store import (
    Component,
    CopyTask,
    HostCopy,
    HostSpan,
    HostStore,
    PrefixTransfer,
)


def build_components(kv_pool, state_pool, draft_kv, *, window_pool, window: bool, state: bool,
                     required: bool) -> dict:
    """The cache's storage components by role. ``required`` (host tier on) turns a pool without
    the needed layout views into a startup error naming the missing storage capability.
    ``window_pool`` holds the window KV: the target pool, or the drafter's context."""
    def comp(pool, method, name, kind):
        if hasattr(pool, method):
            return Component(name, kind, getattr(pool, method))
        if required:
            raise ValueError(f"--prefix-cache-host-gib needs {kind} storage views from "
                             f"{type(pool).__name__} ({method}); this cache layout has none")
        return None

    paged = (kv_pool.prefix_components() if hasattr(kv_pool, "prefix_components")
             else [comp(kv_pool, "paged_views", "paged_kv", "paged")])
    if draft_kv is not None and draft_kv.paged_views():
        paged.append(comp(draft_kv, "paged_views", "draft_kv", "paged"))
    out = {"paged": [c for c in paged if c is not None], "window": None, "state": None}
    if window:
        name = "draft_window" if window_pool is draft_kv else "window_kv"
        out["window"] = comp(window_pool, "window_views", name, "window")
    if state:
        out["state"] = comp(state_pool, "state_views", "recurrent_state", "boundary_state")
    return out


class HostTier:
    def __init__(self, device, host_bytes: int, components: dict, window_limit: int, tp_group,
                 *, host_buf=None) -> None:
        self.store = HostStore(host_bytes, buf=host_buf)
        self.transfer = PrefixTransfer(device)
        self.tp_group = tp_group
        self.paged = components["paged"]
        self.host_bytes = {c.name: 0 for c in (*self.paged, components["window"],
                                              components["state"]) if c}
        self.restore_wait_ms = 0.0
        self.window_limit = window_limit
        self.window_inflight = 0
        # A waiting transfer gets the next poll's window slots before any idle backups.
        self.window_wanted = False

    @staticmethod
    def backup_units(comp, indices) -> int:
        return (len(comp.residency.missing_pages(indices)) if comp.residency is not None
                else len(indices))

    def backup_bytes(self, comp, indices) -> int:
        return self.backup_units(comp, indices) * comp.unit_bytes()

    def allocate_raw(self, comp, count: int, lease=None):
        """Allocate ``count`` units of ``comp`` directly in ``HostStore`` (e.g. disk staging)."""
        copy = HostCopy(self.store, comp, count, lease)
        if copy.segments is None:
            return None
        self.host_bytes[comp.name] += copy.allocated_bytes
        copy.on_free = self._freed
        return copy

    def allocate(self, comp, indices, lease):
        """Reserve the missing rows, sharing any immutable history already on the host."""
        def allocate(count):
            return self.allocate_raw(comp, count, lease)

        if comp.residency is not None:
            return comp.residency.backup(comp, indices, allocate)
        return allocate(len(indices))

    def _freed(self, copy: HostCopy) -> None:
        self.host_bytes[copy.comp.name] -= copy.allocated_bytes

    def complete(self, indices) -> None:
        """A complete page keeps its host copy across restore. A writable tail does not."""
        for comp in self.paged:
            if comp.residency is not None:
                comp.residency.immutable.update(int(p) for p in indices)

    def credit(self, window_tokens: int, *, save: bool = False) -> bool:
        """Private saves obey the queue limit. A single oversize window can run alone."""
        if save and self.transfer.backup_full:
            return False
        ok = not self.window_inflight or self.window_inflight + window_tokens <= self.window_limit
        self.window_wanted |= not ok
        return ok

    def submit(self, direction: str, tasks, window_tokens: int, done) -> None:
        def finish():
            self.window_inflight -= window_tokens
            done()

        self.window_inflight += window_tokens
        self.transfer.submit(direction, tasks, finish)

    @staticmethod
    def tasks(units, copies) -> list:
        return [CopyTask(comp, idx, HostSpan(copy, 0, len(idx)))
                for (comp, idx), copy in zip(units, copies, strict=True)]

    # ---------------------------------------------------------------- lifecycle
    def poll(self, residency) -> None:
        self.transfer.poll(self.tp_group, residency)

    def drain(self) -> None:
        self.transfer.drain(self.tp_group)

    def status(self) -> dict:
        t = self.transfer
        return {
            "enabled": True,
            # Values are this worker's (TP rank 0's); an instance total is per-rank x tp_size.
            "scope": "worker",
            "tp_size": 1 if self.tp_group is None else self.tp_group.size(),
            "host_budget_bytes": self.store.budget,
            "host_allocated_bytes": self.store.budget,
            "host_used_bytes": self.store.used,
            "host_inflight_bytes": t.inflight_bytes,
            "transfer_device_bytes": t.device_bytes,
            "restore_wait_ms": self.restore_wait_ms,
            **t.stats,
        }

    def component_status(self, comp: Component) -> dict:
        per = self.transfer.comp_bytes.get(comp.name, {})
        return {"host_used_bytes": self.host_bytes.get(comp.name, 0),
                "h2d_bytes": per.get("h2d", 0), "d2h_bytes": per.get("d2h", 0)}
