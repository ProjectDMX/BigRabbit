from __future__ import annotations

import torch

from bigrabbit.kernel.gdn_precision import RECURRENCE_DTYPE
from bigrabbit.kernel.triton.gdn_replay import gdn_replay_advance, gdn_replay_fold


def replay_shapes(n_layers, conv_dim, v_heads, k_heads, key_dim, value_dim, kernel, dtype,
                  rows, ring, draft_steps, graph_batch,
                  slot_states=()) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Shape and dtype of every ReplaySSM buffer; allocation and byte budgets both use it."""
    shapes = {
        "u": ((n_layers, rows, v_heads, ring, value_dim), RECURRENCE_DTYPE),
        "k": ((n_layers, rows, k_heads, ring, key_dim), RECURRENCE_DTYPE),
        "g": ((n_layers, rows, v_heads, ring), RECURRENCE_DTYPE),
        "start": ((rows,), torch.int32),   # checkpoint position per record row
        "stats": ((2,), torch.int64),      # folds, folded records
    }
    if draft_steps:
        width = min(draft_steps + 1, ring // 2)
        # Two pending rounds remain addressable until the older output is drained.
        # Raw conv inputs by absolute position: the target's kernel-1 inputs before a round
        # plus the round's draft/verify inputs.
        shapes["window"] = ((n_layers, rows, kernel - 1 + 2 * width, conv_dim), dtype)
        # The target's declared slot states after every verify input, plus a sink input for a
        # captured graph's padding rows; the committed one becomes the live state (the records
        # above only stand in for the GDN state).
        for spec in (spec for spec in slot_states if not spec.draft):
            shapes[f"verify_{spec.name}"] = (
                (max(1, len(spec.layer_ids)), rows, 2 * width + 1, *spec.shape),
                spec.dtype if spec.dtype is not None else dtype)
    if graph_batch:
        # Fixed per-sequence rows, slots and offsets that captured graphs read; decode, draft
        # and verify replays run in stream order, each staging its own values right before.
        shapes["graph_rows"] = ((graph_batch,), torch.int32)
        shapes["graph_slots"] = ((graph_batch,), torch.int32)
        shapes["graph_cu"] = ((graph_batch + 1,), torch.int32)
    return shapes


# Buffers that are not per record row; every other buffer keeps each row's layers adjacent.
FIXED = ("start", "stats", "graph_rows", "graph_slots", "graph_cu")


def _device(values, device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


class GdnReplay:
    """Update records of each active request's GDN inputs after its checkpoint.

    A request's record row is its ``table_idx``; its full-state slot is the checkpoint at
    position ``start[row]`` (GPU), and its records ``[start, cached_len)`` complete the target
    state. Draft and verify also write records past ``cached_len``; they become target history
    only as ``cached_len`` advances over them. Folds are decided on the GPU from ``start``:
    target decode folds and advances ``start`` before its first GDN layer, an SD round before
    drafting. The host only resets ``start`` at prefill.
    """

    def __init__(self, pool, shapes, device, runtime=None) -> None:
        self.pool = pool
        from .linear_state_pool import slot_major
        from .runtime_pool import Units, slot_rows

        # Per-layer records keep each row's layers adjacent, like the state slots. With a shared
        # runtime a row is mapped while a request holds its table row.
        buffers, banks = {}, []
        for name, (shape, dtype) in shapes.items():
            if name in FIXED:
                buffers[name] = torch.zeros(shape, dtype=dtype, device=device)
            elif runtime is None:
                buffers[name] = slot_major(shape, dtype, device)
            else:
                buffers[name], bank = slot_rows(runtime, f"replay_{name}", shape, dtype)
                banks.append(bank)
        self.units = Units(banks) if banks else None
        if self.units is not None:
            self.units.pin([0])  # every layer view starts inside row 0
        self.u, self.k, self.g = buffers["u"], buffers["k"], buffers["g"]
        self.start, self.stats = buffers["start"], buffers["stats"]
        self.window = buffers.get("window")
        self.verify_states = {name.removeprefix("verify_"): buffer
                              for name, buffer in buffers.items() if name.startswith("verify_")}
        self.graph_rows = buffers.get("graph_rows")
        self.graph_slots = buffers.get("graph_slots")
        self.graph_cu = buffers.get("graph_cu")
        self.rows, self.ring = self.u.shape[1], self.u.shape[3]
        # (first, last) positions whose conv state the window holds after a round's commit.
        self.window_span: list[tuple[int, int] | None] = [None] * self.rows
        # Logical positions per role, folds, exports and fold-kernel GPU time, for /v1/stats.
        self.counts = dict.fromkeys(("ar_tokens", "draft_tokens", "verify_tokens", "flushes",
                                     "flushed_records", "snapshot_exports"), 0)
        self.counts.update(flush_gpu_ms=0.0, export_gpu_ms=0.0)
        self._timed: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._stats_host = torch.zeros(2, dtype=torch.int64, pin_memory=True)
        self._stats_copied: torch.cuda.Event | None = None
        self.flush_base = [0, 0]  # folds and folded records of the objects a rebuild replaced
        # Compile the export and round fold/advance variants now, not inside the first round or
        # donation (the decode variants compile with the graphs); padding rows do nothing.
        pad = _device([-1], device)
        for widths in (0, pad):
            gdn_replay_fold(pool.recurrent_states, self.u, self.k, self.g, self.start, pad, pad,
                            pad, pad, widths)
        gdn_replay_advance(self.start, self.stats, pad, pad, pad, self.ring)

    def snapshot(self) -> dict:
        """Counters as of the previous snapshot's copy of the GPU fold counters (lagging by
        one report so reading never waits), plus the GPU time of completed fold kernels."""
        pending = []
        for key, start, end in self._timed:
            if end.query():
                self.counts[key] += start.elapsed_time(end)
            else:
                pending.append((key, start, end))
        self._timed = pending
        if self._stats_copied is None or self._stats_copied.query():
            if self._stats_copied is not None:
                self.counts["flushes"], self.counts["flushed_records"] = (
                    base + n for base, n in zip(self.flush_base, self._stats_host.tolist()))
            self._stats_host.copy_(self.stats, non_blocking=True)
            self._stats_copied = torch.cuda.Event()
            self._stats_copied.record()
        return dict(self.counts)

    def observe(self, batch) -> None:
        """Count the real positions a forward runs through the records. A verify's are its
        gated lengths, known only when the round commits (``SpeculativeDecoder.observe``)."""
        if batch.is_speculative_verify:
            return
        if batch.draft_experts is not None:
            self.counts["draft_tokens"] += batch.size
        else:
            self.counts["ar_tokens"] += batch.decode_size

    @staticmethod
    def _slot(req) -> int:
        return req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx

    def record_rows(self, reqs) -> list[int]:
        """Record row per request; padding rows (the graph dummy) are -1."""
        return [r.table_idx if r.table_idx < self.rows else -1 for r in reqs]

    def begin_prefill(self, reqs) -> None:
        # Prefill leaves the complete state in the slot: no records until the next decode.
        self.restart(reqs, [req.device_len for req in reqs])

    def restart(self, reqs, positions) -> None:
        """Each request's slot holds its complete state after ``positions`` inputs."""
        if not reqs:
            return
        device = self.pool.device
        rows = [req.table_idx for req in reqs]
        self.start[_device(rows, device)] = _device(positions, device)
        for row in rows:
            self.window_span[row] = None

    def _fold(self, rows, src, dst, ends, widths, key: str) -> None:
        pool = self.pool
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        gdn_replay_fold(pool.recurrent_states, self.u, self.k, self.g, self.start, rows, src,
                        dst, ends, widths)
        end.record()
        self._timed.append((key, start, end))

    def can_export(self, req, position: int) -> bool:
        """The complete state after ``position`` inputs is reachable now: the current state,
        or a position inside the round committed since the last forward (nothing has folded
        past it yet)."""
        span = self.window_span[req.table_idx]
        return position == req.cached_len or (
            span is not None and span[1] == req.cached_len and span[0] <= position <= span[1])

    def export(self, req, position: int, dst: int) -> None:
        """Write the complete state after ``position`` inputs (see ``can_export``) into ``dst``."""
        row, slot = req.table_idx, self._slot(req)
        device = self.pool.device
        self._fold(*(_device([v], device) for v in (row, slot, dst, position)), 0, "export_gpu_ms")
        self.counts["snapshot_exports"] += 1
        conv = self.pool.conv_states
        span = self.window_span[row]
        if span is not None and span[0] <= position <= span[1]:
            conv[:, dst] = self.window[:, row, self._window_cols(position)].transpose(-1, -2)
        else:
            conv[:, dst].copy_(conv[:, slot])

    def materialize(self, req) -> None:
        """Make the request's own slot its complete current state (it is about to be donated)."""
        device = self.pool.device
        row, slot, end = (_device([v], device) for v in (req.table_idx, self._slot(req), req.cached_len))
        self._fold(row, slot, slot, end, 0, "export_gpu_ms")
        self.counts["snapshot_exports"] += 1

    def _window_cols(self, position: int) -> list[int]:
        # Conv state at ``position``: the raw inputs of the kernel-1 positions before it.
        width, km1 = self.window.shape[2], self.pool.conv_states.shape[-1]
        return [(position - km1 + j) % width for j in range(km1)]

    def begin_round(self, reqs, lengths, *, firsts, previous=None, draft=True) -> _ReplayRound:
        """Reserve records without folding past an unconfirmed round's start.

        ``firsts`` supplies device logical input positions for the next round. ``previous``
        is a CUDA vector of safe rollback anchors in this batch's request order.
        """
        device = self.pool.device
        rows = [req.table_idx for req in reqs]
        slots = [self._slot(req) for req in reqs]
        rows_t, slots_t, widths_t = (
            _device(v, device) for v in (rows, slots, [n + 1 for n in lengths]))
        firsts_t = firsts.to(torch.int32).clone()
        anchor = firsts_t if previous is None else previous.to(torch.int32)
        widths_t = firsts_t - anchor + widths_t
        # Folding through an unconfirmed round would destroy a later stop rollback.
        self._fold(rows_t, slots_t, slots_t, anchor, widths_t, "flush_gpu_ms")
        gdn_replay_advance(self.start, self.stats, rows_t, anchor, widths_t, self.ring)
        conv = self.pool.conv_states
        km1 = conv.shape[-1]
        cols = (firsts_t[:, None] - km1 + torch.arange(km1, device=device)) % self.window.shape[2]
        self.window[:, rows_t[:, None], cols] = conv[:, slots_t].transpose(-1, -2)
        if draft:
            for name, records in self.verify_states.items():
                records[:, rows_t, (firsts_t - 1) % (records.shape[2] - 1)] = self.pool.slot_states[name][:, slots_t]
        for row in rows:
            self.window_span[row] = None
        return _ReplayRound(self, reqs, rows, rows_t, slots_t, firsts_t, draft)

    def commit_device(self, rows, slots, firsts, retained, mask=None):
        ends = firsts + retained
        conv = self.pool.conv_states
        km1 = conv.shape[-1]
        cols = (ends[:, None] - km1 + torch.arange(km1, device=conv.device)) % self.window.shape[2]
        active = retained > 0 if mask is None else (retained > 0) & mask
        conv[:, slots] = torch.where(active[None, :, None, None],
                                    self.window[:, rows[:, None], cols].transpose(-1, -2), conv[:, slots])
        for name, records in self.verify_states.items():
            state = self.pool.slot_states[name]
            last = (ends - 1) % (records.shape[2] - 1)
            keep = active.reshape(1, -1, *([1] * (state.ndim - 2)))
            state[:, slots] = torch.where(keep, records[:, rows, last], state[:, slots])


class _ReplayRound:
    """One SD round retained until host drain, including a shorter stop rollback."""

    def __init__(self, replay, reqs, rows, rows_t, slots_t, firsts_t, draft):
        self.replay, self.reqs, self.rows, self.draft = replay, list(reqs), rows, draft
        self.rows_device, self.slots_device, self.firsts_device = rows_t, slots_t, firsts_t

    def prepare_verify(self, batch, lengths) -> None:
        if self.draft:
            for name, records in self.replay.verify_states.items():
                self.replay.pool.slot_states[name][:, self.slots_device] = records[
                    :, self.rows_device, (self.firsts_device - 1) % (records.shape[2] - 1)]
        if self.replay.verify_states:
            device = self.replay.pool.device
            counts = _device([n + 1 for n in lengths], device)
            total = sum(lengths) + len(lengths)
            offsets = counts.cumsum(0) - counts
            requests = torch.repeat_interleave(torch.arange(len(lengths), device=device), counts,
                                               output_size=total)
            positions = self.firsts_device[requests] + torch.arange(total, device=device) - offsets[requests]
            width = next(iter(self.replay.verify_states.values())).shape[2] - 1
            batch.verify_records = (self.rows_device[requests].long(), (positions % width).long())

    def commit_device(self, retained: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Commit positive retained lengths without host reads; zero rows are terminating.

        May run again with shorter lengths after the next round has written its records.
        The caller keeps this handle until that rollback decision is final.
        """
        self.replay.commit_device(*self.commit_buffers, retained, mask)

    @property
    def commit_buffers(self):
        return self.rows_device, self.slots_device, self.firsts_device

    def finish(self, retained) -> None:
        # Drain restores confirmed host lengths before releasing this round.
        for req, row, count in zip(self.reqs, self.rows, retained, strict=True):
            if count:
                self.replay.window_span[row] = (req.cached_len - count, req.cached_len)
