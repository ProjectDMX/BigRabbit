from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from bigrabbit.core import Batch
from bigrabbit.distributed import DistributedCommunicator
from bigrabbit.engine import ForwardOutput
from bigrabbit.engine.sample import make_device_tensor
from bigrabbit.engine.speculative_commit import (
    accepted_output,
    greedy_accept,
    proposal_slots,
    retain_tokens,
)
from bigrabbit.kernel.triton.speculative_metadata import prepare_query_kernels, store_tokens_kernel
from bigrabbit.speculative.self_draft import SelfDrafter
from bigrabbit.utils import div_ceil

from .forcing import forcing, take_forced
from .resident_decode import prepare_stable_decode
from .window_stats import Window, WindowStats

# A request's drafts end at the first one whose confidence is below this constant (Strata's
# --spec-min-p; 0.3 beat its 0.5 on Flash-Next and GLM TP2). No per-request or measured SD-vs-AR control.
P_MIN = 0.3

if TYPE_CHECKING:
    from bigrabbit.engine import Engine
    from bigrabbit.engine.cache import CacheManager
    from bigrabbit.engine.forward import ForwardInput
    from bigrabbit.engine.table import TableManager


@dataclass
class SpeculativeRound:
    """Drafted tokens and their provisional resources, ready for target verification."""

    batch: Batch
    verify: Batch
    proposals: torch.Tensor
    draft_probs: torch.Tensor | None
    lengths: list[int]
    ends: list[int]
    state: object | None
    sample_args: object
    history: object | None = None  # the drafter's own history (DraftResult.history)
    window: Window | None = None


@dataclass
class SpeculativeCursor:
    next_starts: torch.Tensor
    terminal: torch.Tensor
    caps: list[int]


class _Commit:
    """The target's states and the drafter's history, committed at the same retained length."""

    def __init__(self, owner, target, window: Window) -> None:
        self.owner = owner
        self.target = target
        self.window = window
        self.parts = [] if target is None else [target]
        self.release = None

    def commit_device(self, retained, mask=None) -> None:
        for part in self.parts:
            part.commit_device(retained, mask)

    def commit(self, retained, rollback) -> None:
        if any(rollback):
            self.commit_device(make_device_tensor(retained, torch.int32, self.owner.engine.device),
                               make_device_tensor(rollback, torch.bool, self.owner.engine.device))
        for part in self.parts:
            part.finish(retained)
        if self.release is not None:
            self.release()


class SpeculativeDecoder:
    """Share target history, draft into temporary KV, then verify and commit a prefix."""

    def __init__(
        self,
        engine: Engine,
        cache: CacheManager,
        table: TableManager,
        prepare: Callable[[Batch], ForwardInput],
    ) -> None:
        self.engine = engine
        self.cache = cache
        self.table = table
        self.prepare = prepare
        self.ar_input = None
        self.draft_views: list = []  # shared runtime: views whose draft pages are reserved
        self.uncommitted: _Commit | None = None  # until the whole forward hands off its outputs
        self.phase = engine.config.speculative_phase
        # FlashInfer uses its updated default-generator offset for the current draw.
        # A separate seed keeps subsequent Torch draws from reusing that random stream.
        self.generator = torch.Generator(device=engine.device)
        self.generator.manual_seed((torch.cuda.initial_seed() + 1) % (1 << 64))
        drafter = engine.config.drafter_class
        if drafter is SelfDrafter:
            self.drafter = SelfDrafter(engine, table, self._logits, self.generator)
        else:
            self.drafter = drafter(engine, table, self.generator)
        # tp > 1: every rank commits rank 0's acceptance, so no rank can diverge or hang.
        self.comm = DistributedCommunicator() if engine.config.tp_info.size > 1 else None
        self.control = getattr(self.drafter, "control", None)
        self.windows = WindowStats(engine)
        self.draft_tokens = 0
        self.accepted_draft_tokens = 0
        self.emitted_tokens = 0
        self.verify_positions = [0, 0]  # real and physical
        self.verify_steps = 0
        self.verify_rounds = {"inwave": 0, "outwave": 0}
        self.verify_requests = {"inwave": 0, "outwave": 0}
        # Decode requests that ran AR instead of SD, by reason.
        self.fallback_requests: dict[str, int] = {}
        # Requests that ran SD with a shorter draft: cut by their own output tail or by a resource.
        self.clipped_requests = {"tail": 0, "capacity": 0}
        self.state_slot_stops = 0
        self.draft_length_histogram = [0] * (engine.config.speculative_num_steps + 1)
        self.eos_ids = torch.empty(0, dtype=torch.int32, device=engine.device)
        prepare_query_kernels(table.token_pool, table.page_table, engine.config.speculative_num_steps)

    def snapshot(self) -> dict:
        result = {
            "drafter": self.engine.config.speculative_drafter,
            "phase": self.phase,
            "draft_tokens": self.draft_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
            "emitted_tokens": self.emitted_tokens,
            "verify_positions": self.verify_positions[0],
            "verify_physical_positions": self.verify_positions[1],
            "verify_steps": self.verify_steps,
            "verify_rounds": dict(self.verify_rounds),
            "verify_requests": dict(self.verify_requests),
            "fallback_requests": dict(self.fallback_requests),
            "clipped_requests": dict(self.clipped_requests),
            "state_slot_stops": self.state_slot_stops,
            "draft_length_histogram": list(self.draft_length_histogram),
        }
        result.update(self.drafter.snapshot())
        result.update(self.windows.snapshot())
        return result

    def _record_lengths(self, lengths) -> None:
        for length in lengths:
            self.draft_length_histogram[length] += 1

    def _fallback(self, reason: str, batch: Batch) -> None:
        self.fallback_requests[reason] = self.fallback_requests.get(reason, 0) + batch.size

    def _draft_lengths(self, batch: Batch) -> tuple[list[int], bool]:
        """Per-request draft limits and whether free KV pages or window slots, not the tail, cut one."""
        config = self.engine.config
        budget = config.max_forward_len - batch.size
        pages = self.cache.available_size // self.cache.page_size
        page_size = self.cache.page_size
        cache, windows = self.cache, None
        if cache.swa_paged:
            # Each drafted position also binds a window slot; release what the requests have
            # moved past before shortening any draft.
            if cache.swa_available_size < batch.size * config.speculative_num_steps:
                cache.maybe_free_swa_out_of_window(batch.reqs, force=True)
            windows = cache.swa_available_size
        lengths = []
        kv_short = False
        for req, reserved in zip(batch.reqs, batch.speculative_reserved_ends
                                 or [r.device_len for r in batch.reqs]):
            first_page = div_ceil(reserved, page_size)
            capacity = (first_page + pages) * page_size - req.device_len
            if windows is not None:
                capacity = min(capacity, (first_page + windows // page_size) * page_size - req.device_len)
            # A request ending its thinking takes one forced token per step.
            wanted = 0 if forcing(req) else max(0, min(config.speculative_num_steps, req.remain_len - 1, budget))
            length = max(0, min(wanted, capacity))
            kv_short |= length < wanted
            lengths.append(length)
            budget -= length
            taken = max(0, div_ceil(req.device_len + length, page_size) - first_page)
            pages -= taken
            if windows is not None:
                windows -= taken * page_size
        return lengths, kv_short

    def _logits(self, batch: Batch) -> torch.Tensor:
        batch.padded_reqs = batch.reqs
        forward_input = self.prepare(batch)
        batch.input_ids = self.table.token_pool[forward_input.input_tuple]
        return self.engine.compute_logits(batch)

    def allows(self, in_wave: bool) -> bool:
        return self.phase in ("all", "inwave" if in_wave else "outwave")

    def estimate(self, batch: Batch, in_wave: bool) -> list[int] | None:
        """Draft lengths of the round this batch would run here, None for AR: from the phase
        and the output tails only, reserving nothing. Admission may still shorten or refuse
        it for capacity."""
        steps = self.engine.config.speculative_num_steps
        lengths = [min(steps, req.remain_len - 1) for req in batch.reqs]
        if not self.allows(in_wave) or not any(lengths):
            return None
        return lengths

    def verify_rows(self, size: int, real: int) -> int:
        graphs = self.engine.graph_runner.speculative
        return graphs.verify_tokens(size, real) if graphs is not None else real

    def observe(self, batch, output, accepted: list, retained: list, rollback: list) -> None:
        """Committed outcome of the last round: per request the drafts the target accepted
        (None when unknown), before any stop truncated them."""
        self.accepted_draft_tokens += sum(a for a in accepted if a is not None)
        counts = output.speculative_lengths_cpu.tolist()
        discarded = any(count > 0 and kept == 0 for count, kept in zip(counts, retained, strict=True))
        self.windows.cancelled_rounds += int(discarded or any(rollback))
        lengths = [max(0, count - 1) for count in counts]
        window = output.window
        self.windows.gated_positions += sum(cap - length for cap, length, count in
                                            zip(window.lengths, lengths, counts) if count)
        window.lengths, window.drafts, window.rows = lengths, sum(lengths), sum(counts)
        self.engine.graph_runner.finish_replays(window.replay_shapes, window.rows)
        self.draft_tokens += sum(lengths)
        self.verify_positions[0] += sum(counts)
        pool = self.engine.linear_state_pool
        if pool is not None and pool.replay is not None:
            pool.replay.counts["verify_tokens"] += sum(counts)
        self._record_lengths(lengths)

    def forward(self, forward_input: ForwardInput) -> ForwardOutput | None:
        """One decode step outside a prefill wave: SD when allowed, else AR."""
        batch = forward_input.batch
        waiting_ar = (self.control is not None and self.control.waiting is not None
                      and self.control.waiting[1] == 0)
        if waiting_ar and batch.speculative_anchor_device is not None:
            # Retire an unprofitable drafter on the ordinary AR path.
            return None
        window = self.windows.begin(batch.size)
        round_ = None
        if not self.allows(False):
            self._fallback("phase", batch)
        else:
            lengths = self.admit(batch, window)
            if lengths is not None and (batch.has_pending_ar or (
                    self.control is not None and self.control.waiting is not None)):
                return None
            round_ = self.start(batch, lengths, window=window) if lengths is not None else None
        if round_ is None:
            if batch.speculative_anchor_device is not None:
                lengths = [0] * batch.size
                pool = self.cache.linear_state_pool
                if self.cache.page_units is not None:
                    self._reserve_round(batch, lengths)
                    if not self.draft_views:
                        return None
                elif pool is not None and pool.replay is None and pool.num_free_slots < batch.size:
                    return None
                round_ = self.start(batch, lengths, window=window)
            else:
                if forward_input.input_tuple is None:
                    forward_input, self.ar_input = prepare_stable_decode(
                        batch, self.ar_input, engine=self.engine, token_pool=self.table.token_pool,
                        build_forward_input=self.prepare)
                    batch.input_ids = self.table.token_pool[forward_input.input_tuple]
                output = self.engine.forward_batch(batch, forward_input.sample_args)
                self.table.token_pool[forward_input.write_tuple] = output.next_tokens_gpu
                self._record_lengths([0] * batch.size)
                return self.windows.end(window, output, [0] * batch.size)
        logits = self.engine.compute_logits(round_.verify)
        return self.finish(round_, logits, "outwave")

    def admit_inwave(self, batch: Batch, window: Window) -> list[int] | None:
        """Draft lengths of a ragged round beside a prefill wave, or None for AR."""
        if not self.allows(True):
            self._fallback("phase", batch)
            return None
        lengths = self.admit(batch, window)
        if lengths is None:
            self._record_lengths([0] * batch.size)
        return lengths

    def admit(self, batch: Batch, window: Window) -> list[int] | None:
        """Admit each request's legal draft length before writing provisional state."""
        steps = self.engine.config.speculative_num_steps
        lengths, kv_short = self._draft_lengths(batch)
        limited = self.cache.limit_speculation(lengths)
        if any(lengths) and not any(limited):
            self.state_slot_stops += 1
        if not any(lengths):
            reason = "kv_capacity" if kv_short else "thinking_budget" if any(map(forcing, batch.reqs)) else "tail"
        elif not any(limited):
            reason = "state_capacity"
        else:
            reason = None
            if self.control is None and batch.has_pending_ar and not window.in_wave:
                return limited
            if self.cache.page_units is not None:
                def reserve(selected):
                    nonlocal limited
                    if not any(selected):
                        return selected
                    reserved = self._reserve_round(batch, selected, in_wave=window.in_wave)
                    if reserved != selected:
                        limited = reserved
                    return reserved

                # Decide AR before reclaiming prefixes; price only the shape that fits.
                lengths = self.drafter.plan(batch, limited, window=window, reserve=reserve)
            else:
                lengths = self.drafter.plan(batch, limited, window=window)
            if self.control is not None and self.control.waiting is not None and not window.in_wave:
                return lengths
            if not any(lengths):
                reason = "kv_capacity" if not any(limited) else "draft_plan"
        if reason is not None:
            self._drop_round()
            self._fallback(reason, batch)
            return None
        for req, length in zip(batch.reqs, limited):
            if forcing(req):
                continue
            if length < min(steps, req.remain_len - 1):
                self.clipped_requests["capacity"] += 1
            elif length < steps:
                self.clipped_requests["tail"] += 1
        return lengths

    def _reserve_round(self, batch: Batch, lengths: list[int], *, in_wave: bool = False) -> list[int]:
        """Reserve the round, shortening drafts until its actual rows fit."""
        self._drop_round()
        pool = self.cache.linear_state_pool
        reserved_ends = batch.speculative_reserved_ends or [req.device_len for req in batch.reqs]
        while True:
            views = [copy(req) for req in batch.reqs]
            for view, length, reserved in zip(views, lengths, reserved_ends, strict=True):
                view.cached_len, view.device_len = reserved, max(reserved, view.device_len + length)
            states = pool.speculative_size(lengths) if pool is not None else 0
            # Waves have already claimed their verification rows. A replay
            # writes into graph storage, while an eager round needs its own.
            need = 0
            if not in_wave and self.engine.prefill_arena is not None:
                rows = batch.size + sum(lengths)
                graphs = self.engine.graph_runner.speculative
                if graphs is None or not graphs.covers_verify(batch.size, rows):
                    need = self.engine.prefill_bytes(rows, verify=True)
            self.draft_views = views
            if self.cache.reserve_round(views, states, prefill_bytes=need):
                return lengths
            self.draft_views = []
            if not any(lengths):
                break
            limit = max(lengths) // 2
            lengths = [min(length, limit) for length in lengths]
        return [0] * len(lengths)

    def _drop_round(self) -> None:
        """Give back what a round that does not run had reserved."""
        for view in self.draft_views:
            self.cache.cancel_decode_reservation(view)
        self.draft_views = []
        self.cache.drop_speculative_slots()

    def launched(self) -> None:
        """The registered output now owns this round, even if the next round fails."""
        self.uncommitted = None

    def discard(self) -> None:
        self._drop_round()
        if self.uncommitted is not None:
            window = self.uncommitted.window
            self.engine.graph_runner.finish_replays(window.replay_shapes, None)
            self.uncommitted.commit([0] * window.size, [])
            self.uncommitted = None

    def start(self, batch: Batch, lengths: list[int], *, window: Window) -> SpeculativeRound:
        """Draft the admitted lengths and prepare the verification batch."""
        self.ar_input = None
        window.attempted = any(lengths)
        starts = [req.device_len for req in batch.reqs]
        reserved = batch.speculative_reserved_ends or starts
        ends = [max(old, start + length) for old, start, length in zip(reserved, starts, lengths, strict=True)]
        if batch.query_starts_device is None:
            batch.query_starts_device = make_device_tensor(
                [start - 1 for start in starts], torch.int32, self.engine.device)
        active = (torch.ones(batch.size, dtype=torch.int32, device=self.engine.device)
                  if batch.query_lengths_device is None else (batch.query_lengths_device > 0).int())
        # The views a shared runtime reserved the draft pages for at admission.
        views = self.draft_views or [copy(req) for req in batch.reqs]
        state = self.cache.begin_speculation(
            batch.reqs, views, lengths, draft=self.drafter.uses_target_state,
            firsts=batch.query_starts_device, previous=batch.speculative_anchor_device)
        self.uncommitted = _Commit(self, state, window)
        # The ordinary decode query is already allocated. Reserve only the extra
        # span; the same physical slots serve drafting and target verification.
        for req, old, end in zip(views, reserved, ends, strict=True):
            req.cached_len, req.device_len = old, end
        self.cache.allocate_paged(views, speculative=True)
        self.draft_views = []

        if self.control is not None:
            self.control.mark(window)
        draft = self.drafter.propose(batch, views, starts, lengths)
        if self.control is not None:
            self.control.mark(window)
        lengths = draft.lengths
        if any(lengths):
            caps = make_device_tensor(lengths, torch.int32, self.engine.device)
            kept = (draft.confidence >= P_MIN).to(torch.int32).cumprod(1).sum(1)
            kept = torch.minimum(kept, caps).to(torch.int32)
            if self.comm is not None:
                self.comm.broadcast(kept)
        else:
            kept = torch.zeros_like(active)
        limits = make_device_tensor([req.max_device_len for req in batch.reqs], torch.int32, self.engine.device)
        remaining = (limits - batch.query_starts_device - 1).clamp_min(0)
        counts = torch.minimum(kept + 1, remaining) * active
        if draft.probabilities is not None:
            kept = (counts - 1).clamp_min(0)
            positions = torch.arange(draft.probabilities.shape[1], device=self.engine.device)
            draft.probabilities.masked_fill_(positions[None, :, None] >= kept[:, None, None], 0)

        # The verify batch holds only the positions the gate kept: reading the kept counts here
        # (the round's one wait on the device) sizes it, and picks its graph, by the real rows.
        query_rows = torch.stack((batch.query_starts_device, counts)).tolist()
        kept_lengths = [max(count - 1, 0) for count in query_rows[1]]
        # Target attention overwrites every provisional query, layer by layer,
        # while retaining only the already verified prefix before the round.
        for req, start, length in zip(views, starts, kept_lengths, strict=True):
            req.cached_len, req.device_len = start - 1, start + length
        verify = Batch(views, is_speculative_verify=True,
                       replay_shapes=window.replay_shapes,
                       query_starts_device=batch.query_starts_device,
                       query_lengths_device=counts, query_rows=query_rows,
                       query_indptr_device=torch.cat((torch.zeros(1, dtype=torch.int32, device=counts.device),
                                                      counts.cumsum(0, dtype=torch.int32))))
        if state is not None:
            state.prepare_verify(verify, kept_lengths)
        verify.padded_reqs = verify.reqs
        verify_input = self.prepare(verify)
        verify.input_ids = self.table.token_pool[verify_input.input_tuple]
        if draft.history is not None:
            draft.history.verify = verify  # its real streams are the history's inputs
        return SpeculativeRound(batch, verify, draft.tokens, draft.probabilities,
                                lengths, ends, state, verify_input.sample_args, draft.history, window)

    def finish(self, round_: SpeculativeRound, logits: torch.Tensor, phase: str) -> ForwardOutput:
        """Accept, clip, and commit on the device; the host drains one packed result."""
        import triton

        if self.control is not None:
            self.control.mark(round_.window)
        engine, sampler = self.engine, self.engine.sampler
        batch, verify, proposals = round_.batch, round_.verify, round_.proposals
        forced = take_forced(batch)
        if forced is not None:
            _force_first_rows(logits, verify.query_indptr_device, verify.query_lengths_device, forced)
        physical = verify.positions.numel()
        self.verify_positions[1] += self.verify_rows(batch.size, physical) if phase == "outwave" else physical
        self.verify_steps += 1
        self.verify_rounds[phase] += 1
        self.verify_requests[phase] += batch.size
        size, width = proposals.shape
        device = engine.device
        graphs = engine.speculative_commit
        captured = (graphs.replay(round_, logits, self.table.token_pool, self.eos_ids)
                    if graphs is not None and round_.sample_args.temperatures is None else None)
        state = self.uncommitted
        if captured is not None:
            packet, next_starts, terminal, history, buffers = captured
            state.release = lambda: graphs.release(buffers)
            if history is not None:
                state.parts.append(history)
            return self._result(round_, packet, next_starts, terminal, state, phase)
        engine.graph_runner.eager_counts["commit"] += 1
        table_rows, limits, ignore_eos = make_device_tensor(
            [req.table_idx for req in batch.reqs] + [req.max_device_len for req in batch.reqs]
            + [req.sampling_params.ignore_eos for req in batch.reqs], torch.int64, device).split(size)
        counts, firsts, cu = verify.query_lengths_device, verify.query_starts_device, verify.query_indptr_device
        req_ids = verify.query_requests_device
        args = round_.sample_args
        if args.temperatures is None:
            output, accepted = greedy_accept(logits, proposals, counts, cu, req_ids, self.comm)
        else:
            slots = proposal_slots(cu, req_ids, size, width)
            live = torch.arange(width - 1, device=device) < (counts - 1).clamp_min(0)[:, None]
            probabilities = sampler.probabilities(logits, args)
            p = probabilities.new_zeros(size * width + 1, probabilities.shape[1])
            p.index_copy_(0, slots, probabilities)
            p = p[:-1].view(size, width, -1)
            q = round_.draft_probs
            candidates = proposals[:, :-1].long()
            p_chosen = p[:, :-1].gather(2, candidates[:, :, None]).squeeze(2)
            q_chosen = (q[:, :-1].gather(2, candidates[:, :, None]).squeeze(2)
                        if q is not None else torch.zeros_like(p_chosen))
            uniform = torch.rand(size, width - 1, device=device, generator=self.generator)
            hit = (uniform * q_chosen < p_chosen) & live
            accepted = hit.to(torch.int32).cumprod(1).sum(1)
            requests = torch.arange(size, device=device)
            correction = p[requests, accepted]
            if q is not None:
                correction = (correction - q[requests, accepted]).clamp_min_(0)
            # Inactive requests have no distribution and will commit no output.
            correction[:, 0] += (counts == 0).to(correction.dtype)
            token = torch.multinomial(correction, 1, generator=self.generator).to(torch.int32)
            output, accepted = accepted_output(proposals, accepted, token, counts, self.comm)
        eos = (output[:, :, None] == self.eos_ids).any(-1)
        retained, next_starts, terminal = retain_tokens(output, accepted, counts, firsts, limits, ignore_eos, eos)
        store_tokens_kernel[(size,)](self.table.token_pool, table_rows, firsts, output, retained,
                                    self.table.token_pool.shape[1], width, triton.next_power_of_2(width))
        if round_.history is not None:
            state.parts.append(round_.history)
        state.commit_device(retained)
        packet = torch.cat((output, accepted[:, None], counts[:, None]), dim=1)
        return self._result(round_, packet, next_starts, terminal, state, phase)

    def _result(self, round_, packet, next_starts, terminal, state, phase):
        width = round_.proposals.shape[1]
        cursor = SpeculativeCursor(next_starts, terminal, [req.extend_len for req in round_.verify.reqs])
        host = packet.to("cpu", non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(self.engine.stream)
        result = ForwardOutput(packet[:, :width], host[:, :width], ready, speculative_ends=round_.ends,
                               speculative_state=state, speculative_accepted_cpu=host[:, -2],
                               speculative_lengths_cpu=host[:, -1], speculative_cursor=cursor)
        return self.windows.end(round_.window, result, round_.lengths)


def _force_first_rows(logits: torch.Tensor, indptr: torch.Tensor, counts: torch.Tensor, forced: list[int]) -> None:
    """Make each forcing request's verify row (it drafts none) choose its forced token."""
    ids = make_device_tensor(forced, torch.int64, logits.device)
    rows = torch.full((logits.shape[0],), -1, dtype=torch.int64, device=logits.device)
    rows.scatter_reduce_(0, indptr[:-1].long(), torch.where(counts > 0, ids, -1), "amax")
    hit, cols = rows[:, None] >= 0, rows.clamp_min(0)[:, None]
    logits.masked_fill_(hit, float("-inf"))
    logits.scatter_(1, cols, torch.where(hit, 0.0, logits.gather(1, cols)))
