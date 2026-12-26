from __future__ import annotations

import math
import time
from collections.abc import Iterable
from typing import NoReturn

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.engine.forward import ForwardData, ForwardInput
from bigrabbit.engine.rebuild import rebuild_cache, resize
from bigrabbit.engine.results import Completion
from bigrabbit.engine.text_execution import TextExecution
from bigrabbit.env import ENV
from bigrabbit.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    CacheRebuildBackendMsg,
    CacheRebuildResultMsg,
    CacheStatusMsg,
    DetokenizeMsg,
    ErrorReplyMsg,
    ExitMsg,
    PromptAdmittedMsg,
    UserMsg,
)
from bigrabbit.utils import (
    init_logger,
    load_eos_token_ids,
    load_toolcall_anchor_id,
)
from bigrabbit.worker.worker import Worker

from .batch_composition import (
    DecodeBatchSelector,
    LegacyBatchComposer,
    compose_mixed_batch,
    direct_prefill_batch_is_eligible,
)
from .config import SchedulerConfig
from .control_io import queue_view, step_view
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .pause import PauseManager
from .prefill import ChunkedReq, PrefillManager
from .status import SchedulerStatusReporter
from .thinking import load_thinking_budget

logger = init_logger(__name__)


class Scheduler(SchedulerIOMixin):
    control = None  # the concurrency components' port, when any is configured

    def __init__(self, config: SchedulerConfig):
        from bigrabbit.concurrency import wants_expert_prices, wide_admission

        if config.max_running_req is None and wide_admission(config):
            object.__setattr__(config, "wide_admission", True)  # read once, by engine sizing
        object.__setattr__(config, "expert_prices", wants_expert_prices(config))  # engine startup
        with TextExecution.prepare(config) as build:
            self.worker = Worker(config, build)
            self._setup(config)

    def _setup(self, config: SchedulerConfig) -> None:
        from bigrabbit.concurrency import build

        self.flow = self.worker.flow
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(self.flow.requests, self.decode_manager)
        self.pause_manager = None
        if self.flow.shared_runtime:
            self.decode_manager.reserve_outputs = False
            self.pause_manager = PauseManager(self.flow.requests, self.decode_manager, self.prefill_manager)
        self._primary_prefill_tokens: dict[int, int] = {}
        self._running_uids: set[int] = set()
        self.selector = DecodeBatchSelector() if config.speculative_num_steps else None
        self.batch_composer: LegacyBatchComposer | None = None
        if config.batching_policy == "legacy":
            self.batch_composer = LegacyBatchComposer(
                prefill_manager=self.prefill_manager,
                decode_manager=self.decode_manager,
            )
        elif config.batching_policy != "wave":
            raise ValueError(f"Unknown batching policy: {config.batching_policy!r}")

        self.finished_reqs: set[Req] = set()
        self._prefix_status_at = -math.inf  # when the cache status was last published
        self._closed_wave: Batch | None = None  # a wave that closed this round, logged after its outputs
        # Acknowledge cancellation only after publishing samples from earlier launches.
        self._pending_abort_acks: set[int] = set()
        # Different tokenizer workers can deliver an abort before its prompt.
        self._abort_tombstones: dict[int, None] = {}
        self._inflight: list[ForwardData] = []
        self._pending_rebuild: CacheRebuildBackendMsg | None = None
        self.tokenizer = self.flow.tokenizer
        self.eos_token_ids = load_eos_token_ids(config.model_path, self.tokenizer)
        self.thinking = load_thinking_budget(self.tokenizer, config)
        self.toolcall_anchor_id = None
        if config.special_token_ckpt and (
            self.flow.cache.state_cache or self.flow.cache.window_cache
        ):
            from bigrabbit.protocol.function_call_parser import toolcall_opener_for

            self.toolcall_anchor_id = load_toolcall_anchor_id(
                self.tokenizer,
                toolcall_opener_for(getattr(config, "tool_call_parser", "")),
            )
        self.flow.configure_tokens(self.eos_token_ids, self.toolcall_anchor_id)
        self.config = config
        self._refresh_prefill_budget()
        # Only the primary rank prints batch lines: the others neither read nor format them.
        self.status_reporter = SchedulerStatusReporter(
            log=logger.info_rank0,
            decode_log_interval=config.decode_log_interval,
            shared_pool=self.flow.status.shared_pool,
            engine_counters=self.flow.status.engine_counters,
        ) if config.tp_info.is_primary() else None
        self.control = build(config, self.flow.control_runtime())
        self._scheduling_sent_at = 0.0  # when _steer last sent the reports (time.monotonic)
        self._engine_sent_at = 0.0

        super().__init__(config, self.flow.tp_group)

    def _cache_status(self) -> dict:
        """Every caller publishes it: the periodic report skips a second walk within a second."""
        self._prefix_status_at = time.monotonic()
        cache = self.flow.cache.status()
        if self.pause_manager is not None:
            cache["runtime"].update(self.pause_manager.status())
        return cache

    def startup_snapshot(self) -> dict:
        observer = self.flow.observer
        return dict(self.flow.status.startup_snapshot(), prefix_cache=self._cache_status(),
                    scheduling=self._scheduling_status(),
                    safety=observer.delivery if observer is not None else "off")

    def run_when_idle(self) -> None:
        self._publish_running()
        self._publish_prefill(wait=True)
        stats = self.flow.idle()
        if stats is not None:
            logger.info_rank0("MoE cache stats snapshot: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
        cache = self._cache_status()
        status = self.flow.status
        counters = status.counters(decode=True)
        self.send_result([CacheStatusMsg(
            cache, counters["speculative"], self._scheduling_status(), status.ranks(cache),
            cuda_graph=counters["cuda_graph"], gdn_replayssm=counters["gdn_replayssm"],
            engine=self._engine_report())])
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")

    @torch.inference_mode()
    def rebuild_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        runtime_cache_gib: float | None = None,
    ) -> None:
        """Resize explicit expert slots or the shared runtime while the scheduler is idle."""
        assert not self.flow.wave_active, "rebuild requires no active resident prefill"
        assert not self._queued, "rebuild requires no pending prefill"
        assert not self.decode_manager.runnable, "rebuild requires no running decode"
        rebuild_cache(self.flow, moe_cache_size=moe_cache_size, runtime_cache_gib=runtime_cache_gib)
        self._refresh_prefill_budget()

    def _refresh_prefill_budget(self) -> None:
        self.prefill_budget, self.image_prefill_limit = self.flow.prefill_limits()

    def _begin_turn(self, inflight: bool) -> None:
        busy = inflight or self._queued or self.decode_manager.runnable
        blocking = not (busy or self._pending_rebuild or self.flow.cache.host_work)
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)
        if self._pending_rebuild and not (inflight or self._queued or self.decode_manager.runnable):
            self._execute_pending_rebuild()

    def overlap_loop(self) -> None:
        """Launch the next batch before processing the previous one's replies."""
        self._begin_turn(bool(self._inflight))
        self.worker.wait_for_execution()
        self._relieve()
        if self.selector is not None and self.prefill_manager.runnable:
            self._process_last_outputs(self._inflight)
            self._inflight = []
        forward_input = self._schedule_next_batch()
        data = None
        try:
            data = self._launch(forward_input, overlap=True)
        except torch.OutOfMemoryError as exc:
            self._recover_prefill_oom(
                exc, forward_input.batch if forward_input is not None else None,
                "prefill batch")
        self.worker.wait_for_execution()
        self._process_last_outputs(self._inflight)
        self._end_turn([data] if data is not None else [])

    def _launch(self, inputs: ForwardInput | None, *, overlap: bool) -> ForwardData | None:
        if inputs is None:
            return None
        data = self.flow.launch(inputs, overlap=overlap)
        if data is not None:
            self.decode_manager.filter_reqs(inputs.batch.reqs)
        return data

    def _end_turn(self, inflight: list[ForwardData]) -> None:
        self._inflight = inflight
        self._advance_pauses()
        self._flush_abort_acks()
        self.flow.finish_prefill()

    def normal_loop(self) -> None:
        self._begin_turn(False)
        self._relieve()
        forward_input = self._schedule_next_batch()
        ongoing_data = None
        try:
            ongoing_data = self._launch(forward_input, overlap=False)
        except torch.OutOfMemoryError as exc:
            self._recover_prefill_oom(
                exc, forward_input.batch if forward_input is not None else None,
                "prefill batch")
        self._process_last_data(ongoing_data)
        self._end_turn([])

    def wave_loop(self) -> None:
        """Admit at wave boundaries. Publish first tokens immediately and overlap decode."""
        executor = self.flow.wave
        self._begin_turn(bool(self._inflight) or executor.active)
        self.flow.cache.poll()
        self.worker.wait_for_execution()
        if not executor.active:
            # Riders keep their page-table entries for the whole wave.
            self._relieve()
            if self.prefill_manager.runnable:
                self._process_last_outputs(self._inflight)
                self._inflight = []

        outputs = self._wave_step()
        self.worker.wait_for_execution()
        ready, deferred = self._inflight, []
        for data in outputs:
            self.decode_manager.filter_reqs(req for req in data[0].batch.reqs if not req.aborted)
            if data[0].batch.has_prefill:
                ready.append(data)
            else:
                deferred.append(data)
        self._process_last_outputs(ready, self._scheduling_status())
        batch, self._closed_wave = self._closed_wave, None
        if batch is not None and self.status_reporter is not None:
            # After the outputs: the wave's prefilled requests now count as running.
            status, last = self.flow.status, executor.last_wave
            self._report(batch, *self.flow.cache.page_usage(), status.mamba_slots(),
                         status.swa_tokens(), wave=(last["rows"], last["seconds"]))
        self._end_turn(deferred)

    def _wave_step(self) -> list[ForwardData]:
        executor = self.flow.wave
        if not executor.active and self.prefill_manager.runnable:
            # Taken before admission rewrites the pending entries' chunk cursors.
            continuation_uids = {
                pending.uid for pending in self.prefill_manager.pending_list
                if pending.chunked_req is not None}
            decode = self.decode_manager.schedule_next_batch()
            uid, required = self._next_image_block()
            if required > self.prefill_budget:
                batch = self.prefill_manager.schedule_next_batch(required, allowed_uids={uid}, max_reqs=1)
                if batch is not None:
                    try:
                        return self._forward_direct_resident_batch(batch)
                    except torch.OutOfMemoryError as exc:
                        self._recover_prefill_oom(exc, batch, "image prefill")
                        return []
                if decode is None:
                    return []
                try:
                    return self.flow.decode(decode)
                except torch.OutOfMemoryError as exc:
                    self._recover_prefill_oom(exc, decode, "decode")
                    return []
            pending_rows = sum(p.input_len - (p.chunked_req.cached_len if p.chunked_req else 0)
                               for p in self.prefill_manager.pending_list)
            geometry = executor.geometry(pending_rows, self.prefill_budget, decode, required)
            decoding = self.decode_manager.running_reqs or self.decode_manager.held
            if geometry is None and not (decoding or self._inflight_reqs()):
                # Nothing runs or drains, so the room cannot grow: the head would wait forever.
                head = self.prefill_manager.pending_list[0].uid
                self._fail_request(head, "request does not fit: no prefill tile fits the "
                                   "execution memory left", self.prefill_manager.abort_req(head))
                return []
            batch = self.prefill_manager.schedule_next_batch(
                geometry.wave_tokens, incremental_window_prefill=True,
                wave=geometry) if geometry is not None else None
            if batch is not None:
                if executor.prefers_direct(batch) and direct_prefill_batch_is_eligible(
                        batch, token_budget=self.prefill_budget,
                        continuation_uids=continuation_uids):
                    mixed = compose_mixed_batch(list(decode.reqs) if decode else [], batch)
                    try:
                        return self._forward_direct_resident_batch(mixed)
                    except torch.OutOfMemoryError as exc:
                        self._recover_prefill_oom(exc, mixed, "direct prefill")
                        return []
                try:
                    self.flow.open_wave(batch, geometry, decode)
                except torch.OutOfMemoryError as exc:
                    self._recover_prefill_oom(exc, batch, "wave open")
                    return []
                self._report_prompt_admissions(batch)
                # The wave's pages are allocated now; no reply comes until its last tile.
                cache = self._cache_status()
                self.send_result([CacheStatusMsg(cache, None, self._scheduling_status(),
                                                 self.flow.status.ranks(cache))])
        if executor.active:
            batch = executor.prefill_batch
            try:
                outputs = self.flow.advance_wave()
            except torch.OutOfMemoryError as exc:
                self._recover_prefill_oom(exc, batch, "wave advance")
                return []
            if not executor.active:
                for req in batch.reqs:
                    if req.aborted:
                        self._free_req_resources(req)
                # Every wave logs, chunks without output and short decode included.
                self._closed_wave = batch
            return outputs
        batch = self.decode_manager.schedule_next_batch()
        if batch is None:
            return []
        try:
            return self.flow.decode(batch)
        except torch.OutOfMemoryError as exc:
            self._recover_prefill_oom(exc, batch, "decode")
            return []

    def _next_image_block(self) -> tuple[int | None, int]:
        if self.image_prefill_limit:
            return self.prefill_manager.next_image_block()
        return None, 0

    def _scheduling_status(self) -> dict | None:
        """The /v1/stats ``scheduling`` object: the wave policy's counters and the concurrency
        components' reports; None without either."""
        status = self.flow.wave.snapshot() if self.flow.wave is not None else None
        if self.control is not None:
            status = {**(status or {}), "concurrency": self.control.report()}
        return status

    def _forward_direct_resident_batch(self, batch: Batch) -> list[ForwardData]:
        """Run one eager resident-loop batch and retain resident drain timing."""
        inputs = self.flow.batches.wave_input(batch)
        self._report_prompt_admissions(batch)
        return self.flow.direct(inputs)

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        if self.config.batching_policy == "wave":
            while True:
                self.wave_loop()
        elif ENV.DISABLE_OVERLAP_SCHEDULING:
            with self.worker.execution_stream():
                while True:
                    self.normal_loop()
        else:
            while True:
                self.overlap_loop()

    def shutdown(self) -> None:
        self.worker.shutdown()

    def _process_last_outputs(
        self, outputs: list[ForwardData], scheduling: dict | None = None
    ) -> None:
        """Drain one scheduler round without losing any newly-finished request.

        Resident execution can make several outputs ready together: the prior decode output,
        followed by one or more terminal prefill outputs. ``finished_reqs`` from the preceding
        round must suppress already-launched speculative tokens in every one of those outputs,
        while requests that finish in an earlier output of this round must remain visible to
        later outputs and to the next round. Commit the union only after the whole ordered group
        has drained; an empty group intentionally preserves the prior suppression set.
        """
        if not outputs:
            return
        if len(outputs) == 1:
            self._process_last_data(outputs[0], scheduling=scheduling)
            return

        suppressed_reqs = set(self.finished_reqs)
        round_finished_reqs: set[Req] = set()
        for data in outputs:
            newly_finished = self._process_last_data(
                data,
                suppressed_finished_reqs=suppressed_reqs,
                scheduling=scheduling,
            )
            round_finished_reqs.update(newly_finished)
            suppressed_reqs.update(newly_finished)
        self.finished_reqs = round_finished_reqs

    def _process_last_data(
        self,
        last_data: ForwardData | None,
        *,
        suppressed_finished_reqs: set[Req] | None = None,
        scheduling: dict | None = None,
    ) -> set[Req]:
        if last_data is None:
            return set()

        commit_finished_reqs = suppressed_finished_reqs is None
        if suppressed_finished_reqs is None:
            suppressed_finished_reqs = self.finished_reqs

        result = Completion(last_data)
        batch, sampled_at_s = result.batch, result.sampled_at
        reply: list[DetokenizeMsg] = []
        new_finished_reqs: set[Req] = set()
        for i, req in enumerate(batch.reqs):
            if isinstance(req, ChunkedReq):
                if req.aborted:
                    new_finished_reqs.add(req)
                continue
            if req in suppressed_finished_reqs or not self.flow.results.can_emit(req):
                continue
            if req.aborted:
                new_finished_reqs.add(req)
                continue
            tokens = result.tokens(i)
            if tokens.numel() == 0:
                continue
            if self.thinking is not None and req.input_ids.numel() == req.prompt_len:
                self.thinking.start(req)
            for j, token in enumerate(tokens):
                message = self._accept(req, token, sampled_at_s)
                reply.append(message)
                if message.finished:
                    new_finished_reqs.add(req)
                    break
            result.retained[i] = j + 1
            result.rollback[i] = j + 1 != len(tokens)

        values = self.flow.results.commit(result, new_finished_reqs)
        # Aborted requests send no message here; their acknowledgement carries the record.
        terminal = {msg.uid for msg in reply if msg.finished} | result.errors.keys()
        target = self.control.target() if terminal and self.control is not None else None
        records = {uid: self._engine_record(uid, target) for uid in terminal}
        for msg in reply:
            if msg.finished:
                msg.engine_record = records[msg.uid]
        reply = self.flow.results.deliver(result, reply)
        for req in new_finished_reqs:
            self.decode_manager.remove_req(req)
            if self.pause_manager is not None:
                self.pause_manager.finish(req.uid)
        self.decode_manager.filter_reqs(
            req for i, req in enumerate(batch.reqs) if result.retained[i] and req not in new_finished_reqs)

        if commit_finished_reqs:
            self.finished_reqs = new_finished_reqs
        if values is not None and self.control is not None and self.config.tp_info.is_primary():
            self.control.on_step(step_view(result.output.window, values))
        status = self.flow.status
        used, total = self.flow.cache.page_usage()
        mamba_slots = status.mamba_slots()
        swa_tokens = status.swa_tokens()
        if reply:
            last = reply[-1]
            sample = status.sample(batch.has_decode)
            last.cuda_graph = sample["cuda_graph"]
            last.resources = sample["resources"]
            last.gdn_replayssm = sample["gdn_replayssm"]
            last.speculative = sample["speculative"]
            # A full host-cache snapshot walks every copy. Throttle it independently of sampling.
            if sampled_at_s - self._prefix_status_at >= 1.0:
                last.prefix_cache = self._cache_status()
            last.scheduling = scheduling if scheduling is not None else self._scheduling_status()
            mem = status.gpu_bytes()
            mamba_used, mamba_total = mamba_slots or (0, 0)
            swa_used, swa_total = swa_tokens or (0, 0)
            for m in reply:
                m.kv_used_pages = used
                m.kv_total_pages = total
                m.mamba_used_slots = mamba_used
                m.mamba_total_slots = mamba_total
                m.swa_used_tokens = swa_used
                m.swa_total_tokens = swa_total
                m.gpu_mem_bytes = mem
        self._report(batch, used, total, mamba_slots, swa_tokens)
        self.send_result(reply + [ErrorReplyMsg(uid, error, code=code, engine_record=records[uid])
                                  for uid, (error, code) in result.errors.items()])
        return new_finished_reqs

    def _report(self, batch: Batch, used: int, total: int, mamba_slots, swa_tokens,
                wave: tuple[int, float] | None = None) -> None:
        if self.status_reporter is None:
            return
        self.status_reporter.report_batch(
            batch,
            running_reqs=len(self.decode_manager.running_reqs),
            queue_reqs=len(self.prefill_manager.pending_list),
            kv_used_pages=used,
            kv_total_pages=total,
            page_size=self.config.page_size,
            mamba_slots=mamba_slots,
            swa_tokens=swa_tokens,
            wave=wave,
        )

    def _engine_report(self) -> dict:
        results = self.flow.results
        return {**self.flow.status.engine_counters(), "held_tokens": results.held_tokens, "safety": results.safety}

    def _engine_record(self, uid: int, target: tuple | None = None) -> dict:
        """A request's engine record as it ends, from the components that own its parts, with
        the concurrency target in force now (``target``: when the caller already has it)."""
        if target is None:
            target = self.control.target() if self.control is not None else (None, None)
        pauses = (self.pause_manager.take(uid) if self.pause_manager is not None
                  else dict(paused=0, restored=0, recompute=0))
        return {**self.flow.results.take(uid), **pauses,
                "controller": target[0], "target": target[1]}

    @property
    def _queued(self) -> bool:
        """Prompts waiting for prefill, or paused requests still to be saved or restored."""
        pauses = self.pause_manager
        return self.prefill_manager.runnable or (pauses is not None and pauses.runnable)

    def _relieve(self) -> None:
        """Before choosing a batch: under memory pressure the newest requests give way, else
        paused requests start coming back."""
        if self.control is not None:
            self._steer()
        if self.pause_manager is not None:
            self.pause_manager.relieve(self._inflight_reqs(), self._fail_request)
        self.prefill_manager.parking = bool(
            self.control is not None and self.pause_manager is not None and self.flow.requests.can_park)

    def _steer(self) -> None:
        """Ask the concurrency components (on TP rank 0; every rank then executes the same
        decision) how many prompts may start, how many more to park, whom to pause or
        restore."""
        executor = self.flow.wave
        queue = queue_view(self.decode_manager, self.prefill_manager, self.pause_manager,
                           executor.wave_reqs if executor is not None else [])
        decision = None
        if self.config.tp_info.is_primary():
            decision = self.control.decide(queue, self.flow.cache.ledger)
        if self.config.tp_info.size > 1:
            shared = [decision]
            torch.distributed.broadcast_object_list(shared, src=0, group=self.tp_cpu_group)
            decision = shared[0]
        self.prefill_manager.admit_limit = decision.admit_new
        if decision.prefill_park:  # a new ask; else an earlier one waits for prefill to try it
            self.prefill_manager.park = decision.prefill_park
        if self.pause_manager is not None:
            self.pause_manager.steer(decision, queue)

    def _advance_pauses(self) -> None:
        """End of every round, output or not: drained held requests are paused, host copies
        move along, restored requests run again, and the concurrency reports go out once a
        second (replies carry them while requests run; none follows a park landing on the host
        while nothing runs)."""
        self._publish_prefill()
        readers = self._inflight_reqs()
        if self.pause_manager is not None:
            self.pause_manager.advance(readers)
            if self.pause_manager.update_status():
                self.send_result([CacheStatusMsg(self._cache_status())])
        self._publish_running(readers)
        now = time.monotonic()
        if self.control is not None and now - self._scheduling_sent_at >= 1.0:
            self._scheduling_sent_at = now
            self.send_result([CacheStatusMsg(scheduling=self._scheduling_status())])
        # Replies carry these while output flows; a turn Safety holds sends none until release.
        if now - self._engine_sent_at >= 1.0:
            self._engine_sent_at = now
            # None: a publication in the last second already carried the cache status.
            cache = self._cache_status() if now - self._prefix_status_at >= 1.0 else None
            counters = self.flow.status.counters(decode=True)
            self.send_result([CacheStatusMsg(
                cache, counters["speculative"], cuda_graph=counters["cuda_graph"],
                gdn_replayssm=counters["gdn_replayssm"], engine=self._engine_report(),
                gpu_mem_bytes=self.flow.status.gpu_bytes())])

    def _publish_running(self, inflight: Iterable[Req] = ()) -> None:
        """Report runnable requests and work still executing, excluding paused requests."""
        reqs = self.decode_manager.running_reqs.union(inflight)
        reqs.update(pending.chunked_req for pending in self.prefill_manager.pending_list
                    if pending.chunked_req is not None
                    and pending.uid not in self.prefill_manager.deferred_uids)
        uids = {req.uid for req in reqs if not req.aborted and req.table_idx != -1}
        if uids != self._running_uids:
            self._running_uids = uids
            self.send_result([CacheStatusMsg(running_uids=sorted(uids))])

    def _fail_request(self, uid: int, error: str, req: Req | None, *,
                      code: str = "context_length_exceeded",
                      live_state: bool | None = None) -> None:
        """End a request with a public error. A running one's resources go when no batch reads
        them (now, or at the drain of the batch it is in, like an abort).

        ``code``: the stable machine-readable reason on the wire. ``live_state``: forwarded to
        the resource release -- False for a request whose forward died mid-write, whose state
        must not become resumable (see _recover_prefill_oom)."""
        self._primary_prefill_tokens.pop(uid, None)
        record = self._engine_record(uid)
        self.flow.results.cancel(uid, error)
        if req is not None:
            req.aborted = True
            self.decode_manager.remove_req(req)
            if req not in self._inflight_reqs():
                self._free_req_resources(req, live_state=live_state)
        self.send_result([ErrorReplyMsg(uid=uid, error=error, code=code,
                                        engine_record=record)])

    def _inflight_reqs(self) -> set:
        """Requests whose GPU data a launched batch or an open prefill wave still reads."""
        reqs = {req for data in self._inflight for req in data[0].batch.reqs}
        if self.flow.wave is not None:
            reqs.update(self.flow.wave.wave_reqs)
        return reqs

    def _accept(self, req: Req, token: torch.Tensor, sampled_at: float) -> DetokenizeMsg:
        """Only the committed host prefix determines stopping, even with a forward in flight."""
        req.append_host(token.unsqueeze(0))
        value = int(token.item())
        eos = not req.sampling_params.ignore_eos and value in self.eos_token_ids
        stop = self._match_stop_str(req) if not eos and req.sampling_params.stop_strs else None
        finished = eos or stop is not None or req.input_ids.numel() == req.max_device_len
        if not finished:
            if self.thinking is not None:
                self.thinking.observe(req, value)
            if value == self.toolcall_anchor_id and req.toolcall_anchor_len is None:
                req.toolcall_anchor_len = req.input_ids.numel()
        return DetokenizeMsg(
            uid=req.uid, next_token=value, finished=finished,
            finish_reason=("stop" if eos or stop is not None else "length") if finished else None,
            matched_stop=stop, stop_strs=req.sampling_params.stop_strs or None,
            sampled_at_s=sampled_at, prefill_tokens=self._primary_prefill_tokens.pop(req.uid, None))

    def _match_stop_str(self, req: Req) -> str | None:
        """First stop string present in this request's generated tail, else None. Decodes
        only a short suffix (bounded by the longest stop string's char length, so a stop of
        N chars spans at most N tokens) to keep the per-step cost small."""
        stop_strs = req.sampling_params.stop_strs
        prompt_len = req.prompt_len
        if len(req.input_ids) <= prompt_len:
            return None
        max_chars = max(len(s) for s in stop_strs)
        tail_start = max(prompt_len, len(req.input_ids) - (max_chars + 1))
        tail = self.tokenizer.decode(req.input_ids[tail_start:].tolist())
        for s in stop_strs:
            if s in tail:
                return s
        return None

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            self._enqueue(msg)
        elif isinstance(msg, AbortBackendMsg):
            self._abort(msg.uid)
        elif isinstance(msg, CacheRebuildBackendMsg):
            self._request_rebuild(msg)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _enqueue(self, msg: UserMsg) -> None:
        logger.debug_rank0("Received user msg: %s", msg)
        self.flow.results.begin(msg)
        tombstones = self._abort_tombstones
        if msg.uid in tombstones:
            del tombstones[msg.uid]
            self.flow.results.cancel(msg.uid)
            logger.debug_rank0(
                "Dropping request %d because its abort arrived before admission", msg.uid
            )
            return
        input_len, max_seq_len = len(msg.input_ids), self.flow.max_seq_len
        max_output_len = max_seq_len - input_len
        if max_output_len <= 0:
            # Clients recognize this text even when their protocol omits the error code.
            error = (f"prompt is too long for the {max_seq_len}-token limit. "
                     f"{input_len} input tokens leave no room for generation. "
                     "Please shorten the prompt or increase the KV cache budget.")
            logger.warning_rank0(f"Request {msg.uid} rejected. {error}")
            self._fail_request(msg.uid, error, None)
            return
        if msg.sampling_params.max_tokens > max_output_len:
            msg.sampling_params.max_tokens = max_output_len
            logger.warning_rank0(
                f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
            )
        rows = msg.mm_input.largest_block if msg.mm_input is not None else 0
        if rows > self.image_prefill_limit:
            self._fail_request(msg.uid, f"an image needs {rows} rows in one prefill, "
                               f"but the physical capacity is {self.image_prefill_limit}", None)
            return
        self.prefill_manager.add_one_req(msg)

    def _abort(self, uid: int) -> None:
        logger.debug_rank0("Aborting request %d", uid)
        tombstones = self._abort_tombstones
        tombstones[uid] = None
        while len(tombstones) > 65_536:
            tombstones.pop(next(iter(tombstones)))
        pending_req = self.prefill_manager.abort_req(uid)
        if self.pause_manager is not None:
            self.pause_manager.abort(uid)
        decode_req = self.decode_manager.abort_req(uid)
        # A final forward leaves the decode queue before its result is committed.
        readers = self._inflight_reqs()
        req = pending_req or decode_req or next((r for r in readers if r.uid == uid), None)
        if req is not None:
            if req in readers:
                req.aborted = True
            else:
                self._free_req_resources(req)
        self.flow.results.cancel(uid)
        self._pending_abort_acks.add(uid)

    def _request_rebuild(self, msg: CacheRebuildBackendMsg) -> None:
        if not self.flow.cache.supports_runtime_rebuild:
            self._reply_rebuild(
                msg.request_id, "unsupported", "this model's cache does not support runtime rebuild"
            )
        elif msg.mode != "if_idle":
            self._reply_rebuild(
                msg.request_id, "unsupported", f"mode {msg.mode!r} unsupported (use if_idle)"
            )
        elif self.flow.wave_active or self._queued or self.decode_manager.runnable:
            self._reply_rebuild(msg.request_id, "busy")
        else:
            self._pending_rebuild = msg

    def _free_req_resources(self, req: Req, *, live_state: bool | None = None) -> None:
        self.flow.results.release(req, live_state=live_state)
        if self.pause_manager is not None:
            self.pause_manager.finish(req.uid)

    # ------------------------------------------------------------------
    # Prefill-activation OOM: reject the one request, keep the worker alive.
    #
    # A fresh prefill that cannot grow the shared activation arena raises
    # torch.OutOfMemoryError from inside the model forward (kernel/ggml.py's
    # torch.empty through the C++ arena's TORCH_CHECK). Uncaught, it unwinds
    # run_forever, the worker process exits, and the frontend takes the whole
    # API down with it -- one request kills the service. These handlers turn
    # that into a per-request rejection: the wave executor has already
    # abandoned the failed wave's expert session (ResidentWaveExecutor's own
    # except calls _abandon), so here we fail the failed batch's requests
    # through the regular _fail_request/ErrorReplyMsg path and let the round
    # finish normally -- the round end's finish_prefill/return_prefill hands
    # the arena's borrowed expert slots back once the failed forward's tensors
    # are gone (the exception's frames, and with them its tensor references,
    # are dropped when the except block ends; gc.collect drops any cycles).
    # ------------------------------------------------------------------

    @staticmethod
    def _prefill_oom_error(exc: BaseException) -> str:
        """Client-facing text for a request whose forward ran out of activation memory:
        what happened, that the server kept serving, and that retrying is sensible."""
        return (f"this request's prefill ran out of GPU activation memory "
                f"({type(exc).__name__}: {exc}). The request was rejected; the server and "
                f"its other requests kept running. Retryable: shorten the prompt, or retry "
                f"after in-flight load drains.")

    def _recover_prefill_oom(self, exc: BaseException, batch: Batch | None,
                             stage: str) -> None:
        """Handle a torch.OutOfMemoryError raised by one forward step.

        Fails the requests that step was serving -- a prefill batch's prefill members
        (decode riders of a mixed batch keep running: their committed state is valid and
        the next round re-runs them), a decode-only batch's own requests -- and returns
        nothing, so the scheduler round completes and the arena claims are released at
        its end. Multi-rank deployments propagate: peers may still be inside a model
        collective (the engine's memory probe makes the same distinction)."""
        if self.config.tp_info.size > 1:
            raise  # Peers may still be inside a model collective.
        import gc
        import traceback

        from bigrabbit.message import PREFILL_MEMORY_EXHAUSTED

        logger.error("Prefill OOM at %s: %s\n%s", stage, exc, traceback.format_exc())
        if batch is None:
            return
        error = self._prefill_oom_error(exc)
        targets = batch.prefill_reqs if batch.has_prefill else batch.reqs
        failed: list[int] = []
        for req in targets:
            uid = req.uid
            # A continuation chunk still queued would otherwise be re-admitted later.
            self.prefill_manager.abort_req(uid)
            self._fail_request(uid, error, req, code=PREFILL_MEMORY_EXHAUSTED,
                               live_state=False)
            failed.append(uid)
        logger.error("Prefill OOM (%s) rejected %d request(s): %s; worker continues",
                     stage, len(failed), failed)
        gc.collect()

    def _reply_rebuild(self, request_id: str, status: str, error: str | None = None) -> None:
        snapshot = self.flow.status.rebuilt(self._cache_status())
        self.send_result([CacheRebuildResultMsg(request_id=request_id, status=status, error=error, **snapshot)])

    def _execute_pending_rebuild(self) -> None:
        msg, self._pending_rebuild = self._pending_rebuild, None
        status, error = resize(self.flow, moe_cache_size=msg.moe_cache_size,
                               runtime_cache_gib=msg.runtime_cache_gib)
        if status != "failed":
            self._refresh_prefill_budget()
        self._reply_rebuild(msg.request_id, status, error)

    def _schedule_next_batch(self) -> ForwardInput | None:
        assert self.batch_composer is not None
        uid, required = self._next_image_block()
        if required > self.prefill_budget:
            batch = (self.prefill_manager.schedule_next_batch(required, allowed_uids={uid}, max_reqs=1)
                     or self.decode_manager.schedule_next_batch())
        else:
            batch = self.batch_composer.schedule_next_batch(self.prefill_budget)
        if batch is None:
            return None
        if self.selector is not None and batch.is_decode_only:
            reqs, _ = self.selector.select(batch, self.config.max_forward_len)
            batch = Batch(reqs, decode_size=len(reqs))
        forward_input = self.flow.batches.prepare(batch)
        self._report_prompt_admissions(batch)
        if any(isinstance(req, ChunkedReq) for req in batch.prefill_reqs):
            # An intermediate chunk's pages are allocated now and no reply will carry them.
            self.send_result([CacheStatusMsg(self._cache_status())])
        return forward_input

    def _publish_prefill(self, *, wait: bool = False) -> None:
        tokens = self.flow.completed_prefill(wait=wait)
        if tokens:
            self.send_result([CacheStatusMsg(prefill_tokens_delta=tokens)])

    def _report_prompt_admissions(self, batch: Batch) -> None:
        """Publish first-prefill accounting only after batch preparation succeeded.

        ``send_result`` is rank-aware: TP rank 0 forwards the signal, other ranks are
        no-ops. The offline handler explicitly ignores this online-accounting message.
        """
        self._publish_running(self._inflight_reqs() | set(batch.reqs))
        for uid, _, cached in batch.prompt_admissions:
            self._primary_prefill_tokens[uid] = 0
            self.flow.cache.count_reuse(uid, cached)
        for req in batch.prefill_reqs:
            self.flow.results.computed(req.uid, req.extend_len)
            if req.uid in self._primary_prefill_tokens:
                self._primary_prefill_tokens[req.uid] += req.extend_len
        if not batch.prompt_admissions:
            return
        started_at_s = time.monotonic()
        self.send_result(
            [
                PromptAdmittedMsg(uid=uid, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens,
                                  prefill_started_at_s=started_at_s)
                for uid, prompt_tokens, cached_tokens in batch.prompt_admissions
            ]
        )

    def _flush_abort_acks(self) -> None:
        pending = self._pending_abort_acks
        if not pending:
            return
        uids = sorted(pending)
        pending.clear()
        for uid in uids:
            self._primary_prefill_tokens.pop(uid, None)
        self.send_result([ErrorReplyMsg(uid=uid, error="request aborted",
                                        engine_record=self._engine_record(uid)) for uid in uids])
