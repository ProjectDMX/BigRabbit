"""Autoregressive text generation, assembled on the worker of each tensor-parallel rank."""

from __future__ import annotations

import gc
from collections import deque
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.engine import Engine, ForwardOutput
from bigrabbit.engine.batches import BatchBuilder
from bigrabbit.engine.cache import CacheManager
from bigrabbit.engine.forward import ForwardData, ForwardInput, ForwardOOM
from bigrabbit.engine.geometry import Geometry
from bigrabbit.engine.requests import RequestResources
from bigrabbit.engine.resident_execution import (
    ResidentWaveExecutor,
    keep_prefill_log,
    request_output_view,
)
from bigrabbit.engine.results import Results
from bigrabbit.engine.status import TextStatus
from bigrabbit.engine.table import TableManager
from bigrabbit.dmi import DMI
from bigrabbit.engine.observations import build as build_observer
from bigrabbit.kvcache.disk_store import model_fingerprint_from_config
from bigrabbit.kvcache.prefix_store import disk_budget_bytes, host_budget_bytes
from bigrabbit.utils import init_logger, load_tokenizer, mem_GB

if TYPE_CHECKING:
    from bigrabbit.worker.worker import Worker

logger = init_logger(__name__)


class TextExecution:
    """Autoregressive generation on one worker: the model engine, request storage, batch
    preparation, sampling results and resident waves."""

    @classmethod
    @contextmanager
    def prepare(cls, config):
        """Read the tokenizer and check the Safety plan against it on the CPU, before the worker
        binds a device, so these errors leave the process free to try again. Yields the
        worker's builder; the observer is required so no caller skips the plan.

        Binding the engine starts the observer's transport threads, so any later failure in
        the block closes the observer before it propagates; otherwise the process aborts at
        exit even when the caller handles the error. The regular shutdown is not used: its
        cross-rank barrier would wait for ranks that never started."""
        observer = build_observer(config)
        tokenizer = load_tokenizer(config.model_path)
        if observer is not None:
            from bigrabbit.models.register import text_protocol

            parser = getattr(config, "tool_call_parser", None)
            if parser is None:
                parser = text_protocol(config.model_path).tool_parser_for(tokenizer.chat_template)
            observer.bind_tokenizer(tokenizer, parser)
        dmi = DMI(config.tp_info, observer)
        try:
            yield partial(cls, dmi=dmi, tokenizer=tokenizer)
        except BaseException:
            dmi.close()
            raise

    def __init__(self, config, worker: Worker, *, dmi, tokenizer):
        self.config = config
        self.worker = worker
        self.device = worker.device
        self.observer = dmi.consumer
        self.tokenizer = tokenizer
        with worker.execution_stream():
            self.engine = Engine(config, worker.device, worker.execution, observer=dmi,
                                 bind_cache=self._bind_cache)
        pool = self.engine.linear_state_pool
        self.table = TableManager(config.max_running_req, self.engine.page_table,
                                  pool.replay if pool is not None else None, storage=self.engine.tables)
        experts = self.engine.moe_offload_cache
        if experts is not None and experts.slot_units is not None:
            self.cache.experts = experts
            self.cache.prefill_arena = self.engine.prefill_arena
        elif self.engine.elastic_ffn is not None:
            self.cache.experts = self.engine.elastic_ffn
            self.cache.runtime_stats |= dict(weight_loans=0, weight_recalls=0)
        self.requests = RequestResources(
            self.cache, self.table, self.engine.prefill_bytes if self.engine.prefill_arena else None)
        self.batches = BatchBuilder(self.engine, self.cache, self.table)
        self.results = Results(self.batches, self.observer)
        self.status = TextStatus(self.engine, self.cache, self.results)
        self.shared_runtime = self.engine.runtime is not None
        self.tp_group = self.engine.tp_cpu_group
        self.wave = ResidentWaveExecutor(self.batches, experts) if config.batching_policy == "wave" else None
        self._prefill_events = deque()
        self.toolcall_anchor_id = None
        # Check the same admission as the first request, including everything
        # allocated after the engine measured its prefill tile.
        if self.wave is not None and self.wave.geometry(1, self.prefill_limits()[0], None, 0) is None:
            raise ValueError("no prefill tile fits the execution memory left; lower "
                             "--runtime-cache-gib or --max-running-requests")

    def _bind_cache(self, engine: Engine) -> None:
        config = self.config
        disk_bytes = disk_budget_bytes(config)
        # All storage tiers share full-token coordinates in one page table.
        self.cache = CacheManager(
            engine.num_pages, config.page_size, engine.page_table, config.cache_type,
            linear_state_pool=engine.linear_state_pool,
            swa_pool=engine.kv_cache,
            sliding_window_size=next(
                (g.sliding_window for g in config.model_config.kv_cache_group_specs() if g.is_swa),
                None,
            ) or getattr(engine.kv_cache, "sliding_window_size", None),
            policy=config.prefix_cache_policy,
            host_bytes=host_budget_bytes(
                config, engine.tp_cpu_group if config.tp_info.size > 1 else None),
            host_required=config.prefix_cache_host_gib is not None,
            draft_kv=engine.dflash.context if engine.dflash is not None else None,
            tp_group=engine.tp_cpu_group if config.tp_info.size > 1 else None,
            page_units=engine.page_units,
            require_prefix_data=self.observer is not None and self.observer.full_prompt,
            disk_bytes=disk_bytes,
            disk_dir=config.prefix_cache_disk_dir,
            disk_min_tokens=config.prefix_cache_disk_min_tokens,
            disk_required=disk_bytes > 0,
            model_fingerprint=model_fingerprint_from_config(config) if disk_bytes > 0 else None,
            tp_rank=config.tp_info.rank,
        )
        # The effective host budget is logged once the host cache is actually built:
        # this covers an explicit --prefix-cache-host-gib and every KV placement (the
        # old auto-only startup log skipped both). All ranks agree on the budget, so
        # rank 0's per-worker figure times the worker count is the host total.
        host = self.cache.host
        if host is not None:
            per_worker = host.store.budget
            workers = config.tp_info.size
            if workers > 1:
                logger.info_rank0(f"Host KV tier: {mem_GB(per_worker)} per worker, "
                                  f"{mem_GB(per_worker * workers)} total across {workers} "
                                  f"workers (host cache initialized)")
            else:
                logger.info_rank0(f"Host KV tier: {mem_GB(per_worker)} "
                                  f"(host cache initialized)")
        disk = self.cache.disk
        if disk is not None:
            logger.info_rank0(
                f"Disk prefix tier: {mem_GB(disk.budget)} per worker at {disk.root_dir} "
                f"(min_tokens={disk.min_tokens}, used={mem_GB(disk.used)})"
            )

    @property
    def wave_active(self) -> bool:
        return self.wave is not None and self.wave.active

    @property
    def max_seq_len(self) -> int:
        return self.engine.max_seq_len

    def prefill_limits(self) -> tuple[int, int, tuple[int, int] | None]:
        limit = self.cache.prefill_chunk_budget
        budget = min(self.config.max_extend_tokens, limit) if limit else self.config.max_extend_tokens
        image = getattr(self.engine, "image_prefill_limit", 0)
        image = min(image, self.cache.swa_capacity) if image and limit else image
        return budget, image, getattr(self.engine, "image_limit", None)

    def control_runtime(self) -> dict:
        experts, limits = self.engine.moe_offload_cache, self.engine.runtime_limits or {}
        return dict(
            expert_layers=experts.num_layers - len(experts.cpu_layer_ids) if experts is not None else 0,
            default_rows=limits.get("default_running_requests", self.config.max_running_req),
            graph_sizes=self.engine.graph_runner.graph_bs_list,
            expert_ms=self.engine.expert_prices,
        )

    def idle(self) -> dict | None:
        self.cache.check_integrity()
        experts = self.engine.moe_offload_cache
        if experts is None:
            return None
        if self.results.served:
            self.results.served = False
            self.engine.save_expert_profile()
        return experts.cumulative_stats_snapshot()

    def configure_tokens(self, eos_ids, toolcall_anchor_id) -> None:
        self.toolcall_anchor_id = toolcall_anchor_id
        decoder = self.batches.speculative
        if decoder is not None:
            decoder.eos_ids = torch.tensor(
                list(eos_ids), dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True)

    def release_inputs(self) -> None:
        """The preparation stream now follows every launched reader."""
        if self.wave is not None:
            self.wave.release_inputs()

    def shutdown(self) -> None:
        try:
            self.cache.close()
        finally:
            try:
                self.engine.ctx.dmi.close()
            finally:
                # A report writer may fail only on rank zero. Its peers still need the barrier.
                self.tp_group.barrier().wait()
                self.engine.shutdown()

    def _run(self, batch: Batch, run, *args, riders: Batch | None = None):
        try:
            return run(*args)
        except (torch.OutOfMemoryError, MemoryError) as exc:
            if self.wave_active or not self.engine.can_recover_oom(exc):
                raise
            self.worker.drain()  # surfaces asynchronous execution failures
            if self.wave is not None and batch.has_prefill:
                count = riders.size if riders is not None else batch.decode_size
                logger.warning_rank0(
                    "Prefill OOM batch_size=%d riders=%d %s: %s",
                    len(batch.prefill_reqs) + count, count, type(exc).__name__, str(exc).partition("\n")[0])
            raise ForwardOOM(batch, riders) from None

    @contextmanager
    def discard(self, rows: dict[Req, int], inflight: list[ForwardData], *, recompute: set[Req]):
        """Drain earlier outputs without committing a failed row, then retire its storage."""
        self.release_inputs()
        self.batches.clear_views()
        if self.batches.speculative is not None:
            self.batches.speculative.discard()
        self.engine.abort_forward()
        # A continuation and its previous chunk share a table row, but are different
        # Req objects. Earlier speculative commits can still read every slot in the batch.
        uids = {r.uid for r in rows}
        hidden = [(r, r.table_idx) for inputs, _ in inflight for r in inputs.batch.reqs if r.uid in uids]
        for req, _ in hidden:
            req.table_idx = -1
        yield
        for req, index in hidden:
            req.table_idx = index
        self.cache.drain()
        for req, end in rows.items():
            if req in recompute:
                self.cache.commit_toolcall_anchor(req)
            req.cached_len = max(end, self.cache.speculative_ends.pop(req.table_idx, 0))
            self.requests.release_paused(req, recompute=req in recompute)
        gc.collect()
        self.engine.return_prefill()

    def prepare_batch(self, batch: Batch) -> ForwardInput:
        prepare = self.batches.wave_input if self.wave is not None else self.batches.prepare
        return self._run(batch, prepare, batch)

    def launch(self, inputs: ForwardInput, *, overlap: bool = True) -> ForwardData | None:
        """Without overlap the caller already runs on the execution stream."""
        if overlap:
            with self.worker.execution_stream():
                output = self._run(inputs.batch, self._forward, inputs)
        else:
            output = self._run(inputs.batch, self._forward, inputs)
        return (inputs, output) if output is not None else None

    def decode(self, batch: Batch) -> list[ForwardData]:
        data = self.launch(self._run(batch, self.batches.decode, batch))
        if data is None:
            return []
        decoder = self.batches.speculative
        stable = self.batches.stable if decoder is None else decoder.ar_input
        if stable is not None and data[1].speculative_ends is None:
            self.cache.reserve_next_decode(batch.reqs)
        return [data]

    def direct(self, inputs: ForwardInput) -> list[ForwardData]:
        """Split an eager mixed forward so the first token can be delivered immediately."""
        # Short continuations read just the positions selected by sparse attention.
        data = self.launch(inputs)
        if data is None:
            return []
        forward_input, output = data
        batch = inputs.batch
        if batch.has_decode:
            self.cache.reserve_next_decode(batch.decode_reqs)
        if not batch.is_mixed:
            return [(forward_input, output)]

        decode_input = request_output_view(batch.decode_reqs, decode_size=batch.decode_size)
        prefill_input = request_output_view(batch.prefill_reqs)
        keep_prefill_log(prefill_input.batch, batch)
        decode_output = output._replace(
            next_tokens_gpu=output.next_tokens_gpu[: batch.decode_size],
            next_tokens_cpu=output.next_tokens_cpu[: batch.decode_size],
        )
        prefill_output = output._replace(
            next_tokens_gpu=output.next_tokens_gpu[batch.decode_size :],
            next_tokens_cpu=output.next_tokens_cpu[batch.decode_size :],
        )
        return [
            (decode_input, decode_output),
            (prefill_input, prefill_output),
        ]

    def open_wave(self, batch: Batch, geometry: Geometry, riders: Batch | None) -> None:
        def open_resident():
            with self.worker.execution_stream():
                self.engine.encode_images(batch)  # before the wave's state takes its room
            with self.engine.prefill_scope(None):
                self.wave.open_wave(batch, geometry, riders)

        self._run(batch, open_resident, riders=riders)

    def advance_wave(self) -> list[ForwardData]:
        batch = self.wave.prefill_batch
        with self.worker.execution_stream():
            with self.engine.prefill_scope(None):
                outputs = self._run(batch, self.wave.advance_wave, riders=self.wave.rider_batch)
            if not self.wave.active:
                self._record_prefill(batch)
                done = (self.wave.last_wave["rows"], self.wave.last_wave["seconds"])
                # The first output is the riders' when any rode: credit the wave with them.
                if outputs:
                    outputs[0][0].batch.wave_done = done
                else:
                    self.results.wave(*done)
        if not self.wave.active and any(req.aborted for req in batch.reqs):
            # Aborted members have no token copy event for the normal output drain.
            self.engine.stream.synchronize()
        for inputs, output in outputs:
            self.batches.register(inputs.batch, output)
            if inputs.batch.is_decode_only and output.speculative_ends is None:
                self.cache.reserve_next_decode(inputs.batch.decode_reqs)
        return outputs

    def _record_prefill(self, batch: Batch) -> None:
        if batch.log_new_tokens:
            done = torch.cuda.Event()
            done.record(self.engine.stream)
            self._prefill_events.append((done, batch.log_new_tokens))

    def finish_prefill(self) -> None:
        if not self.wave_active:
            self.engine.return_prefill()

    def completed_prefill(self, *, wait: bool = False) -> int:
        tokens = 0
        while self._prefill_events:
            done, count = self._prefill_events[0]
            if wait:
                done.synchronize()
            elif not done.query():
                break
            self._prefill_events.popleft()
            tokens += count
        return tokens

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput | None:
        batch, sample_args, input_mapping, output_mapping = forward_input
        self.engine.restore_linear_states(batch)
        window = (self.results.windows.begin(batch.size)
                  if self.batches.speculative is None and batch.is_decode_only else None)
        if input_mapping is not None:
            batch.input_ids = self.table.token_pool[input_mapping]
        if self.toolcall_anchor_id is not None and batch.has_decode:
            self.cache.snapshot_toolcall_anchor(batch.decode_reqs)
        forward_output = (
            self.batches.speculative.forward(forward_input)
            if self.batches.speculative is not None and batch.is_decode_only
            else self.engine.forward_batch(batch, sample_args)
        )
        if forward_output is None:
            self.cache.hold_unrun(batch.reqs)
            return None
        self._record_prefill(batch)
        if forward_output.speculative_ends is None and output_mapping is not None:
            self.table.token_pool[output_mapping] = forward_output.next_tokens_gpu
        if window is not None:
            forward_output = self.results.windows.end(window, forward_output, [0] * batch.size)
        self.batches.register(batch, forward_output)
        return forward_output
