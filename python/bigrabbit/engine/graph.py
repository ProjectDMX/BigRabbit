from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List

import torch
from bigrabbit.core import Batch, Req, get_global_ctx
from bigrabbit.distributed import get_tp_info
from bigrabbit.utils import init_logger, mem_GB
from bigrabbit.utils.progress import emit_warmup
from tqdm import tqdm

from .model_forward import forward_model

if TYPE_CHECKING:
    from bigrabbit.attention import BaseAttnBackend
    from bigrabbit.models import BaseLLMModel
    from bigrabbit.moe.offload_cache import OffloadMoeCache

logger = init_logger(__name__)


@dataclass
class _GraphCapture:
    graph: torch.cuda.CUDAGraph
    # The batch it was captured over: its tensors are the persistent inputs replay staging
    # rewrites, so a disk table computes from it the rows the launch will look up.
    batch: Batch

    def replay(self, batch, model, timing=None):
        with model.host_table_replay(self.batch):
            if self.batch.observations:
                get_global_ctx().observer.prepare_replay(batch, self.batch.observations)
            if timing:
                timing[0].record()
            self.graph.replay()
            if timing:
                timing[1].record()
        batch.draft_features = self.batch.draft_features


class _TimedReplay:
    """Time consecutive runs of each graph on real inputs, without replaying a request twice."""

    def __init__(self, primary, alternate):
        self.batch = primary.batch
        self.primary = primary
        self.alternate = alternate
        self.windows = []
        self.selected = None
        self.mixed_ms = 0.0
        self.comparisons = self.remaining = self.interval = 0

    def status(self):
        selected = ("measuring" if self.selected is None else
                    "mixed" if self.selected is self.primary else "fetch_all")
        return dict(phase="verify" if self.batch.is_speculative_verify else "target_decode",
                    rows=self.batch.input_ids.numel(), selected=selected, comparisons=self.comparisons)

    def replay(self, batch, model):
        if self.remaining:
            self.remaining -= 1
            return self.selected.replay(batch, model)
        # Warm the cache, then time both orders to limit bias as it fills.
        span = 16
        # A stable GPU-only path should not periodically pay for a stalled CPU pool.
        if len(self.windows) == span and self.selected is self.alternate:
            if not self.windows[-1][1].query():
                return self.selected.replay(batch, model)
            if sum(a.elapsed_time(b) for a, b in self.windows) / span <= self.mixed_ms:
                self.windows.clear()
                self.remaining = self.interval
                return self.selected.replay(batch, model)
        block = len(self.windows) // span
        if block < 5:
            capture = self.primary if block in (1, 4) else self.alternate
            timing = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            capture.replay(batch, model, timing)
            self.windows.append(timing)
            return
        if not self.windows[-1][1].query():
            return self.alternate.replay(batch, model)
        times = [a.elapsed_time(b) for a, b in self.windows]
        # Occasional long CPU waits still count against end-to-end throughput.
        self.mixed_ms = (sum(times[span:2 * span]) + sum(times[4 * span:])) / (2 * span)
        fetch_ms = sum(times[2 * span:4 * span]) / (2 * span)
        winner = self.primary if self.mixed_ms < fetch_ms else self.alternate
        self.interval = min(self.interval * 2, 64 * span) if winner is self.selected else 16 * span
        self.remaining = self.interval
        self.comparisons += 1
        self.selected = winner
        self.windows.clear()
        self.selected.replay(batch, model)


@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    mrope_positions: torch.Tensor | None
    logits: torch.Tensor
    table_idx: torch.Tensor  # per-request slot id for GatedDeltaNet state gather/scatter
    # Decode GDN query indptr = arange(bs+1); a constant per captured bs, filled once.
    fla_cu_seqlens: torch.Tensor
    # ReplaySSM record row per decode row (GdnReplay.record_rows); padding rows -1.
    fla_rows: torch.Tensor | None

    @classmethod
    def init(cls, bs: int, vocab_size: int, device: torch.device,
             rows: torch.Tensor | None = None, *, mrope: bool = False) -> GraphCaptureBuffer:
        return GraphCaptureBuffer(
            input_ids=torch.zeros(bs, dtype=torch.int32, device=device),
            out_loc=torch.zeros(bs, dtype=torch.int32, device=device),
            positions=torch.zeros(bs, dtype=torch.int32, device=device),
            mrope_positions=torch.zeros((3, bs), dtype=torch.int32, device=device) if mrope else None,
            logits=torch.empty(bs, vocab_size, dtype=torch.float32, device=device),
            table_idx=torch.zeros(bs, dtype=torch.int32, device=device),
            fla_cu_seqlens=torch.arange(bs + 1, dtype=torch.int32, device=device),
            fla_rows=rows[:bs] if rows is not None else None,
        )

    def set_batch(self, batch: Batch) -> None:
        from bigrabbit.attention.linear import FLAMetadata, FLAPathMetadata

        _slice = slice(batch.padded_size)
        bs = batch.padded_size
        batch.input_ids = self.input_ids[_slice]
        batch.out_loc = self.out_loc[_slice]
        batch.positions = self.positions[_slice]
        if self.mrope_positions is not None:
            batch.mrope_positions = self.mrope_positions[:, _slice]
        batch.linear_table_idx = self.table_idx[_slice]
        # Decode GDN metadata reads the persistent cu_seqlens (constant arange) and the
        # persistent table_idx slot map, so the captured kernels see stable addresses.
        batch.fla_metadata = FLAMetadata(
            decode=FLAPathMetadata(
                cu_seqlens=self.fla_cu_seqlens[: bs + 1],
                cache_indices=self.table_idx[_slice],
                rows=self.fla_rows[_slice] if self.fla_rows is not None else None,
            )
        )

    def copy_from(self, batch: Batch) -> None:
        _slice = slice(batch.positions.numel())
        self.input_ids[_slice] = batch.input_ids
        if batch.out_loc is not None:
            self.out_loc[_slice] = batch.out_loc
        self.positions[_slice] = batch.positions
        if self.mrope_positions is not None:
            self.mrope_positions[:, _slice] = batch.get_attn_positions()
        if batch.linear_table_idx is not None:
            self.table_idx[_slice] = batch.linear_table_idx
        if self.fla_rows is not None:
            self.fla_rows[_slice] = batch.fla_metadata.decode.rows


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
    max_running_req: int | None,
) -> tuple[List[int], int]:
    """Target-decode graph sizes and the configured size limit they are drawn from."""
    if cuda_graph_bs is not None:
        return cuda_graph_bs, max(cuda_graph_bs, default=0)

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return [], 0

    largest = min(cuda_graph_max_bs, max_running_req or cuda_graph_max_bs)
    # Every size up to 32, every 4th above: a batch pads up to the next graph, and up to 32 a
    # padding row costs a large share of the step; one graph is ~32 MiB and the pool is shared.
    sizes = list(range(1, min(32, largest) + 1)) + list(range(36, largest + 1, 4))
    if sizes[-1] != largest:
        sizes.append(largest)  # The final partial bucket must still cover the configured cap.
    return sizes, largest


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


class GraphRunner:
    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        model: BaseLLMModel,
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        vocab_size: int,
        dummy_req: Req,
        moe_offload_cache: OffloadMoeCache | None = None,
        speculative_config=None,
        graph_bs_limit: int | None = None,
        max_running_req: int | None = None,
        mrope: bool = False,
    ) -> None:
        cuda_graph_bs, limit = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
            max_running_req=max_running_req,
        )
        # A rebuild passes the startup limit; the sparse set alone cannot recover it.
        self.graph_bs_limit = graph_bs_limit if graph_bs_limit is not None else limit
        self.attn_backend = attn_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.mrope = mrope
        self.moe_offload_cache = moe_offload_cache
        self.model = model
        self.stream = stream
        self.device = device
        self.timed_replays = []
        self.replay_counts: dict[tuple[str, int, int, int], int] = {}
        # SD forwards that ran eagerly although SD graphs were captured: an uncovered
        # shape, a draft beside a pinned resident group, or verify rows beside a wave.
        self.eager_counts = {"draft": 0, "verify": 0, "verify_range": 0, "commit": 0}
        self.speculative = None
        # Rows a replay fills with real requests; the rest are padding that routes to no expert.
        self.real_rows = torch.empty((), dtype=torch.int32, device=device)
        started = time.perf_counter()
        before = torch.cuda.memory_reserved(device)
        self._capture_graphs(max_seq_len, vocab_size)
        self.speculative_reserved_bytes = 0
        if self.max_graph_bs and speculative_config is not None:
            from .speculative_graph import SpeculativeGraphs
            sd_before = torch.cuda.memory_reserved(device)
            self.speculative = SpeculativeGraphs(self, model, speculative_config, max_seq_len,
                                                 vocab_size)
            self.speculative_reserved_bytes = max(0, torch.cuda.memory_reserved(device) - sd_before)
        torch.cuda.synchronize(device)
        self.capture_seconds = time.perf_counter() - started if self.max_graph_bs else 0.0
        self.extra_reserved_bytes = max(0, torch.cuda.memory_reserved(device) - before) if self.max_graph_bs else 0

    def _reset_moe_offload_cache(self) -> None:
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.reset()

    def _capture_graphs(self, max_seq_len: int, vocab_size: int):
        # Mark the post-weights "warmup" phase for /health: this stretch (graph capture — or the
        # remaining readiness work when graphs are disabled) moves no bytes, so without this the
        # loader would sit at 100% (last byte bar) until the ready ack. total=0 ⇒ the desktop
        # reads it as an indeterminate phase and animates the bar. Must precede the
        # graphs-disabled early return so that config gets the phase too.
        emit_warmup("Warming up")
        self.graph_map: Dict[int, _GraphCapture | _TimedReplay] = {}
        if self.max_graph_bs == 0:
            return logger.info_rank0("CUDA graph is disabled.")

        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}")
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")

        pool = get_global_ctx().linear_state_pool
        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs, vocab_size, self.device,
            rows=pool.replay.graph_rows if pool is not None and pool.replay is not None else None,
            mrope=self.mrope)
        # MoE-only rebuild preserves real prefix KV, so capture must write the dummy slot.
        self.buffer.out_loc[:] = get_global_ctx().page_table[self.dummy_req.table_idx, 0]
        self._reset_moe_offload_cache()

        pbar = tqdm(
            sorted(self.graph_bs_list, reverse=True),
            desc="Preparing for capturing CUDA graphs...",
            unit="batch",
            disable=not get_tp_info().is_primary(),  # disable for non-primary ranks
        )
        self.pool = None
        for index, bs in enumerate(pbar):
            emit_warmup("Capturing CUDA graphs", index, len(self.graph_bs_list))
            free_memory = get_free_memory(self.device)
            pbar.desc = f"Capturing graphs: bs = {bs:<3} | avail_mem = {mem_GB(free_memory)}"
            pbar.refresh()
            batch = Batch(reqs=[self.dummy_req] * bs, decode_size=bs)
            batch.padded_reqs = batch.reqs
            self.real_rows.fill_(bs)
            batch.num_token_non_padded = self.real_rows
            self.attn_backend.prepare_for_capture(batch)
            self.buffer.set_batch(batch)
            # Capture on the dummy linear-state slot so GatedDeltaNet
            # gather/scatter touches scratch rather than a request-owned slot.
            self._set_dummy_linear_slots(bs)
            capture = self.capture_forward(batch, self.buffer.logits[:bs])
            self._reset_moe_offload_cache()
            self.graph_map[bs] = capture

        emit_warmup("Capturing CUDA graphs", len(self.graph_bs_list), len(self.graph_bs_list))
        assert self.pool is not None
        self._reset_moe_offload_cache()
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)}")

    def capture_forward(self, batch, logits):
        def capture(inputs):
            graph = torch.cuda.CUDAGraph()
            with get_global_ctx().forward_batch(inputs):
                logits.copy_(forward_model(self.model))
                with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                    logits.copy_(forward_model(self.model))
            return _GraphCapture(graph, inputs)

        cache = self.moe_offload_cache
        primary = capture(batch)
        if self.pool is None:
            self.pool = primary.graph.pool()
        if hasattr(cache, "alternate_capture"):
            alternate = cache.alternate_capture(batch, get_tp_info().size)
            if alternate is not None:
                alternate.observations = []
                timed = _TimedReplay(primary, capture(alternate))
                self.timed_replays.append(timed)
                return timed
        return primary

    def _dummy_state_slot(self) -> int:
        return (
            self.dummy_req.linear_slot_idx
            if self.dummy_req.linear_slot_idx is not None
            else self.dummy_req.table_idx
        )

    def _set_dummy_linear_slots(self, bs: int) -> None:
        self.buffer.table_idx[:bs].fill_(self._dummy_state_slot())
        if self.buffer.fla_rows is not None:
            self.buffer.fla_rows[:bs].fill_(-1)

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        if batch.draft_experts is not None or batch.is_speculative_verify:
            return self.speculative is not None and self.speculative.can_replay(batch)
        return batch.is_decode_only and batch.size <= self.max_graph_bs

    def replay(self, batch: Batch) -> torch.Tensor:
        assert self.can_use_cuda_graph(batch)
        if batch.draft_experts is not None or batch.is_speculative_verify:
            logits = self.speculative.replay(batch)
            phase = "verify" if batch.is_speculative_verify else "draft"
            self.record_replay(batch, phase, self.speculative._key(batch)[2])
            return logits
        self.buffer.copy_from(batch)
        self.real_rows.fill_(batch.size)
        capture = self.graph_map[batch.padded_size]
        self.attn_backend.prepare_for_replay(batch)
        capture.replay(batch, self.model)
        shape = ("target_decode", batch.size, batch.size, batch.padded_size)
        self.replay_counts[shape] = self.replay_counts.get(shape, 0) + 1
        return self.buffer.logits[: batch.size]

    def record_replay(self, batch, phase, physical):
        # Device lengths arrive with the ordinary output packet; -1 stays internal until drain.
        queries = -1 if batch.replay_shapes is not None else batch.positions.numel()
        shape = (phase, batch.size, queries, physical)
        self.replay_counts[shape] = self.replay_counts.get(shape, 0) + 1
        if batch.replay_shapes is not None:
            batch.replay_shapes[shape] = batch.replay_shapes.get(shape, 0) + 1

    def finish_replays(self, shapes, queries):
        for pending, count in shapes.items():
            self.replay_counts[pending] -= count
            if not self.replay_counts[pending]:
                del self.replay_counts[pending]
            if queries is None:  # a failed round has no output packet to publish
                continue
            phase, size, _, physical = pending
            shape = (phase, size, queries, physical)
            self.replay_counts[shape] = self.replay_counts.get(shape, 0) + count

    def stats_snapshot(self) -> dict:
        result = {"enabled": bool(self.max_graph_bs), "target_decode": 0, "draft": 0, "verify": 0,
                  "commit": 0,
                  "capture_seconds": self.capture_seconds, "extra_reserved_bytes": self.extra_reserved_bytes,
                  "replay_shapes": [], "speculative_eager": dict(self.eager_counts),
                  "hybrid_replay": [pair.status() for pair in self.timed_replays]}
        for (phase, batch_size, query_tokens, physical_query_tokens), count in sorted(self.replay_counts.items()):
            result[phase] += count
            if query_tokens < 0:
                continue
            result["replay_shapes"].append(dict(phase=phase, batch_size=batch_size,
                                                query_tokens=query_tokens, replays=count,
                                                physical_query_tokens=physical_query_tokens))
        return result

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (  # choose the first available batch size
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    # NOTE: This must be called before freeing NCCL resources to prevent program hang
    def destroy_cuda_graphs(self) -> None:
        # Drop the CUDAGraph objects (and the shared mempool they hold) AND the static
        # GraphCaptureBuffer tensors ([max_bs, vocab] logits + input/out_loc/positions/...).
        # Dropping the references is the load-bearing step; without it a runtime rebuild's
        # free-before-alloc cannot reclaim this GPU memory. empty_cache() is left to the
        # caller / next capture (GraphRunner._capture_graphs already runs it).
        self.graph_map = {}
        self.timed_replays.clear()
        self.speculative = None
        self.pool = None
        self.buffer = None
        gc.collect()
