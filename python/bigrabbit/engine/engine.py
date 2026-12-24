from __future__ import annotations

import contextlib
import gc
import math
import time
from datetime import timedelta
from typing import Callable, Dict, Iterable, NamedTuple, Sequence, Tuple

import torch
from bigrabbit.attention import create_attention_backend
from bigrabbit.core import Batch, Context, Req, set_global_ctx
from bigrabbit.distributed import destroy_distributed, enable_pynccl_distributed
from bigrabbit.gpu_select import gpu_identity
from bigrabbit.layers import set_rope_device
from bigrabbit.models import create_model, load_weight
from bigrabbit.moe import create_moe_backend, is_offload_moe_backend
from bigrabbit.checkpoint.brw import is_brw_checkpoint
from bigrabbit.moe.expert_format import ExpertLayout, ExpertMethod, bind_expert_method, expert_math
from bigrabbit.moe.expert_banks import has_expert_weight_override, load_expert_banks
from bigrabbit.moe.offload_cache import (
    MARLIN_MAX_CACHE_SIZE,
    OffloadMoeCache,
    attach_offload_moe_cache,
    iter_moe_layers,
    iter_offload_moe_layers,
)
from bigrabbit.utils import align_ceil, div_ceil, init_logger, mem_GB, torch_dtype
from bigrabbit.utils.progress import emit_warmup

from .cache_budget import prefill_release_blocks
from .config import AUTO_RUNTIME, MAX_AUTO_RUNNING, EngineConfig
from .geometry import Geometry
from .resolve import layered_cache_shortfall, resolve_config
from .graph import GraphRunner, _determine_cuda_graph_bs, get_free_memory
from .sample import BatchSamplingArgs, Sampler
from .model_forward import forward_model
from .table import RequestTables, table_blocks
from bigrabbit.kvcache import create_kv_pool, resolve_pool_class
from bigrabbit.kvcache.base import CacheRebuildRejected
from bigrabbit.kvcache.linear_state_pool import replay_records
from bigrabbit.kvcache.prefix_store import transfer_device_bytes
from bigrabbit.kvcache.residency import HOST_PLACEMENTS

logger = init_logger(__name__)


def _require_offload_cache_size(cache_size: int, num_experts: int) -> None:
    """The offload MoE cache needs at least one slot per expert per layer. A too-small size
    (e.g. a bare offload run with moe_cache_size unset and auto disabled) must fail loudly."""
    if cache_size < num_experts:
        raise ValueError(
            f"moe_cache_size={cache_size} is too small: need at least num_experts={num_experts} "
            f"slots. Pass --moe-cache-size/--moe-cache-rate, or use --moe-cache-auto "
            f"(the default for offload/hybrid backends when no cache-sizing flag is given; "
            f"--moe-backend cpu always sizes its own fixed two-layer buffer and ignores "
            f"cache-sizing flags)."
        )


def _startup_kv_budget(memory_ratio: float, init_free_memory: int, new_free_memory: int) -> int:
    """Local cache budget after resident allocations, using pre-model free memory as baseline."""
    return int(memory_ratio * init_free_memory) - (init_free_memory - new_free_memory)


def _page_table_width(max_seq_len: int, page_size: int) -> int:
    """Column count for the page table. ``_write_page_table`` writes WHOLE trailing pages, so the
    highest column touched is ``align_ceil(max_seq_len, page_size) - 1`` -- which the 32-alignment
    alone does not cover once page_size > 32 (an unaligned --max-seq-len-override on DSV4's P=128
    or trtllm's forced 64 would index past the row)."""
    return align_ceil(align_ceil(max_seq_len, page_size), 32)


def _make_dummy_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    host_weights: tuple[str, ...] = (),
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    for key, param in model_state.items():
        weight_device = torch.device("cpu") if key in host_weights else device
        if param.dtype in fp8_dtypes:
            # torch.randn is not implemented for fp8; fill via a uint8 view with small
            # codes (avoid NaN/inf fp8 encodings). Lets dummy-weight startup work for
            # block-fp8 models (the dense fp8 linears are fp8 regardless of moe_backend).
            t = torch.empty(param.shape, dtype=param.dtype, device=weight_device)
            t.view(torch.uint8).random_(0, 16)
            state_dict[key] = t
        elif param.dtype.is_floating_point or param.dtype.is_complex:
            state_dict[key] = torch.randn(param.shape, dtype=param.dtype, device=weight_device)
        elif param.dtype == torch.uint8 and key.endswith("weight_scale_inv"):
            # MXFP8 e8m0 exponent codes: 127 encodes scale 1.0; zeros would collapse
            # every scale to 2^-127 and zero the model. Scoped BY NAME: other uint8
            # buffers are packed payloads whose bytes mean something else entirely
            # (GGUF qweight blocks embed fp16 scales -- 0x7F7F is fp16 NaN), so they
            # keep the benign all-zeros fill below.
            state_dict[key] = torch.full(param.shape, 127, dtype=param.dtype, device=weight_device)
        else:
            state_dict[key] = torch.zeros(param.shape, dtype=param.dtype, device=weight_device)
    return state_dict


def _materialize_loaded_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    device: torch.device,
    host_weights: tuple[str, ...] = (),
    stream=None,
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    for key, weight in weights:
        if stream is not None and (view := stream.stage(key, weight)) is not None:
            state_dict[key] = view
            continue
        weight_device = torch.device("cpu") if key in host_weights else device
        expected = model_state.get(key)
        if key in host_weights and (expected is None or weight.dtype != expected.dtype):
            raise ValueError("host embedding placement requires the checkpoint's embedding in the "
                             "model's own dtype (BF16, or a GGUF's packed rows)")
        if expected is None:
            state_dict[key] = weight.to(device=weight_device)
        else:
            state_dict[key] = weight.to(device=weight_device, dtype=expected.dtype)
    return state_dict


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event
    speculative_ends: list[int] | None = None
    speculative_state: object | None = None
    window: object | None = None
    speculative_accepted_cpu: torch.Tensor | None = None
    speculative_lengths_cpu: torch.Tensor | None = None
    speculative_cursor: object | None = None


class Engine:
    dense_stream = None  # the decoder layers streamed from host memory (--stream-layers)
    dflash_layout = None  # the drafter's storage layout, set when a DFlash path is given
    dummy_location = 0  # Shared pools pin page zero for graph padding.
    tables: RequestTables | None = None
    runtime = None  # shared runtime blocks (--runtime-cache-gib)
    runtime_limits = None  # the context and concurrency limits derived from it

    page_units = None  # the runtime chunks each KV page id maps, target and drafter
    # (ms per missed expert, ms per cached expert read) of a decode step, with config.expert_prices
    expert_prices = None
    gpu_copy_gbs = None  # measured at this start when the profile lacked it

    def __init__(self, config: EngineConfig, device: torch.device, stream: torch.cuda.Stream,
                 observer=None, *, bind_cache: Callable[[Engine], None] | None = None):
        self.device = device
        # What the caller asked for, before resolution replaces auto values.
        self.execution_requested = dict(
            batching_policy=config.batching_policy,
            speculative_method=config.speculative_method,
            speculative_num_steps=config.speculative_num_steps,
            speculative_draft_model_path=config.speculative_draft_model_path,
            mtp_experts=config.mtp_experts,
            speculative_phase=config.speculative_phase,
            dense_quant=config.dense_quantization,
            embedding_placement=config.embedding_placement,
            kv_dtype=config.kv_dtype,
            kv_placement=config.kv_placement,
        )
        if config.tp_info.size > 1 and is_brw_checkpoint(config.model_path):
            # BRW stores dense weights whole, as TP1 loads them; only the model readers shard.
            raise ValueError("BRW checkpoints serve with tensor parallel size 1; "
                             "use the original checkpoint for tensor parallelism")
        auto_moe = config.moe_backend == "auto"
        self.execution_fallbacks = resolve_config(config)
        torch.manual_seed(42)
        self.stream = stream
        self.dtype = config.dtype
        self.config = config  # retained for runtime cache rebuild (rebuild_runtime_cache)
        # KV pool family fixed at construction from the model config: its classmethods own the
        # page-token geometry and cost arithmetic the engine needs BEFORE the pool exists
        # (num_pages sizing, --moe-cache-auto); the instance owns rebuild/validation after.
        self._pool_cls = resolve_pool_class(config.model_config)
        self.ctx = Context(config.page_size, observer=observer)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        self.tp_gpus = None  # the TP GPU set in rank order: a TP bench holds for this set only
        if config.tp_info.size > 1:
            self.tp_gpus = [None] * config.tp_info.size
            torch.distributed.all_gather_object(
                self.tp_gpus, _profile_gpu(self.device.index)[1], group=self.tp_cpu_group)
        from bigrabbit.moe.cpu_executor import bind_cpus, gpu_numa_node, pool_cpus

        nodes = [gpu_numa_node(self.device.index)]
        if config.tp_info.size > 1:
            nodes = [None] * config.tp_info.size
            torch.distributed.all_gather_object(
                nodes, gpu_numa_node(self.device.index), group=self.tp_cpu_group)
        # the CPU expert pool, which the auto pick's bench and a saved profile must match
        self.cpu_pool = {"cpus": pool_cpus(config.tp_info.rank, nodes),
                         "workers": config.moe_cpu_threads}
        moe_layers = config.model_config.num_moe_layers
        cpu_layers = _resolve_cpu_layers(config, moe_layers)
        # Only experts cached on the GPU miss; with every MoE layer on the CPU nothing does.
        priced = (config.expert_prices and is_offload_moe_backend(config.moe_backend)
                  and len(cpu_layers) < moe_layers)
        if config.moe_backend == "hybrid" and (auto_moe or config.moe_hybrid_max_fetch < 0) or priced:
            self._settle_hybrid(config, auto_moe)
        if priced:
            self._bench_gpu_copy(config)
        if config.moe_backend == "hybrid" or cpu_layers:
            # Before the host expert banks exist, so their pages land on the GPU's node, as the
            # CPU expert pool and every PCIe copy read them.
            bind_cpus(self.cpu_pool["cpus"])
            logger.info(f"TP rank {config.tp_info.rank}: CPU expert pool on CPUs {self.cpu_pool['cpus']}")
        free_min, free_max = self._sync_get_memory()
        init_free_memory = free_max  # Graph coverage uses the pre-model free memory.
        local_init_free = self._local_free
        self._baseline_free = free_min  # rebuild baseline: cross-rank MIN, deterministic across ranks
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        placement, self._host_weight_names = self.model.set_embedding_placement(config.embedding_placement)
        object.__setattr__(config, "embedding_placement", placement)
        from .layered_execution import LayeredExecutionAdapter

        self._layered_execution_adapter = LayeredExecutionAdapter.create(self)
        if (config.batching_policy == "wave"
                and self._layered_execution_adapter is None):
            raise ValueError(
                f"model {type(self.model).__name__} does not support layer-group prefill"
            )
        self.model.load_state_dict(self._load_weight_state_dict(config))
        if observer is not None:
            observer.bind(self.ctx, self.model.observation_layers, self.device, self.tp_cpu_group)
        visual = getattr(self.model, "visual", None)
        self.vision_weight_bytes = sum(t.nbytes for t in visual.state_dict().values()
                                       if t.is_cuda) if visual is not None else 0
        # The drafter's own weights count as resident weights in every budget.
        self._load_dflash(config)
        self.mtp = None
        if config.speculative_drafter == "mtp":
            from bigrabbit.speculative.mtp import MTPRuntime

            self.mtp = MTPRuntime(self, self.model.load_mtp(config.mtp_model or config.model_path,
                                                            self.device, config.mtp_experts))
        self.ctx.mtp_runtime = self.mtp
        # Host-resident tables (qwen4_exp's PLE table): after the weights so a load failure is
        # not masked, before the expert banks so their host-memory planning sees it, and before
        # the baseline below so disk tables' device staging counts as fixed memory.
        if hasattr(self.model, "load_host_tables"):
            self.model.load_host_tables(config, _host_table_token_bound(config))
        post_weights_free = self._sync_get_memory()[0]
        self._weights_bytes = self._baseline_free - post_weights_free
        # Pool-budget baseline for the desktop cache sliders: free VRAM after the weights are
        # resident but before ANY runtime cache pool (MoE expert cache below, KV pages, GDN
        # state) is allocated. This is the stable "if all free VRAM went to one pool" budget —
        # unlike a query-time mem_get_info it doesn't drift with allocator caching, CUDA
        # graphs, or other processes. Cross-rank MIN, deterministic across ranks.
        self._post_weights_free = post_weights_free
        self.moe_offload_cache = None
        self.cpu_moe_executor = None
        self._resident_expert_host_bytes = 0
        self.expert_workspace_bytes = 0
        self.expert_shared_bytes = 0
        self.expert_prepare_report = None
        self._graph_fixed_bytes = self._graph_device_bytes = self._graph_local_bytes = 0
        self._graph_slack_bytes = 0
        self._prefill_peak_bytes = 0  # what experts sized last leave free for the prefill tile
        # Elastic experts: the activation part of that peak lives on reserved expert slots
        # instead (kernel/prefill_arena.py), claimed per batch and returned when prefill stops.
        self._prefill_activation_bytes = self._prefill_history_bytes = 0
        self.prefill_arena = None
        self._runtime_auto = False  # the runtime was sized automatically (_size_runtime)
        if is_offload_moe_backend(config.moe_backend):
            self._init_offload_moe_cache(config)
        elif has_expert_weight_override(config.model_config.expert_quant):
            self._init_resident_expert_banks(config)
            # Resident experts are weights: both baselines move past them.
            self._post_weights_free = self._sync_get_memory()[0]
            self._weights_bytes = self._baseline_free - self._post_weights_free
        emit_warmup("Preparing the execution backend")
        if hasattr(self.model, "prepare_for_runtime"):
            self.model.prepare_for_runtime()

        if self.runtime is None:  # Automatic offloaded experts already created their common pool.
            self._sync_get_memory()
            available = _startup_kv_budget(
                config.memory_ratio, local_init_free, self._local_free) - transfer_device_bytes(config)
            self._init_runtime(config, available)
        self._alloc_expert_workspace(config)
        num_tokens = self.num_pages * config.page_size
        if num_tokens < config.max_seq_len:
            raise ValueError(
                f"configured context is {config.max_seq_len} tokens; the KV pool holds "
                f"{num_tokens}. Increase cache memory or set --max-seq-len-override to at "
                f"most {num_tokens}")
        self.ctx.kv_cache = self.kv_cache = create_kv_pool(
            config, self.num_pages, device=self.device, dtype=self.dtype, runtime=self.runtime
        )

        self.max_seq_len = config.max_seq_len
        width = _page_table_width(self.max_seq_len, config.page_size)
        self.tables = RequestTables(config.max_running_req, width)
        self._bind_tables()

        # ======================= Attention & MoE backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)

        if self.dflash_layout is not None:
            from bigrabbit.speculative.dflash import DFlashRuntime

            self.ctx.draft_context = self.dflash = DFlashRuntime(
                self, self.dflash_model, self.dflash_layout)

        # ======================= Linear (GatedDeltaNet) state initialization ========================
        linear_group = config.model_config.linear_attention_group()
        if linear_group is not None:
            from bigrabbit.kvcache.linear_state_pool import LinearStatePool

            self.linear_state_pool = LinearStatePool(
                group=linear_group,
                num_slots=self._runtime_state_slots(config),
                dtype=self.dtype,
                device=self.device,
                tp_size=config.tp_info.size,
                records=replay_records(config),
                slot_states=config.model_config.slot_states,
                runtime=self.runtime,
            )
            self.ctx.linear_state_pool = self.linear_state_pool
        else:
            self.linear_state_pool = None

        self._compose_page_units()

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)
        self.speculative_commit = None

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        # Dummy rows use the state pool's padding sink, never a live request slot.
        if self.linear_state_pool is not None:
            self.dummy_req.linear_slot_idx = self.linear_state_pool.padding_slot
        self.page_table[self.dummy_req.table_idx].fill_(self.dummy_location)
        self._prepare_fp8_gemv()
        self._capture_graphs(config, init_free_memory)
        emit_warmup("Preparing prefill and caches")
        self._withhold_graph_slack(config)
        if config.attention_backend.split(",")[0] == "triton":
            # Prefill runs on the first comma part; warm its autotune cache.
            self._warmup_prefill()

        # Mapped host pages and transfer buffers consume device memory. Let the
        # owner bind its cache before measuring the remaining execution room.
        if bind_cache is not None:
            bind_cache(self)
        # Only the startup plan may shrink a runtime it sized itself; rebuilds keep theirs.
        self._fit_prefill_tile(config, shrink=self._runtime_auto)
        if _elastic_experts(config):
            self._fill_shared_cache(config)
        if self.moe_offload_cache is not None:
            self._prefill_expert_slots(config)
        self.expert_geometry = self._gather_expert_geometry()

    def _capture_graphs(self, config, free_memory, graph_bs=None, graph_bs_limit=None) -> None:
        self._sync_get_memory()
        before = self._local_free
        self._map_capture_scratch(config, True)
        drafters = self.drafters
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs if graph_bs is None else graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            max_running_req=config.max_running_req,
            free_memory=free_memory,
            max_seq_len=_page_table_width(self.max_seq_len, config.page_size),
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
            moe_offload_cache=self.moe_offload_cache,
            speculative_config=config if config.speculative_graphs else None,
            graph_bs_limit=graph_bs_limit,
            mrope=getattr(config.model_config.rotary_config, "mrope_section", None) is not None,
        )
        for drafter in drafters:
            drafter.capture_graphs(self.graph_runner)
        if self.graph_runner.speculative is not None:
            from .speculative_commit import SpeculativeCommitGraphs
            self.speculative_commit = SpeculativeCommitGraphs(self, self.graph_runner)
        self._map_capture_scratch(config, False)
        self._sync_get_memory()
        # What stays reserved after empty_cache is the graphs' private pools: their freed
        # blocks serve only replays, never an eager prefill.
        slack = (torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
                 if self.graph_runner.max_graph_bs else 0)
        self._graph_local_bytes += max(0, before - self._local_free)
        measured = torch.tensor([self._graph_local_bytes, slack], dtype=torch.int64)
        torch.distributed.all_reduce(measured, op=torch.distributed.ReduceOp.MAX,
                                     group=self.tp_cpu_group)
        self._graph_device_bytes, self._graph_slack_bytes = (int(v) for v in measured.tolist())
        self._graph_fixed_bytes = max(self._graph_fixed_bytes, self._unpriced_graph_bytes(config))
        if self._select_fp8_gemv(self.graph_runner.graph_bs_list):
            # The capture ran the default kernels; replay the picked ones.
            self._destroy_graphs()
            self._capture_graphs(config, free_memory, graph_bs, graph_bs_limit)

    def _prepare_fp8_gemv(self) -> None:
        """Restore compatible choices before capture. Without decode graphs, pick missing
        FP8 decode GEMV kernels from a two-request,
        two-token prefill, which runs every dense projection of the target decode runs (each
        drafter runs its own in the pick). With graphs the capture records the row counts
        each shape reaches and picks them afterwards."""
        from bigrabbit.kernel.triton.fp8_pertensor_linear import (
            fp8_components, prepare_gemv_cache, recording,
        )

        prepare_gemv_cache(self.tp_cpu_group)
        self._fp8_drafted: set[int] = set()  # request counts whose draft rows the pick has seen
        if not self._decode_graph_shape(self.config)[0] and fp8_components():
            with recording():
                self._dummy_prefill(2, 2)
            self._select_fp8_gemv([])

    def fp8_gemv_report(self) -> dict:
        from bigrabbit.kernel.triton.fp8_pertensor_linear import gemv_report

        return gemv_report()

    def _decode_graph_shape(self, config: EngineConfig) -> tuple[list[int], int]:
        """The decode graphs' batch sizes and rows per request in a verify window."""
        bs_list, _ = _determine_cuda_graph_bs(config.cuda_graph_bs, config.cuda_graph_max_bs,
                                              self._baseline_free, config.max_running_req)
        return bs_list, (config.speculative_num_steps or 0) + 1

    def _select_fp8_gemv(self, graph_bs: list[int]) -> bool:
        """Measure every schedulable FP8 decode row count, including the speculative head."""
        from bigrabbit.kernel.triton import fp8_pertensor_linear as fp8

        steps = (self.config.speculative_num_steps or 0) + 1
        running = self.config.max_running_req
        eager_bs = list(range(max(graph_bs, default=0) + 1, running + 1))
        prefill_rows = sorted({bs * n for n in {1, steps} for bs in eager_bs})
        # Verify requests may have different lengths, so their total rows fill this range.
        rows = list(range(1, running * steps + 1))
        drafted = [bs for bs in eager_bs if bs not in self._fp8_drafted]
        if drafted and self.drafters and fp8.fp8_components():
            # Drafters run their own row counts (a fused input can widen the rows).
            started = time.monotonic()
            with fp8.recording():
                forwards = sum(drafter.run_fp8_rows(drafted) for drafter in self.drafters)
            torch.cuda.synchronize(self.device)
            self._fp8_drafted.update(drafted)
            logger.info_rank0(f"FP8 decode GEMV: drafters ran {forwards} forwards for {len(drafted)} "
                              f"request counts in {time.monotonic() - started:.1f} s")
        changed = fp8.select_gemv_paths(math.inf, lambda times: (
            torch.distributed.all_reduce(times, op=torch.distributed.ReduceOp.MAX,
                                         group=self.tp_cpu_group)),
            rows, prefill_rows=prefill_rows)
        if changed is not None or fp8.gemv_report()["restored"]:
            logger.info_rank0(fp8.gemv_report()["summary"])
        return bool(changed)

    def prepare_dense_kernels(self) -> None:
        """Compile every FP8 dense kernel serving uses (``br prepare-dense``): a short prefill
        records the prefill layouts, then each component prepares the layouts it ran."""
        from bigrabbit.kernel.triton.fp8_pertensor_linear import fp8_components

        self._dummy_prefill(min(2, self.max_seq_len))
        decode_rows = self.config.max_running_req * ((self.config.speculative_num_steps or 0) + 1)
        for component in fp8_components():
            component.prepare_kernels(decode_rows, max(self.config.max_forward_len, self.config.image_prefill_bound))
        torch.cuda.synchronize(self.device)

    def _unpriced_graph_bytes(self, config) -> int:
        """Measured graph bytes beyond what this startup path already set aside."""
        priced = _graph_rows(config, config.max_running_req) * (
            4 * config.model_config.vocab_size + 4 * self.page_table.shape[1])
        if not config.moe_cache_auto and not config.speculative_graphs:
            priced += self._baseline_free - int(config.memory_ratio * self._baseline_free)
        return max(self._graph_device_bytes - priced, 0)

    def _destroy_graphs(self) -> None:
        self._sync_get_memory()
        before = self._local_free
        self.speculative_commit = None
        for drafter in self.drafters:
            drafter.destroy_graphs()
        self.attn_backend.reset_capture()
        self.graph_runner.destroy_cuda_graphs()
        self._sync_get_memory()
        # Warmup-owned buffers and loaded CUDA code can outlive the graphs. Keep their
        # measured residue so the next capture's price does not lose it.
        self._graph_local_bytes = max(0, self._graph_local_bytes - (self._local_free - before))

    def _resize_expert_cache(self, config, size: int) -> None:
        for layer in iter_offload_moe_layers(self.model):
            layer.expert_workspace = None
        self.moe_offload_cache.rebuild(size)
        object.__setattr__(config, "moe_cache_size", size)
        self._alloc_expert_workspace(config)

    def _fill_shared_cache(self, config) -> None:
        """Fill the common cache only after graph and prefill execution memory is known.
        Prefill activations borrow expert slots owned past the execution minimum, so only the
        rest of the tile's peak (including SD verify logits) stays outside it."""
        blocks, cache, g = self.runtime, self.moe_offload_cache, self.runtime.granularity
        arena = _arena_need(self._prefill_activation_bytes)
        # Without an arena the cache takes what is free beside the tile's peak, within
        # memory_ratio's share; an arena adds only the activation part of that peak.
        room = min(self._sync_get_memory()[0] - self._prefill_peak_bytes - _EXPERT_RESERVE_BYTES,
                   self._fill_limit - blocks.total_bytes)
        grown = min(room + arena, blocks.capacity_bytes - blocks.total_bytes)
        agreed = torch.tensor([max(0, room // g), max(0, grown // g)], dtype=torch.int64)
        torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group)
        plain, count = agreed.tolist()
        if count - plain < arena // g:  # a cache its size or memory_ratio caps keeps the reserve
            arena, count = 0, plain
        blocks.grow(count)
        handles, lent, reserved = [], "", 0
        if arena:  # owned past the minimum before the request state is sized
            fits = torch.tensor([int(cache.prefill_target(arena) is not None)], dtype=torch.int64)
            torch.distributed.all_reduce(fits, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group)
            handles = cache.reserve_prefill(arena) if fits.item() else []
            if not handles:  # no slot addresses or blocks for it: the tile's peak stays outside
                blocks.release_free(count - plain)
        limits = self._runtime_limits(
            config, self._request_budget(blocks.total_bytes),
            self._shared_cache_room - blocks.total_bytes, self.runtime_limits,
            cache_size=cache.cache_size, address_budget=blocks.capacity_bytes)
        if handles:
            from bigrabbit.kernel.prefill_arena import PrefillArena

            self.prefill_arena = PrefillArena(blocks, handles)
            self._fit_arena(config)
            reserved = cache.prefill_status()["prefill_reserved_slots"]
            lent = (f"; {reserved} more owned lend {mem_GB(self.prefill_arena.size)} to prefill "
                    "activations while it runs")
        limits["prefill_tile_tokens"] = config.max_extend_tokens
        if self.image_prefill_limit:
            limits["image_block_capacity"] = self.image_prefill_limit
        self.runtime_limits = blocks.limits = limits
        object.__setattr__(config, "runtime_cache_gib", blocks.total_bytes / (1 << 30))
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        self.max_seq_len = min(self.max_seq_len, limits["context_tokens"])
        count = torch.tensor([cache.available_loan_slots()], dtype=torch.int64)
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group)
        cache.lend(int(count.item()))
        logger.info_rank0(
            f"Unified cache: {mem_GB(blocks.total_bytes)}, {config.max_running_req} request rows; "
            f"{cache.owned_slots - reserved} execution-minimum and {cache.lent_slots} reclaimable "
            "expert slots"
            f"{lent}")

    def _fit_arena(self, config) -> None:
        """Measure whole segments on the serving allocator before lending spare blocks."""
        tile, page = max(config.max_extend_tokens, self.image_prefill_limit), config.page_size
        while True:
            with self.prefill_scope(None):
                segments = self._probe_prefill(tile)
                if segments is not None:
                    sizes = (s["total_size"] for s in self.prefill_arena.pool.snapshot(False))
                    self._largest_segment_per_row = max(sizes, default=0) / tile
            self.return_prefill()
            if segments is not None:
                break
            if tile <= page:
                raise ValueError("the shared runtime pool cannot fit one prefill page")
            tile = max(page, tile // 2 // page * page)
        base, per_row = self._wave_peak
        self._segment_per_row = max(per_row, (segments - base) / tile)
        self.prefill_arena.peak = 0
        object.__setattr__(config, "max_extend_tokens", min(config.max_extend_tokens, tile))
        self.image_prefill_limit = min(self.image_prefill_limit, tile)

    def _prefill_expert_slots(self, config) -> None:
        """Load the experts the last run kept hot (its saved profile) into the empty slots, so
        the first requests do not warm the cache miss by miss; nothing without a profile."""
        from bigrabbit.moe import expert_profile

        cache = self.moe_offload_cache
        cache.decode_freq.zero_()  # graph capture and warm-ups decoded dummy routes
        self._expert_profile = expert_profile.profile_path(config, config.tp_info.rank)
        cache.profile = expert_profile.load(self._expert_profile, cache.slot_for_id.numel())
        if cache.slot_units is not None and not cache.profile:
            cache.profile = list(range(cache.slot_for_id.numel()))
        started = time.monotonic()
        filled = cache.fill()
        torch.cuda.synchronize(self.device)
        if cache.profile:
            logger.info_rank0(
                f"Expert slots prefilled from {self._expert_profile}: {filled} experts, "
                f"{mem_GB(filled * cache._expert_row_bytes)} in {time.monotonic() - started:.1f} s")

    def save_expert_profile(self) -> None:
        """Keep the experts decode used most as the next start's profile."""
        from bigrabbit.moe import expert_profile

        cache = self.moe_offload_cache
        routed = cache.decode_order()
        # Experts this run never decoded stay behind the rest: a later start may own more slots.
        now = set(routed)
        cache.profile = routed + [f for f in cache.profile if f not in now]
        if cache.profile:
            expert_profile.save(self._expert_profile, cache.profile, cache.slot_for_id.numel())

    def _load_dflash(self, config: EngineConfig) -> None:
        self.dflash_model = self.dflash = None
        if config.speculative_draft_model_path is None:
            return
        from bigrabbit.speculative.dflash_cache import DFlashLayout
        from bigrabbit.speculative.dflash_model import DFlashModel, read_dflash_config

        draft = read_dflash_config(config.speculative_draft_model_path)
        target = config.model_config
        if (draft.hidden_size != target.hidden_size or draft.vocab_size != target.vocab_size
                or draft.num_target_layers != target.num_layers):
            raise ValueError("DFlash checkpoint dimensions do not match the target model")
        if not getattr(self.model, "supports_draft_features", False):
            raise ValueError("Target model does not expose DFlash context features")
        if config.speculative_num_steps >= draft.block_size:
            raise ValueError(f"DFlash checkpoint supports at most {draft.block_size - 1} draft tokens")
        if (not draft.target_layer_ids
                or any(not 0 <= layer < target.num_layers for layer in draft.target_layer_ids)
                or not 0 <= draft.mask_token_id < target.vocab_size):
            raise ValueError("DFlash context layer or mask token is outside the target model")
        self.dflash_model = DFlashModel(
            config.speculative_draft_model_path, dtype=self.dtype, device=self.device,
            dense_quant=config.dflash_dense_quant,
        )
        self.dflash_layout = DFlashLayout(config, draft)

    def _resolve_runtime(self, config: EngineConfig, expert_bytes: int,
                         available: int | None = None) -> None:
        """Size request storage alongside explicit expert banks or resident model weights."""
        from bigrabbit.engine.cache_budget import net_cache_budget_bytes

        net = net_cache_budget_bytes(config.memory_ratio, self._baseline_free, self._weights_bytes,
                                     transfer_device_bytes(config) + self.expert_shared_bytes)
        execution = net - expert_bytes
        if config.runtime_cache_gib is AUTO_RUNTIME:
            if available is not None:
                execution = min(execution, available)
            limits = self._size_runtime(
                config, execution if available is None else available,
                fill=available is not None, execution=execution)
        else:
            budget = int(config.runtime_cache_gib * (1 << 30))
            limits = self._runtime_limits(config, budget, execution - budget, {})
        default = limits["max_running_requests"]
        if config.max_running_req is None and config.wide_admission:
            budget = int(config.runtime_cache_gib * (1 << 30))
            limits = self._runtime_limits(config, budget, execution - budget, dict(
                requested_running_requests=_wide_rows(limits)))
        limits["default_running_requests"] = default
        budget = int(config.runtime_cache_gib * (1 << 30))
        self.runtime_limits = limits
        self._runtime_execution = execution - budget  # a smaller runtime is re-derived on this
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        object.__setattr__(config, "max_running_req", limits["max_running_requests"])
        if config.cuda_graph_bs is None:
            # Short requests can fill every runtime row; 8K capacity is not a batch cap.
            object.__setattr__(config, "cuda_graph_max_bs",
                               _graph_rows(config, limits["max_running_requests"]))
        for attr, value in self._pool_cls.config_overrides(config).items():
            object.__setattr__(config, attr, value)

    def _arena_headroom(self, config) -> int:
        """With a prefill arena the activation headroom (1 - memory_ratio of the baseline) can
        hold expert slots too, so the common cache's addresses must reach it: otherwise the
        cache stops at the old ceiling and the arena's share never becomes expert slots."""
        return self._baseline_free - int(config.memory_ratio * self._baseline_free)

    def _plan_shared_cache(self, config, capacity: int, minimum: int) -> None:
        """Fix execution shapes first; reserve addresses for the pool measured after capture."""
        from bigrabbit.engine.cache_budget import net_cache_budget_bytes
        from bigrabbit.kvcache.runtime_pool import granularity

        asked, requested = config.runtime_cache_gib, config.max_running_req
        room = net_cache_budget_bytes(config.memory_ratio, self._baseline_free, self._weights_bytes,
                                      transfer_device_bytes(config) + self.expert_shared_bytes)
        if requested is None:
            # Preserve the bounded default admission plan, not all rows a large cache could hold.
            prior = self._size_runtime(config, room - minimum, fill=False,
                                       execution=room - minimum, cache_size=capacity)
            running = prior["max_running_requests"]
        else:
            running = requested
        room += self._arena_headroom(config)  # after the default concurrency: it stays as planned
        self._runtime_auto = asked is AUTO_RUNTIME
        ceiling = room if self._runtime_auto else int(asked * (1 << 30))
        if ceiling <= minimum:
            raise ValueError(f"common cache {mem_GB(ceiling)} cannot hold its "
                             f"{mem_GB(minimum)} expert execution minimum and request state")
        prior = dict(requested_running_requests=running)
        limits = self._runtime_limits(config, ceiling - minimum, room, prior,
                                      cache_size=capacity, address_budget=ceiling)
        if requested is None and config.wide_admission:
            prior = dict(requested_running_requests=_wide_rows(limits))
            limits = self._runtime_limits(config, ceiling - minimum, room, prior,
                                          cache_size=capacity, address_budget=ceiling)
        g = granularity(self.device)
        # Addresses reach the headroom; what is mapped stays within memory_ratio's share.
        self._fill_limit = min(ceiling, room - limits["execution_bytes"] - self._arena_headroom(config))
        ceiling = min(ceiling, room - limits["execution_bytes"]) // g * g
        limits = self._runtime_limits(config, ceiling - minimum, room - ceiling, prior,
                                      cache_size=capacity, address_budget=ceiling)
        limits.update(requested_running_requests=requested, default_running_requests=running)
        self.runtime_limits = limits
        self._shared_cache_room = room
        self._runtime_execution = room - ceiling
        layout = self._runtime_layout(config)
        window = (self.dflash_layout.request_window() if self.dflash_layout is not None
                  and self.dflash_layout.window_layers else self._pool_cls.runtime_request_window(config))
        count = limits["max_running_requests"]
        width = _page_table_width(limits["context_tokens"], config.page_size)
        reserved = _request_blocks(layout, window, count, count) + table_blocks(count, count, width, g)
        self._shared_cache_initial = minimum + reserved * g
        object.__setattr__(config, "runtime_cache_gib", ceiling / (1 << 30))
        object.__setattr__(config, "max_running_req", count)
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        if config.cuda_graph_bs is None:
            object.__setattr__(config, "cuda_graph_max_bs", _graph_rows(config, count))
        for attr, value in self._pool_cls.config_overrides(config).items():
            object.__setattr__(config, attr, value)

    def _init_runtime(self, config: EngineConfig, available: int) -> None:
        """--runtime-cache-gib: one set of physical blocks behind the target KV, GDN states and
        records and the drafter's history. Page and slot counts only size the address space
        the whole runtime could fill; memory is mapped as units are allocated."""
        from bigrabbit.kvcache.runtime_pool import PhysicalBlocks

        if self.runtime_limits is None:
            room = torch.tensor([available], dtype=torch.int64)
            if config.runtime_cache_gib is AUTO_RUNTIME and config.tp_info.size > 1:
                # One plan before deriving context, concurrency and graphs.
                torch.distributed.all_reduce(room, op=torch.distributed.ReduceOp.MIN,
                                             group=self.tp_cpu_group)
            self._resolve_runtime(config, 0, available=int(room.item()))
        budget = int(config.runtime_cache_gib * (1 << 30))
        fits = torch.tensor([int(budget <= available)], dtype=torch.int64)
        if config.tp_info.size > 1:  # every rank must hold its R, or none starts
            torch.distributed.all_reduce(fits, op=torch.distributed.ReduceOp.MIN,
                                         group=self.tp_cpu_group)
        if not fits.item():
            raise ValueError(
                f"--runtime-cache-gib {config.runtime_cache_gib} needs {mem_GB(budget)}; a GPU "
                f"has only {mem_GB(available)} left after weights and experts")
        initial = getattr(self, "_shared_cache_initial", budget)
        self.runtime = PhysicalBlocks(initial, self.device, self.stream, capacity_bytes=budget)
        self.runtime.limits = self.runtime_limits
        self.num_pages = self._runtime_pages(config, self.runtime.capacity_bytes)
        logger.info_rank0(f"Shared cache addresses {mem_GB(budget)} ({config.kv_placement} KV): "
                          f"{self.runtime_limits}")

    def _runtime_layout(self, config: EngineConfig):
        """The pools' runtime layouts, as each component describes its own."""
        from bigrabbit.kvcache.linear_state_pool import record_banks, state_banks
        from bigrabbit.kvcache.runtime_pool import RuntimeLayout, granularity

        draft = self.dflash_layout
        return RuntimeLayout(
            granularity(self.device),
            pages=self._pool_cls.runtime_banks(config) + (draft.page_banks() if draft else []),
            windows=self._pool_cls.runtime_window_banks(config) + (draft.window_banks() if draft else []),
            scratch=self._pool_cls.runtime_scratch_banks(config),
            writable=self._pool_cls.runtime_write_banks(config),
            states=state_banks(config), rows=record_banks(config))

    def _size_runtime(self, config: EngineConfig, room: int, *, fill: bool,
                      execution: int, cache_size: int | None = None) -> dict:
        """Size automatic memory and concurrency without changing the configured context.
        Offloaded experts keep the room beyond one request's configured history; without
        them, fill the available room. History follows the pool's GPU or tiered placement."""
        from bigrabbit.kvcache.runtime_pool import granularity

        g = granularity(self.device)
        target = config.max_seq_len_override or config.max_seq_len
        prior = dict(requested_context_tokens=config.max_seq_len_override,
                     model_context_tokens=target)

        def limits(blocks: int, execution: int) -> dict | None:
            try:
                return self._runtime_limits(config, blocks * g, execution, prior,
                                            cache_size=cache_size, measure_context=True,
                                            resident=resident)
            except ValueError:
                return None

        # Keep the GPU-resident admission plan when it fits; the host tier is a last resort.
        for resident in (True, False):
            blocks = max(room // g, 0)
            if not fill:  # the fewest blocks holding the target context
                low = 1
                while low < blocks:
                    mid = (low + blocks) // 2
                    got = limits(mid, 1 << 62)
                    low, blocks = ((low, mid) if got and got["context_tokens"] >= target
                                   else (mid + 1, blocks))
            while blocks > 1 and limits(blocks, execution - blocks * g) is None:
                blocks = blocks * 9 // 10  # its execution buffers must fit beside it
            got = limits(blocks, execution - blocks * g)
            if (got and got["context_tokens"] >= target) or config.kv_placement not in HOST_PLACEMENTS:
                break
        if got is None:
            raise ValueError(f"{mem_GB(room)} beside the weights and experts holds no shared "
                             "runtime; free GPU memory or lower the requested context")
        # Probes can measure a shorter supported length; the published plan must hold the target.
        got = self._runtime_limits(config, blocks * g, execution - blocks * g, prior,
                                   cache_size=cache_size)
        object.__setattr__(config, "runtime_cache_gib", blocks * g / (1 << 30))
        self._runtime_auto = True
        logger.info_rank0(f"Shared runtime sized automatically: {mem_GB(blocks * g)}")
        return got

    def _runtime_pages(self, config: EngineConfig, budget: int) -> int:
        """Logical pages cannot exceed the unique history the GPU and host can store."""
        layout = self._runtime_layout(config)
        index, payload = layout.unit_bytes("pages"), layout.unit_bytes("writable")
        pages = budget // index
        if payload:
            host = int(config.prefix_cache_host_gib * (1 << 30))
            pages = min(pages, (budget + host) // (index + payload))
        return pages

    def _runtime_limits(self, config: EngineConfig, budget: int, execution: int,
                        prior: dict, *, cache_size: int | None = None,
                        measure_context: bool = False, resident: bool = False,
                        address_budget: int | None = None) -> dict:
        """The longest request a runtime of ``budget`` bytes holds alone, and how many it holds
        at their minimum (a page, a GDN state, index and record rows, a drafter window each): the
        context and concurrency limits. Each request's drafter index lists and sampling
        logits/probabilities (``execution_bytes``) must fit ``execution``. A context the user
        fixed, or (``prior`` limits, on a rebuild) the running concurrency, must fit. Context
        always stays configured; only sizing probes may measure a shorter supported length.
        The pool's layout determines which history can live on the host."""
        from bigrabbit.kvcache.prefix_policy import POLICIES
        from bigrabbit.utils import div_ceil as up

        if config.kv_placement in HOST_PLACEMENTS and config.prefix_cache_host_gib is None:
            from bigrabbit.kvcache.prefix_store import host_budget_bytes

            # The host banks are loaded now; use this same budget when the scheduler starts.
            host_bytes = host_budget_bytes(config, self.tp_cpu_group if config.tp_info.size > 1 else None)
            object.__setattr__(config, "prefix_cache_host_gib", host_bytes / (1 << 30))
            if not host_bytes and self.execution_requested["kv_placement"] == "auto":
                object.__setattr__(config, "kv_placement", "gpu")
        layout = self._runtime_layout(config)
        total = budget // layout.granularity
        ps, steps, draft = config.page_size, config.speculative_num_steps or 0, self.dflash_layout
        window = (draft.request_window() if draft is not None and draft.window_layers
                  else self._pool_cls.runtime_request_window(config))  # units of one page

        def largest(fits, high):
            low = 0
            while low < high:
                mid = (low + high + 1) // 2
                low, high = (mid, high) if fits(mid) else (low, mid - 1)
            return low

        # One request alone, at its minimum legal progress (an AR step; SD rounds shrink to
        # what fits): its tokens and the next, the dummy page, the padding state and its own,
        # the reused checkpoint still locked while its new checkpoints are reserved, its record
        # row (rows are handed out from 0), the window sentinel and its window.
        checkpoints = 0
        if config.cache_type != "naive":
            policy = POLICIES[getattr(config, "prefix_cache_policy", "baseline")]
            checkpoints = 1 + policy.max_prefill_checkpoints
        asked = prior.get("requested_context_tokens", config.max_seq_len_override)
        model_max = prior.get("model_context_tokens", config.max_seq_len)
        required = model_max if asked is None else asked
        host_bytes = host_page_bytes = 0
        if layout.unit_bytes("writable"):
            # Pausing saves target/index, draft history/window and one recurrent snapshot.
            host_bytes = int(config.prefix_cache_host_gib * (1 << 30))
            host_page_bytes = self._pool_cls.page_bytes(config)
            if draft is not None:
                host_page_bytes += sum(banks * unit for banks, unit in draft.page_banks())

        # A smaller admission ceiling after capture does not move the padding row.
        width = _page_table_width(required, ps)
        fixed_requests = self.tables.dummy if self.tables is not None else 1

        def index_blocks(rows, capacity=0):
            return table_blocks(rows, max(rows, capacity, fixed_requests), width, layout.granularity)

        def context_blocks(length, capacity=1):
            pages = up(length + 1, ps)
            counts = dict(pages=pages + 1, windows=1 + min(pages, window),
                          states=2 + checkpoints, rows=1, scratch=max(fixed_requests, capacity) + 1,
                          writable=pages + 1)
            tables = index_blocks(1, capacity)
            host_need = (pages * host_page_bytes + min(pages, window) * layout.unit_bytes("windows")
                         + layout.unit_bytes("states"))
            if not resident and host_bytes > 0 and host_need <= host_bytes:
                counts["writable"] = 0
                return tables + layout.blocks(**counts) + layout.blocks_at("writable", (0, pages))
            return tables + layout.blocks(**counts)

        def alone(length):
            return context_blocks(length) <= total

        def check_context(context):
            if context < 1 or (not measure_context and context < required):
                suggestion = (f" or set --max-seq-len-override to at most {context}"
                              if context else "")
                raise ValueError(
                    f"configured context is {required} tokens; {mem_GB(budget)} of runtime "
                    f"with the configured KV placement and host budget holds one request of "
                    f"{context} tokens. Increase cache memory{suggestion}")

        context = largest(alone, required)
        check_context(context)
        # Sampling logits and probabilities (an SD round's verify rows). Request
        # indices consume shared blocks, not a second set of execution buffers.
        vocab = config.model_config.vocab_size
        row_bytes = 2 * 4 * (steps + 1) * vocab
        # A target's address table spans the pool ceiling even when some blocks belong to experts.
        address_pages = self._runtime_pages(config, budget if address_budget is None else address_budget)
        cache_metadata = self._pool_cls.runtime_metadata_bytes(config, address_pages)
        draft_pages = self._runtime_pages(config, budget) if draft else 0
        draft_execution = (lambda c: sum(draft.execution_bytes(
            draft_pages, c, width).values())) if draft else lambda c: 0
        # Each graph-captured batch row: fp32 logits and the attention backend's page-table row.
        executing = lambda c: ((c + 1) * row_bytes
                               + cache_metadata + draft_execution(c)
                               + _graph_rows(config, c) * (4 * vocab + 4 * width)
                               + self._expert_workspace_bytes(config, c, cache_size=cache_size))

        def fits(count):
            blocks = _request_blocks(layout, window, count, fixed_requests) + index_blocks(count)
            return blocks <= total and executing(count) <= execution

        resource = largest(fits, MAX_AUTO_RUNNING)
        requested = prior.get("requested_running_requests", config.max_running_req)
        effective = resource if requested is None else min(requested, resource)
        # A lone request and a distant padding row can span more blocks than two
        # adjacent rows. Their cost is not monotone in the padding row's position.
        # Size probes can grow the pool instead of giving up concurrency.
        if not measure_context:
            while effective > 1 and context_blocks(context, effective) > total:
                effective -= 1
        if effective < 1 and not prior and executing(1) > execution:
            # A larger runtime would leave even less of this memory.
            raise ValueError(
                f"{mem_GB(max(execution, 0))} of GPU memory beside the weights, the expert cache "
                f"and the {mem_GB(budget)} runtime cannot hold one request's execution buffers "
                f"({mem_GB(executing(1))}); free GPU memory, e.g. with a smaller --moe-cache-size")
        if effective < prior.get("max_running_requests", 1):
            raise ValueError(
                f"{mem_GB(budget)} of runtime holds {resource} requests at their minimum; "
                f"{prior.get('max_running_requests', 1)} are required"
                + (" (the concurrency the server started with is kept; start it with a lower "
                   "--max-running-requests to allow a smaller runtime)"
                   if "max_running_requests" in prior else ""))
        effective = prior.get("max_running_requests", effective)
        # Scratch for every table row stays mapped even when only one request runs.
        fixed_requests = max(fixed_requests, effective)
        if measure_context:
            context = largest(alone, context)
            check_context(context)

        def holds(length):  # requests of ``length`` tokens held at once, whole history on the GPU
            pages = up(length + 1, ps)
            return largest(lambda c: layout.blocks(
                pages=c * pages + 1, windows=1 + c * min(pages, window),
                states=c * (1 + checkpoints) + 1, rows=c, scratch=fixed_requests + 1,
                writable=c * pages + 1) + index_blocks(c) <= total, MAX_AUTO_RUNNING)

        # A context below 8K reports itself, so that wide admission (_wide_rows) can count it.
        typical = ({str(n): holds(n) for n in (8192, 32768, 131072) if n <= context}
                   or {str(context): holds(context)})
        return dict(context_tokens=context, max_running_requests=effective,
                    running_requests_at_context=typical,
                    requested_running_requests=requested, resource_running_requests=resource,
                    requested_context_tokens=asked, model_context_tokens=model_max,
                    context_floor_bytes=context_blocks(context) * layout.granularity,
                    execution_bytes=executing(effective),
                    default_running_requests=prior.get("default_running_requests", effective))

    def _bind_tables(self) -> None:
        self.tables.bind(self.runtime)
        self.ctx.page_table = self.page_table = self.tables.page_table
        self.ctx.token_pool = self.tables.token_pool
        self.kv_cache.attach_page_table(self.page_table)

    def _compose_page_units(self) -> None:
        """Pages map the target's and the drafter's full-history banks together."""
        from bigrabbit.kvcache.runtime_pool import Units

        draft = self.dflash.context.page_banks if self.dflash is not None else []
        self.page_units = Units(self.kv_cache.banks + draft)
        self.page_units.pin([0])  # the dummy page, and every layer view's base
        residency = getattr(self.kv_cache, "residency", None)
        if residency is not None:
            residency.initialize_dummy()

    def _map_capture_scratch(self, config: EngineConfig, mapped: bool) -> None:
        """Only single-token pages use slots beyond the pinned dummy page in capture."""
        from .speculative_graph import MAX_BATCH

        steps = config.speculative_num_steps or 0
        if self.page_units is None or not steps or not config.speculative_graphs or config.page_size > 1:
            return
        rows = min(_graph_rows(config, config.max_running_req), MAX_BATCH)
        scratch = range(min(rows * (steps + 1), self.num_pages))
        if mapped:
            if not self.page_units.acquire(scratch):
                raise RuntimeError("shared runtime cannot map graph capture scratch blocks")
        else:
            self.page_units.release(scratch)

    def _fit_runtime_rebuild(self, config: EngineConfig, gib: float, expert_bytes: int,
                             cache_size: int):
        """A new runtime total must fit beside the weights and target experts, and still hold
        the configured context and running requests; checked before anything is freed."""
        budget = int(gib * (1 << 30))
        available = self._runtime_available(config, expert_bytes)
        if budget <= 0:
            raise CacheRebuildRejected(f"runtime_cache_gib must be > 0, got {gib}")
        if budget > available:
            raise CacheRebuildRejected(
                f"runtime_cache_gib {gib} needs {mem_GB(budget)}; {mem_GB(available)} is left "
                "beside the weights and experts; old cache kept, still serving")
        try:
            return budget, self._runtime_limits(config, budget, available - budget,
                                                self.runtime_limits, cache_size=cache_size)
        except ValueError as error:
            raise CacheRebuildRejected(f"{error}; old cache kept, still serving") from error

    def _runtime_available(self, config: EngineConfig, expert_bytes: int) -> int:
        """Bytes left for the runtime and execution beside the weights, experts and graphs."""
        from bigrabbit.engine.cache_budget import net_cache_budget_bytes

        return net_cache_budget_bytes(
            config.memory_ratio, self._baseline_free, self._weights_bytes,
            transfer_device_bytes(config) + self.expert_shared_bytes
            + self._graph_fixed_bytes) - expert_bytes

    def _withhold_graph_slack(self, config: EngineConfig) -> None:
        """Keep graph-private slack out of the execution allowance eager work can use."""
        if _elastic_experts(config):
            return  # The common pool grows only after graph/private execution memory is measured.
        blocks = self.runtime
        count = div_ceil(self._graph_slack_bytes, blocks.granularity)
        if not count:
            return
        asked = blocks.total_bytes
        size, per_expert = self._target_moe_and_expert_bytes(None)
        if self._runtime_auto and self.moe_offload_cache is not None:
            # A fixed expert cache can leave execution room beyond its buffers. Price the
            # graphs there before taking blocks from the minimum one-context runtime.
            execution = self._runtime_available(config, size * per_expert) - asked
            try:
                self._runtime_limits(config, asked, execution, self.runtime_limits,
                                     cache_size=size)
            except ValueError:
                pass
            else:
                self._runtime_execution = execution
                return
        self._shrink_runtime(config, count, "stays in the CUDA graph pools, which only graph "
                             "replays reuse")
        blocks.graph_slack_bytes = asked - blocks.total_bytes

    def _request_budget(self, budget: int) -> int:
        """Exclude the experts' non-reclaimable slots from the common budget."""
        return budget - self.moe_offload_cache.owned_bytes if _elastic_experts(self.config) else budget

    def _shrink_runtime(self, config: EngineConfig, count: int, held: str) -> None:
        """Give ``count`` free runtime blocks back to the device for what ``held`` names and
        re-derive the runtime's limits. Never above the startup concurrency: the page table,
        the dummy row, scratch rows and graphs were all sized for it."""
        blocks, started = self.runtime, self.runtime_limits
        asked = blocks.total_bytes
        budget = asked - count * blocks.granularity
        size, _ = self._target_moe_and_expert_bytes(None)
        prior = {k: v for k, v in started.items() if k != "max_running_requests"}
        prior["requested_running_requests"] = started["max_running_requests"]
        try:
            limits = self._runtime_limits(config, self._request_budget(budget), self._runtime_execution, prior,
                                          cache_size=size or None, address_budget=blocks.capacity_bytes)
        except ValueError as error:
            raise ValueError(f"{error}: of the {mem_GB(asked)} asked, "
                             f"{mem_GB(asked - budget)} {held}") from error
        limits["requested_running_requests"] = started["requested_running_requests"]
        blocks.release_free(count)
        blocks.limits = self.runtime_limits = limits
        object.__setattr__(config, "runtime_cache_gib", budget / (1 << 30))  # what rebuilds check
        object.__setattr__(config, "max_running_req", limits["max_running_requests"])
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        self.max_seq_len = min(self.max_seq_len, limits["context_tokens"])
        logger.info_rank0(f"Shared runtime holds {mem_GB(budget)} of the {mem_GB(asked)} asked: "
                          f"{mem_GB(asked - budget)} {held}: {limits}")

    def _replace_runtime(self, config: EngineConfig, budget: int, limits: dict) -> None:
        """Swap the physical blocks under idle pools, which re-create their views on them."""
        from bigrabbit.kvcache.runtime_pool import PhysicalBlocks

        self.runtime = PhysicalBlocks(budget, self.device, self.stream)
        self.runtime.limits = self.runtime_limits = limits
        object.__setattr__(config, "runtime_cache_gib", budget / (1 << 30))
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        self.num_pages = self._runtime_pages(config, self.runtime.total_bytes)
        if self.kv_cache.needs_rebind_on_rebuild:
            self.model.mark_for_rebind()
        self.kv_cache.rebuild(self.num_pages + 1, runtime=self.runtime)
        if self.linear_state_pool is not None:
            self.linear_state_pool.rebuild(self._runtime_state_slots(config), runtime=self.runtime)

    def _runtime_state_slots(self, config: EngineConfig) -> int:
        """State slots the runtime could hold, plus the padding sink."""
        return self.runtime.capacity_bytes // self._runtime_layout(config).unit_bytes("states") + 1

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = _forward_token_bound(config) * config.model_config.hidden_size * self.dtype.itemsize
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        model_state = self.model.state_dict()
        if config.use_dummy_weight:
            return _make_dummy_weight_state_dict(
                model_state, device=self.device, host_weights=self._host_weight_names)
        if config.stream_layers:
            self.dense_stream = self.model.setup_dense_stream(config.stream_layers, self.device)
        # _materialize casts each loaded tensor to its model-param dtype (model_state), so
        # models declaring per-tensor dtypes (e.g. DSV4's mixed fp8/fp32/bf16) are preserved;
        # offload models exclude experts (served from the offload cache, not dense weights).
        # Streamed layers are staged in host memory, so the reader stays on the CPU.
        return _materialize_loaded_weight_state_dict(
            model_state,
            load_weight(
                config.model_path,
                self.device if self.dense_stream is None else torch.device("cpu"),
                include_moe_experts=not is_offload_moe_backend(config.moe_backend)
                and not has_expert_weight_override(config.model_config.expert_quant),
                dense_precision=config.model_config.dense_precision,
                model_config=config.model_config,
            ),
            device=self.device,
            host_weights=self._host_weight_names,
            stream=self.dense_stream,
        )

    def _gather_expert_geometry(self) -> dict | None:
        """``geometry.experts`` for /v1/cache/status: the bound format and each TP rank's
        actual expert storage. Collective over the TP CPU group -- every rank calls it."""
        from bigrabbit.layers import MoELayer

        cache = self.moe_offload_cache
        layers = (list(iter_offload_moe_layers(self.model)) if cache is not None
                  else list(iter_moe_layers(self.model, MoELayer)))
        if not layers or layers[0].expert_method is None:
            return None
        method = layers[0].expert_method

        def nbytes(tensors) -> int:
            storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                        for t in tensors}
            return sum(storages.values())

        if cache is not None:
            fmt = cache.quant_format
            host = nbytes(t for per_layer in cache.bank_sources.values() for t in per_layer)
            device = cache.resident_bytes
            shared_host, shared_device = nbytes(cache.host_shared.values()), nbytes(cache.shared.values())
        else:
            fmt = layers[0].weight_format
            host = self._resident_expert_host_bytes
            device = nbytes(
                t for layer in layers
                for t in [*(layer.expert_banks or {}).values(),
                          *(v for v in vars(layer).values() if isinstance(v, torch.Tensor))]
            )
            shared = layers[0].expert_shared
            shared_host, shared_device = 0, nbytes(shared.values())
        if self.cpu_moe_executor is not None:
            shared_host += self.cpu_moe_executor.host_shared_bytes
        rank = {
            "rank": self.config.tp_info.rank,
            "device": str(self.device),
            "compute_backend": self.config.moe_backend,
            "kernel_backend": [*method.kernel_backends, *(["cpu"] if self.cpu_moe_executor else [])],
            "storage_mode": "slot_cache" if cache is not None else "resident",
            "expert_host_bytes": host,
            "expert_device_bytes": device,
            "shared_host_bytes": shared_host,
            "shared_device_bytes": shared_device,
            # The decode stream's reserved scratch; prefill tiles allocate theirs per call.
            "workspace_device_bytes": self.expert_workspace_bytes,
            # Startup/rebuild kernel measurement snapshot, not per-token telemetry.
            "kernel_preparation": self.expert_prepare_report,
        }
        ranks = [None] * self.config.tp_info.size
        torch.distributed.all_gather_object(ranks, rank, group=self.tp_cpu_group)
        parameters = dict(method.format_parameters)
        if cache is not None:
            parameters["pools"] = cache.pool_report()
        return {"format": fmt, "format_parameters": parameters, "ranks": ranks}

    def _bind_experts(self, config: EngineConfig, layers: list, quant_format: str,
                      format_state) -> ExpertMethod:
        """Bind every MoE layer's expert method from the loaded format."""
        sample = layers[0]
        self.expert_method = bind_expert_method(
            expert_math(sample),
            ExpertLayout(quant_format, sample.hidden_size, sample.intermediate_size,
                         sample.num_experts),
            format_state,
            device=self.device,
            backend=config.moe_backend,
        )
        if config.speculative_graphs and not self.expert_method.speculative_graphs:
            raise ValueError(f"{quant_format} expert method does not support SD CUDA Graph")
        self._expert_top_k = sample.top_k
        for layer in layers:
            layer.expert_method = (self.expert_method if self.expert_method.for_layer is None
                                   else self.expert_method.for_layer(layer.layer_id))
        return self.expert_method

    def _expert_budget_estimate(self, config: EngineConfig):
        """``slot_bytes -> bytes``: what the slot cache will roughly get, known before the banks
        load (an explicit size, or what the auto plan has left after the weights)."""
        from bigrabbit.engine.cache_budget import net_cache_budget_bytes

        if not config.moe_cache_auto:
            return lambda slot_bytes: config.moe_cache_size * slot_bytes
        budget = net_cache_budget_bytes(config.memory_ratio, self._baseline_free, self._weights_bytes, 0)
        return lambda slot_bytes: budget

    def _expert_workspace_spec(self, config: EngineConfig, running: int,
                               *, cache_size: int | None = None) -> dict:
        """Expert scratch for the decode stream: decode, SD drafting and verification run one
        graph (or eager step) at a time, so one scratch sized for the largest padded batch
        serves them all. Prefill tiles allocate their own, inside the measured prefill peak."""
        method = getattr(self, "expert_method", None)
        if method is None:
            return {}
        rows = max(running, _graph_rows(config, running), 1) * ((config.speculative_num_steps or 0) + 1)
        bank_rows = config.model_config.num_experts
        if is_offload_moe_backend(config.moe_backend):
            bank_rows = max(bank_rows, config.moe_cache_size if cache_size is None else cache_size)
        return method.workspace_spec(rows, self._expert_top_k, bank_rows=bank_rows)

    def _expert_workspace_bytes(self, config: EngineConfig, running: int,
                                *, cache_size: int | None = None) -> int:
        spec = self._expert_workspace_spec(config, running, cache_size=cache_size)
        return sum(math.prod(shape) * dtype.itemsize for shape, dtype in spec.values())

    def _alloc_expert_workspace(self, config: EngineConfig) -> None:
        """Reserve the decode stream's expert scratch once the concurrency is settled."""
        from bigrabbit.layers import MoELayer

        spec = self._expert_workspace_spec(config, config.max_running_req)
        if not spec:
            return
        workspace = {name: torch.empty(shape, dtype=dtype, device=self.device)
                     for name, (shape, dtype) in spec.items()}
        self.expert_workspace_bytes = self._expert_workspace_bytes(config, config.max_running_req)
        layers = (iter_offload_moe_layers(self.model) if self.moe_offload_cache is not None
                  else iter_moe_layers(self.model, MoELayer))
        for layer in layers:
            layer.expert_workspace = workspace
        if self.expert_method.prepare is not None:
            self._prepare_expert_method(config, workspace)

    def _prepare_expert_method(self, config: EngineConfig, workspace: dict) -> None:
        """Let the expert format measure its kernels on loaded experts and this workspace
        before graph capture. Release temporary memory before sizing the cache."""
        from bigrabbit.layers import MoELayer

        started = time.monotonic()
        cache = self.moe_offload_cache
        if cache is None:
            layer = next(iter_moe_layers(self.model, MoELayer))
            banks, shared = layer._resident_banks(), layer.expert_shared
            valid = torch.arange(layer.num_experts, device=self.device)
            views = [(banks, valid, 1)]
        else:
            layer = next((layer for layer in iter_offload_moe_layers(self.model)
                          if not cache.is_cpu_layer(layer.layer_id)), None)
            if layer is None:
                return
            # The cache owner loads a bounded sample through its ordinary decode admission.
            valid = torch.arange(min(cache.num_experts, cache.cache_size),
                                 dtype=torch.int32, device=self.device).view(1, -1)
            cache.ensure_experts(layer.layer_id, valid)
            cache.copy_missing()
            valid = valid.view(-1)
            banks = dict(zip(cache.bank_schema, cache.bank_views(layer.layer_id)))
            shared = cache.shared
            # Grouped and short prefill chunks read the slot cache; longer chunks stream a whole
            # layer into an [experts, ...] view of the same rows.
            views = [(banks, valid, 1)]
            if not cache.prefill_group_size:
                views.append((dict(zip(cache.bank_schema,
                                       cache.bank_views(layer.layer_id, cache.num_experts))),
                              valid[valid < cache.num_experts],
                              math.ceil(layer.short_prefill_rows())))
        bs_list, steps = self._decode_graph_shape(config)
        capacity = workspace["route_output"].shape[0] // self._expert_top_k
        rows = sorted({bs * n for bs in bs_list for n in {1, steps} if bs * n <= capacity})
        # Eager decode and shorter speculative rounds are reachable outside captured buckets.
        running = config.max_running_req or max(bs_list, default=1)
        rows = sorted(set(rows).union(
            batch * width for batch in range(1, running + 1) for width in range(1, steps + 1)
            if batch * width <= capacity))
        prefill_rows = max(config.max_extend_tokens, config.image_prefill_bound)
        ends = [low - 1 for _, _, low in views[1:]] + [prefill_rows]
        prefill = [dict(banks=b, valid_bank_rows=v, min_rows=low, max_rows=high)
                   for (b, v, low), high in zip(views, ends) if low <= high]
        self.expert_prepare_report = self.expert_method.prepare(
            banks=banks, shared=shared, valid_bank_rows=valid, row_counts=rows,
            prefill=prefill,
            top_k=self._expert_top_k, workspace=workspace,
            # Bounded by the configured graph/activation reserve: part of it may stay with
            # the decode graphs as candidates' per-call storage past the workspace.
            temporary_bytes=max(0, min(torch.cuda.mem_get_info(self.device)[0] - (1 << 30),
                                       int((1 - config.memory_ratio) * self._baseline_free))),
            deadline=started + _EXPERT_PREPARE_SECONDS)
        if cache is not None:
            cache.reset()
            cache.reset_stats()
        if "summary" in self.expert_prepare_report:
            logger.info(self.expert_prepare_report["summary"])

    def _init_resident_expert_banks(self, config: EngineConfig) -> None:
        """Hold format-loaded experts (NoWAG) whole on the GPU: each layer reads its own
        banks; logical expert ids are the bank rows. Host copies are released per layer."""
        from bigrabbit.layers import MoELayer

        layers = list(iter_moe_layers(self.model, MoELayer))
        uploaded: list[dict[str, torch.Tensor]] = [{} for _ in layers]

        def upload(layer_id: int, banks: dict) -> None:
            for name, bank in banks.items():
                uploaded[layer_id][name] = bank.tensor.to(self.device)
                bank.release()

        banks = load_expert_banks(config.model_path, config.model_config, device=self.device,
                                  dtype=self.dtype, layer_sink=upload)
        method = self._bind_experts(config, layers, banks.quant_format, banks.format_state)
        shared = {name: t.to(self.device) for name, t in banks.shared.items()}
        # Only the model-supplied banks (expert biases) keep a pinned host copy.
        self._resident_expert_host_bytes = sum(
            t.numel() * t.element_size()
            for name, per_layer in banks.sources.items()
            if name not in uploaded[0]
            for t in per_layer
        )
        for layer_id, layer in enumerate(layers):
            # Banks the model supplies itself (expert biases) arrive whole, not streamed.
            for name, per_layer in banks.sources.items():
                if name not in uploaded[layer_id]:
                    uploaded[layer_id][name] = per_layer[layer_id].to(self.device)
            layer.expert_banks = uploaded[layer_id]
            layer.expert_shared = shared
            layer.expert_method = method

    def _init_offload_moe_cache(self, config: EngineConfig) -> OffloadMoeCache:
        # A model may fully own cache construction via make_offload_moe_cache.
        # Otherwise load_expert_banks gives the model module a setup hook first, then
        # falls back to per-quant providers, and the engine wires the banks into cache.
        cache_factory = getattr(self.model, "make_offload_moe_cache", None)
        if cache_factory is not None and config.moe_cache_auto:
            raise ValueError(
                "--moe-cache-auto is not supported for models with a custom "
                "make_offload_moe_cache; pass --moe-cache-size explicitly."
            )
        # decode_target picks the bank layout + the per-decode mechanism:
        #   "hybrid" -> GPU-cache + CPU-overflow co-compute, every layer (--moe-backend hybrid);
        #   "cpu"    -> CPU executor for the cpu_layer_ids set (all layers under --moe-backend
        #               cpu, the --moe-cpu-layers subset under offload);
        #   "gpu"    -> plain GPU offload.
        # cpu/hybrid both read experts on the CPU, so banks load in the native (CPU-readable)
        # layout; the GPU slot-cache GEMM reads those same native rows. decode_target also
        # gates the CPU executor build below.
        cpu_layer_ids = _resolve_cpu_layers(config, config.model_config.num_moe_layers)
        if config.moe_backend == "hybrid":
            decode_target = "hybrid"
        elif cpu_layer_ids:
            decode_target = "cpu"
        else:
            decode_target = "gpu"
        if cache_factory is None:
            # Fast path: a BRW checkpoint loads its repacked banks directly.
            # Slow path: load_expert_banks auto-picks parallel vs serial baseline by
            # expert-tensor granularity. Both pin-after-fill.
            # --expert-load: serial/parallel force the read; auto (None) lets load_expert_banks
            # pick (parallel for scattered experts, with a low-RAM fallback to serial).
            expert_parallel = {"serial": False, "parallel": True}.get(config.expert_load, None)
            banks = load_expert_banks(
                config.model_path,
                config.model_config,
                device=self.device,
                dtype=self.dtype,
                dummy=config.use_dummy_weight,
                parallel=expert_parallel,
                decode_target=("cpu" if decode_target in ("cpu", "hybrid") else "gpu"),
                expert_budget=self._expert_budget_estimate(config),
                min_pool_slots=_pool_floor(config),
            )
            self._expert_cache_bytes = _expert_cache_price(config, banks)
            self._bind_experts(config, list(iter_offload_moe_layers(self.model)),
                               banks.quant_format, banks.format_state)
            self.expert_shared_bytes = sum(t.numel() * t.element_size()
                                           for t in banks.shared.values())
            cache_options = config.offload_cache_options
            capacity = config.model_config.num_moe_layers * config.model_config.num_experts
            if banks.quant_format == "nvfp4_marlin":
                capacity = min(capacity, MARLIN_MAX_CACHE_SIZE)
            if config.moe_cache_auto:
                from bigrabbit.engine.cache_budget import expert_cache_bytes, max_pages, net_cache_budget_bytes
                from bigrabbit.kvcache.runtime_pool import granularity

                room = net_cache_budget_bytes(config.memory_ratio, self._baseline_free,
                                               self._weights_bytes, self.expert_shared_bytes)
                size = min(capacity, max_pages(self._expert_cache_bytes,
                                               room + self._arena_headroom(config)))
                minimum = len(set(banks.pool_of_layer or [0])) * _pool_floor(config)
                if size < minimum:
                    raise ValueError(f"common cache holds {size} expert slots; "
                                     f"{minimum} are required for execution")
                # Reserve addresses now; only execution-minimum slots are pinned permanently.
                slots = max(minimum, OffloadMoeCache.startup_slots(
                    config.model_config.num_experts,
                    cache_options.get("prefill_group_size", 0), size))
                block_bytes = granularity(self.device)
                held = expert_cache_bytes(banks.sources, banks.pool_of_layer, _pool_floor(config),
                                          block_bytes)(slots)
                self._plan_shared_cache(config, size, held)
                object.__setattr__(config, "moe_cache_size", size)
                logger.info_rank0(f"Automatic expert cache reserves addresses for {size} slots")
            batching_policy = config.batching_policy
            if batching_policy == "wave" and (reason := layered_cache_shortfall(config)):
                if (self.execution_requested["batching_policy"] != "auto"
                        or (config.speculative_num_steps and config.speculative_phase != "outwave")):
                    raise ValueError(reason)
                # Only now is the auto-sized cache known; auto batching keeps serving.
                batching_policy = "legacy"
                object.__setattr__(config, "batching_policy", batching_policy)
                cache_options = config.offload_cache_options
                self.execution_fallbacks.append(
                    dict(feature="batching", reason="layered_unsupported", detail=reason))
                logger.info_rank0(f"Not using batching: {reason}")
            _require_offload_cache_size(config.moe_cache_size, config.model_config.num_experts)
            if not config.moe_cache_auto:
                self._resolve_runtime(config, self._expert_cache_bytes(config.moe_cache_size))
            if batching_policy == "wave" and (
                not config.moe_prefill_overlap
                or config.moe_cache_size < config.model_config.num_experts
            ):
                raise ValueError(
                    f"{config.batching_policy} batching needs room for one complete "
                    "resident expert layer "
                    "after --moe-cache-auto is resolved"
                )
            cache = OffloadMoeCache(
                num_layers=config.model_config.num_moe_layers,
                moe_layer_ids=config.model_config.moe_layer_ids,
                model_layers=config.model_config.num_layers,
                num_experts=config.model_config.num_experts,
                cache_size=config.moe_cache_size,
                device=self.device,
                cache_policy=config.moe_cache_policy,
                prefill_overlap=config.moe_prefill_overlap,
                **cache_options,
                prefill_hit_d2d=config.moe_prefill_hit_d2d,
                quant_format=banks.quant_format,
                decode_target=decode_target,
                hybrid_max_fetch=config.moe_hybrid_max_fetch,
                pool_of_layer=banks.pool_of_layer,
            )
            if _elastic_experts(config):
                self._init_runtime(config, int(config.runtime_cache_gib * (1 << 30)))
                cache.set_bank_sources(
                    banks.sources, layer_residency=banks.layer_residency,
                    blocks=self.runtime, owned=slots)
            else:
                cache.set_bank_sources(banks.sources, layer_residency=banks.layer_residency)
            if banks.pool_of_layer is not None:
                ranges = ", ".join(
                    f"pool {p}: {n} layers, slots {o}-{o + size - 1}" for p, (n, o, size)
                    in enumerate(zip(cache._pool_layers, cache.pool_offsets, cache.pool_sizes)))
                logger.info_rank0(f"Expert slot cache: {cache.num_pools} pool(s); {ranges}")
            cache.set_alphas(banks.gate_up_alpha, banks.down_alpha)
            cache.set_shared(banks.shared)
            if config.batching_policy == "wave":
                logger.info_rank0(
                    "Resident wave expert cache: "
                    f"requested_group_size={config.prefill_layer_group_size}, "
                    f"effective_group_size={cache.effective_prefill_group_size}, "
                    f"shared_expert_slots={cache.cache_size}"
                )
        else:
            cache = cache_factory(config, self.device)
            self._bind_experts(config, list(iter_offload_moe_layers(self.model)),
                               cache.quant_format, None)
            cache.decode_target = decode_target
            cache.hybrid_max_fetch = config.moe_hybrid_max_fetch
        cache.cpu_layer_ids = cpu_layer_ids
        # attach_offload_moe_cache walks for OffloadMoELayers, or defers to a model's
        # _iter_offload_moe_layers() hook when its MoE blocks are bespoke nn.Modules (DSV4).
        layers = attach_offload_moe_cache(self.model, cache)
        assert len(layers) == config.model_config.num_moe_layers
        if cache.decode_target in ("cpu", "hybrid"):
            self._init_cpu_moe_executor(config, cache, layers)
        if decode_target == "hybrid":
            cache.hybrid_prefill_cpu = config.moe_hybrid_prefill_cpu
            self._resolve_hybrid_fetch(config, cache)
        if config.expert_prices:
            self.expert_prices = self._expert_prices(config, cache)
        self.ctx.moe_offload_cache = cache
        self.moe_offload_cache = cache
        return cache

    def _settle_hybrid(self, config: EngineConfig, auto: bool) -> None:
        """Keep the --moe-backend auto hybrid candidate only where the `br bench bw` profile
        at the serving TP size recommends it on every rank; offload otherwise.

        Without a usable profile on some rank, every rank measures now, together, and saves
        the profile for the next start; a failed measurement means offload. An explicit
        hybrid stays hybrid: it only needs the profile's fetch costs (_resolve_hybrid_fetch);
        an offload server measures only for its expert prices (_expert_prices).
        """
        from bigrabbit.moe.bench_profile import MIN_HYBRID_GAIN, load_backend_recommendation
        from bigrabbit.moe.expert_banks import cpu_expert_format

        tp, rank = config.tp_info.size, config.tp_info.rank

        def any_rank(flag: bool) -> bool:
            value = torch.tensor([int(flag)])
            if tp > 1:
                torch.distributed.all_reduce(
                    value, op=torch.distributed.ReduceOp.MAX, group=self.tp_cpu_group)
            return bool(value.item())

        fmt = cpu_expert_format(config.model_path, config.model_config)
        gpu_name, gpu_uuid = _profile_gpu(self.device.index)
        pick = load_backend_recommendation(
            fmt, gpu_name=gpu_name, gpu_uuid=gpu_uuid, peers=self.tp_gpus, cpu_pool=self.cpu_pool)
        if any_rank(pick is None):
            from bigrabbit.moe.benchbw import calibrate

            start = time.perf_counter()
            torch_threads = torch.get_num_threads()  # each bench executor clamps it
            try:
                m = calibrate(fmt, self.device.index, rank, self.tp_gpus or [gpu_uuid],
                              self.tp_cpu_group, self.cpu_pool["cpus"], config.moe_cpu_threads)
                pick = m["recommended"]
                logger.info(
                    f"TP rank {rank}: measured {fmt!r} experts at TP {tp} in "
                    f"{time.perf_counter() - start:.1f} s: PCIe gather {m['pcie_alone_gbs']} "
                    f"GB/s alone, {m['pcie_overlap_gbs']} + CPU MoE {m['cpu_overlap_gbs']} "
                    f"GB/s at once -> hybrid predicted {m['gain']:.2f}x offload "
                    f"(needs {MIN_HYBRID_GAIN}x) -> {pick}; saved {m['out_path']}"
                )
            except Exception as e:  # a failed measurement only costs the hybrid upgrade
                pick = "offload"
                logger.warning(
                    f"TP rank {rank}: measuring {fmt!r} experts for --moe-backend "
                    f"{'auto' if auto else 'hybrid'} failed after "
                    f"{time.perf_counter() - start:.1f} s ({e}){'; using offload' if auto else ''}"
                )
            finally:
                torch.set_num_threads(torch_threads)
        if not auto:
            return
        if any_rank(pick != "hybrid"):
            object.__setattr__(config, "moe_backend", "offload")
            object.__setattr__(config.model_config, "moe_backend", "offload")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")

    def _bandwidths(self, config: EngineConfig) -> dict | None:
        """This server's `br bench bw` entry for its expert format (bench_profile.load_bandwidths)."""
        from bigrabbit.moe.bench_profile import load_bandwidths
        from bigrabbit.moe.expert_banks import cpu_expert_format

        gpu_name, gpu_uuid = _profile_gpu(self.device.index)
        return load_bandwidths(cpu_expert_format(config.model_path, config.model_config),
                               gpu_name=gpu_name, gpu_uuid=gpu_uuid, peers=self.tp_gpus,
                               cpu_pool=self.cpu_pool)

    def _bench_gpu_copy(self, config: EngineConfig) -> None:
        """Measure the GPU's copy bandwidth for a usable profile without it (before the pools
        exist) and add it to the profile; one that cannot be written keeps it for this run."""
        from bigrabbit.moe.bench_profile import serving_profile_path
        from bigrabbit.moe.benchbw import measure_gpu_copy_bw, save_gpu_copy_bw

        bandwidths = self._bandwidths(config)
        if bandwidths is None or bandwidths["gpu_copy_gbs"] is not None:
            return
        self.gpu_copy_gbs = round(measure_gpu_copy_bw(self.device), 1)
        path = serving_profile_path(_profile_gpu(self.device.index)[1], config.tp_info.size)
        try:
            save_gpu_copy_bw(path, self.gpu_copy_gbs)
        except OSError as e:
            logger.warning(f"GPU copy bandwidth {self.gpu_copy_gbs} GB/s not saved to {path}: {e}")

    def _expert_prices(self, config: EngineConfig, cache) -> tuple[float, float] | None:
        """What a decode step pays, in ms, per missed expert and per cached expert it reads (a
        read streams the slot from GPU memory); None without the bandwidths. Offload copies
        every miss over PCIe. Hybrid: auto (--moe-hybrid-max-fetch -1) splits a layer's misses
        where both lanes finish together, priced as one miss over both at once (1/pi =
        1/t_pcie + 1/t_cpu). A fixed cap F fetches min(misses, F) of a layer's misses over
        PCIe, no more than the slots it can replace this round, and the CPU computes the rest
        alongside. One price per miss cannot follow that split, so: F of at least min(experts
        a layer has, rows x top-k), which no layer's misses exceed, is priced as PCIe alone,
        and a lower F (0 included) as the CPU alone. Exact for F = 0 and for a cap no layer
        reaches when the replaceable slots suffice; otherwise the step's misses go over PCIe,
        the CPU or both, and the real price may be above or below the one used, depending on
        how the misses split and on the two bandwidths (the CPU can be the faster lane)."""
        bandwidths = self._bandwidths(config) or {}
        lanes = ("pcie_gather_gbs",)
        if cache.decode_target == "hybrid":
            widest = min(cache.num_experts,
                         config.max_running_req * config.model_config.num_experts_per_tok)
            if cache.hybrid_cost_report() is not None:
                lanes = ("pcie_gather_overlap_gbs", "cpu_moe_overlap_gbs")
            elif cache.hybrid_max_fetch < widest:
                lanes = ("cpu_moe_overlap_gbs",)
        gbs = [bandwidths.get(key) for key in lanes]
        gbs.append(bandwidths.get("gpu_copy_gbs") or self.gpu_copy_gbs)
        if not all(gbs):
            return None
        ms = cache.expert_row_bytes / 1e6  # bytes / (GB/s) -> ms
        return ms / sum(gbs[:-1]), ms / gbs[-1]

    def _resolve_hybrid_fetch(self, config: EngineConfig, cache) -> None:
        """Resolve --moe-hybrid-max-fetch -1 (auto) into the benched fetch costs.

        Price the loaded experts with contention measured by `br bench bw` at the
        serving TP size. TP ranks share mean costs so their expert caches stay in
        step. Without a usable profile on every rank, the fixed cap of 1 applies.
        """
        if config.moe_hybrid_max_fetch >= 0:
            return  # explicit fixed cap
        from bigrabbit.moe.bench_profile import load_hybrid_contention
        from bigrabbit.moe.expert_banks import cpu_expert_format

        gpu_name, gpu_uuid = _profile_gpu(self.device.index)
        tp = config.tp_info.size
        bench = load_hybrid_contention(
            cpu_expert_format(config.model_path, config.model_config),
            gpu_name=gpu_name, gpu_uuid=gpu_uuid, peers=self.tp_gpus,
            cpu_pool=self.cpu_pool,
        )
        if tp > 1:
            # Ranks route alike: one split keeps their expert caches, and so their per-layer
            # times, the same instead of one rank waiting for the other in every all-reduce.
            benches = [None] * tp
            torch.distributed.all_gather_object(benches, bench, group=self.tp_cpu_group)
            bench = None if None in benches else tuple(sum(b) / tp for b in zip(*benches))
        if bench is None:
            cache.hybrid_max_fetch = 1
            where = f" at TP {tp} (`br bench bw --gpu` with all {tp} GPUs)" if tp > 1 else ""
            logger.warning_rank0(
                "--moe-hybrid-max-fetch auto: no usable `br bench bw` profile for "
                f"{cache.quant_format!r} experts{where}; using a fixed fetch cap of 1"
            )
            return
        prices = torch.tensor(cache.measure_hybrid_us(), dtype=torch.float64)
        if tp > 1:
            torch.distributed.all_reduce(prices, group=self.tp_cpu_group)
            prices /= tp
        cache.price_hybrid(*bench, prices.tolist(), tp)
        costs = cache.hybrid_cost_report()["costs_us"]
        logger.info_rank0(
            f"--moe-hybrid-max-fetch auto: pooled measurements (µs) for "
            f"{cache.cpu_executor.num_threads} CPU workers, top-{cache.cpu_executor.top_k}. "
            f"Standalone PCIe/CPU per expert {costs['standalone_by_pool']}, "
            f"overlapped PCIe fixed/per expert and CPU fixed/per expert {costs['by_pool']}, "
            f"CPU per expert for 1–8 rows {costs['t_cpu_by_rows_by_pool']}"
        )

    def _init_cpu_moe_executor(self, config: EngineConfig, cache, layers) -> None:
        """Build the persistent CPU MoE executor (decode-time expert compute).

        Must run before CUDA graph capture: the worker pool has to be live for the
        eager warmup forward, and the pinned IO buffers / host-func task pointers
        must be stable for the captured nodes. Buffers/tasks themselves are
        allocated lazily on the first (eager) forward at each batch size.
        """
        from bigrabbit.moe.cpu_executor import CpuMoeExecutor
        from bigrabbit.moe.expert_format import expert_math

        sample = layers[0]
        required = ("top_k", "activation", "apply_router_weight_on_input")
        if not all(hasattr(sample, attr) for attr in required):
            raise NotImplementedError(
                "CPU MoE backend is not yet supported for this model architecture "
                f"(MoE layer {type(sample).__name__} is missing {required})."
            )
        # Decode batches never exceed max_running_req, but CUDA-graph padding can
        # round a batch up to the largest captured size; cover both. Verification
        # runs every draft position of each row.
        max_tokens = max(config.max_running_req, _graph_rows(config, config.max_running_req), 1)
        max_tokens *= config.speculative_num_steps + 1
        executor = CpuMoeExecutor(
            cache,
            top_k=sample.top_k,
            math=expert_math(sample),
            num_threads=config.moe_cpu_threads,
            max_tokens=max_tokens,
            device=self.device,
            expert_method=self.expert_method,
        )
        cache.set_cpu_executor(executor)
        self.cpu_moe_executor = executor

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = self._local_free = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        return min_free_memory, max_free_memory

    def _target_moe_and_expert_bytes(self, moe_cache_size: int | None) -> tuple[int, int]:
        """The target slot count and its bytes per slot, as the pools split that count."""
        cache = self.moe_offload_cache
        target_moe = moe_cache_size if moe_cache_size is not None else (cache.cache_size if cache else 0)
        if cache is None or not target_moe:
            return target_moe, 0
        return target_moe, div_ceil(cache.slots_bytes(target_moe), target_moe)

    @torch.inference_mode()
    def rebuild_runtime_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        runtime_cache_gib: float | None = None,
    ) -> None:
        """Resize an idle request pool or independent expert cache and recapture its graphs."""
        config = self.config
        if moe_cache_size is None and runtime_cache_gib is None:
            return
        cache = self.moe_offload_cache
        if cache is not None and cache.slot_units is not None:
            raise CacheRebuildRejected("automatic expert slots live on the shared runtime's "
                                       "blocks: neither they nor the runtime are resized by a "
                                       "rebuild (expert slots change by loans)")
        if moe_cache_size is not None:
            if self.moe_offload_cache is None:
                raise CacheRebuildRejected(
                    "moe_cache_size requested but this model has no MoE offload cache"
                )
            try:
                self.moe_offload_cache.validate_rebuild(moe_cache_size)
            except ValueError as e:
                raise CacheRebuildRejected(str(e)) from e
        target_moe, per_expert_bytes = self._target_moe_and_expert_bytes(moe_cache_size)
        gib = config.runtime_cache_gib if runtime_cache_gib is None else runtime_cache_gib

        def check_budget():
            return self._fit_runtime_rebuild(config, gib, target_moe * per_expert_bytes, target_moe)

        budget, limits = check_budget()
        torch.cuda.synchronize(self.device)
        # Preserve the CUDA-graph batch-size set resolved at startup. The auto heuristic keys
        # off free memory, which is far smaller now that the caches are resident (post-cache
        # free << startup pre-load free), so re-deriving it here would silently drop large
        # batch sizes after the first rebuild. Reusing the already-resolved list keeps the
        # captured decode coverage identical. Recheck the new graphs' measured cost below.
        prior_graph_bs = self.graph_runner.graph_bs_list
        prior_graph_limit = self.graph_runner.graph_bs_limit
        prior_graph_cost = (self._graph_fixed_bytes, self._graph_device_bytes)
        # Point of no return for the worker's rollback logic: from here the live graphs and
        # pools start being freed. A failure BEFORE this flag flips leaves the engine serving
        # untouched (no rollback needed); after it, only a rebuild restores service.
        self.rebuild_teardown_started = True
        prior_replays = self.graph_runner.replay_counts
        prior_eager = self.graph_runner.eager_counts
        self._destroy_graphs()
        if runtime_cache_gib is not None:
            # A smaller runtime may fund larger expert banks and scratch below.
            self.page_units = None
            self.runtime.close()
        if moe_cache_size is not None:
            self._resize_expert_cache(config, moe_cache_size)
        if runtime_cache_gib is not None:
            self._replace_runtime(config, budget, limits)
            self._bind_tables()
            self.page_table[self.dummy_req.table_idx].fill_(self.dummy_location)
            if self.dflash is not None:
                self.dflash.rebuild()
            self._compose_page_units()
        # Re-capture against the new tensors after freed memory returns to the device.
        gc.collect()
        free_min = self._sync_get_memory()[0]
        try:
            self._capture_graphs(config, free_min, prior_graph_bs, prior_graph_limit)
            self.graph_runner.replay_counts = prior_replays
            self.graph_runner.eager_counts = prior_eager
            try:
                _, limits = check_budget()
            except CacheRebuildRejected as error:
                # Teardown already happened: the scheduler must restore the old geometry.
                raise RuntimeError(str(error)) from error
            self.runtime.limits = self.runtime_limits = limits
            self._fit_prefill_tile(config)
            self.expert_geometry = self._gather_expert_geometry()
        except Exception:
            # A larger failed plan must not price the previously serving geometry out of
            # its own rollback. The worker owns that rollback (TP=1 only).
            self._graph_fixed_bytes, self._graph_device_bytes = prior_graph_cost
            raise

    def compute_logits(self, batch: Batch) -> torch.Tensor:
        assert torch.cuda.current_stream() == self.stream
        self._observe_replay(batch)
        batch.graph_replayed = self.graph_runner.can_use_cuda_graph(batch)
        with self.ctx.forward_batch(batch):
            if batch.graph_replayed:
                logits = self.graph_runner.replay(batch)
            else:
                if batch.draft_experts is not None or batch.is_speculative_verify:
                    self.graph_runner.eager_counts[
                        "verify" if batch.is_speculative_verify else "draft"] += 1
                with self.prefill_scope(batch) if batch.has_prefill else contextlib.nullcontext():
                    self.embed_images(batch)
                    logits = forward_model(self.model)
                    batch.mm_embeds = None
        if self.cpu_moe_executor is not None:
            # One pinned read: surfaces a fired flag-handshake watchdog (dead coordinator
            # -> stale expert outputs) as a loud error instead of silent corruption.
            self.cpu_moe_executor.raise_if_unhealthy()
        return logits

    def prefill_bytes(self, rows: int, wave: Geometry | None = None, *, verify: bool = False) -> int:
        """Price one physical forward and the admitted rows kept between layer groups."""
        base, _ = self._wave_peak
        slope = self._segment_per_row
        if wave is None:
            # Unlike a prompt probe, eager verification projects every candidate row.
            retained = self.sampling_bytes(rows) if verify else 0
        else:
            # WaveLoan stores overflow tiles separately.
            local = min(rows, wave.wave_tokens)
            retained = (local + wave.decode_rows) * self._prefill_retained_bytes(self.config)
            retained += wave.sampling_bytes
            rows = min(local, wave.tile_tokens) + wave.decode_rows
            if wave.decode_rows:
                # A merged group can need a new whole segment while the previous
                # tile's buffers are still live, even for just one extra decode row.
                slope += self._largest_segment_per_row
        return _arena_need(math.ceil(base + rows * slope) + self._prefill_history_bytes + retained)

    @contextlib.contextmanager
    def prefill_scope(self, batch: Batch | None):
        """Run eager activations of a batch (None: a whole wave) on the prefill arena,
        claiming the expert slots they need first; the claim stays until return_prefill."""
        arena = self.prefill_arena
        if arena is None:
            yield
            return
        need = arena.size
        if batch is not None and not arena.borrowed:
            need = arena.live + self.prefill_bytes(batch.input_ids.numel(), verify=batch.is_speculative_verify)
        if need > arena.claimed:
            arena.claimed = self.moe_offload_cache.claim_prefill(need)
        with arena.route():
            yield

    def return_prefill(self) -> None:
        """Give the claimed slots back to the experts once nothing allocated on them lives,
        on every TP rank alike (resident groups are planned from the slots left)."""
        arena = self.prefill_arena
        if arena is None:
            return
        if not arena.claimed:
            if arena.borrowed:  # the planned wave was cancelled before it opened
                arena.release()
            return
        live = torch.tensor([arena.release()])
        if self.config.tp_info.size > 1:
            torch.distributed.all_reduce(live, op=torch.distributed.ReduceOp.MAX,
                                         group=self.tp_cpu_group)
        if live.item():
            return
        with torch.cuda.stream(self.stream):
            self.moe_offload_cache.return_prefill()
        arena.claimed = 0

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        logits = self.compute_logits(batch)
        if self.mtp is not None and batch.is_decode_only:
            self.mtp.history_rows += batch.size
        for req in batch.reqs:
            req.complete_one()

        batch_logits = logits[: batch.size]
        next_tokens_gpu = self.sampler.sample(batch_logits, args).to(torch.int32)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(self.stream)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def prepare_execution_metadata(
        self,
        batch: Batch,
        input_mapping,
        *,
        linear_cache_is_hybrid: bool,
        layered_prefill: bool = False,
    ) -> None:
        """Let execution backends own metadata after Scheduler allocates rows."""
        if self.linear_state_pool is not None:
            if batch.is_decode_only:
                pool = self.linear_state_pool
                slots = [
                    req.linear_slot_idx if req.linear_slot_idx is not None
                    else pool.padding_slot if linear_cache_is_hybrid else req.table_idx
                    for req in batch.padded_reqs
                ]
                batch.linear_table_idx = torch.tensor(
                    slots, dtype=torch.int32, device="cpu", pin_memory=True,
                ).to(self.device, non_blocking=True)
            if batch.fla_metadata is None:
                from bigrabbit.attention.linear import build_fla_metadata

                batch.fla_metadata = build_fla_metadata(batch, self.device)
        if batch.has_decode:
            decode_rows = (
                len(batch.padded_reqs)
                if batch.is_decode_only
                else batch.decode_size
            )
            batch.active_table_idx = input_mapping[0][:decode_rows].view(-1)
        if layered_prefill:
            if batch.has_decode:
                raise ValueError(
                    "layered prefill metadata requires a prefill-only batch"
                )
            self.attn_backend.prepare_layered_prefill_metadata(batch)
        else:
            self.attn_backend.prepare_metadata(batch)

    def capture_stable_decode_state(self, batch: Batch) -> object | None:
        adapter = self._layered_execution_adapter
        if adapter is not None:
            return adapter.capture_stable_decode_state(batch)
        if not self.graph_runner.can_use_cuda_graph(batch):
            return None
        return self.attn_backend.capture_stable_decode_state(batch)

    def restore_stable_decode_state(self, batch: Batch, state: object) -> bool:
        adapter = self._layered_execution_adapter
        if adapter is not None:
            return adapter.restore_stable_decode_state(batch, state)
        return self.attn_backend.restore_stable_decode_state(batch, state)

    @property
    def layer_group_num_layers(self) -> int:
        if self._layered_execution_adapter is not None:
            return self._layered_execution_adapter.num_stages
        try:
            return self.model.layer_group_num_layers
        except AttributeError as exc:
            raise ValueError(
                f"model {type(self.model).__name__} does not support layer-group prefill"
            ) from exc

    @property
    def layered_execution_adapter(self):
        if self._layered_execution_adapter is None:
            raise ValueError(
                f"model {type(self.model).__name__} does not support layered execution"
            )
        return self._layered_execution_adapter

    def embed_images(self, batch: Batch) -> None:
        if batch.mm_slices:
            from .image_batch import gather_image_embeddings

            gather_image_embeddings(batch, self.model, self.device)

    def begin_layer_group_prefill(self, batch: Batch):
        """Embed one eager decode, prefill, or mixed layer-group state."""
        self.embed_images(batch)
        with self.ctx.forward_batch(batch):
            state = self.model.begin_layer_group_prefill(batch.input_ids)
            batch.mm_embeds = None
            return state

    def restore_linear_states(self, batch: Batch) -> None:
        """Restore request-owned recurrent state immediately before embedding."""
        pool = self.linear_state_pool
        if pool is None or not batch.has_prefill:
            return
        for req in batch.prefill_reqs:
            if req.mamba_restore_src is not None:
                pool.copy_from(req.mamba_restore_src, req.linear_slot_idx)
                req.mamba_restore_src = None

    def advance_layer_group_prefill(self, batch: Batch, state, end_layer: int):
        """Advance one chunk from ``state.next_layer`` up to ``end_layer``."""
        with self.ctx.forward_batch(batch):
            return self.model.advance_layer_group_prefill(state, end_layer)

    def advance_layer_group_decode(self, batch: Batch, state, end_layer: int):
        """Advance decode rows through fixed non-resident layer-group graphs."""
        if not batch.is_decode_only and not batch.is_speculative_verify:
            raise ValueError("layer-group decode execution requires decode or verify rows")
        start_layer = (
            0 if state is None else self.model.layer_group_state_layer(state)
        )
        if not start_layer < end_layer <= self.layer_group_num_layers:
            raise ValueError(
                f"invalid decode layer range [{start_layer}, {end_layer})"
            )
        with self.ctx.forward_batch(batch):
            if state is None:
                state = self.model.begin_layer_group_prefill(batch.input_ids)
            return self.model.advance_layer_group_prefill(state, end_layer)

    def execution_status(self) -> dict:
        """Requested versus resolved batching/SD settings, and why an auto choice fell back."""
        from bigrabbit.quant.dense import effective_dense_precision
        from bigrabbit.quant.kv import kv_storage_name

        config, runner, cache = self.config, self.graph_runner, self.moe_offload_cache
        steps = config.speculative_num_steps
        layered = config.batching_policy == "wave"
        hybrid = cache is not None and cache.decode_target == "hybrid"
        costs = cache.hybrid_cost_report() if hybrid else None
        is_moe = getattr(config.model_config, "is_moe", False)
        return dict(
            requested=dict(self.execution_requested),
            effective=dict(
                moe_backend=config.moe_backend if is_moe else None,
                # None under a fixed --moe-hybrid-max-fetch cap. The fraction is the split
                # of many misses, where the fixed costs vanish.
                moe_hybrid_fetch_fraction=costs["fetch_fraction"] if costs else None,
                moe_hybrid_fetch_costs_us=costs["costs_us"] if costs else None,
                batching_policy=config.batching_policy,
                dense_quant=effective_dense_precision(config.model_config),
                embedding_placement=config.embedding_placement,
                kv_dtype=kv_storage_name(config.kv_dtype, config.dtype),
                kv_placement=config.kv_placement,
                drafter=self.dflash.name if self.dflash is not None else config.speculative_drafter,
                mtp_experts=config.mtp_experts if config.speculative_drafter == "mtp" else None,
                speculative_num_steps=steps,
                speculative_phase=(config.speculative_phase if layered else "outwave") if steps else None,
                thinking_budget_ratio=(getattr(config, "thinking_budget_ratio", None)
                                       if getattr(config, "reasoning_parser", None) else None),
                cuda_graph=dict(
                    batch_sizes=list(runner.graph_bs_list),
                    speculative=runner.speculative is not None,
                ),
            ),
            fallback_reasons=[dict(fallback) for fallback in self.execution_fallbacks],
            resources=self.resource_status(),
        )

    def resource_status(self) -> dict:
        """Buffers held now; CPU executor staging grows when a new row count first runs."""
        executor = self.cpu_moe_executor
        tables = (self.model.host_table_status() if hasattr(self.model, "host_table_status") else
                  dict(effective_backend=None, fallback_reason="model has no host tables", tables=[]))
        status = dict(
            host_tables=dict(rank=self.config.tp_info.rank,
                             requested_backend=self.config.host_table_backend,
                             **{"resident_value_bytes": 0, **tables}),
            speculative_graph_reserved_bytes=self.graph_runner.speculative_reserved_bytes,
            cuda_graph_device_bytes=self._graph_device_bytes,
            cpu_executor_pinned_io_bytes=executor.pinned_io_bytes if executor is not None else 0,
            # Expert-kernel calls since the latest preparation that it did not cover.
            expert_kernels=(self.expert_method.observe() if getattr(
                self, "expert_method", None) is not None and self.expert_method.observe
                is not None else None),
        )
        if (stream := self.dense_stream) is not None:
            status["dense_stream"] = dict(layers=stream.layers, host_bytes=stream.host_bytes,
                                          device_bytes=stream.device_bytes)
        return status

    def _join_layered_expert_work(self) -> None:
        cache = self.moe_offload_cache
        if cache is not None:
            cache.join_admissions()

    def finish_layer_group_logits(self, batch: Batch, state) -> torch.Tensor:
        """Logits for every row of a state that ran all layers (SD verification)."""
        self.graph_runner.eager_counts["verify_range"] += 1
        self._observe_replay(batch)
        with self.ctx.forward_batch(batch):
            logits = self.model.finish_layer_group_prefill(state)
        self._join_layered_expert_work()
        if self.cpu_moe_executor is not None:
            self.cpu_moe_executor.raise_if_unhealthy()
        return logits

    def _observe_replay(self, batch: Batch) -> None:
        if self.linear_state_pool is not None and self.linear_state_pool.replay is not None:
            self.linear_state_pool.replay.observe(batch)

    def finish_layer_group_prefill(
        self,
        batch: Batch,
        state,
        args: BatchSamplingArgs,
        request_slice: slice | None = None,
        output_indices: torch.Tensor | None = None,
        request_indices: Sequence[int] | None = None,
    ) -> ForwardOutput:
        """Finalize all requests, a request subset, or explicit state rows."""
        if request_slice is not None and (
            output_indices is not None or request_indices is not None
        ):
            raise ValueError(
                "request_slice is mutually exclusive with output_indices/request_indices"
            )
        if request_indices is not None and output_indices is None:
            raise ValueError("request_indices requires matching output_indices")
        with self.ctx.forward_batch(batch):
            if request_indices is not None:
                if len(request_indices) != int(output_indices.numel()):
                    raise ValueError(
                        "request_indices and output_indices must select the same number of rows"
                    )
                selected_reqs = [batch.reqs[index] for index in request_indices]
                selected_args = args.select(list(request_indices))
            elif request_slice is None:
                selected_reqs = batch.reqs
                selected_args = args
            else:
                selected_reqs = batch.reqs[request_slice]
                last_indices = batch.attn_metadata.get_last_indices(batch.size)
                output_indices = last_indices[request_slice].contiguous()
                selected_args = args.select(request_slice)
            logits = self.model.finish_layer_group_prefill(state, output_indices)
            # Layered MTP already consumed the features. A decode view can
            # otherwise pin the entire merged tile until its output drains.
            batch.draft_features = None
        self._join_layered_expert_work()
        # Layered decode rows bypass compute_logits. A mixed batch finishes its decode and
        # prefill subsets in separate calls, so count only the decode rows completed here.
        replay = self.linear_state_pool.replay if self.linear_state_pool is not None else None
        if replay is not None:
            decode = {id(req) for req in batch.decode_reqs}
            replay.counts["ar_tokens"] += sum(id(req) in decode for req in selected_reqs)
        if self.cpu_moe_executor is not None:
            self.cpu_moe_executor.raise_if_unhealthy()
        for req in selected_reqs:
            req.complete_one()
        next_tokens_gpu = self.sampler.sample(logits, selected_args).to(torch.int32)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(torch.cuda.current_stream(self.device))
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    @torch.inference_mode()
    def _warmup_prefill(self) -> None:
        """Compile the Triton prefill path before the first real request.

        Decode CUDA graph capture warms the decode path, but the first prefill
        can still pay Triton/cublas setup costs.
        """
        if self.max_seq_len < 2:
            return

        warmup_lens = [min(80, self.max_seq_len)]
        if self.max_seq_len >= 128:
            warmup_lens.append(128)
        warmup_lens = sorted({length for length in warmup_lens if length >= 2})
        if not warmup_lens:
            return

        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record(self.stream)
        for length in warmup_lens:
            self._dummy_prefill(length)
        ended.record(self.stream)
        torch.cuda.synchronize(self.device)
        logger.info_rank0(
            f"Prefill warmup complete for lengths {warmup_lens} "
            f"in {started.elapsed_time(ended) / 1000.0:.3f} s"
        )

    def _dummy_prefill(self, length: int, count: int = 1) -> None:
        """Run a prefill probe against the permanent dummy KV page."""
        dummy_row = self.page_table[self.dummy_req.table_idx]
        try:
            reqs = []
            for _ in range(count):
                warm_req = Req(
                    input_ids=torch.zeros(length, dtype=torch.int32, device="cpu"),
                    table_idx=self.dummy_req.table_idx,
                    cached_len=0,
                    output_len=1,
                    uid=-1,
                    sampling_params=None,  # type: ignore[arg-type]
                    cache_handle=None,  # type: ignore[arg-type]
                )
                warm_req.linear_slot_idx = self.dummy_req.linear_slot_idx
                reqs.append(warm_req)
            batch = Batch(reqs=reqs, decode_size=0)
            batch.padded_reqs = batch.reqs
            batch.input_ids = torch.zeros(length * count, dtype=torch.int32, device=self.device)
            batch.positions = torch.arange(length, dtype=torch.int32,
                                           device=self.device).repeat(count)
            batch.out_loc = dummy_row[:length].repeat(count)
            self.attn_backend.prepare_metadata(batch)
            with self.ctx.forward_batch(batch):
                forward_model(self.model)
        finally:
            dummy_row.fill_(self.dummy_location)
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.reset()

    def _fit_prefill_tile(self, config, shrink: bool = False) -> None:
        """Shared runtime or wave: the largest prefill tile, up to
        --max-extend-tokens, whose activation peak fits the memory left beside the runtime,
        weights, experts and the sampling rows that can run alongside prefill.
        Two small probes give the peak's per-token growth; component workspace sizes account
        for jumps beyond those rows before the predicted tile runs to confirm it.
        One-token requests, against one sequence of as many tokens, give
        what each request in a batch adds (its logits row, its rounded-up GDN chunk); room for
        the most requests a batch can hold is set aside. A layered pipeline also keeps each
        token's hidden state, residual and drafter features across its layer groups, counted
        per token. Every TP rank probes the same shapes. The scheduler never starts a larger
        tile."""
        # Probes run without history; a later chunk's scoring may need more (index keys).
        self._prefill_history_bytes = self.model.prefill_history_bytes(self.max_seq_len)
        # Out-of-wave verification never coexists with prefill. Each prompt or
        # rider samples just one row while the wave's activations are live.
        wave = config.batching_policy == "wave"
        steps = config.speculative_num_steps or 0
        sampling = self.sampling_bytes(config.max_running_req)
        verify = sampling * steps if wave and config.speculative_phase == "outwave" else 0
        budget = self._baseline_free - sampling * (steps + 1) - self._prefill_history_bytes
        budget += verify
        # The user's --max-extend-tokens bounds every refit; earlier fits only narrowed it.
        self._asked_extend = getattr(self, "_asked_extend", config.max_extend_tokens)
        ps = config.page_size
        text_limit = min(self._asked_extend, self.max_seq_len)
        if text_limit < ps:  # ordinary chunks must fit at least one page
            raise ValueError(f"a {text_limit}-token prefill cap (--max-extend-tokens or the context) "
                             f"is below one {ps}-token page")
        high = min(max(text_limit, config.image_prefill_bound), self.max_seq_len)
        small = max(1, min(256, high // 4))  # probes stay within the cap and the context
        retained = self._prefill_retained_bytes(config)
        while True:
            large = min(2 * small, high)
            peak_a = self._probe_prefill(small)
            peak_b = self._probe_prefill(large) if large != small else peak_a
            # First-use autotuning can temporarily exceed even the largest tile.
            # An inverted pair would charge that scratch space to every wave.
            if peak_a is not None and peak_b is not None:
                if peak_b < peak_a:
                    peak_a = self._probe_prefill(small)
                if peak_a is not None:
                    break
            if small == 1:
                if peak_a is None:
                    raise ValueError("a one-token prefill probe does not fit execution memory")
                # Only one row was measurable. Confirm the minimum tile below.
                high, large, peak_b = ps, 1, peak_a
                break
            small = max(small // 2, 1)
        # No more requests than run at once: a batch the server really runs, before the fit.
        per_request = self._request_bytes(min(small, config.max_running_req))
        request_rows = int(min(config.max_running_req, high) * per_request)
        budget -= request_rows
        workspace_a = self._prefill_workspace_bytes(small)
        workspace_b = self._prefill_workspace_bytes(large)
        measured_rows = max(large - small, 1)
        workspace_slope = max(workspace_b - workspace_a, 0) / measured_rows
        per_token = max(max(peak_b - peak_a, 0) / measured_rows, workspace_slope) + retained
        base = peak_a - (per_token - retained) * small

        def available():
            free = budget - self._synced_used_bytes()
            return _wave_room(free) if wave else free

        room = available() - base
        # Image attention spans can end within a KV page. Probe their logical rows;
        # the ordinary prefill cap below still ends on a whole page.
        unit = 1 if config.image_prefill_bound else ps
        tile = min(high, int(room // per_token)) if per_token else high
        low, upper = 0, max(tile // unit, 0)
        while low < upper:
            units = (low + upper + 1) // 2
            rows = units * unit
            # The measured slope already includes linear workspace growth; add only its jumps.
            extra = max(0, self._prefill_workspace_bytes(rows)
                        - workspace_a - (rows - small) * workspace_slope)
            if rows * per_token + extra <= room:
                low = units
            else:
                upper = units - 1
        tile = max(low * unit, ps)
        while True:
            peak = self._probe_prefill(tile)
            remaining = available()
            required = None
            if peak is not None:
                required = peak + tile * retained
                if wave:  # Admission uses the fitted line even below the smallest probe.
                    required = max(required, base + tile * per_token)
                if max(required, verify) <= remaining:
                    break
            if tile > ps and verify <= remaining:
                tile = max(ps, tile // 2 // unit * unit)
                continue
            if shrink:
                # The automatic runtime is sized before the graphs; speculative graphs can take
                # the room left for prefill (NoWAG + MTP on 24 GB: ~2.3 GiB of verify, draft and
                # commit graphs beyond the logged capture). Give free runtime blocks back for the
                # asked tile, re-derive the context and concurrency, and fit once more.
                extra = max(0, self._prefill_workspace_bytes(high) - workspace_a
                            - (high - small) * workspace_slope)
                need = prefill_release_blocks(max(base + high * per_token + extra, verify), required,
                                              remaining, self.runtime.granularity, wave=wave)
                # The requested tile is a ceiling. Keep enough for the full
                # context, even if a smaller tile is all that will fit beside it.
                spare = self._request_budget(self.runtime.total_bytes) - self.runtime_limits["context_floor_bytes"]
                give = min(need, len(self.runtime.free), spare // self.runtime.granularity)
                if give > 0:
                    self._shrink_runtime(config, give, "goes to the prefill tile")
                    return self._fit_prefill_tile(config, shrink=False)
            raise ValueError(
                f"a {tile}-token prefill does not fit the {mem_GB(max(0, remaining))} of execution "
                "memory left after runtime, weights, experts, graphs and SD workspace; "
                "lower --runtime-cache-gib (or the KV cache) or the expert cache")
        self.image_prefill_limit = tile if config.image_prefill_bound else 0
        object.__setattr__(config, "max_extend_tokens", min(text_limit, tile) // ps * ps)
        # Keep out-of-wave sampling headroom outside the prefill activation budget.
        self._prefill_peak_bytes = math.ceil(self._baseline_free - budget + verify + required)
        self._prefill_activation_bytes = math.ceil(required + request_rows + self._prefill_history_bytes)
        self.runtime.limits["prefill_tile_tokens"] = config.max_extend_tokens
        if config.image_prefill_bound:
            self.runtime.limits["image_block_capacity"] = tile
        # A wave keeps N rows' state beside one b-row tile: peak(b) + N*retained must
        # fit the budget. peak(b) is the probed line, raised to pass through the fitted tile.
        self._wave_peak = (base, max(per_token - retained, (peak - base) / tile))
        self._execution_budget = budget
        # The probes' activations stay cached in the allocator and would hold the whole
        # headroom; allocations outside it (kernels loaded at their first launch, library
        # workspaces: ~0.5 GiB on the first request) need that memory free at the driver.
        torch.cuda.empty_cache()

    def sampling_bytes(self, rows: int, *, rejection: bool = False) -> int:
        """FP32 logits and probabilities, plus draft and reordered target rows for rejection."""
        return (4 if rejection else 2) * 4 * rows * self.config.model_config.vocab_size

    def _request_bytes(self, n: int) -> float:
        """What each request adds to a prefill batch's peak (its logits row, its rounded-up
        linear-state chunk): ``n`` one-token requests against one sequence of as many tokens,
        halving ``n`` until both probes fit."""
        while True:
            batch_peak, sequence_peak = self._probe_prefill(1, n), self._probe_prefill(n)
            if batch_peak is not None and sequence_peak is not None:
                return max(batch_peak - sequence_peak, 0) / n
            if n == 1:
                raise ValueError("a one-request prefill probe does not fit execution memory")
            n = max(n // 2, 1)

    def wave_memory(self) -> tuple[int, float, float, int]:
        """wave: (room, peak bytes at zero rows, peak bytes per tile row, retained
        bytes per wave row), so that a wave of N rows in b-row tiles fits while
        base + b * per_row + N * retained <= room. Admission fits the actual
        uncached rows and their whole segments together with the request's KV."""
        if self.prefill_arena is not None:
            room = (self.prefill_arena.size - (64 << 20)) * 16 // 17 - self._prefill_history_bytes
            return room, *self._wave_peak, self._prefill_retained_bytes(self.config)
        room = self._execution_budget - self._synced_used_bytes()
        if self.config.tp_info.size > 1:  # rank 0 plans for every rank: the least room
            tensor = torch.tensor([room])
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MIN,
                                         group=self.tp_cpu_group)
            room = int(tensor.item())
        return _wave_room(room), *self._wave_peak, self._prefill_retained_bytes(self.config)

    def _prefill_retained_bytes(self, config) -> int:
        """Bytes a layered pipeline keeps per prefill token between layer groups, beyond one
        forward's activation peak: hidden state, residual and the drafter's features."""
        if config.batching_policy != "wave":
            return 0
        adapter = self._layered_execution_adapter
        return adapter.retained_bytes_per_token

    def _prefill_workspace_bytes(self, rows: int) -> int:
        """The expert component's workspace bound, shared before any TP forward starts."""
        method = getattr(self, "expert_method", None)
        if method is None:
            return 0
        cache = self.moe_offload_cache
        bank_rows = cache.cache_size if cache is not None else self.config.model_config.num_experts
        spec = method.workspace_spec(rows, self._expert_top_k, bank_rows=bank_rows)
        size = torch.tensor([sum(math.prod(shape) * dtype.itemsize for shape, dtype in spec.values())])
        if self.config.tp_info.size > 1:
            torch.distributed.all_reduce(size, op=torch.distributed.ReduceOp.MAX,
                                         group=self.tp_cpu_group)
        return int(size.item())

    def _synced_used_bytes(self) -> int:
        """Device bytes in use now (PyTorch's free cache outside graph pools counted as
        usable), the most of any TP rank, so every rank derives the same tile."""
        reusable = max(0, torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(
            self.device) - self._graph_slack_bytes)
        used = torch.tensor([self._baseline_free - torch.cuda.mem_get_info(self.device)[0]
                             - reusable])
        if self.config.tp_info.size > 1:
            torch.distributed.all_reduce(used, op=torch.distributed.ReduceOp.MAX,
                                         group=self.tp_cpu_group)
        return int(used.item())

    def _probe_prefill(self, tile: int, count: int = 1) -> int | None:
        """Peak bytes across ranks, or None on a single-rank OOM."""
        torch.cuda.reset_peak_memory_stats(self.device)
        before = torch.cuda.memory_allocated(self.device)
        failed = False
        try:
            self._dummy_prefill(tile, count)
        except torch.OutOfMemoryError:
            if self.config.tp_info.size > 1:
                raise  # Peers may still be inside a model collective.
            failed = True
        torch.cuda.synchronize(self.device)
        if failed:
            # Leave the exception scope before freeing the failed forward's tensors.
            gc.collect()
            torch.cuda.empty_cache()
            return None
        # The serving pool retains whole segments, including allocator padding.
        used = (self.prefill_arena.live if self.prefill_arena is not None
                else torch.cuda.max_memory_allocated(self.device) - before)
        peak = torch.tensor([used])
        if self.config.tp_info.size > 1:
            torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX,
                                         group=self.tp_cpu_group)
        return int(peak.item())

    @property
    def drafters(self) -> list:
        """The draft components in use (DFlash, MTP)."""
        return [d for d in (self.dflash, self.mtp) if d is not None]

    def shutdown(self) -> None:
        for drafter in self.drafters:
            drafter.destroy_graphs()
        self.graph_runner.destroy_cuda_graphs()
        if hasattr(self.model, "close_host_tables"):
            self.model.close_host_tables()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _profile_gpu(index: int) -> Tuple[str | None, str | None]:
    """(name, uuid) of visible device ``index``; (None, None) without CUDA."""
    if not torch.cuda.is_available():
        return None, None
    ident = gpu_identity(index)
    return ident["name"], ident["uuid"]


def _parse_cpu_layers_spec(spec: str, num_moe_layers: int) -> frozenset[int]:
    """Parse ``--moe-cpu-layers``: an explicit MoE-layer id list (``"3,7,11"``), a count
    (``"8"`` -> 8 layers evenly strided across depth), or a fraction (``"0.5"``). Ids are
    indices into the MoE layers, ``[0, num_moe_layers)``."""
    s = spec.strip()
    if not s:
        return frozenset()
    if "," in s:
        ids = {int(x) for x in s.split(",") if x.strip()}
        for i in ids:
            if not 0 <= i < num_moe_layers:
                raise ValueError(
                    f"--moe-cpu-layers id {i} out of range [0, {num_moe_layers})"
                )
        return frozenset(ids)
    if "." in s:
        frac = float(s)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"--moe-cpu-layers fraction {frac} must be in [0, 1]")
        k = round(frac * num_moe_layers)
    else:
        k = int(s)
        if not 0 <= k <= num_moe_layers:
            raise ValueError(f"--moe-cpu-layers count {k} must be in [0, {num_moe_layers}]")
    # k layers spread evenly across depth (frozenset dedups any rounding collisions;
    # k == 0 yields an empty range, hence an empty set).
    return frozenset(round(i * num_moe_layers / k) for i in range(k))


def _resolve_cpu_layers(config: EngineConfig, num_moe_layers: int) -> frozenset[int]:
    """MoE layer ids whose decode runs on the CPU executor.

    ``--moe-backend cpu`` -> every layer. ``--moe-backend offload`` + ``--moe-cpu-layers``
    -> the parsed subset (the rest stay on the GPU offload/PCIe path). Otherwise none.
    """
    if config.moe_backend == "cpu":
        return frozenset(range(num_moe_layers))
    spec = config.moe_cpu_layers
    if not spec or not is_offload_moe_backend(config.moe_backend):
        return frozenset()
    return _parse_cpu_layers_spec(spec, num_moe_layers)


_EXPERT_RESERVE_BYTES = 512 << 20  # left free beside the expert cache sized last


def _wave_room(available: int) -> int:
    # Holes between live tiles and library workspaces made an exact-fit 128K wave
    # run out with 76 MiB left. Keep the same margin at startup and admission.
    return available - available // 16


def _arena_need(nbytes: int) -> int:
    """Keep segment rounding room: a mixed batch can need different sizes from the
    single-sequence probe (20 MiB segments for mid-size tensors)."""
    return nbytes * 17 // 16 + (64 << 20)


def _elastic_experts(config) -> bool:
    """Automatic expert slots sharing the same physical budget as request state."""
    return config.moe_cache_auto and is_offload_moe_backend(config.moe_backend)


_GRAPH_ROWS = 160  # the default largest captured decode batch (engine/graph.py)


def _wide_rows(limits: dict) -> int:
    """Request rows for wide admission: as many requests as the default plan's runtime
    (``limits``) holds with 8K tokens of history each (with the whole context, if shorter), up
    to the default largest graph batch, and never fewer than the default plan's.
    The rows' own execution buffers then shrink the runtime a little, so the final limits may
    report one fewer 8K request than rows."""
    at_context = limits["running_requests_at_context"]
    holds = at_context.get("8192", min(at_context.values(), default=0))
    return max(limits["max_running_requests"], min(_GRAPH_ROWS, holds))


def _request_blocks(layout, window: int, requests: int, scratch: int) -> int:
    return layout.blocks(pages=requests + 1, windows=1 + requests * window,
                         states=requests + 1, rows=requests,
                         scratch=max(requests, scratch) + 1, writable=requests + 1)


# Per GPU and startup or rebuild: the expert format's kernel measurement budget.
_EXPERT_PREPARE_SECONDS = 30.0


def _graph_rows(config, running: int) -> int:
    """The largest decode batch graphs are captured for with ``running`` requests: an explicit
    batch list as given, else the explicit or default cap, never above ``running``."""
    if config.cuda_graph_bs is not None:
        return max(config.cuda_graph_bs, default=0)
    cap = _GRAPH_ROWS if config.cuda_graph_max_bs is None else config.cuda_graph_max_bs
    return min(cap, running)


def _pool_floor(config) -> int:
    """Slots a pool of the expert cache gets before the split by layers (``split_slots``)."""
    return config.model_config.num_experts * (
        2 if config.moe_prefill_overlap
        and config.batching_policy != "wave" else 1)


def _expert_cache_price(config, banks):
    """``slots -> bytes`` of the expert cache these banks fill, split into their pools."""
    from bigrabbit.engine.cache_budget import expert_cache_bytes

    return expert_cache_bytes(banks.sources, getattr(banks, "pool_of_layer", None),
                              _pool_floor(config))


def _forward_token_bound(config) -> int:
    """Most tokens one forward can carry. A shared runtime derives the concurrency after the
    weights load: bound it by the largest it can derive."""
    if config.max_running_req is None:
        return max(config.max_extend_tokens + config.running_bound, config.image_prefill_bound)
    return max(config.max_forward_len, config.image_prefill_bound)


def _host_table_token_bound(config) -> int:
    """Most tokens one table lookup sees: a prefill tile beside a decode or verify round of
    every running request (eager, which a small tile or graph limit does not bound), or a
    captured graph's rows times the verify width."""
    width = (config.speculative_num_steps or 0) + 1
    eager = config.max_extend_tokens + config.running_bound * width
    if config.cuda_graph_bs is not None:
        graph_rows = max(config.cuda_graph_bs, default=0)
    else:  # 256: the largest default decode graph (engine/graph.py, large GPUs)
        graph_rows = config.cuda_graph_max_bs if config.cuda_graph_max_bs is not None else 256
    return max(eager, graph_rows * width, config.image_prefill_bound)
