from __future__ import annotations

import contextlib
import gc
import math
import time
from bisect import bisect_right
from datetime import timedelta
from functools import partial
from typing import Callable, Dict, Iterable, NamedTuple, Sequence, Tuple

import torch
from bigrabbit.attention import create_attention_backend
from bigrabbit.core import Batch, Context, Req, set_global_ctx
from bigrabbit.dmi import DMI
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
from bigrabbit.utils import div_ceil, init_logger, mem_GB, torch_dtype
from bigrabbit.utils.progress import emit_warmup

from .cache_budget import prefill_release_blocks
from .capacity import RuntimeCapacity, draft_graph_rows, graph_rows, graph_row_bytes, _COUNT_BOUND, _page_table_width
from .config import AUTO_RUNTIME, MAX_AUTO_RUNNING, EngineConfig
from .geometry import Geometry
from .image_batch import encode_image, gather_image_embeddings, image_spans
from .resolve import disable_dflash, layered_cache_shortfall, resolve_config
from .graph import GraphRunner, _determine_cuda_graph_bs, get_free_memory, graph_bytes
from .sample import BatchSamplingArgs, Sampler
from .model_forward import forward_model
from .table import RequestTables
from bigrabbit.kvcache import create_kv_pool, resolve_kv_placement, resolve_pool_class
from bigrabbit.kvcache.base import CacheRebuildRejected
from bigrabbit.kvcache.linear_state_pool import replay_records
from bigrabbit.kvcache.prefix_store import transfer_device_bytes
from bigrabbit.kvcache.residency import HOST_PLACEMENTS
from bigrabbit.mm.processor import get_mm_processor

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
    if stream is not None:
        state_dict.update(stream.device_views)
    return state_dict


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor | None
    next_tokens_cpu: torch.Tensor | None
    copy_done_event: torch.cuda.Event
    speculative_ends: list[int] | None = None
    speculative_state: object | None = None
    window: object | None = None
    speculative_accepted_cpu: torch.Tensor | None = None
    speculative_lengths_cpu: torch.Tensor | None = None
    speculative_cursor: object | None = None
    readout: list[float | int] | None = None
    readout_error: tuple[str, str | None] | None = None


class Engine:
    dense_stream = None  # the decoder layers streamed from host memory (--stream-layers)
    split_ffn = None  # the feed-forwards with channels in host memory (--dense-split)
    elastic_ffn = None  # the same with --dense-split auto: the runtime pool lends them GPU memory
    _runtime_grows = False  # weights can leave: sized last, by what the graphs and prefill leave of the GPU
    _draft_graph_limit = None  # what fits beside split weights, independent of the batches that draft
    context_chosen = False  # none was given and the model's does not fit: the longest that does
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
                 observer: DMI | None = None, *, bind_cache: Callable[[Engine], None] | None = None):
        self.device = device
        # What the caller asked for, before resolution replaces auto values.
        self.execution_requested = dict(
            batching_policy=config.batching_policy,
            speculative_method=config.speculative_method,
            speculative_num_steps=config.speculative_num_steps,
            speculative_draft_model_path=config.speculative_draft_model_path,
            enable_gdn_replayssm=config.enable_gdn_replayssm,
            mtp_experts=config.mtp_experts,
            speculative_phase=config.speculative_phase,
            dense_quant=config.dense_quantization,
            embedding_placement=config.embedding_placement,
            kv_dtype=config.kv_dtype,
            kv_placement=config.kv_placement,
            speculative_max_requests=config.speculative_max_requests,
        )
        if config.tp_info.size > 1 and is_brw_checkpoint(config.model_path):
            # BRW stores dense weights whole, as TP1 loads them; only the model readers shard.
            raise ValueError("BRW checkpoints serve with tensor parallel size 1; "
                             "use the original checkpoint for tensor parallelism")
        auto_moe = config.moe_backend == "auto"
        # Before the rope table is cut to a given context.
        self.model_context_tokens = config.model_config.rotary_config.max_position
        self.requested_context_tokens = config.max_seq_len_override
        self.execution_fallbacks = resolve_config(config)
        torch.manual_seed(42)
        self.stream = stream
        self.dtype = config.dtype
        self.config = config  # retained for runtime cache rebuild (rebuild_runtime_cache)
        # KV pool family fixed at construction from the model config: its classmethods own the
        # page-token geometry and cost arithmetic the engine needs BEFORE the pool exists
        # (num_pages sizing, --moe-cache-auto); the instance owns rebuild/validation after.
        self._pool_cls = resolve_pool_class(config.model_config)
        self.ctx = Context(config.page_size, dmi=observer or DMI(config.tp_info))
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
        # The drafter's own weights count as resident weights in every budget, also in the one
        # that decides which of the target's leave.
        self._load_dflash(config)
        self.model.load_state_dict(self._load_weight_state_dict(config))
        if self.ctx.dmi.consumer is not None:
            self.ctx.dmi.bind(self.ctx, self.model.observation_layers, self.device, self.tp_cpu_group)
        visual = getattr(self.model, "visual", None)
        self.vision_weight_bytes = sum(t.nbytes for t in visual.state_dict().values()
                                       if t.is_cuda) if visual is not None else 0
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
        self._speculative_max_bs = None
        self._graph_slack_bytes = 0
        self._prefill_peak_bytes = 0  # what experts sized last leave free for the prefill tile
        # Elastic experts: the activation part of that peak lives on reserved expert slots
        # instead (kernel/prefill_arena.py), claimed per batch and returned when prefill stops.
        self._prefill_activation_bytes = self._prefill_history_bytes = 0
        self.prefill_arena = None
        self.image_limit = None  # (tokens, square side in pixels) of the largest image served
        self._image_extra_bytes = 0  # set aside for the encoder alone: a wave gets no rows for it
        self._runtime_auto = False
        if is_offload_moe_backend(config.moe_backend):
            self._init_offload_moe_cache(config)
        elif has_expert_weight_override(config.model_config.expert_quant):
            self._init_resident_expert_banks(config)
            # Resident experts are weights: both baselines move past them.
            self._post_weights_free = self._sync_get_memory()[0]
            self._weights_bytes = self._baseline_free - self._post_weights_free
        elif self.split_ffn is not None and self.split_ffn.split.copy_rows > 1:
            self.cpu_moe_executor = self.split_ffn.start_cpu(config.moe_cpu_threads)
        emit_warmup("Preparing the execution backend")
        if hasattr(self.model, "prepare_for_runtime"):
            self.model.prepare_for_runtime()

        if self.runtime is None:  # Automatic offloaded experts already created their common pool.
            self._resolve_host_budget(config)
            self._sync_get_memory()
            available = _startup_kv_budget(
                config.memory_ratio, local_init_free, self._local_free) - transfer_device_bytes(config)
            self._init_runtime(config, available)
        if self.elastic_ffn is not None:
            self.elastic_ffn.bind(self.runtime)
        self._alloc_expert_workspace(config)
        num_tokens = self.num_pages * config.page_size
        if num_tokens < config.max_seq_len:
            raise ValueError(
                f"configured context is {config.max_seq_len} tokens; the KV pool holds "
                f"{num_tokens}. Increase cache memory or set --max-seq-len-override to at "
                f"most {num_tokens}")
        self.ctx.kv_cache = self.kv_cache = create_kv_pool(
            config, self.num_pages, device=self.device, dtype=self.dtype, runtime=self.runtime,
            pool_cls=self._pool_cls,
            draft_window=self.dflash_layout.shared_window_group() if self.dflash_layout is not None else None,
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
        self._fit_prefill(config, shrink=self._runtime_auto and not _elastic_experts(config))
        if _elastic_experts(config):
            self._fill_shared_cache(config)
        self._plan_readout_tile()
        if self.moe_offload_cache is not None:
            cache = self.moe_offload_cache
            if config.batching_policy == "wave":
                logger.info_rank0(
                    "Resident wave expert cache: "
                    f"requested_group_size={config.prefill_layer_group_size}, "
                    f"effective_group_size={cache.effective_prefill_group_size}, "
                    f"shared_expert_slots={cache.cache_size}"
                )
            self._prefill_expert_slots(config)
        self.expert_geometry = self._gather_expert_geometry()

    def _capture_graphs(self, config, free_memory, graph_bs=None, graph_bs_limit=None) -> None:
        self._sync_get_memory()
        before = self._local_free
        if graph_bs_limit is None:
            graph_bs_limit = draft_graph_rows(config, config.max_running_req)
            if self._draft_graph_limit is not None:
                graph_bs_limit = min(graph_bs_limit, self._draft_graph_limit)
        scratch = None
        shared = _elastic_experts(config)

        def reserve_speculative(rows: int) -> int:
            nonlocal scratch
            automatic = shared or (self.dflash is not None and self.execution_requested["speculative_method"] is None)
            if not automatic:
                rows = max(1, rows)
            # Only single-token pages use slots beyond the pinned dummy page.
            if rows and self.page_units is not None and config.page_size == 1:
                pages = range(min(config.verify_rows(rows), self.num_pages))
                if not self.page_units.acquire(pages):
                    if automatic:
                        return 0
                    raise RuntimeError("shared runtime cannot map graph capture scratch blocks")
                scratch = pages
            return rows

        # Request state and the minimum experts are already backed. Sampling
        # must still fit outside the blocks that prefill lends back to experts.
        held = self._shared_reserve(config) + transfer_device_bytes(config) if shared else 0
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
            max_seq_len=self.page_table.shape[1],
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
            moe_offload_cache=self.moe_offload_cache,
            speculative_config=config if config.speculative_graphs and graph_bs_limit else None,
            graph_bs_limit=graph_bs_limit,
            measure_free=lambda: max(0, self._sync_get_memory()[0] - held),
            speculative_max_bs=self._speculative_max_bs,
            reserve_speculative=reserve_speculative,
            states=self.elastic_ffn,
            mrope=getattr(config.model_config.rotary_config, "mrope_section", None) is not None,
        )
        for drafter in drafters:
            drafter.capture_graphs(self.graph_runner)
        if self.graph_runner.speculative is not None:
            # A rebuild keeps this limit: memory of destroyed graphs would hide the new ones' cost.
            self._speculative_max_bs = self.graph_runner.speculative.batch_sizes[-1]
            from .speculative_commit import SpeculativeCommitGraphs
            self.speculative_commit = SpeculativeCommitGraphs(self, self.graph_runner)
        if self.elastic_ffn is not None:  # captured with every layer away
            self.graph_runner.select_paths(self.elastic_ffn.skips(len(self.elastic_ffn.layers)))
        if scratch is not None:
            self.page_units.release(scratch)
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
            self._capture_graphs(config, free_memory, graph_bs, self.graph_runner.graph_bs_limit)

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
        priced = graph_rows(config, self.tables.dummy) * graph_row_bytes(config, self.page_table.shape[1])
        # Without an expert cache, speculative graphs also live in the headroom at startup: charging
        # them to the runtime would refuse a rebuild of the size that is already serving.
        if not config.moe_cache_auto and not (config.speculative_graphs and self.moe_offload_cache is not None):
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

    def _shared_reserve(self, config) -> int:
        """Sampling runs outside the common pool, even when prefill borrows expert blocks."""
        return self._peak_sampling_bytes(config.max_running_req) + _EXPERT_RESERVE_BYTES

    def _fill_shared_cache(self, config) -> None:
        """Fill the common cache only after graph and prefill execution memory is known.
        Prefill activations borrow expert slots owned past the execution minimum, so only the
        rest of the tile's peak (including SD verify logits) stays outside it."""
        from .cache_budget import max_pages

        blocks, cache, g = self.runtime, self.moe_offload_cache, self.runtime.granularity
        arena = div_ceil(_arena_need(self._prefill_activation_bytes), g)
        # Reserve whole segments even when the activation area is lent to
        # experts. Only those segments may extend into memory_ratio headroom.
        free = self._sync_get_memory()[0] - self._shared_reserve(config)
        room = self._tp_min(min(free - arena * g, self._fill_limit - blocks.total_bytes))
        blocks.grow(max(0, room // g))
        expert_room = blocks.total_bytes - self._request_floor
        # A partly staged layer cannot enlarge a wave group. Leave those
        # blocks available for loans and the edges of the activation arena.
        layers = max_pages(lambda n: self._expert_cache_bytes(n * cache.num_experts), expert_room)
        slots = cache.startup_slots(cache.num_experts, cache.prefill_group_size,
                                    min(cache.cache_size, self._tp_min(layers) * cache.num_experts))
        if slots > cache.owned_slots:
            cache.own(slots - cache.owned_slots)
        handles, lent, reserved = [], "", 0
        if room >= 0 and arena * g <= blocks.capacity_bytes - blocks.total_bytes:
            blocks.grow(arena)
            # Rounding each expert bank outwards must not eat into the request floor.
            target = cache.prefill_target(arena * g)
            fits = target is not None and self._expert_cache_bytes(target) <= expert_room + arena * g
            if self._tp_min(int(fits)):
                handles = cache.reserve_prefill(arena * g)
            if not handles:
                blocks.release_free(arena)
        limits = self._capacity(config, cache_size=cache.cache_size).limits(
            self._tp_min(self._request_budget(blocks.total_bytes)), self._shared_cache_room - blocks.total_bytes,
            prior=self.runtime_limits, addresses=blocks.capacity_bytes)
        if handles:
            from bigrabbit.kernel.prefill_arena import PrefillArena

            self.prefill_arena = PrefillArena(blocks, handles)
            self._fit_arena(config)
            reserved = cache.prefill_status()["prefill_reserved_slots"]
            lent = (f"; {reserved} more owned lend {mem_GB(self.prefill_arena.size)} to prefill "
                    "activations while it runs")
            if config.batching_policy == "wave" and not self.layered_execution_adapter.can_store_state:
                lent += (". Wave prefill cannot store tile states contiguously. "
                         "Multi-tile waves may retain extra activation memory.")
        limits["prefill_tile_tokens"] = config.max_extend_tokens
        if self.image_prefill_limit:
            limits["image_block_capacity"] = self.image_prefill_limit
        if self.image_limit is not None:
            limits["image_token_limit"] = self.image_limit[0]
        self.runtime_limits = blocks.limits = limits
        object.__setattr__(config, "runtime_cache_gib", blocks.total_bytes / (1 << 30))
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        self.max_seq_len = min(self.max_seq_len, limits["context_tokens"])
        count = torch.tensor([cache.available_loan_slots()], dtype=torch.int64)
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group)
        cache.lend(int(count.item()))
        ceiling = limits["requested_running_requests"] or limits["default_running_requests"]
        if config.max_running_req < ceiling:
            logger.warning_rank0(
                f"Concurrency limit reduced from {ceiling} to {config.max_running_req} to fit GPU memory")
        logger.info_rank0(
            f"Unified cache: {mem_GB(blocks.total_bytes)}, {config.max_running_req} request rows; "
            f"{cache.owned_slots - reserved} execution-minimum and {cache.lent_slots} reclaimable "
            "expert slots"
            f"{lent}")

    def _minimum_prefill_tile(self, config) -> int:
        # A non-final chunk must reach the next state capture boundary.
        if self.linear_state_pool is not None and config.cache_type != "naive":
            chunk = min(self.max_seq_len - 1, self.linear_state_pool.capture_chunk)
            return max(config.page_size, chunk)
        return config.page_size

    def _fit_arena(self, config) -> None:
        """Measure whole segments on the serving allocator before lending spare blocks."""
        tile, page = max(config.max_extend_tokens, self.image_prefill_limit), config.page_size
        minimum = self._minimum_prefill_tile(config)
        while True:
            with self.prefill_scope(None):
                segments = self._probe_prefill(tile)
                if segments is not None:
                    sizes = (s["total_size"] for s in self.prefill_arena.pool.snapshot(False))
                    self._largest_segment_per_row = max(sizes, default=0) / tile
            self.return_prefill()
            if segments is not None:
                break
            if tile <= minimum:
                raise ValueError(f"the shared runtime pool cannot fit the minimum {minimum}-token prefill")
            tile = max(minimum, tile // 2 // page * page)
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
        if self.execution_requested["speculative_method"] is not None:
            self._load_dflash_weights(config)
            return
        try:
            self._load_dflash_weights(config)
            self._check_draft_room(config)
        except (ValueError, torch.cuda.OutOfMemoryError) as exc:
            self.dflash_layout = self.dflash_model = None
            object.__setattr__(config, "enable_gdn_replayssm", self.execution_requested["enable_gdn_replayssm"])
            disable_dflash(config, self.execution_fallbacks, str(exc))
        else:
            logger.info_rank0(f"DFlash2 enabled with {config.speculative_draft_model_path}")

    def _load_dflash_weights(self, config: EngineConfig) -> None:
        from bigrabbit.speculative.dflash_cache import DFlashLayout
        from bigrabbit.speculative.dflash_model import DFlashModel, read_dflash_config

        draft = read_dflash_config(config.speculative_draft_model_path)
        target = config.model_config
        if (draft.hidden_size != target.hidden_size or draft.vocab_size != target.vocab_size
                or draft.num_target_layers not in (None, target.num_layers)):
            raise ValueError("DFlash checkpoint dimensions do not match the target model")
        if not getattr(self.model, "supports_draft_features", False):
            raise ValueError("Target model does not expose DFlash context features")
        if config.speculative_num_steps >= draft.block_size:
            raise ValueError(f"DFlash checkpoint supports at most {draft.block_size - 1} draft tokens")
        if (not draft.target_layer_ids
                or any(not 0 <= layer < target.num_layers for layer in draft.target_layer_ids)
                or not 0 <= draft.mask_token_id < target.vocab_size):
            raise ValueError("DFlash context layer or mask token is outside the target model")
        self.dflash_layout = DFlashLayout(config, draft)
        self.dflash_model = DFlashModel(
            config.speculative_draft_model_path, dtype=self.dtype, device=self.device,
            dense_quant=config.dflash_dense_quant,
        )

    def _check_draft_room(self, config: EngineConfig) -> None:
        """Before loading target weights, make sure a single request still fits with the drafter."""
        from bigrabbit.kvcache.runtime_pool import granularity

        room = self._startup_room(config)
        if config.dense_split != (0, 0):
            ffn = self.model.feed_forwards(config.model_config)
            groups = ffn.groups - 1 if config.dense_split is None else sum(config.dense_split)
            room += ffn.freed(groups, granularity(self.device))
        if config.dense_split is None and config.runtime_cache_gib is AUTO_RUNTIME:
            # Automatic sizing may shorten the context to 1K before asking for more space.
            minimum = config.max_seq_len_override or min(1024, config.max_seq_len)
            need = self._start_need(config, 1, whole=False, context=minimum) + _SPLIT_PADDING_BYTES
        else:
            need = self._startup_history(config, 1)
        if need > room:
            raise ValueError("insufficient GPU memory for the drafter and one target request")

    def _resolve_host_budget(self, config: EngineConfig) -> None:
        # Resolve after loading host banks, before charging transfers or probing capacity.
        if config.kv_placement not in HOST_PLACEMENTS or config.prefix_cache_host_gib is not None:
            return
        from bigrabbit.kvcache.prefix_store import host_budget_bytes

        host_bytes = host_budget_bytes(config, self.tp_cpu_group if config.tp_info.size > 1 else None)
        placement = resolve_kv_placement(self._pool_cls, self.execution_requested["kv_placement"],
                                         config.kv_soft_limit, host_enabled=host_bytes > 0)
        object.__setattr__(config, "prefix_cache_host_gib", host_bytes / (1 << 30))
        object.__setattr__(config, "kv_placement", placement)
        # The effective budget is logged once the host cache is actually built
        # (text_execution._bind_cache), covering explicit values and every placement.

    def _tp_min(self, value: int) -> int:
        if self.config.tp_info.size == 1:
            return value
        limit = torch.tensor([value], dtype=torch.int64)
        torch.distributed.all_reduce(limit, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group)
        return int(limit.item())

    def _capacity(self, config, *, cache_size=None, context=None):
        from bigrabbit.kvcache.runtime_pool import granularity

        local = partial(self._expert_workspace_bytes, config, cache_size=cache_size)
        if config.tp_info.size > 1 and getattr(self, "expert_method", None) is not None:
            # Uneven expert shards need different workspace. Agree once per cache size,
            # before any search can take a different number of steps on another rank.
            size = config.moe_cache_size if cache_size is None else cache_size
            if getattr(self, "_tp_workspace_size", None) != size:
                costs = torch.tensor([local(n) for n in range(1, _COUNT_BOUND + 1)], dtype=torch.int64)
                torch.distributed.all_reduce(costs, op=torch.distributed.ReduceOp.MAX, group=self.tp_cpu_group)
                self._tp_workspace_size, self._tp_workspace = size, costs.tolist()
            prices = self._tp_workspace

            def workspace(n):
                return prices[n - 1]
        else:
            workspace = local
        return RuntimeCapacity(config, self._pool_cls, self.dflash_layout, granularity(self.device),
                               self.tables, self._peak_sampling_bytes, workspace, context)

    def _set_runtime_plan(self, config, budget, limits, default):
        count = limits["max_running_requests"]
        limits.update(requested_running_requests=config.max_running_req, default_running_requests=default,
                      requested_context_tokens=self.requested_context_tokens,
                      model_context_tokens=self.model_context_tokens)
        self.runtime_limits = limits
        self._runtime_auto = config.runtime_cache_gib is AUTO_RUNTIME
        object.__setattr__(config, "runtime_cache_gib", budget / (1 << 30))
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        object.__setattr__(config, "max_running_req", count)
        if config.cuda_graph_bs is None:
            object.__setattr__(config, "cuda_graph_max_bs", graph_rows(config, count))
        for attr, value in self._pool_cls.config_overrides(config).items():
            object.__setattr__(config, attr, value)

    def _resolve_runtime(self, config: EngineConfig, expert_bytes: int,
                         available: int | None = None) -> None:
        """Size request storage alongside explicit expert banks or resident model weights."""
        plan = self._capacity(config)
        room = self._tp_min(self._runtime_available(config, expert_bytes))
        if config.runtime_cache_gib is not AUTO_RUNTIME:
            budget = int(config.runtime_cache_gib * (1 << 30))
            limits = plan.limits(budget, room - budget, requested=config.max_running_req)
        elif self._runtime_grows:
            # Only addresses span the full budget. Map the minimum until actual peaks are known.
            count = self._fit_start(config, available)
            plan = self._capacity(config)
            budget = available // plan.g * plan.g
            room = budget + plan.execution(count, budget)
            limits = plan.limits(budget, room - budget, requested=count)
        else:
            if available is not None:
                room = min(room, available)
            budget, limits = plan.automatic(room, limit=config.max_running_req or MAX_AUTO_RUNNING,
                                            fill=available is not None)
        if config.runtime_cache_gib is AUTO_RUNTIME:
            rows = limits["max_running_requests"]
            # Don't let speculative graphs use space promised to a full history.
            floor = plan.minimum(rows) if self._runtime_grows else limits["context_floor_bytes"]
            self._shared_cache_initial = min(budget, max(floor, plan.capture_bytes(rows)))
        self._runtime_execution = room - budget
        self._set_runtime_plan(config, budget, limits, limits["max_running_requests"])

    def _arena_headroom(self, config) -> int:
        """With a prefill arena the activation headroom (1 - memory_ratio of the baseline) can
        hold expert slots too, so the common cache's addresses must reach it: otherwise the
        cache stops at the old ceiling and the arena's share never becomes expert slots."""
        return self._baseline_free - int(config.memory_ratio * self._baseline_free)

    def _plan_shared_cache(self, config, capacity: int, minimum: int) -> None:
        """Protect the expert floor. Idle blocks are lent back after probing execution."""
        plan = self._capacity(config, cache_size=capacity)
        # Execution may borrow the ratio headroom, except for the driver reserve.
        resident = self._tp_min(self._runtime_available(config, 0))
        room = resident + self._arena_headroom(config) - _EXPERT_RESERVE_BYTES
        minimum = -self._tp_min(-minimum)
        requested = config.max_running_req
        if requested is None:
            budget = plan.compact(room - minimum)
            default = plan.limits(budget, room - minimum - budget)["max_running_requests"]
        else:
            default = requested
        ceiling = None if config.runtime_cache_gib is AUTO_RUNTIME else int(config.runtime_cache_gib * (1 << 30))
        size = partial(plan.automatic, room, reserved=minimum, ceiling=ceiling, resident_limit=resident)
        budget, limits = size(limit=default)
        if requested is None and config.wide_admission and (wide := _wide_rows(limits)) > default:
            budget, limits = size(limit=wide)
        self._fill_limit = min(budget + minimum, resident)
        self._shared_cache_room = room
        rows = limits["max_running_requests"]
        self._request_floor = plan.minimum(rows)
        initial = max(self._request_floor, plan.capture_bytes(rows))
        self._shared_cache_initial = min(self._fill_limit, minimum + initial)
        self._set_runtime_plan(config, budget + minimum, limits, default)

    def _init_runtime(self, config: EngineConfig, available: int) -> None:
        """--runtime-cache-gib: one set of physical blocks behind the target KV, GDN states and
        records and the drafter's history. Page and slot counts only size the address space
        the whole runtime could fill; memory is mapped as units are allocated."""
        from bigrabbit.kvcache.runtime_pool import PhysicalBlocks

        available = self._tp_min(available)
        if self.runtime_limits is None:
            self._resolve_runtime(config, 0, available=available)
        budget = int(config.runtime_cache_gib * (1 << 30))
        if budget > available:
            raise ValueError(
                f"--runtime-cache-gib {config.runtime_cache_gib} needs {mem_GB(budget)}; a GPU "
                f"has only {mem_GB(available)} left after weights and experts")
        initial = getattr(self, "_shared_cache_initial", budget)
        self.runtime = PhysicalBlocks(initial, self.device, self.stream, capacity_bytes=budget)
        self.runtime.limits = self.runtime_limits
        self.num_pages = self._capacity(config).address_pages(self.runtime.capacity_bytes)
        logger.info_rank0(f"Shared cache addresses {mem_GB(budget)} ({config.kv_placement} KV): "
                          f"{self.runtime_limits}")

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

    def _fit_runtime_rebuild(self, config: EngineConfig, gib: float, expert_bytes: int,
                             cache_size: int):
        """A new runtime total must fit beside the weights and target experts, and still hold
        the configured context and running requests; checked before anything is freed."""
        budget = int(gib * (1 << 30))
        available = self._tp_min(self._runtime_available(config, expert_bytes))
        if budget <= 0:
            raise CacheRebuildRejected(f"runtime_cache_gib must be > 0, got {gib}")
        if budget > available:
            raise CacheRebuildRejected(
                f"runtime_cache_gib {gib} needs {mem_GB(budget)}; {mem_GB(available)} is left "
                "beside the weights and experts; old cache kept, still serving")
        execution = available - budget + (self._arena_headroom(config) if self._runtime_grows else 0)
        try:
            return budget, self._capacity(config, cache_size=cache_size).limits(
                budget, execution, prior=self.runtime_limits)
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
        if self._runtime_grows:
            # The first estimate preceded backend plan allocation. Physical growth
            # is limited separately by the free memory measured after prefill.
            self._runtime_execution = self._capacity(config).execution(config.max_running_req, blocks.capacity_bytes)
            return
        asked = blocks.total_bytes
        _, expert_bytes = self._target_moe_and_expert_bytes(None)
        # _runtime_available already deducts graph memory outside the startup
        # headroom. Only return blocks for a remaining execution deficit.
        room = self._tp_min(self._runtime_available(config, expert_bytes))
        plan = self._capacity(config)
        rows = config.max_running_req
        cost = plan.execution(rows, blocks.capacity_bytes)
        # Keep room for the admitted rows during the prefill probe. Only the
        # excess beyond that working set is available for extra history later.
        target = plan.minimum(rows) if self._runtime_auto else asked
        change = (min(target, room - cost) - asked) // blocks.granularity
        change = max(change, -self._releasable_blocks())
        self._runtime_execution = room - asked - change * blocks.granularity
        self._resize_runtime(config, change, "stays in the CUDA graph pools" if change < 0 else "after capture")
        blocks.graph_slack_bytes = max(0, asked - blocks.total_bytes)

    def _request_budget(self, budget: int) -> int:
        """Exclude the experts' non-reclaimable slots from the common budget."""
        return budget - self.moe_offload_cache.owned_bytes if _elastic_experts(self.config) else budget

    def _plan_readout_tile(self):
        """Agree on a private prefill size after startup or a runtime cache resize."""
        budget = self._request_budget(self.runtime.total_bytes)
        tile = self._capacity(self.config).readout_tile(budget, self.config.max_extend_tokens)
        self.runtime.limits["readout_tile_tokens"] = self._tp_min(tile)

    def _releasable_blocks(self):
        blocks = self.runtime
        spare = self._request_budget(blocks.total_bytes) - self.runtime_limits["context_floor_bytes"]
        return self._tp_min(min(len(blocks.free), max(0, spare // blocks.granularity)))

    def _resize_runtime(self, config: EngineConfig, change: int, why: str) -> None:
        """Take ``change`` more blocks into the runtime, or give ``-change`` free ones back to the
        device, and re-derive its limits. Never above the startup concurrency: the page table,
        the dummy row, scratch rows and graphs were all sized for it."""
        blocks, started = self.runtime, self.runtime_limits
        asked = blocks.total_bytes
        budget = asked + change * blocks.granularity
        size, _ = self._target_moe_and_expert_bytes(None)
        try:
            limits = self._capacity(config, cache_size=size or None).limits(
                self._tp_min(self._request_budget(budget)), self._runtime_execution,
                requested=started["max_running_requests"], addresses=blocks.capacity_bytes)
        except ValueError as error:
            raise ValueError(f"{error}: of the {mem_GB(asked)} asked, "
                             f"{mem_GB(asked - budget)} {why}") from error
        limits = {**started, **limits}
        if change > 0:
            blocks.grow(change)
        else:
            blocks.release_free(-change)
        blocks.limits = self.runtime_limits = limits
        object.__setattr__(config, "runtime_cache_gib", budget / (1 << 30))  # what rebuilds check
        object.__setattr__(config, "max_running_req", limits["max_running_requests"])
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        self.max_seq_len = min(self.max_seq_len, limits["context_tokens"])
        part = f" of the {mem_GB(asked)} asked: {mem_GB(asked - budget)}" if change < 0 else ""
        logger.info_rank0(f"Shared runtime holds {mem_GB(budget)}{part} {why}: {limits}")

    def _replace_runtime(self, config: EngineConfig, budget: int, limits: dict) -> None:
        """Swap the physical blocks under idle pools, which re-create their views on them."""
        from bigrabbit.kvcache.runtime_pool import PhysicalBlocks

        self.runtime = PhysicalBlocks(budget, self.device, self.stream)
        self.runtime.limits = self.runtime_limits = limits
        object.__setattr__(config, "runtime_cache_gib", budget / (1 << 30))
        object.__setattr__(config, "max_seq_len_override", limits["context_tokens"])
        self.num_pages = self._capacity(config).address_pages(self.runtime.total_bytes)
        if self.kv_cache.needs_rebind_on_rebuild:
            self.model.mark_for_rebind()
        self.kv_cache.rebuild(self.num_pages + 1, runtime=self.runtime)
        if self.linear_state_pool is not None:
            self.linear_state_pool.rebuild(self._runtime_state_slots(config), runtime=self.runtime)
        if self.elastic_ffn is not None:
            self.elastic_ffn.bind(self.runtime)

    def _runtime_state_slots(self, config: EngineConfig) -> int:
        """State slots the runtime could hold, plus the padding sink."""
        return self.runtime.capacity_bytes // self._capacity(config).layout.unit_bytes("states") + 1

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
        if config.dense_split != (0, 0):
            self._split_feed_forwards(config)
        model_state = self.model.state_dict()
        if config.use_dummy_weight:
            return _make_dummy_weight_state_dict(
                model_state, device=self.device, host_weights=self._host_weight_names)
        if config.stream_layers:
            from bigrabbit.runtime.dense import build_dense_stream
            from bigrabbit.runtime.shards import ShardReader

            build = partial(build_dense_stream, backend=config.stream_backend, device=self.device,
                            open_reader=partial(ShardReader, config.model_path, torch.device("cpu")))
            self.dense_stream = self.model.setup_dense_stream(config.stream_layers, build)
        # _materialize casts each loaded tensor to its model-param dtype (model_state), so
        # models declaring per-tensor dtypes (e.g. DSV4's mixed fp8/fp32/bf16) are preserved;
        # offload models exclude experts (served from the offload cache, not dense weights).
        # Streamed layers are staged in host memory, so the reader stays on the CPU.
        stream = self.dense_stream or self.split_ffn
        return _materialize_loaded_weight_state_dict(
            model_state,
            load_weight(
                config.model_path,
                self.device if stream is None else torch.device("cpu"),
                include_moe_experts=not is_offload_moe_backend(config.moe_backend)
                and not has_expert_weight_override(config.model_config.expert_quant),
                dense_precision=config.model_config.dense_precision,
                model_config=config.model_config,
                skip_names=self.dense_stream.checkpoint_keys if self.dense_stream is not None else frozenset(),
            ),
            device=self.device,
            host_weights=self._host_weight_names,
            stream=stream,
        )

    def _split_feed_forwards(self, config: EngineConfig) -> None:
        """Give the last channels of every feed-forward to host memory, before any weight loads:
        as many as --dense-split asks, or as few as the start needs. The latter come back while
        the runtime pool has room for them."""
        from bigrabbit.kvcache.runtime_pool import granularity
        from bigrabbit.models.gguf.types import bench_key
        from bigrabbit.moe.benchbw import dense_speeds
        from bigrabbit.moe.cpu_executor import bind_cpus
        from bigrabbit.runtime.dense_ffn import ElasticFeedForwards, SplitFeedForwards
        from bigrabbit.runtime.dense_split import DenseSplit, copy_rows, plan_split

        ffn = self.model.feed_forwards(config.model_config)
        freed = partial(ffn.freed, block=granularity(self.device))
        short = (self._startup_history(config, config.max_running_req) - self._startup_room(config)
                 if config.dense_split is None else 0)
        if config.dense_split is None and short <= 0:
            return
        if config.dense_split is None and config.runtime_cache_gib is AUTO_RUNTIME:
            self._runtime_grows = True
            # Prompts in longer pieces were no faster, and the pieces' memory is the runtime's.
            self._asked_extend = min(config.max_extend_tokens, 4096)
            images = get_mm_processor(config.model_path, config.text_model_only, config.mmproj)
            self._asked_image = images.max_image_tokens if images is not None else 0
            room, most = self._startup_room(config) - _SPLIT_PADDING_BYTES, freed(ffn.groups - 1)
            rows = self._fit_start(config, room + most, sizing_split=True)
            if config.speculative_graphs:
                self._draft_graph_limit = self._fit_draft_graphs(config, rows, room, ffn)
            short = self._start_need(config, rows) - room
            if short > most >= self._start_need(config, 1, whole=False) - room:
                short = most  # with every weight away, prompts and images in smaller pieces
            short = max(short, 1)
        speeds = dense_speeds(bench_key(ffn.types), self.device.index, self.cpu_pool)
        if config.dense_split is None:
            split = plan_split(short, freed, ffn.groups - 1, speeds)
            why = f"the GPU is {mem_GB(short)} short"
        else:
            split = DenseSplit(*config.dense_split, copy_rows(*config.dense_split, speeds))
            why = "--dense-split"
        bind_cpus(self.cpu_pool["cpus"])  # as for the host expert banks: pages on the GPU's node
        if config.dense_split is None:
            self.split_ffn = self.elastic_ffn = ElasticFeedForwards(self.model, ffn, split, self.device, self.stream)
        else:
            self.split_ffn = SplitFeedForwards(self.model, ffn, split, self.device)
        self._split_status = dict(copy=split.copy, cpu=split.cpu, copy_rows=split.copy_rows, groups=ffn.groups,
                                  model_context_tokens=self.model_context_tokens,
                                  short_bytes=short, host_bytes=self.split_ffn.stream.host_bytes,
                                  device_bytes=self.split_ffn.stream.device_bytes, speeds=speeds)
        logger.info(f"Dense split {split.copy}+{split.cpu} ({why}): of the {ffn.groups} groups of every "
                    f"feed-forward {split.copy} are copied to the GPU in each step and {split.cpu} computed by "
                    f"the CPU; steps of {split.copy_rows} or more tokens copy all. Measured speeds: {speeds}")

    def _fit_start(self, config: EngineConfig, room: int, *, sizing_split=False) -> int:
        """Size the split for short requests, then admit what fits after loading."""
        # The padding row can straddle fewer blocks at a larger count or context.
        # Neither total cost is monotone. Only shorten an automatic context.
        if self.context_chosen or config.max_seq_len_override is None:
            context = config.max_seq_len
            while context > 1024 and self._start_need(config, context=context) > room:
                context = (context - 1) // 1024 * 1024
            if context < config.max_seq_len:
                self.context_chosen = True
                object.__setattr__(config, "max_seq_len_override", context)
        most = min(config.running_bound, _COUNT_BOUND)
        if sizing_split and config.max_running_req is None:
            most = self._capacity(config).short_rows()
        return next((n for n in range(most, 1, -1) if self._start_need(config, n) <= room), 1)

    def _fit_draft_graphs(self, config: EngineConfig, rows: int, room: int, ffn) -> int:
        """Fit graphs beside the admitted rows, keeping weights on the GPU at idle when possible.
        Larger batches still draft and verify eagerly."""
        from bigrabbit.kvcache.runtime_pool import granularity

        limit, block = draft_graph_rows(config, rows), granularity(self.device)

        def need(size: int) -> int:
            return self._start_need(config, rows, draft_graphs=size) - room

        def missing(size: int) -> int:
            short = need(size)
            away = next((n for n in range(1, ffn.groups) if ffn.freed(n, block) >= short), ffn.groups - 1)
            return (self._start_need(config, rows, idle=True, draft_graphs=size) - room
                    + ffn.returning(away, block) - ffn.freed(away, block))

        fitting = bisect_right(range(1, limit + 1), ffn.freed(ffn.groups - 1, block), key=need)
        # Real starts took 230 to 530 MiB less than the estimate, the most with 64 requests: what lacks
        # less than 300 stays as it is.
        if fitting and missing(fitting) > 300 << 20:
            fitting = bisect_right(range(1, fitting + 1), 0, key=missing) or fitting
        return fitting

    def _start_need(self, config: EngineConfig, rows: int | None = None, whole: bool = True,
                    idle: bool = False, draft_graphs: int | None = None, context: int | None = None) -> int:
        """What a start with this context and ``rows`` requests at once, by default the short batch, takes
        of --memory-ratio's share: the smallest runtime (``idle``: for one request of a prompt piece),
        and what does not fit outside the share of the request buffers, the graphs, the larger of the
        longest prompt piece and image (not ``whole``: the shortest piece) and the reserve."""
        model, context = config.model_config, context or config.max_seq_len
        plan = self._capacity(config, context=context)
        rows = rows or plan.short_rows()
        runtime = plan.minimum(rows)
        execution = plan.execution(rows, runtime)
        if idle:
            runtime = self._capacity(config, context=min(self._asked_extend, context)).minimum(1)
        ffn, tile = self.model.feed_forwards(model), min(self._asked_extend if whole else 1, context)
        prefill = ffn.prefill_bytes(tile)
        if config.kv_dtype in ("int8", "int4"):
            # Both quantized prefills restore the history to the compute dtype first
            # (int8 or packed int4 -> bf16), so the peak is the same.
            from bigrabbit.attention.triton import int8_prefill_bytes

            prefill = max(prefill, int8_prefill_bytes(model, tile, context))
        if self.dflash_model is not None:  # the outputs of the target's layers that the drafter reads
            prefill += self.dtype.itemsize * model.hidden_size * len(self.dflash_model.target_layer_ids) * tile
        if whole and self._asked_image:
            prefill = max(prefill, self.model.encode_bytes(min(self._asked_image, context)))
        if draft_graphs is None:
            draft_graphs = self._draft_graph_limit or 0
        graphs = graph_bytes(config, rows, ffn.graph_mib, draft_graphs)
        beside = execution + graphs + 4 * model.vocab_size * rows + prefill + _RUNTIME_RESERVE_BYTES
        return runtime + max(0, beside - self._arena_headroom(config))

    def _startup_room(self, config: EngineConfig) -> int:
        """What every weight on the GPU would leave of --memory-ratio's share. The meta model
        declares its weights at their loaded size."""
        weights = sum(t.nbytes for name, t in self.model.state_dict().items()
                      if name not in self._host_weight_names)
        room = _startup_kv_budget(config.memory_ratio, self._baseline_free, self._sync_get_memory()[0])
        return room - weights - transfer_device_bytes(config)

    def _startup_history(self, config: EngineConfig, count: int | None) -> int:
        """Use the same minimum as admission before deciding whether weights must move."""
        plan = self._capacity(config)
        if config.runtime_cache_gib is AUTO_RUNTIME:
            count = count or 1
            budget = plan.minimum(count)
        else:
            budget = int(config.runtime_cache_gib * (1 << 30))
            count = plan.limits(budget, math.inf, requested=count)["max_running_requests"]
        # Graph-private allocations and split-weight padding are only known after loading.
        return budget + plan.execution(count, budget) + ((48 + 2 * count) << 20)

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
        rows = config.verify_rows(max(running, graph_rows(config, running), 1))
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

        # Rebuilds recapture the original graph sizes even after lowering admission.
        running = self.tables.dummy if self.tables is not None else config.max_running_req
        spec = self._expert_workspace_spec(config, running)
        if not spec:
            return
        workspace = {name: torch.empty(shape, dtype=dtype, device=self.device)
                     for name, (shape, dtype) in spec.items()}
        self.expert_workspace_bytes = sum(t.nbytes for t in workspace.values())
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
            self._resolve_host_budget(config)
            self._expert_cache_bytes = _expert_cache_price(config, banks, self.device)
            self._bind_experts(config, list(iter_offload_moe_layers(self.model)),
                               banks.quant_format, banks.format_state)
            self.expert_shared_bytes = sum(t.numel() * t.element_size()
                                           for t in banks.shared.values())
            cache_options = config.offload_cache_options
            capacity = config.model_config.num_moe_layers * config.model_config.num_experts
            if banks.quant_format == "nvfp4_marlin":
                capacity = min(capacity, MARLIN_MAX_CACHE_SIZE)
            if config.moe_cache_auto:
                from bigrabbit.engine.cache_budget import max_pages, net_cache_budget_bytes

                room = net_cache_budget_bytes(config.memory_ratio, self._baseline_free,
                                               self._weights_bytes, self.expert_shared_bytes)
                size = self._tp_min(min(capacity, max_pages(self._expert_cache_bytes,
                                                           room + self._arena_headroom(config))))
                minimum = len(set(banks.pool_of_layer or [0])) * _pool_floor(config)
                if size < minimum:
                    raise ValueError(f"common cache holds {size} expert slots; "
                                     f"{minimum} are required for execution")
                self._plan_shared_cache(config, size, self._expert_cache_bytes(minimum))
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
                    blocks=self.runtime, owned=minimum)
            else:
                cache.set_bank_sources(banks.sources, layer_residency=banks.layer_residency)
            if banks.pool_of_layer is not None:
                ranges = ", ".join(
                    f"pool {p}: {n} layers, slots {o}-{o + size - 1}" for p, (n, o, size)
                    in enumerate(zip(cache._pool_layers, cache.pool_offsets, cache.pool_sizes)))
                logger.info_rank0(f"Expert slot cache: {cache.num_pools} pool(s); {ranges}")
            cache.set_alphas(banks.gate_up_alpha, banks.down_alpha)
            cache.set_shared(banks.shared)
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
        max_tokens = config.verify_rows(max(config.max_running_req, graph_rows(config, config.max_running_req), 1))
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
        """The target slot count and its total bytes across all expert pools."""
        cache = self.moe_offload_cache
        target_moe = moe_cache_size if moe_cache_size is not None else (cache.cache_size if cache else 0)
        if cache is None or not target_moe:
            return target_moe, 0
        return target_moe, cache.slots_bytes(target_moe)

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
        target_moe, expert_bytes = self._target_moe_and_expert_bytes(moe_cache_size)
        gib = config.runtime_cache_gib if runtime_cache_gib is None else runtime_cache_gib

        def check_budget():
            return self._fit_runtime_rebuild(config, gib, expert_bytes, target_moe)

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
            self._fit_prefill(config)
            self._plan_readout_tile()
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
                self.encode_images(batch)
                with self.prefill_scope(batch) if batch.has_prefill else contextlib.nullcontext():
                    self.embed_images(batch)
                    logits = forward_model(self.model)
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
            # Only the forward runs inside this arena. The drafter and rejection
            # sampler use the execution space outside it.
            retained = 4 * rows * self.config.model_config.vocab_size if verify else 0
        else:
            # Include the whole admitted wave, even when a loan extends it past wave_tokens.
            retained = (rows + wave.decode_rows) * self._prefill_retained_bytes(self.config)
            retained += wave.sampling_bytes
            rows = min(rows, wave.tile_tokens) + wave.decode_rows
            if wave.decode_rows:
                # A merged group can need a new whole segment while the previous
                # tile's buffers are still live, even for just one extra decode row.
                slope += self._largest_segment_per_row
        return _arena_need(math.ceil(base + rows * slope) + self._prefill_history_bytes + retained)

    @contextlib.contextmanager
    def prefill_scope(self, batch: Batch | None, scratch: int = 0):
        """Run eager activations of a batch (None: a whole wave, or an image encoder's
        ``scratch`` bytes) on the prefill arena, claiming the expert slots they need first;
        the claim stays until return_prefill."""
        arena = self.prefill_arena
        if arena is None:
            yield
            return
        need = arena.live + _arena_need(scratch) if scratch else arena.size
        if batch is not None and not arena.borrowed:
            need = arena.live + self.prefill_bytes(batch.input_ids.numel(), verify=batch.is_speculative_verify)
            if not batch.is_speculative_verify:
                # The single-sequence probe includes one logits row. Each other request needs its own.
                need += (batch.size - 1) * self.config.model_config.vocab_size * self.dtype.itemsize
        if need > arena.claimed:
            arena.claimed = self.moe_offload_cache.claim_prefill(need)
        with arena.route():
            if scratch:  # Tensors cut from one segment reuse its holes; whole segments could not.
                torch.empty(scratch, dtype=torch.uint8, device=self.device)
            yield
        if scratch:
            arena.trim()

    def can_recover_oom(self, exc: BaseException) -> bool:
        if self.config.tp_info.size > 1 or exc.__context__ is not None:
            return False  # peers may still be in a collective, or cleanup itself failed
        if isinstance(exc, torch.OutOfMemoryError):
            return True
        # TVM FFI can map both arena and CUDA allocator failures to Python's MemoryError.
        if type(exc) is not MemoryError:
            return False
        arena = self.prefill_arena
        return (arena is not None and arena.denied) or str(exc).startswith("CUDA out of memory.")

    def abort_forward(self) -> None:
        """After device synchronization, drop partial features and finish submitted CPU work."""
        if self.dflash is not None:
            self.dflash.context.clear_features()
        with torch.cuda.stream(self.stream):
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.abort_forward()
            elif self.cpu_moe_executor is not None:
                self.cpu_moe_executor.drain()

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

        return self._finish_logits(batch, batch.reqs, logits[:batch.size], args)

    def _finish_logits(self, batch: Batch, reqs: list[Req], logits: torch.Tensor,
                       args: BatchSamplingArgs) -> ForwardOutput:
        gpu = cpu = values = error = None
        if batch.prefill_only:
            if self.config.tp_info.is_primary():
                values, error = self.ctx.dmi.prefill_readout(batch, reqs, logits)
        else:
            self.ctx.dmi.final_logits(batch, reqs, logits)
            gpu = self.sampler.sample(logits, args).to(torch.int32)
            cpu = gpu.to("cpu", non_blocking=True)
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(self.device))
        return ForwardOutput(gpu, cpu, done, readout=values, readout_error=error)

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
            gather_image_embeddings(batch, self.device)

    def encode_images(self, batch: Batch) -> None:
        """Encode new images one at a time before anything of their prefill is allocated, so
        the encoder's scratch and the prefill's activations take turns in the same memory."""
        for req in batch.prefill_reqs:
            for item, *_ in image_spans(req):
                if item.embeddings is None:
                    with self.prefill_scope(None, math.ceil(self._image_scratch * item.num_tokens)):
                        encode_image(item, self.model, self.device)

    def begin_layer_group_prefill(self, batch: Batch):
        """Embed one eager decode, prefill, or mixed layer-group state."""
        self.embed_images(batch)
        with self.ctx.forward_batch(batch):
            return self.model.begin_layer_group_prefill(batch.input_ids)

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
                speculative_max_requests=config.speculative_max_requests if steps else None,
                speculative_phase=(config.speculative_phase if layered else "outwave") if steps else None,
                thinking_budget_ratio=(getattr(config, "thinking_budget_ratio", None)
                                       if getattr(config, "reasoning_parser", None)
                                       or getattr(config, "segmented", False) else None),
                cuda_graph=dict(
                    batch_sizes=list(runner.graph_bs_list),
                    speculative=runner.speculative is not None,
                    speculative_max_bs=runner.speculative.batch_sizes[-1] if runner.speculative else 0,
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
        if self.split_ffn is not None:
            status["dense_split"] = self._split_status | {"context_tokens": self.max_seq_len}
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
        return self._finish_logits(batch, selected_reqs, logits, selected_args)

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

    def _fit_prefill(self, config, shrink: bool = False) -> None:
        """Size the prefill tile and the images, then lend what the runtime has free to the weights."""
        weights = self.elastic_ffn
        if weights is not None:  # with 3 layers all on the GPU a prefill needs as much as with more
            weights.lend(weights.available_loan_slots(limit=3))
        # A rebuild may use the reserve: its pool is at full size, and the last few MiB would cost a shorter tile.
        self._fit_prefill_tile(config, shrink, _RUNTIME_RESERVE_BYTES if shrink and self._runtime_grows else 0)
        self._fit_image(config, shrink)
        if shrink and not _elastic_experts(config):
            self._grow_runtime(config)
        if weights is not None:
            weights.lend(weights.available_loan_slots())
            logger.info(f"Feed-forward weights: {weights.lent_slots} of {len(weights.layers)} layers start "
                        "all on the GPU; the others and the requests take turns in its memory"
                        + ("; a smaller --max-seq-len-override keeps more of these weights there and is faster"
                           if weights.lent_slots < len(weights.layers) else ""))
        if self.context_chosen:
            logger.warning("No context was given and the model's "
                           f"{self.model_context_tokens} tokens do not fit on this GPU: "
                           f"the context is {self.max_seq_len} tokens")

    def _grow_runtime(self, config) -> None:
        """Give the runtime, up to memory_ratio's share, what the graphs and the largest prefill or
        image leave of the GPU."""
        blocks, room = self.runtime, self._sync_get_memory()[0] - self._prefill_peak_bytes
        if self._runtime_grows:
            sampling = self._peak_sampling_bytes(config.max_running_req)
            self._probe_prefill(config.max_extend_tokens, beside=sampling)
            room = min(room, torch.cuda.mem_get_info(self.device)[0] - _RUNTIME_RESERVE_BYTES)
            torch.cuda.empty_cache()
        else:
            room = min(room, self._runtime_execution - self.runtime_limits["execution_bytes"])
        room = min(room, blocks.capacity_bytes - blocks.total_bytes)
        count = self._tp_min(max(0, room // blocks.granularity))
        if not self._runtime_grows:
            if not count:
                return
            self._runtime_execution -= count * blocks.granularity
        self._resize_runtime(config, count, "beside the graphs and prefill")

    def _make_prefill_room(self, config, missing: int, high: int, per_request: float) -> bool:
        """The minimum tile missed the estimate. Give back optional graphs
        first, then reprice the concurrency limit with the now fixed padding row."""
        if self.graph_runner.speculative is not None:
            self._destroy_graphs()
            self._speculative_max_bs = None
            self._capture_graphs(config, self._baseline_free, graph_bs_limit=0)
            logger.warning_rank0("Running speculative decoding without graphs to fit prefill")
            return True

        blocks, plan, count = self.runtime, self._capacity(config), config.max_running_req
        backed = self._tp_min(self._request_budget(blocks.total_bytes))
        pinned = backed - self._tp_min(len(blocks.free)) * blocks.granularity

        def execution(rows):
            return self._peak_sampling_bytes(rows) + int(min(rows, high) * per_request)

        def cost(rows):
            return max(pinned, plan.minimum(rows)) + execution(rows)

        budget = backed + execution(count) - missing
        rows = bisect_right(range(1, count), budget, key=cost)
        if not rows:
            return False
        self._request_floor = plan.minimum(rows)
        blocks.release_free((backed - max(pinned, self._request_floor)) // blocks.granularity)
        self.runtime_limits["max_running_requests"] = rows
        object.__setattr__(config, "max_running_req", rows)
        return True

    def _fit_prefill_tile(self, config, shrink: bool = False, reserve: int = 0) -> None:
        """Shared runtime or wave: the largest prefill tile, up to
        --max-extend-tokens, whose activation peak fits the memory left beside the runtime,
        weights, experts, the sampling rows that can run alongside prefill and ``reserve``.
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
        sampling = self._peak_sampling_bytes(config.max_running_req)
        # A pool filled after probing lends its activation blocks to weights.
        # Keep sampling outside those blocks when sizing a non-wave prefill.
        separate = (config.speculative_phase == "outwave" if wave
                    else not (_elastic_experts(config) or self._runtime_grows))
        verify = sampling - self._ordinary_sampling_bytes(config.max_running_req) if separate else 0
        budget = self._baseline_free - sampling - self._prefill_history_bytes - reserve
        budget += verify
        # The user's --max-extend-tokens bounds every refit; earlier fits only narrowed it.
        self._asked_extend = getattr(self, "_asked_extend", config.max_extend_tokens)
        ps = config.page_size
        text_limit = min(self._asked_extend, self.max_seq_len)
        minimum = self._minimum_prefill_tile(config)
        if text_limit < minimum:
            raise ValueError(f"the prefill cap is {text_limit} tokens. Set --max-prefill-length to at least "
                             f"{minimum} tokens for this configuration and check the context length")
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
                    if _elastic_experts(config):
                        free = self._baseline_free - self._synced_used_bytes()
                        missing = self._shared_reserve(config) + self._prefill_history_bytes - free
                        if self._make_prefill_room(config, max(1, missing), high, 0):
                            return self._fit_prefill_tile(config)
                    raise ValueError("a one-token prefill probe does not fit execution memory")
                # Only one row was measurable. Confirm the minimum tile below.
                high, large, peak_b = minimum, 1, peak_a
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

        # Only a startup constraint. The online wave accounts for the filled
        # pool itself and can reuse verification space outside a verify step.
        held = verify + _EXPERT_RESERVE_BYTES if _elastic_experts(config) else 0
        concurrent = 0 if held else verify

        def available():
            free = budget - held - self._synced_used_bytes()
            return _wave_room(free) if wave else free

        def padded(size):  # available() holds the margin of a wave, the probe below that of elastic weights
            return size if wave or self.elastic_ffn is not None else _arena_need(size)

        def estimate(rows):
            # The measured slope already includes linear workspace growth. Add only its jumps.
            extra = max(0, self._prefill_workspace_bytes(rows)
                        - workspace_a - (rows - small) * workspace_slope)
            return padded(base + rows * per_token + extra)

        # Use the same allocator margin when choosing the tile and checking it.
        # Only the image probe may end within a page.
        room = available()
        unit = 1 if config.image_prefill_bound else ps
        tile = bisect_right(range(unit, high + 1, unit), room, key=estimate)
        fitted = tile > 0
        tile = max(tile * unit, minimum)

        while True:
            peak = self._probe_prefill(tile, beside=sampling + reserve if self.elastic_ffn is not None else 0)
            remaining = available()
            required = None
            if peak is not None:
                required = peak + tile * retained
                if wave:  # Admission uses the fitted line even below the smallest probe.
                    required = max(required, base + tile * per_token)
                peak_bytes = max(padded(required), concurrent)
                if peak_bytes <= remaining:
                    break
                # A successful probe can exceed the estimate by a few blocks.
                # Settle that measured difference before halving a working tile.
                if shrink and fitted:
                    need = prefill_release_blocks(peak_bytes, None, remaining, self.runtime.granularity, wave=wave)
                    if 0 < need <= self._releasable_blocks():
                        self._resize_runtime(config, -need, "goes to the prefill tile")
                        break
            if tile > minimum and concurrent <= remaining:
                # A runtime that was counted to leave room for the tile lacks little at most.
                tile = max(minimum, (tile * 7 // 8 if self._runtime_grows else tile // 2) // unit * unit)
                continue
            if _elastic_experts(config):
                g = self.runtime.granularity
                need = prefill_release_blocks(estimate(minimum), required, remaining, g, wave=wave)
                if self._make_prefill_room(config, need * g, high, per_request):
                    return self._fit_prefill_tile(config)
            if shrink:
                # The automatic runtime is sized before the graphs; speculative graphs can take
                # the room left for prefill (NoWAG + MTP on 24 GB: ~2.3 GiB of verify, draft and
                # commit graphs beyond the logged capture). Give free runtime blocks back for the
                # asked tile, re-derive the context and concurrency, and fit once more.
                need = prefill_release_blocks(max(estimate(high), verify), required,
                                              remaining, self.runtime.granularity, wave=wave)
                # The requested tile is a ceiling. Keep enough for the full
                # context, even if a smaller tile is all that will fit beside it.
                give = min(need, self._releasable_blocks())
                if give > 0:
                    self._resize_runtime(config, -give, "goes to the prefill tile")
                    return self._fit_prefill_tile(config, reserve=reserve)
            raise ValueError(
                f"a {tile}-token prefill does not fit the {mem_GB(max(0, remaining))} of execution "
                "memory left after runtime, weights, experts, graphs and SD workspace; "
                "lower --runtime-cache-gib (or the KV cache) or the expert cache")
        self.image_prefill_limit = tile if config.image_prefill_bound else 0
        # In a short context a single final chunk may end within a page.
        text_tile = max(minimum, min(text_limit, tile) // ps * ps)
        object.__setattr__(config, "max_extend_tokens", text_tile)
        # Keep out-of-wave sampling headroom outside the prefill activation budget.
        reserve_peak = (verify + required if _elastic_experts(config) or self._runtime_grows
                        else max(verify, padded(required)))
        self._prefill_peak_bytes = math.ceil(self._baseline_free - budget + reserve_peak)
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

    def _fit_image(self, config, shrink: bool = False) -> None:
        """The largest image served: the checkpoint's own if the encoder's scratch fits where a
        prefill runs. The runtime gives blocks for that down to one full context."""
        images = get_mm_processor(config.model_path, config.text_model_only, config.mmproj)
        if images is None:
            return
        blocks, g, elastic = self.runtime, self.runtime.granularity, _elastic_experts(config)
        tokens, price, given = min(images.max_image_tokens, self.max_seq_len), 0, 0

        def need() -> int:
            scratch = math.ceil(price * tokens)
            return _arena_need(scratch) if elastic else scratch

        # Scratch is linear in the tokens: a small image prices the largest before that must fit.
        size = max(1, tokens // 16)
        budget = self._baseline_free - self._shared_reserve(config) if elastic else self._execution_budget
        while tokens > 0:
            item, side = images.blank_image(size)
            scratch = self._probe_image(item)
            price = scratch or price
            room = budget - self._synced_used_bytes()
            if shrink and need() > room:
                give = min(div_ceil(need() - room, g), self._releasable_blocks())
                if give > 0:
                    self._resize_runtime(config, -give, "goes to the image encoder")
                    room += give * g
                    given += give * g
            if size == tokens:
                if scratch and need() <= room:
                    break
                tokens = min(tokens * 15 // 16, int(room // price)) if price else tokens // 2
            size = tokens
        else:
            tokens = side = price = 0
        self.image_limit, self._image_scratch = (tokens, side), price
        more = max(0, math.ceil(price * tokens) - self._prefill_activation_bytes)
        self._prefill_peak_bytes += more
        self._prefill_activation_bytes += more
        self._image_extra_bytes = more if elastic else given  # elastic experts take back what was given
        blocks.limits["image_token_limit"] = tokens
        torch.cuda.empty_cache()
        logger.info_rank0(f"Largest image: {tokens} of the checkpoint's {images.max_image_tokens} tokens "
                          f"({side}x{side} pixels), {mem_GB(price * tokens)} to encode")

    def _probe_image(self, item) -> float | None:
        """Encoder scratch per token across ranks, allocator padding included, or None on OOM."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        before, failed = torch.cuda.memory_reserved(self.device), False
        try:
            encode_image(item, self.model, self.device)
        except torch.OutOfMemoryError:  # No peer waits: an encoder runs no TP collective.
            failed = True
        result = torch.tensor([failed, torch.cuda.max_memory_reserved(self.device) - before])
        if self.config.tp_info.size > 1:
            torch.distributed.all_reduce(result, op=torch.distributed.ReduceOp.MAX, group=self.tp_cpu_group)
        return None if result[0] else result[1].item() / item.num_tokens

    def sampling_bytes(self, rows: int, *, rejection: bool = False) -> int:
        """FP32 logits and probabilities, plus draft and reordered target rows for rejection."""
        # One extra output row receives padding during the reorder.
        return (4 * rows + 1 if rejection else 2 * rows) * 4 * self.config.model_config.vocab_size

    def _ordinary_sampling_bytes(self, count: int) -> int:
        # The top-k and top-p combination keeps logits, probabilities and their filtered copy.
        return 3 * count * 4 * self.config.model_config.vocab_size

    def _peak_sampling_bytes(self, count: int) -> int:
        """The larger of ordinary decoding and the widest legal verification round."""
        config = self.config
        ordinary = self._ordinary_sampling_bytes(count)
        if not config.speculative_num_steps:
            return ordinary
        drafting = min(count, config.speculative_max_requests or count)
        return max(ordinary, self.sampling_bytes(config.verify_rows(drafting), rejection=True))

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
            room = ((self.prefill_arena.size - (64 << 20)) * 16 // 17 - self._prefill_history_bytes
                    - self._image_extra_bytes)
            return room, *self._wave_peak, self._prefill_retained_bytes(self.config)
        room = self._execution_budget - self._synced_used_bytes() - self._image_extra_bytes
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

    def _probe_prefill(self, tile: int, count: int = 1, beside: int = 0) -> int | None:
        """Peak bytes across ranks, or None on a single-rank OOM. With ``beside`` bytes held next to
        it, None as well when the allocator had to return segments to the driver: a prefill that
        is this short of memory does so in every layer, and takes three times as long."""
        if beside:  # the trial that decides: smaller ones left segments that do not fit it
            torch.cuda.empty_cache()
        returned = lambda: torch.cuda.memory_stats(self.device)["num_alloc_retries"]
        torch.cuda.reset_peak_memory_stats(self.device)
        retries, held = returned(), torch.empty(beside, dtype=torch.uint8, device=self.device)
        before = torch.cuda.memory_allocated(self.device)
        failed = False
        try:
            self._dummy_prefill(tile, count)
            failed = held.nbytes > 0 and returned() > retries
        except (torch.OutOfMemoryError, MemoryError) as exc:  # the latter from a kernel's own buffers
            if not self.can_recover_oom(exc):
                raise
            failed = True
        torch.cuda.synchronize(self.device)
        if failed:
            # Leave the exception scope before freeing the failed forward's tensors.
            self.abort_forward()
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


_EXPERT_PREPARE_SECONDS = 30.0
# Left free beside a runtime sized last: PyTorch took up to 100 MiB more segments while serving.
_RUNTIME_RESERVE_BYTES = 150 << 20
_SPLIT_PADDING_BYTES = 64 << 20  # Padding of split weights is known only after loading.
_EXPERT_RESERVE_BYTES = 512 << 20  # left free beside the expert cache sized last


def _wave_room(available: int) -> int:
    # Holes between live tiles and library workspaces made an exact-fit 128K wave
    # run out with 76 MiB left. Keep the same margin at startup and admission.
    return available - available // 16


def _arena_need(nbytes: int) -> int:
    """Keep segment rounding room: a mixed batch can need different sizes from the
    single-sequence probe (20 MiB segments for mid-size tensors), and the driver never
    hands out the last ~50 MiB it reports free."""
    return nbytes * 17 // 16 + (64 << 20)


def _elastic_experts(config) -> bool:
    """Automatic expert slots sharing the same physical budget as request state."""
    return config.moe_cache_auto and is_offload_moe_backend(config.moe_backend)


def _wide_rows(limits: dict) -> int:
    """Wide admission targets the history capacity at 8K, or the whole context if shorter."""
    at_context = limits["running_requests_at_context"]
    holds = at_context.get("8192", min(at_context.values(), default=0))
    return min(MAX_AUTO_RUNNING, holds)


def _pool_floor(config) -> int:
    """Slots a pool of the expert cache gets before the split by layers (``split_slots``)."""
    return config.model_config.num_experts * (
        2 if config.moe_prefill_overlap
        and config.batching_policy != "wave" else 1)


def _expert_cache_price(config, banks, device):
    """``slots -> bytes`` of the expert cache these banks fill, split into their pools."""
    from bigrabbit.engine.cache_budget import expert_cache_bytes
    from bigrabbit.kvcache.runtime_pool import granularity

    block = granularity(device) if _elastic_experts(config) else 1
    return expert_cache_bytes(banks.sources, getattr(banks, "pool_of_layer", None),
                              _pool_floor(config), block)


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
