import os
from typing import TYPE_CHECKING, Tuple

import torch
from bigrabbit.core import get_global_ctx
from bigrabbit.distributed import DistributedCommunicator, get_tp_info
from bigrabbit.moe import is_offload_moe_backend
from bigrabbit.moe.fused import fused_topk
from bigrabbit.moe.offload_cache import OffloadMoeCache, short_prefill_rows
from bigrabbit.moe.routing import mask_padded_routes, padded_rows
from bigrabbit.utils import div_even

from .base import BaseOP

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` (offload) or
# ``_run_experts`` (dense) with a precomputed routing instead of going through the
# generic softmax+top-k path.
TopK = Tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set BIGRABBIT_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("BIGRABBIT_HYBRID_OVERLAP", "1") != "0"


class MoELayer(BaseOP):
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        weight_format: str = "bf16",
    ):
        super().__init__()

        self.router = None
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._comm = DistributedCommunicator()

        tp_info = get_tp_info()
        self.tp_size = tp_size = tp_info.size
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.weight_format = weight_format
        # Bound by make_moe_layer (resident) or the engine (offload family and
        # resident formats loaded through load_expert_banks, which also sets the banks).
        self.expert_method = None
        self.expert_banks: dict[str, torch.Tensor] | None = None
        self.expert_shared: dict[str, torch.Tensor] = {}
        # The decode stream's reserved expert scratch (engine); prefill allocates its own.
        self.expert_workspace: dict[str, torch.Tensor] | None = None
        intermediate_size_per_partition = div_even(intermediate_size, tp_size)
        if allocate_experts:
            self._alloc_resident_experts(intermediate_size_per_partition)

    def _alloc_resident_experts(self, intermediate_size_per_partition: int) -> None:
        """Allocate the resident (in-GPU) expert weights for ``self.weight_format``.

        The resident sibling of the offload bank schemas; ``_resident_banks`` names
        these tensors by the format's bank names for the bound expert method.
        """
        if self.weight_format == "fp8_block":
            # Stacked block-fp8 experts + bf16 per-128x128-block inverse scales.
            from bigrabbit.kernel.triton.fp8_block_linear import FP8

            blk = 128
            n, i, h = self.num_experts, intermediate_size_per_partition, self.hidden_size
            self.gate_up_proj = torch.empty(n, 2 * i, h, dtype=FP8)
            self.gate_up_scale_inv = torch.empty(
                n, 2 * i // blk, h // blk, dtype=torch.bfloat16
            )
            self.down_proj = torch.empty(n, h, i, dtype=FP8)
            self.down_scale_inv = torch.empty(n, h // blk, i // blk, dtype=torch.bfloat16)
            return
        assert self.weight_format == "bf16", (
            f"no resident expert allocation for weight_format {self.weight_format!r}"
        )
        self.gate_up_proj = torch.empty(
            self.num_experts,
            2 * intermediate_size_per_partition,
            self.hidden_size,
        )
        self.down_proj = torch.empty(
            self.num_experts,
            self.hidden_size,
            intermediate_size_per_partition,
        )

    def _maybe_all_reduce(self, hidden_states: torch.Tensor, reduce: bool = True) -> torch.Tensor:
        """Sum the ranks' partials; ``reduce=False`` leaves this rank's partial to the caller
        (a block that adds its own partials first and reduces once)."""
        if self.tp_size > 1 and reduce:
            return self._comm.all_reduce(hidden_states)
        return hidden_states

    def _resident_banks(self) -> dict[str, torch.Tensor]:
        if self.expert_banks is not None:
            return self.expert_banks
        if self.weight_format == "fp8_block":
            return {
                "gate_up": self.gate_up_proj, "gate_up_scale": self.gate_up_scale_inv,
                "down": self.down_proj, "down_scale": self.down_scale_inv,
            }
        return {"gate_up": self.gate_up_proj, "down": self.down_proj}

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Speculative verify rides the extend path but is a decode-sized step: it keeps the
        # decode workspace so the expert method picks its kernel by route count, as the
        # offload path does.
        batch = get_global_ctx().batch
        prefill = batch.uses_extend_path and not batch.is_speculative_verify
        return self.expert_method.run(
            hidden_states, topk_ids, topk_weights, self._resident_banks(), self.expert_shared,
            workspace=None if prefill else self.expert_workspace,
            prefill=prefill,
            sort_rows=self.num_experts,
        )

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.
        """
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out, reduce)

    def route(self, hidden_states, router_logits):
        if self.router is not None:
            from bigrabbit.moe.routing import route_experts

            return route_experts(self, hidden_states, router_logits)
        batch = get_global_ctx().batch
        padding = (batch.num_token_non_padded
                   if not batch.uses_extend_path or batch.is_speculative_verify else None)
        return fused_topk(hidden_states, router_logits, self.top_k, self.renormalize,
                          num_token_non_padded=padding)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        reduce: bool = True,
    ):
        if self.router is not None and get_global_ctx().batch.draft_experts is not None:
            return self.routed_forward(hidden_states, *self.route(hidden_states, router_logits),
                                       reduce=reduce)
        if self.weight_format != "bf16":
            # Quantized resident experts: generic softmax router + format kernel.
            # The bf16 path below stays on ctx.moe_backend byte-for-byte.
            topk_weights, topk_ids = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=self.top_k,
                renormalize=self.renormalize,
            )
            return self._maybe_all_reduce(
                self._resident_gemm(hidden_states, topk_weights, topk_ids), reduce
            )
        ctx = get_global_ctx()
        final_hidden_states = ctx.moe_backend.forward(
            hidden_states=hidden_states,
            w1=self.gate_up_proj,
            w2=self.down_proj,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
            activation=self.activation,
            apply_router_weight_on_input=self.apply_router_weight_on_input,
        )
        return self._maybe_all_reduce(final_hidden_states, reduce)


class OffloadMoELayer(MoELayer):
    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
        )
        self.layer_id = layer_id
        self.offload_cache: OffloadMoeCache | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        reduce: bool = True,
    ):
        ctx = get_global_ctx()
        if ctx.batch.uses_extend_path and not ctx.batch.is_speculative_verify:
            final_hidden_states = self.prefill_forward(hidden_states, router_logits)
        else:
            final_hidden_states = self.decode_forward(hidden_states, router_logits)
        return self._maybe_all_reduce(final_hidden_states, reduce)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        """
        ctx = get_global_ctx()
        if ctx.batch.uses_extend_path and not ctx.batch.is_speculative_verify:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out, reduce)

    def decode_forward(self, hidden_states, router_logits=None):
        return self._decode_routed(hidden_states, *self.route(hidden_states, router_logits))

    def prefill_forward(self, hidden_states, router_logits=None):
        return self._prefill_routed(hidden_states, *self.route(hidden_states, router_logits))

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; prefill streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """On-demand load: ``ensure_experts`` rewrites ``topk_ids`` into cache slot
        ids in place (loading missing experts), then the GEMM reads the full slot
        cache. All device-side with fixed shapes, so the decode call is CUDA-graph
        capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        cache = self.offload_cache
        assert cache is not None
        # Graph padding rows must fetch no expert whichever router chose them (some pick
        # their own top-k); route() masks as well for the resident layers that skip this.
        topk_weights, topk_ids = mask_padded_routes(
            topk_weights, topk_ids, padded_rows(get_global_ctx().batch))
        if cache.has_resident_prefill_layer(self.layer_id):
            # Requests generating inside a wave decode here, on the wave's resident experts.
            cache.count_decode_routes(
                self.layer_id, topk_ids, record_use=get_global_ctx().batch.draft_experts is None
            )
            cache.map_prefill_experts(self.layer_id, topk_ids)
            return self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=cache.bank_views(self.layer_id),
                n=cache.cache_size,
                alphas=cache.alphas_for_resident_layer_slots(self.layer_id),
                is_prefill=False,
            )
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            assert executor is not None, "CPU MoE executor was not initialized"
            return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
        batch = get_global_ctx().batch
        if cache.decode_target == "hybrid":
            if not batch.fetch_all_experts:
                return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
            cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, fetch_all=True)
        else:
            cache.ensure_decode_experts(
                self.layer_id, topk_ids, record_use=batch.draft_experts is None
            )
        cache.copy_missing()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )

        if cache.decode_target == "hybrid":
            out = out.to(torch.promote_types(out.dtype, cache.cpu_executor.output_dtype))
        return out

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are host nodes.
        Each route is computed exactly once -- the GPU weights are zeroed for CPU-assigned
        routes and the CPU ids are -1 for GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None, "CPU MoE executor was not initialized"
        draft = get_global_ctx().batch.draft_experts is not None
        skips = self.expert_method.skips_empty_routes
        kernel_submit = None
        wait = None
        if draft:
            # Drafts never admit or fetch experts: GPU hits stay on the GPU, misses go
            # to the CPU, and the target's cache policy sees only target routes.
            raw = topk_ids.clone()
            topk_ids.copy_(cache.slot_for_id[self.layer_id][topk_ids.long()])
            on_gpu = topk_ids >= 0
            cpu_ids = torch.where(on_gpu, raw.new_full((), -1), raw)
            gpu_w = torch.where(on_gpu, topk_weights, topk_weights.new_zeros(())).contiguous()
            gpu_slots = topk_ids if skips else topk_ids.clamp_min(0)
        else:
            # The ensure kernel also hands the CPU its routes and rings it, only if it has any;
            # an executor given to set_cpu_executor may offer only decode_submit/decode_sync.
            if hasattr(executor, "kernel_submit"):
                kernel_submit = executor.kernel_submit(self.layer_id, hidden_states)
                if _HYBRID_OVERLAP and kernel_submit is not None and cache.wait_state is not None:
                    wait = cache.wait_state[hidden_states.shape[0] - 1, self.layer_id]
            # One GEMM takes the resident and the fetched routes once the copy lands; a kernel
            # that reads every slot gets slot 0 times weight 0 for the CPU routes.
            gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(
                self.layer_id, topk_ids, topk_weights, clamp=not skips,
                ring=kernel_submit and kernel_submit[1], wait=wait)
        if kernel_submit is not None:
            pending = kernel_submit[0]
        else:
            cpu_weights = topk_weights
            if cpu_ids.shape[1] != executor.top_k:
                # Native tasks use the target's route stride; a narrower draft pads
                # with skipped routes.
                pad = executor.top_k - cpu_ids.shape[1]
                cpu_ids = torch.nn.functional.pad(cpu_ids, (0, pad), value=-1)
                cpu_weights = torch.nn.functional.pad(topk_weights, (0, pad), value=0)
            pending = executor.decode_submit(
                self.layer_id, hidden_states, cpu_weights, cpu_ids.contiguous())

        # Measurement knob: BIGRABBIT_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        if not draft:
            cache.copy_missing()
            cache.copy_admitted(self.layer_id)
        gpu_routed = self._expert_gemm(
            cache, hidden_states, gpu_w, gpu_slots,
            views=cache.bank_views(self.layer_id), n=None,
            alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
        )
        if _HYBRID_OVERLAP and kernel_submit is not None:
            return executor.decode_sync(pending, add_to=gpu_routed, wait=wait)
        cpu_routed = cpu_routed_early if not _HYBRID_OVERLAP else executor.decode_sync(pending)
        return gpu_routed + cpu_routed

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement for the selected scheduling policy.

        Grouped kernels sort logical experts, then map each block to the shared
        pool. Other kernels consume physical slot ids directly.
        """
        cache = self.offload_cache
        assert cache is not None
        batch = get_global_ctx().batch
        if cache.cache_policy == "lrfu" and batch.has_decode and batch.draft_experts is None:
            cache.count_decode_routes(self.layer_id, topk_ids[:batch.decode_size], record_use=True)
        resident = cache.has_resident_prefill_layer(self.layer_id)
        # A chunk whose routes leave some expert of the layer untouched moves strictly fewer
        # bytes through the on-demand slot path than streaming the whole layer (an agent
        # turn's short continuation after a prefix hit), and keeps the rest of the decode
        # working set resident. One host sync per layer; this path is eager anyway.
        short_chunk = (
            not resident and not cache.prefill_group_size
            and hidden_states.shape[0] < self.short_prefill_rows()
            and int(torch.unique(topk_ids).numel()) < self.num_experts
        )
        streaming = cache.prefill_overlap and not cache.prefill_group_size and not short_chunk
        if streaming:
            self._wait_prefill_overlap(cache)
            resident = True
        split = None
        # An executor without submit_rows keeps the GPU prefill path.
        if (not resident and self.expert_method.prefill_skips_empty_routes
                and hasattr(cache.cpu_executor, "submit_rows")):
            split = cache.prefill_cpu_split(self.layer_id, topk_ids)
        if split is not None:
            topk_ids, cpu_ids = split
            pending = cache.cpu_executor.submit_rows(
                self.layer_id, hidden_states, topk_weights, cpu_ids)
        expert_map = (
            cache.slot_for_id[self.layer_id] if self.expert_method.logical_sort else None
        )
        logical_ids = topk_ids.clone() if expert_map is not None else topk_ids
        if resident:
            cache.map_prefill_experts(self.layer_id, topk_ids)
            alphas = cache.alphas_for_resident_layer_slots(self.layer_id)
        else:
            # No resident group (warmup, or a short chunk): load only the routed experts.
            cache.ensure_experts(self.layer_id, topk_ids)
            cache.copy_missing()
            alphas = cache.alphas_for_slots(self.layer_id)
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            logical_ids,
            views=cache.bank_views(self.layer_id),
            n=self.num_experts if expert_map is not None else cache.cache_size,
            alphas=alphas,
            is_prefill=True,
            expert_map=expert_map,
        )
        if streaming:
            cache.release_prefill_layer(self.layer_id)
        if split is not None:
            out = out + cache.cpu_executor.decode_sync(pending)[: out.shape[0]]
        return out

    def short_prefill_rows(self) -> float:
        return short_prefill_rows(self.num_experts, self.top_k)

    def _wait_prefill_overlap(self, cache: OffloadMoeCache) -> tuple[torch.Tensor, ...]:
        """Prefetch the next mapped layer beside this layer's GEMMs.

        The caller maps routing ids through the canonical pool and releases the
        current layer after its GEMMs.
        """
        if self.layer_id == 0:
            cache.begin_prefill()
        cache.prefetch_prefill_layer(self.layer_id)
        if cache.prefill_buffer_count > 1:
            cache.prefetch_prefill_layer(self.layer_id + 1)
        return cache.wait_prefill_layer(self.layer_id)

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
        expert_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the bound expert method over the bank ``views`` the movement step
        produced (registration order); ``topk_ids`` index their rows, or are logical
        ids when ``expert_map`` is given."""
        if not is_prefill and not self.expert_method.skips_empty_routes:
            topk_ids = topk_ids.clamp_min(0)  # a padding route reads slot 0 at weight 0
        banks = dict(zip(cache.bank_schema, views))
        if alphas is not None:
            banks["gate_up_alpha"], banks["down_alpha"] = alphas
        return self.expert_method.run(
            hidden_states, topk_ids, topk_weights, banks, cache.shared,
            workspace=None if is_prefill else self.expert_workspace,
            prefill=is_prefill, sort_rows=n, expert_map=expert_map,
        )


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    weight_format: str = "bf16",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    extra_attrs: dict | None = None,
) -> MoELayer:
    """Build the experts layer for ``config.moe_backend`` -- the one construction
    seam between a model and the MoE strategy.

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid, which
    ignore ``weight_format``: the quant format comes from the offload cache) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``extra_attrs`` become instance attributes --
    the seam for per-format scalars the base signature does not carry (e.g.
    ``hidden_act_alpha``/``swiglu_limit``, read back via ``getattr`` by the engine
    and format kernels). ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_backend(config.moe_backend)
    layer_cls = (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    from bigrabbit.moe.expert_banks import has_expert_weight_override

    separate_weights = has_expert_weight_override(config.expert_quant)
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["layer_id"] = layer_id
    elif separate_weights:
        kwargs.update(weight_format=config.expert_quant, allocate_experts=False)
    else:
        kwargs["weight_format"] = weight_format
    layer = layer_cls(**kwargs)
    layer.layer_id = layer_id
    if config.moe_router is not None:
        from bigrabbit.moe.routing import ROUTERS

        layer.router = ROUTERS[config.moe_router](layer.top_k, layer.renormalize)
    for name, value in (extra_attrs or {}).items():
        setattr(layer, name, value)
    if not offload and not separate_weights:
        bind_resident_method(layer)
    return layer


def bind_resident_method(layer: MoELayer, format_state=None) -> None:
    """Bind a resident layer's expert method once its format scalars are set."""
    from bigrabbit.moe.expert_format import ExpertLayout, bind_expert_method, expert_math

    layout = ExpertLayout(
        layer.weight_format, layer.hidden_size, layer.intermediate_size, layer.num_experts
    )
    layer.expert_method = bind_expert_method(
        expert_math(layer), layout, format_state, device=torch.get_default_device(), backend="fused"
    )
