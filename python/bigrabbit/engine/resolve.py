"""Resolve an engine configuration's automatic and incompatible settings before startup."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
from bigrabbit.attention import AttnType
from bigrabbit.attention.select import (
    required_attn_types,
    resolve_auto_attention_backend,
    validate_attention_backend_choice,
)
from bigrabbit.checkpoint.brw import is_brw_checkpoint
from bigrabbit.kvcache import resolve_pool_class
from bigrabbit.kvcache.residency import HOST_PLACEMENTS
from bigrabbit.moe import is_offload_moe_backend
from bigrabbit.moe.expert_banks import has_expert_weight_override
from bigrabbit.utils import init_logger

from .config import AUTO_RUNTIME, EngineConfig

logger = init_logger(__name__)


def _resolve_cache_type(has_linear_attention: bool, requested: str) -> str:
    # Hybrid GDN models default to a prefix tree that also keeps GDN states (snapshots at chunk
    # boundaries -> cross-request prefix reuse). An explicit ``--cache-type naive`` opts out
    # to the old no-reuse path (debugging / parity baseline / lower GDN-state memory).
    if has_linear_attention:
        return "naive" if requested == "naive" else "hybrid_radix"
    return requested


# MoE-only knobs and the value each resolves to on a dense model. moe_backend is handled
# separately (its dense value is 'fused', but 'auto' resolves there without a warning).
_DENSE_MOE_SETTINGS = {
    "moe_cache_size": 0,
    "moe_cache_rate": None,
    "moe_cache_auto": False,
    "moe_cpu_layers": None,
    "moe_cpu_threads": 0,
    "moe_hybrid_max_fetch": -1,
    "moe_prefill_overlap": True,
    "moe_prefill_hit_d2d": False,
    "expert_load": "auto",
}


_SD_GRAPH_UNSUPPORTED = (
    "SD CUDA Graph requires BF16 activations and a graph-capable expert method "
    "with --moe-backend offload or hybrid, "
    "FlashInfer attention, page size 1 and at most 8 draft steps; "
    "pass --cuda-graph-max-bs 0 to run speculation eagerly"
)


def layered_cache_shortfall(config: EngineConfig) -> str | None:
    # wave rides decode inside the resident group, so one expert layer of shared cache is
    # enough (the next group is prefetched only when it fits beside the current one).
    if config.moe_cache_size < config.model_config.num_experts:
        return "wave batching requires at least one expert layer of shared cache"
    return None


def dense_precision(config: EngineConfig) -> str:
    """Resolve the dense plan before either Safety or the weight loader needs it."""
    from bigrabbit.quant.dense import resolve_dense_precision, source_dense_precision

    model_config = config.model_config
    fp8 = getattr(model_config, "dense_plan", False) and source_dense_precision(model_config) == "bf16"
    return resolve_dense_precision(
        getattr(config, "dense_quantization", "auto"), getattr(config, "model_path", None),
        "fp8" if fp8 else "source",
    )


def _model_class(config: EngineConfig) -> type:
    from bigrabbit.models.register import _load_attr, get_model_spec

    spec = get_model_spec(config.hf_config.architectures[0])
    return _load_attr(spec.module, spec.model_cls)


def _wave_unsupported(config: EngineConfig, is_moe: bool) -> str | None:
    """Why wave batching cannot serve this resolved configuration, if so."""
    from .layered_execution import LayeredExecutionAdapter

    if not is_moe or config.moe_backend not in ("offload", "hybrid"):
        return "wave batching requires an offloaded MoE model (--moe-backend offload or hybrid)"
    if not config.moe_prefill_overlap:
        return "wave batching requires MoE prefill overlap"
    if not config.moe_cache_auto and (reason := layered_cache_shortfall(config)):
        return reason
    model_cls = _model_class(config)
    if not hasattr(model_cls, "create_layered_execution_adapter") and not all(
            hasattr(model_cls, name) for name in LayeredExecutionAdapter._REQUIRED_MODEL_METHODS):
        return f"model {model_cls.__name__} does not support layer-group prefill"
    return None


def _stream_layers_unsupported(config: EngineConfig, is_moe: bool) -> str | None:
    """Why the resolved configuration cannot stream its last decoder layers, if so."""
    from bigrabbit.quant.dense import source_dense_precision

    model_config = config.model_config
    model_cls = _model_class(config)
    if not hasattr(model_cls, "setup_dense_stream"):
        return f"model {model_cls.__name__} does not support layer streaming"
    if is_moe:
        return "a model with routed experts is not supported"
    if config.stream_layers > model_config.num_layers:
        return f"the model has {model_config.num_layers} decoder layers"
    if config.tp_info.size != 1:
        return "streaming runs on one GPU (tensor parallel size 1)"
    if config.speculative_num_steps:
        return "speculative decoding is not supported; pass --speculative-method none"
    if config.use_dummy_weight:
        return "dummy weights are not supported"
    text = getattr(config.hf_config, "text_config", config.hf_config)
    if (is_brw_checkpoint(config.model_path) or getattr(text, "dtype", None) != torch.bfloat16
            or getattr(config.hf_config, "quantization_config", None) is not None
            or source_dense_precision(model_config) != "bf16"):
        return "streaming needs an unquantized BF16 safetensors checkpoint"
    if model_config.dense_precision != "source":
        return "streaming keeps the checkpoint's precision; pass --dense-quant auto"
    if config.dtype != torch.bfloat16:
        return "streaming computes in BF16; pass --dtype bfloat16"
    # graph.py: an explicit size list wins; otherwise a limit below 1 turns graphs off.
    if config.cuda_graph_bs != [] and not (config.cuda_graph_bs is None
                                           and config.cuda_graph_max_bs is not None
                                           and config.cuda_graph_max_bs < 1):
        return "CUDA graphs are not supported; pass --cuda-graph-max-bs 0"
    return None


def resolve_config(config: EngineConfig) -> list[dict]:
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    model_config = config.model_config
    if config.embedding_placement == "host" and model_config.tie_word_embeddings:
        raise ValueError("host embedding placement does not support a tied output head")
    single_stream_only = getattr(model_config, "single_stream_only", False)
    pool_family = resolve_pool_class(model_config)
    has_swa_attention = getattr(model_config, "has_swa_attention", False)
    has_linear_attention = getattr(model_config, "has_linear_attention", False)
    group = model_config.linear_attention_group() if has_linear_attention else None
    if getattr(config, "enable_gdn_replayssm", False) and group is not None \
            and not getattr(group, "speculative_replay", False):
        raise ValueError(f"--enable-gdn-replayssm needs GatedDeltaNet linear attention; "
                         f"this model's linear layers are {group.kind}")
    is_moe = getattr(model_config, "is_moe", False)
    if not is_moe and (getattr(config, "nowag_expert_path", None) is not None
                       or getattr(model_config, "nowag_expert_path", None) is not None):
        raise ValueError("--nowag-expert-path requires a model with routed experts")
    expert_quant = getattr(model_config, "expert_quant", "none")

    fallbacks: list[dict] = []
    hybrid_candidate = False

    if not is_moe:
        # A dense model has no routed experts: the MoE knobs are inert, and the offload family
        # is worse than inert -- engine init would build an expert cache for a model that has
        # none and abort startup (weights already resident) on an unrelated expert-source
        # error. Drop them at this one choke point, which the CLI and the programmatic
        # LLM(...) path both pass through. 'auto'/'fused' is the silent dense resolution;
        # anything else was asked for explicitly, so report what is being ignored.
        dropped = [
            f"{name}={getattr(config, name)!r}"
            for name, dense_value in _DENSE_MOE_SETTINGS.items()
            if getattr(config, name, dense_value) != dense_value
        ]
        if config.moe_backend not in ("auto", "fused"):
            dropped.insert(0, f"moe_backend={config.moe_backend!r}")
        override("moe_backend", "fused")
        for name, dense_value in _DENSE_MOE_SETTINGS.items():
            override(name, dense_value)
        if dropped:
            logger.warning_rank0(
                f"{getattr(model_config, 'model_type', 'model')} is a dense model (no routed "
                f"experts); ignoring MoE settings: {', '.join(dropped)}"
            )

    if not pool_family.shared_runtime:
        raise ValueError(f"{pool_family.__name__} does not support shared request storage")
    if config.runtime_cache_gib is None:
        override("runtime_cache_gib", AUTO_RUNTIME)

    if single_stream_only:
        # The model runs one sequence at a time: it collapses the batch to one row and the
        # decode CUDA graph is captured at bs=1. Force the runtime knobs so the KV pool, page
        # table and graph capture all stay bs=1.
        if config.max_running_req != 1:
            override("max_running_req", 1)
        if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs >= 1:
            override("cuda_graph_bs", [1])
            override("cuda_graph_max_bs", 1)

    if config.cuda_graph_max_bs is None and config.max_running_req is not None:
        override("cuda_graph_max_bs", config.max_running_req)

    for attr, value in pool_family.config_overrides(config).items():
        logger.info_rank0(f"{pool_family.__name__}: {attr} -> {value!r}")
        override(attr, value)

    if has_swa_attention:
        # Both SWA cache paths use the global-paged swa pool (page_size==1 only for now).
        if config.page_size != 1:
            raise ValueError(
                f"SWA models currently support only page_size=1, got {config.page_size}."
            )
        # naive keeps cache_type='naive' (no reuse) on the paged pool (== sglang SWAChunkCache);
        # radix materializes as swa_radix (the prefix tree keeps windows too, == sglang
        # SWARadixCache). Both allocate from the same swa pool + free out-of-window.
        if config.cache_type != "naive":
            override("cache_type", "swa_radix")

    if has_linear_attention:
        override(
            "cache_type",
            _resolve_cache_type(True, config.cache_type),
        )

    # Type x backend capability matrix: resolve auto from the per-type priority
    # lists, then validate whatever is now selected (explicit or auto) -- every
    # comma part must serve every required type, with packages/arch available.
    attn_types = required_attn_types(model_config)
    _dtype = getattr(config, "dtype", None)  # duck-typed test configs omit it
    if (
        AttnType.QSA in attn_types
        and _dtype is not None
        and _dtype.itemsize != 2
    ):
        # Reject at config time: the QSA pool's own assert only fires after the
        # model is resident (and not at all under `python -O`).
        raise ValueError(
            f"--dtype {config.dtype}: block-sparse attention serves 16-bit "
            "compute only (the index slab budgets 2 bytes/token); use bfloat16 "
            "or float16."
        )
    if config.attention_backend == "auto":
        override(
            "attention_backend",
            resolve_auto_attention_backend(attn_types, has_linear_attention),
        )
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")
    validate_attention_backend_choice(config, override, attn_types)

    if config.moe_cache_rate is not None:
        total_experts = config.model_config.num_moe_layers * config.model_config.num_experts
        override("moe_cache_size", math.ceil(total_experts * config.moe_cache_rate))

    # The CPU MoE executor supports the silu/gelu family plus the clamped
    # swigluoai (csrc ActKind, run in the generic GEMV epilogue). A model with any other expert
    # activation cannot decode on the CPU: reject an explicit cpu/hybrid pick at
    # config time, and keep auto from upgrading offload -> hybrid off the profile.
    _cpu_moe_acts = (
        "silu", "swish", "gelu", "gelu_tanh", "gelu_pytorch_tanh", "swigluoai",
    )
    # hidden_act (the dense activation) stands proxy for the expert activation --
    # true for every in-tree model.
    _cpu_moe_act_ok = getattr(model_config, "hidden_act", "silu") in _cpu_moe_acts
    if (
        is_moe
        and not _cpu_moe_act_ok
        and (config.moe_backend in ("cpu", "hybrid") or config.moe_cpu_layers)
    ):
        asked = (
            f"--moe-cpu-layers={config.moe_cpu_layers!r}"
            if config.moe_backend not in ("cpu", "hybrid")
            else f"--moe-backend {config.moe_backend!r}"
        )
        raise ValueError(
            f"{asked}: the CPU MoE executor does not support this model's expert "
            f"activation {getattr(model_config, 'hidden_act', None)!r}; drop the flag "
            "and let every layer decode on the GPU offload path instead."
        )

    if is_moe and (config.moe_backend in ("cpu", "hybrid") or config.moe_cpu_layers):
        from bigrabbit.moe.cpu_executor import require_compiled_support
        from bigrabbit.moe.expert_banks import cpu_expert_format

        cpu_format = cpu_expert_format(config.model_path, model_config)
        require_compiled_support(
            model_config.hidden_act, cpu_format, getattr(model_config, "swiglu_limit", None)
        )

    if is_moe and config.moe_backend == "auto":
        # A MoE model always defaults to the offload family: experts stream from pinned host
        # banks into an auto-sized GPU slot cache, which is the only default that serves a model
        # bigger than the GPU. The resident 'fused' path (bf16 / block-fp8 experts, the two
        # formats MoELayer can allocate) is still reachable, but only when asked for explicitly
        # -- auto never picks it, because nothing here knows whether the experts would fit in
        # HBM and a wrong guess is a weight-load OOM rather than a slower-but-working run.
        # Hardware-adaptive config: hybrid is the candidate wherever the CPU MoE executor can
        # run these experts. Engine init keeps it only where the `br bench bw` profile
        # predicts hybrid moves expert misses faster than offload (bench_profile.recommend),
        # measuring at startup when there is no profile. hybrid is
        # VRAM-equivalent to offload -- same auto-sized GPU slot cache
        # alongside a host-RAM CPU executor, so this never
        # raises the OOM risk. offload remains the always-safe fallback.
        from bigrabbit.moe.bench_profile import bench_format
        from bigrabbit.moe.benchbw import _CPU_MOE_FORMATS, format_base
        from bigrabbit.moe.cpu_executor import compiled_extension_supports
        from bigrabbit.moe.expert_banks import cpu_expert_format

        _act = getattr(model_config, "hidden_act", "silu")
        cpu_format = cpu_expert_format(config.model_path, model_config)
        if not _cpu_moe_act_ok:
            no_hybrid = f"the CPU MoE executor does not support expert activation {_act!r}"
        elif format_base(bench_format(cpu_format)) not in _CPU_MOE_FORMATS:
            no_hybrid = f"br bench bw cannot measure a CPU MoE kernel for {cpu_format!r} experts"
        elif not compiled_extension_supports(
            _act, cpu_format, getattr(model_config, "swiglu_limit", None)
        ):
            # Stale prebuilt _cpu_moe.so: an explicit cpu/hybrid pick still hard-fails in
            # the executor, but a default must not turn into a post-load crash.
            no_hybrid = (
                f"the compiled _cpu_moe extension does not support activation {_act!r} with "
                f"{cpu_format!r} experts (rebuild with `python setup.py build_ext --inplace`)"
            )
        elif config.moe_cpu_layers:
            no_hybrid = "--moe-cpu-layers splits layers on the offload backend"
        else:
            no_hybrid = None
        default_backend = "offload" if no_hybrid else "hybrid"
        if no_hybrid:
            logger.info_rank0(f"Auto-selected MoE backend: offload ({no_hybrid})")
        override("moe_backend", default_backend)
        hybrid_candidate = not no_hybrid

        if (
            is_offload_moe_backend(config.moe_backend)
            and config.moe_cache_size <= 0
            and config.moe_cache_rate is None
            and not getattr(config, "moe_cache_auto", False)
        ):
            # args.py's "no sizing flag -> default --moe-cache-auto" only fires when the
            # backend is already offload-family at *parse* time. A bare `br serve <BRW MoE
            # checkpoint>` (no --moe-backend, no cache flags) still has moe_backend=="auto" at
            # parse time -- the auto -> offload/cpu/hybrid resolution above is the first point
            # the concrete backend is known, so mirror the same default here: no sizing flag
            # was given, so let the scheduler resolve the cache size from free VRAM instead of
            # failing the _require_offload_cache_size guard with size=0.
            override("moe_cache_auto", True)
            logger.info_rank0(
                "No MoE cache sizing flag given; defaulting to --moe-cache-auto for "
                f"auto-selected backend {config.moe_backend!r}"
            )

    if is_moe and config.moe_backend == "fused":
        # An explicit 'fused' keeps the experts resident, so there is no slot cache to size. The
        # sizing flags no longer redirect the backend, so ignore them here and say so -- the
        # geometry the user asked for is what runs. Report the flag actually passed: --moe-cache-
        # rate was already folded into moe_cache_size above, and the three are mutually exclusive.
        if config.moe_cache_rate:
            inert = f"--moe-cache-rate={config.moe_cache_rate}"
        elif config.moe_cache_size:
            inert = f"--moe-cache-size={config.moe_cache_size}"
        elif getattr(config, "moe_cache_auto", False):
            inert = "--moe-cache-auto"
        else:
            inert = None
        if inert:
            logger.warning_rank0(
                f"MoE backend 'fused' keeps its experts resident; ignoring {inert} "
                "(use --moe-backend offload to serve experts from a slot cache)"
            )
            override("moe_cache_size", 0)
            override("moe_cache_rate", None)
            override("moe_cache_auto", False)

    if is_moe and config.moe_backend == "cpu":
        # CPU-compute decode keeps experts in host RAM and computes them on the CPU;
        # the GPU only holds the two-layer prefill double buffer. So the slot cache is
        # fixed at exactly two expert layers (prefill overlap requires >= 2*num_experts)
        # and --moe-cache-size / --moe-cache-auto / --moe-cache-rate do not apply.
        num_experts = config.model_config.num_experts
        if getattr(config, "moe_cache_auto", False):
            override("moe_cache_auto", False)
        override("moe_cache_size", 2 * num_experts)
        override("moe_prefill_overlap", True)
        logger.info_rank0(
            f"MoE backend 'cpu': decode computes experts on CPU; GPU keeps a "
            f"two-layer prefill buffer (moe_cache_size={2 * num_experts})"
        )

    if (
        is_moe
        and expert_quant not in ("none", "fp8_block")
        and not has_expert_weight_override(expert_quant)
        and not is_offload_moe_backend(config.moe_backend)
    ):
        raise ValueError(
            f"{expert_quant} experts require --moe-backend offload or cpu, "
            f"got {config.moe_backend!r}"
        )

    if is_moe and config.moe_cpu_layers and config.moe_backend != "offload":
        # The hybrid split pins a subset of *offload* layers to CPU decode; it needs the
        # offload host banks + slot cache. 'cpu' already runs every layer on CPU; 'fused'
        # keeps experts resident on the GPU (no host banks for the CPU executor to read).
        raise ValueError(
            "--moe-cpu-layers requires --moe-backend offload (got "
            f"{config.moe_backend!r}); use --moe-backend cpu to run all layers on CPU"
        )

    if config.speculative_num_steps != 0:  # an explicit 0 already turns SD off
        if config.speculative_method == "none":
            override("speculative_num_steps", 0)
        elif (config.speculative_method is None and config.speculative_draft_model_path is None
              and getattr(model_config, "mtp_layers", 0)):
            # A checkpoint that ships its MTP head drafts with it unless told otherwise. BRW
            # conversion keeps only the target's weights, so a BRW directory has no MTP head.
            if (not is_brw_checkpoint(config.model_path)
                    and getattr(_model_class(config), "has_mtp_weights", lambda _: False)(config.model_path)):
                override("speculative_method", "mtp")
                logger.info_rank0("Speculative decoding: mtp by default (the checkpoint ships an "
                                  "MTP head); --speculative-method none turns it off")
            elif config.speculative_num_steps:
                raise ValueError("--speculative-num-steps: the checkpoint declares an MTP layer "
                                 "but ships no MTP weights to draft with")
    if config.speculative_num_steps == 0:
        override("speculative_draft_model_path", None)
        override("speculative_method", None)
    elif config.speculative_num_steps is None:
        # A draft source, an SD phase or a DFlash window asks for SD; without one the
        # default is AR because self-drafting measured slower than AR.
        asked = (config.speculative_draft_model_path or config.speculative_method
                 or config.speculative_phase != "outwave" or config.dflash_attention_window)
        # MTP drafts 2: on the Qwen GGUF 3 gained a single stream but lost at 8 concurrent
        # requests. DFlash and self drafting keep 4.
        override("speculative_num_steps", (2 if config.speculative_method == "mtp" else 4) if asked else 0)
    # An omitted step count and its explicit equivalent use the same state representation.
    if config.speculative_num_steps and getattr(group, "speculative_replay", False):
        override("enable_gdn_replayssm", True)
    if config.speculative_method == "mtp" and is_brw_checkpoint(config.model_path):
        raise ValueError("--speculative-method mtp: a BRW checkpoint has no MTP head; serve the "
                         "original checkpoint to draft with MTP")

    batching_policy = config.batching_policy
    if batching_policy in ("auto", "wave"):
        # auto: wave for every SD phase; the SD step count is resolved above so the decision
        # sees the effective configuration.
        reason = _wave_unsupported(config, is_moe)
        if reason and batching_policy == "wave":
            raise ValueError(reason)
        if batching_policy == "auto":
            override("batching_policy", "legacy" if reason else "wave")
            if reason:
                fallbacks.append(dict(feature="batching", reason="layered_unsupported", detail=reason))

    if is_moe:
        object.__setattr__(model_config, "moe_backend", config.moe_backend)
    object.__setattr__(model_config, "nvfp4_backend", config.nvfp4_backend)
    from bigrabbit.quant.kv import resolve_kv_dtype

    object.__setattr__(model_config, "dense_precision", dense_precision(config))
    override("kv_dtype", resolve_kv_dtype(getattr(config, "kv_dtype", "auto"), pool_family))
    placement = getattr(config, "kv_placement", "auto")
    if placement == "auto":
        preferred = getattr(model_config, "preferred_kv_placement", None)
        placement = (preferred if preferred in pool_family.kv_placements
                     and config.prefix_cache_host_gib != 0
                     else "gpu")
        override("kv_placement", placement)
    if placement not in pool_family.kv_placements:
        raise ValueError(f"{pool_family.__name__} does not support --kv-placement {placement}")
    if placement in HOST_PLACEMENTS and config.prefix_cache_host_gib == 0:
        raise ValueError(f"--kv-placement {placement} requires a nonzero host cache budget (--prefix-cache-host-gib)")

    # Layer-group prefill (ResidualLayerGroupCausalLM.advance_layer_group_prefill) calls layers
    # directly, bypassing the stream; wave needs an offloaded MoE, which streaming rejects.
    if config.stream_layers and (reason := _stream_layers_unsupported(config, is_moe)):
        raise ValueError(f"--stream-layers {config.stream_layers}: {reason}")

    if config.speculative_num_steps and config.speculative_method == "mtp":
        if not model_config.mtp_layers:
            raise ValueError(f"--speculative-method mtp: {model_config.model_type} has no native "
                             "MTP layers this server can draft with")
        if config.mtp_experts is None:  # the drafter's quantized format when it has one
            override("mtp_experts", _model_class(config).mtp_expert_formats[0])
            why = (" (this model's MTP layer has no quantized expert format)"
                   if config.mtp_experts == "bf16" else "")
            logger.info_rank0(f"MTP experts: {config.mtp_experts} by default{why}")
        # The MTP layers keep their attention history in the target's pages.
        model_config = model_config.with_mtp_history()
        override("model_config", model_config)
    elif any(spec.draft for spec in getattr(model_config, "slot_states", ())):
        # A drafter's own states exist only while that drafter runs; AR does not pay for them.
        model_config = dataclasses.replace(model_config, slot_states=tuple(
            spec for spec in model_config.slot_states if not spec.draft))
        override("model_config", model_config)
    if config.speculative_num_steps:
        config.__post_init__()  # re-check the SD constraints against the resolved components

    if config.speculative_num_steps and config.cuda_graph_max_bs != 0 and config.cuda_graph_bs != []:
        # Never fall back silently: eager SD is far slower and would mislead comparisons.
        if not config.speculative_graphs:
            raise ValueError(_SD_GRAPH_UNSUPPORTED)
    elif config.speculative_num_steps:
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)

    # The rope cos/sin table is baked to rotary_config.max_position, and neither rope kernel
    # bounds-checks the position it gathers with -- a longer ceiling reads past the table.
    rotary = getattr(model_config, "rotary_config", None)
    seq_override = getattr(config, "max_seq_len_override", None)
    if seq_override is not None and rotary is not None:
        if seq_override > rotary.max_position:
            raise ValueError(
                f"--max-seq-len-override {seq_override} exceeds the model's "
                f"rope table ({rotary.max_position} positions). Serving past it would read "
                "out of bounds; extend the checkpoint's rope_scaling / "
                "max_position_embeddings in config.json instead."
            )

    # The startup ServerArgs dump is the *requested* config, printed in the frontend process
    # before any of the resolution above ran -- so "moe_backend='auto'" is all it can say. This
    # is the one line that reports what actually runs, for every path (explicit backends never
    # hit an "Auto-selected ..." log at all).
    resolved = [
        f"attention_backend={config.attention_backend!r}",
        f"cache_type={config.cache_type!r}",
        f"page_size={config.page_size}",
    ]
    if is_moe:
        # Engine init keeps an auto hybrid only if the bandwidth bench predicts it faster.
        candidate = " (auto candidate)" if hybrid_candidate else ""
        resolved.insert(0, f"moe_backend={config.moe_backend!r}{candidate}")
    resolved += [
        f"batching_policy={config.batching_policy!r}",
        f"speculative_num_steps={config.speculative_num_steps}",
    ]
    logger.info_rank0(f"Resolved config: {', '.join(resolved)}")
    for fallback in fallbacks:
        logger.info_rank0(f"Not using {fallback['feature']}: {fallback['detail']}")
    return fallbacks
