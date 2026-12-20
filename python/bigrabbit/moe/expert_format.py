"""Expert weight formats: bank layouts and the bound compute method every MoE path calls.

The model's expert component states its math (:class:`ExpertMath`); a format declares its
banks here and implements the compute. Movement (resident, slot cache, streaming) stays
in the callers, which only hand the bound method bank views whose rows the routes index.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable

import torch
from .nowag.weights import BANK_NAMES as NOWAG_BANK_NAMES, BIAS_NAMES as NOWAG_BIAS_NAMES

# quant_format -> bank names, in registration order: the single place a format's bank
# layout is declared. The cache machinery (copy_missing, the prefill double buffers,
# bank_views) iterates banks in this order and set_bank_sources validates against it.
_BANK_SCHEMAS: dict[str, tuple[str, ...]] = {
    # dense bf16 expert weights
    "bf16": ("gate_up", "down"),
    # DeepSeek-V3-style 128x128 block-fp8 experts (Qwen3.5-FP8): fp8-e4m3 weights +
    # bf16 per-block weight_scale_inv. gate_up [L*E, 2I, H] fp8 + gate_up_scale
    # [L*E, 2I//128, H//128] bf16; down [L*E, H, I] fp8 + down_scale [L*E, H//128, I//128].
    # Half the host/cache footprint of bf16; the grouped GEMM (kernel/triton/fp8_blockscale_moe)
    # reads the routed fp8 rows directly and dequantizes in the K-loop (no bf16 materialization).
    "fp8_block": ("gate_up", "gate_up_scale", "down", "down_scale"),
    # native ModelOpt rows for the Triton inline-dequant kernels: packed e2m1 codes +
    # fp8-e4m3 per-16 block scales + per-output-row fp16 globals (w1/w3 carry distinct
    # globals, and folding them into the e4m3 block scales would underflow)
    "nvfp4": (
        "gate_up_packed",
        "gate_up_scale",
        "gate_up_global",
        "down_packed",
        "down_scale",
        "down_global",
    ),
    # pre-tiled layouts for the borrowed kernels; the globals are folded into the
    # block scales at repack time and collapse to [L*E] GPU-resident alpha vectors
    # (set_alphas), so they are not banks
    "nvfp4_marlin": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    "nvfp4_b12x": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # DeepSeek-V4 FP4: packed e2m1 codes + e8m0 per-32 block scales, no global scale
    # (4 banks). Read by DeepSeek-V4's own DS-FP4 grouped GEMV kernels.
    "ds_fp4": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # NoWAG: three projections, each with word-major packed assignments [W, N]
    # and input/output normalizers. The model-wide codebook is a shared tensor.
    "nowag": NOWAG_BANK_NAMES,
    # llama.cpp GGUF: packed ggml rows, gate rows then up rows; each layer has its own ggml
    # types (GgufExpertState) and its rows padded to its expert pool's 16-byte stride.
    "gguf": ("gate_up", "down"),
}

# Banks a format carries only when the model has them (expert biases).
_OPTIONAL_BANKS: dict[str, tuple[str, ...]] = {"nowag": NOWAG_BIAS_NAMES}

# Dynamic per-token, per-128-lane E4M3 quantize/dequantize with UE8M0 scales
# (DeepSeek-V4 expert inputs), and the same per 32 lanes (DeepSeek-V4.1).
E4M3_GROUP128_UE8M0 = "dynamic_e4m3_per_token_group128_ue8m0"
E4M3_GROUP32_UE8M0 = "dynamic_e4m3_per_token_group32_ue8m0"
E4M3_GROUPS = {E4M3_GROUP128_UE8M0: 128, E4M3_GROUP32_UE8M0: 32}


@dataclass(frozen=True)
class ExpertMath:
    """The routed-expert computation the model defines, independent of weight format."""

    activation: str = "silu"
    activation_alpha: float = 1.702
    activation_limit: float | None = None
    router_weight_on_input: bool = False
    # The router weight scales the down projection's input (after the gated
    # activation, before any down input rounding) instead of its output.
    router_weight_on_down_input: bool = False
    gate_up_input_rounding: str | None = None
    down_input_rounding: str | None = None


@dataclass(frozen=True)
class ExpertLayout:
    format: str
    hidden_size: int
    intermediate_size: int
    num_experts: int


@dataclass(frozen=True)
class ExpertMethod:
    """``run(x, expert_rows, route_weights, banks, shared, *, workspace, out, ...)`` and
    ``workspace_spec(rows, top_k, *, bank_rows)`` bound to one math/layout.

    ``run`` also takes the caller's existing kernel-selection hints: ``prefill`` (the
    batch runs the extend path), ``sort_rows`` (rows a grouped kernel sorts over) and
    ``expert_map`` (``expert_rows`` are logical ids, mapped to bank rows in-kernel).
    """

    run: Callable[..., torch.Tensor]
    workspace_spec: Callable[..., dict[str, tuple[tuple[int, ...], torch.dtype]]]
    # The grouped kernel sorts logical ids and maps them through ``expert_map``,
    # so a resident group sorts over E experts rather than every cache slot.
    logical_sort: bool = False
    # Reported by /v1/cache/status: the kernels this method may dispatch to and the
    # format's own encoding parameters.
    kernel_backends: tuple[str, ...] = ()
    format_parameters: dict = field(default_factory=dict)
    speculative_graphs: bool = False
    # Decode writes zero for negative route IDs without reading an expert bank.
    skips_empty_routes: bool = False
    # Prefill writes zero for negative route IDs (the hybrid short-prefill split needs it).
    prefill_skips_empty_routes: bool = False
    # Format-owned CPU descriptor preparation; the executor retains the returned
    # buffers and passes the native arguments to its existing worker pool.
    prepare_cpu: Callable | None = None
    # ``prepare(*, banks, shared, valid_bank_rows, row_counts, top_k, workspace,
    # temporary_bytes, deadline) -> report``: format-owned bounded measurement against
    # the loaded banks and frozen workspace before graph capture; ``run`` then uses its
    # choices for those decode row counts. Formats without one keep their fixed kernels.
    prepare: Callable | None = None
    # ``observe() -> dict``: what calls met since the latest ``prepare`` (calls it did
    # not cover), cheap enough for every stats reply and never waiting on the GPU.
    observe: Callable | None = None
    # ``for_layer(layer_id) -> ExpertMethod`` for formats whose layers differ (GGUF types).
    for_layer: Callable | None = None
    # Distinct CPU timings for layers sharing padded bank slots.
    cpu_layouts: tuple[str, ...] = ()


@dataclass(frozen=True)
class GgufExpertState:
    """(gate_up, down) ggml type of every MoE layer's routed experts, and the expert sizes: a bank
    slot holds an expert's packed rows back to back (gate rows, then up rows), then zero padding."""

    layer_types: tuple[tuple[int, int], ...]
    hidden: int
    intermediate: int


def expert_math(layer) -> ExpertMath:
    """Read the math a MoE layer was built with (format scalars ride on ``extra_attrs``)."""
    return ExpertMath(
        activation=layer.activation,
        activation_alpha=getattr(layer, "hidden_act_alpha", 1.702),
        activation_limit=getattr(layer, "swiglu_limit", None),
        router_weight_on_input=layer.apply_router_weight_on_input,
        router_weight_on_down_input=getattr(layer, "router_weight_on_down_input", False),
        gate_up_input_rounding=getattr(layer, "gate_up_input_rounding", None),
        down_input_rounding=getattr(layer, "down_input_rounding", None),
    )


def _into(out: torch.Tensor | None, result: torch.Tensor) -> torch.Tensor:
    if out is None or out is result:
        return result
    return out.copy_(result)


def _no_workspace(rows: int, top_k: int, *, bank_rows: int) -> dict:
    return {}


def _run_bf16(math, resident, x, rows, weights, banks, shared, *, workspace=None, out=None,
              prefill=False, sort_rows=None, expert_map=None):
    from bigrabbit.moe.fused import fused_experts_decode_impl, fused_experts_impl

    args = (x, banks["gate_up"], banks["down"], weights, rows, math.activation,
            math.router_weight_on_input)
    limit = math.activation_limit
    # Resident bf16 decode also runs the grouped kernel (it overwrites ``x``).
    if prefill or resident:
        return _into(out, fused_experts_impl(*args, expert_map=expert_map, activation_limit=limit))
    return _into(out, fused_experts_decode_impl(*args, activation_limit=limit))


def _run_fp8_block(math, resident, x, rows, weights, banks, shared, *, workspace=None, out=None,
                   prefill=False, sort_rows=None, expert_map=None):
    from bigrabbit.moe.fused_fp8_block import (
        fused_experts_decode_fp8_block,
        fused_experts_fp8_block,
    )

    w = (banks["gate_up"], banks["gate_up_scale"], banks["down"], banks["down_scale"])
    if prefill:
        return _into(out, fused_experts_fp8_block(
            x, *w, weights, rows, sort_rows, math.activation, math.router_weight_on_input,
            expert_map,
        ))
    return _into(out, fused_experts_decode_fp8_block(
        x, *w, weights, rows, math.activation, math.router_weight_on_input,
    ))


def _run_nvfp4_tiled(fmt, math, resident, x, rows, weights, banks, shared, *, workspace=None,
                     out=None, prefill=False, sort_rows=None, expert_map=None):
    # Borrowed W4A16 fused MoE -- Marlin (vLLM, sm_80-99) or b12x (flashinfer, sm_120)
    # over their pre-tiled banks; one kernel serves prefill and decode, with the
    # movement-matched per-row global scales passed as the *_alpha banks.
    from bigrabbit.moe.nvfp4_backends import b12x_fused_experts, marlin_fused_experts

    fused = marlin_fused_experts if fmt == "nvfp4_marlin" else b12x_fused_experts
    return _into(out, fused(
        x, banks["gate_up_packed"], banks["gate_up_scale"], banks["gate_up_alpha"],
        banks["down_packed"], banks["down_scale"], banks["down_alpha"],
        weights, rows, math.activation, math.router_weight_on_input,
    ))


def _run_nvfp4(math, resident, x, rows, weights, banks, shared, *, workspace=None, out=None,
               prefill=False, sort_rows=None, expert_map=None):
    # Triton inline-dequant kernels over the native ModelOpt rows: no BF16 copy of the experts.
    w = tuple(banks[name] for name in _BANK_SCHEMAS["nvfp4"])
    if prefill:
        from bigrabbit.moe.fused_nvfp4 import fused_experts_nvfp4

        return _into(out, fused_experts_nvfp4(
            x, *w, weights, rows, sort_rows, math.activation, math.router_weight_on_input,
            math.activation_alpha, math.activation_limit, expert_map,
        ))
    from bigrabbit.moe.fused_nvfp4 import fused_experts_decode_nvfp4_expert_once

    return _into(out, fused_experts_decode_nvfp4_expert_once(
        x, *w, weights, rows, math.activation, math.router_weight_on_input,
        math.activation_alpha, math.activation_limit,
    ))




def _run_ds_fp4(math, resident, x, rows, weights, banks, shared, *, workspace=None, out=None,
                prefill=False, sort_rows=None, expert_map=None):
    # Grouped inline-dequant GEMM for streaming prefill chunks; per-route dequant GEMV
    # for decode and the sparse small-chunk slot path (sorting the whole slot cache
    # would drown in padding).
    w = tuple(banks[name] for name in _BANK_SCHEMAS["ds_fp4"])
    rounding = (math.activation_limit or 0.0, E4M3_GROUPS[math.gate_up_input_rounding],
                E4M3_GROUPS[math.down_input_rounding], math.router_weight_on_down_input)
    if prefill and sort_rows is not None:
        from bigrabbit.moe.fused_ds_fp4 import routed_experts_fp4_prefill

        return _into(out, routed_experts_fp4_prefill(
            x, rows, weights, *w, *rounding, sort_rows, expert_map,
        ))
    from bigrabbit.moe.fused_ds_fp4 import routed_experts_fp4

    return _into(out, routed_experts_fp4(x, rows, weights, *w, *rounding))


def _run_gguf(types, hidden, inter_size, experts, math, x, rows, weights, banks, shared, *, workspace=None,
              out=None, prefill=False, sort_rows=None, expert_map=None):
    from bigrabbit.kernel import ggml
    from bigrabbit.layers.activation import silu_and_mul
    from bigrabbit.models.gguf.types import row_bytes

    gu_type, down_type = types
    ids = rows.to(torch.int32)
    gu_row, down_row = row_bytes(gu_type, hidden), row_bytes(down_type, inter_size)
    gate_up = banks["gate_up"][:, : 2 * inter_size * gu_row].view(-1, 2 * inter_size, gu_row)
    down = banks["down"][:, : hidden * down_row].view(-1, hidden, down_row)
    # Negative route ids come back as zero rows: hybrid decode's CPU routes, and the padded routes
    # BR's resident wave prefill keeps as -1. The vector kernels always do this; the matrix kernels
    # only with inactive=True, and without it they write through unset inverse-map entries (an
    # illegal access). Keep inactive=True in prefill too.
    if x.shape[0] <= min(ggml.mmvq_max_tokens(gu_type), ggml.mmvq_max_tokens(down_type)):
        glu = ("swiglu", 0.0) if math.activation_limit is None else ("swiglu_clamp", math.activation_limit)
        # the producer's q8_1 rows ride on the tensor object: a view, reshape or copy drops them (quantized here then)
        inter = ggml.mul_mat_id_glu(gate_up, gu_type, x, ids, *glu, xq=getattr(x, "ggml_q8_1", None))
    else:
        # Match the fused vector kernel: round after SwiGLU, with its gate and up still in FP32.
        h = ggml.mul_mat_id(gate_up, gu_type, x.float(), ids, inactive=True, tile_experts=experts)
        inter = x.new_empty((*ids.shape, inter_size))
        silu_and_mul(h.view(-1, 2 * inter_size), out=inter.view(-1, inter_size), limit=math.activation_limit)
        del h
    y = ggml.mul_mat_id(down, down_type, inter, ids, inactive=True, tile_experts=experts)
    return _into(out, ggml.moe_weighted_sum(y, weights))


def _prepare_gguf_cpu(state: GgufExpertState, banks, shared):
    """The CPU executor's arguments for GGUF banks: per-layer bank tables, each layer's ggml types
    and slot bytes, computed by the ggml-cpu variant this CPU runs."""
    from bigrabbit.kernel import _cpu_moe, ggml_cpu

    variant = ggml_cpu.select()
    if variant is None:
        raise NotImplementedError("this build has no ggml-cpu kernels (x86-64 only); use --moe-backend offload")
    _cpu_moe.set_ggml_cpu(variant.api)
    tables = [torch.tensor([t.data_ptr() for t in banks[name]], dtype=torch.int64) for name in ("gate_up", "down")]
    ptrs = dict(
        gate_up_ptr=tables[0].data_ptr(), down_ptr=tables[1].data_ptr(), gate_up_scale_ptr=0,
        gate_up_global_ptr=0, down_scale_ptr=0, down_global_ptr=0, gate_up_bias_ptr=0, down_bias_ptr=0,
        gguf_types=[t for pair in state.layer_types for t in pair],
        gguf_slots=[n for gu, dn in zip(banks["gate_up"], banks["down"]) for n in (gu.shape[1], dn.shape[1])],
    )
    return ptrs, (state.hidden, state.intermediate), [*tables, *banks["gate_up"], *banks["down"]]


def _ggml_type_counts(types) -> dict[str, int]:
    """ggml's type names (``q4_K``, ``iq4_nl``) to their layer counts."""
    from bigrabbit.models.gguf.types import type_name

    names = [type_name(t).lower().replace("_k", "_K") for t in types]
    return {name: names.count(name) for name in dict.fromkeys(names)}


def _bind_gguf(math: ExpertMath, state: GgufExpertState, backend: str, experts: int) -> ExpertMethod:
    if math.activation != "silu" or math.router_weight_on_input:
        raise ValueError(f"gguf expert kernels cannot compute {math}")
    check_expert_math("gguf", math)
    from bigrabbit.models.gguf.types import type_name

    layouts = tuple(f"{type_name(g)}/{type_name(d)}" for g, d in state.layer_types)

    def bind(layer_id: int) -> ExpertMethod:
        run = partial(_run_gguf, state.layer_types[layer_id], state.hidden, state.intermediate, experts, math)
        return ExpertMethod(
            run, _no_workspace, speculative_graphs=True, skips_empty_routes=True,
            prefill_skips_empty_routes=True, kernel_backends=("ggml",), for_layer=bind,
            prepare_cpu=partial(_prepare_gguf_cpu, state), cpu_layouts=layouts,
            format_parameters={"gate_up_types": _ggml_type_counts(t for t, _ in state.layer_types),
                               "down_types": _ggml_type_counts(t for _, t in state.layer_types)},
        )

    return bind(0)


def check_expert_math(fmt: str, math: ExpertMath) -> None:
    """Reject math the format's kernels would not compute. Only ds_fp4 rounds expert inputs
    and weights the down input; it always does both, on its 32- or 128-lane grids."""
    if fmt == "ds_fp4":
        ok = (math.activation == "silu" and not math.router_weight_on_input
              and math.gate_up_input_rounding in E4M3_GROUPS
              and math.down_input_rounding in E4M3_GROUPS)
    else:
        ok = (math.gate_up_input_rounding is None and math.down_input_rounding is None
              and not math.router_weight_on_down_input)
    if not ok:
        raise ValueError(f"{fmt} expert kernels cannot compute {math}")


_METHODS = {
    "bf16": ExpertMethod(_run_bf16, _no_workspace, logical_sort=True,
                          speculative_graphs=True,
                          skips_empty_routes=True),
    "fp8_block": ExpertMethod(_run_fp8_block, _no_workspace, logical_sort=True,
                              speculative_graphs=True, skips_empty_routes=True),
    "nvfp4": ExpertMethod(_run_nvfp4, _no_workspace, logical_sort=True,
                           speculative_graphs=True, skips_empty_routes=True),
    "nvfp4_marlin": ExpertMethod(partial(_run_nvfp4_tiled, "nvfp4_marlin"), _no_workspace,
                                  speculative_graphs=True),
    "nvfp4_b12x": ExpertMethod(partial(_run_nvfp4_tiled, "nvfp4_b12x"), _no_workspace,
                                speculative_graphs=True),
    "ds_fp4": ExpertMethod(_run_ds_fp4, _no_workspace, logical_sort=True,
                            skips_empty_routes=True),
}


def bind_expert_method(
    math: ExpertMath,
    layout: ExpertLayout,
    format_state,
    *,
    device: torch.device,
    backend: str,
) -> ExpertMethod:
    """Check that ``layout.format`` can compute ``math`` on ``device`` and bind it.

    ``backend`` is BigRabbit's resolved ``--moe-backend``; ``"fused"`` means the
    experts are resident in GPU memory rather than streamed through a slot cache.
    """
    if layout.format == "nowag":
        from bigrabbit.moe.nowag.method import bind_nowag_method

        return bind_nowag_method(math, layout, format_state, device=device, backend=backend)
    if layout.format == "gguf":
        return _bind_gguf(math, format_state, backend, layout.num_experts)
    if layout.format not in _METHODS:
        raise ValueError(f"no expert compute method for format {layout.format!r}")
    check_expert_math(layout.format, math)
    method = _METHODS[layout.format]
    return replace(method, run=partial(method.run, math, backend == "fused"),
                   kernel_backends=(layout.format,))


__all__ = [
    "E4M3_GROUP128_UE8M0",
    "E4M3_GROUP32_UE8M0",
    "E4M3_GROUPS",
    "ExpertLayout",
    "ExpertMath",
    "ExpertMethod",
    "GgufExpertState",
    "bind_expert_method",
    "check_expert_math",
    "expert_math",
]
