"""NoWAG expert compute bound to the model's expert math."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial

import torch

from bigrabbit.moe.expert_format import (
    E4M3_GROUP128_UE8M0,
    ExpertLayout,
    ExpertMath,
    ExpertMethod,
)

from bigrabbit.kernel.nowag import cuda_ops
from bigrabbit.kernel.nowag.moe_activation import MoeActivationMath
from bigrabbit.kernel.nowag.moe_auto import (
    TRITON,
    MoeCandidate,
    MoeProblem,
    default_candidate,
    shortfall,
    moe_auto_workspace_spec,
    nowag_moe_auto,
    workspace_envelope,
)
from bigrabbit.kernel.nowag.moe_prepare import prepare_moe_auto
from bigrabbit.kernel.triton.dsv4.fp8_linear import (
    act_quant_fp8_inplace,
    act_quant_fp8_roundtrip,
)

from .weights import BIAS_NAMES, NowagState

# Where the down input normalizer is applied: folded into the Gate/Up epilogue, or
# after the down input rounding (it must not move across that rounding point).
_GATE_UP_EPILOGUE_NORM = "gate_up_epilogue"
_DOWN_PROLOGUE_NORM = "down_prologue"


# Model activation name -> the NoWAG kernels' gated activation.
_ACTIVATION_KINDS = {
    "silu": "silu_mul",
    "swish": "silu_mul",
    "gelu": "gelu_mul",
    "gelu_tanh": "gelu_tanh_mul",
    "gelu_pytorch_tanh": "gelu_tanh_mul",
    "swigluoai": "swigluoai_mul",
}


def check_nowag_math(math: ExpertMath) -> None:
    """Raise for expert math the NoWAG kernels cannot compute yet."""
    if math.activation not in _ACTIVATION_KINDS:
        raise NotImplementedError(
            f"NoWAG experts cannot compute activation {math.activation!r} yet"
        )
    if math.router_weight_on_input:
        raise NotImplementedError(
            "NoWAG experts cannot apply router weights on the expert input yet"
        )
    for name in ("gate_up_input_rounding", "down_input_rounding"):
        if getattr(math, name) not in (None, E4M3_GROUP128_UE8M0):
            raise NotImplementedError(
                f"NoWAG experts cannot compute {name}={getattr(math, name)!r}"
            )


def _kernel_math(math: ExpertMath) -> dict:
    """The kernel's math arguments, which also key its execution profiles."""
    return dict(
        activation_kind=_ACTIVATION_KINDS[math.activation],
        swiglu_limit=math.activation_limit,
        gate_up_input_rounding=math.gate_up_input_rounding or "none",
        down_input_rounding=math.down_input_rounding or "none",
        down_norm_placement=(
            _DOWN_PROLOGUE_NORM if math.down_input_rounding else _GATE_UP_EPILOGUE_NORM
        ),
    )


def _round_down_input(middle: torch.Tensor) -> torch.Tensor:
    return act_quant_fp8_inplace(middle, 128)


def bind_nowag_method(
    math: ExpertMath,
    layout: ExpertLayout,
    state: NowagState,
    *,
    device: torch.device,
    backend: str,
) -> ExpertMethod:
    from .cpu import prepare_cpu_weights

    check_nowag_math(math)
    kernel_backend = os.environ.get("BIGRABBIT_NOWAG_BACKEND", "auto")
    if kernel_backend not in ("triton", "auto"):
        raise ValueError("BIGRABBIT_NOWAG_BACKEND must be 'triton' or 'auto'")
    auto = kernel_backend == "auto" and device.type == "cuda"
    problem = MoeProblem(
        device_index=device.index if device.index is not None else 0,
        hidden_size=layout.hidden_size, intermediate_size=state.intermediate_size,
        num_experts=layout.num_experts,
        math=MoeActivationMath(activation_alpha=math.activation_alpha, **_kernel_math(math)),
        group_size=state.d, assignment_bits=state.assignment_bits,
        down_input_group_start_lane=state.down_start_lane,
        router_weight_on_middle=math.router_weight_on_down_input,
        sharded=state.intermediate_size != layout.intermediate_size,
    )
    if device.type == "cuda":
        cuda_ops._extension()  # compile before warmup and graph capture, not mid-forward
    if auto:
        # Load the bundled profiles here, not inside a budget query.
        workspace_envelope(problem, 1, 1, bank_rows=layout.num_experts)
    # Prepared choices and what calls met since; replaced whole by each preparation.
    kernels = {"policy": {}, "generation": 0, "uncovered": {}, "outside": None}
    backends = ("triton",) + (("cuda_exact_k48",) if auto and problem.exact else ()) + (
        ("cuda_small_batch",) if auto and problem.routewise else ())
    return ExpertMethod(
        run=partial(_run, math, problem, auto, kernels),
        workspace_spec=partial(_workspace_spec, problem, auto),
        kernel_backends=backends,
        format_parameters={"d": state.d, "assignment_bits": state.assignment_bits},
        speculative_graphs=True,
        skips_empty_routes=True,
        prepare_cpu=partial(prepare_cpu_weights, math, state),
        prepare=partial(_prepare, problem, kernels) if auto else None,
        observe=partial(_observe, kernels) if auto else None,
    )


def _prepare(problem: MoeProblem, state: dict, *, banks, shared, valid_bank_rows, row_counts,
             top_k, workspace, temporary_bytes, deadline, prefill=None) -> dict:
    if any(name in banks for name in BIAS_NAMES):
        problem = replace(problem, biased=True)
    policy, report = prepare_moe_auto(
        problem, banks=banks, codebook=shared["codebook"], valid_bank_rows=valid_bank_rows,
        row_counts=row_counts, top_k=top_k, workspace=workspace,
        temporary_bytes=temporary_bytes, deadline=deadline, prefill=prefill)
    device = shared["codebook"].device
    state.update(
        policy={(phase, top_k, bank_rows): entry for (phase, bank_rows), entry in policy.items()},
        generation=state["generation"] + 1, uncovered={}, scope=report.get("coverage"),
        outside=torch.zeros(1, dtype=torch.int32, device=device),
        outside_host=torch.zeros(1, dtype=torch.int32, pin_memory=True))
    report["generation"] = state["generation"]
    return report


def _observe(state: dict) -> dict:
    """What calls met since the latest preparation; never waits on the GPU."""
    if state["outside"] is None:
        return {"generation": 0}
    # The copy lands by the next look, so a flag shows up one look late.
    routes_outside = bool(state["outside_host"][0])
    state["outside_host"].copy_(state["outside"], non_blocking=True)
    return {"generation": state["generation"], "coverage": state["scope"],
            "uncovered_calls": dict(state["uncovered"]),
            "routes_outside_measured_range": routes_outside}


def _prepared(state: dict, phase: str, rows: int, top_k: int, bank_rows: int):
    """Prepared candidates for this call: measured for a decode row count, estimated over
    the prefill row range."""
    entry = state["policy"].get((phase, top_k, bank_rows))
    if entry is None:
        return None
    if "points" in entry:
        return entry["points"].get(rows)
    return next((c for low, high, c in entry["segments"] if low <= rows <= high), None)


def _workspace_spec(problem: MoeProblem, auto: bool, rows: int, top_k: int, *,
                    bank_rows: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    if auto:
        return workspace_envelope(problem, rows, top_k, bank_rows=bank_rows)
    return moe_auto_workspace_spec(
        (MoeCandidate(TRITON),), rows=rows, top_k=top_k, hidden_size=problem.hidden_size,
        intermediate_size=problem.intermediate_size, bank_rows=bank_rows,
        model_num_experts=problem.num_experts) if rows else {}


def _run(
    math: ExpertMath,
    problem: MoeProblem,
    auto: bool,
    state: dict,
    x: torch.Tensor,
    slots: torch.Tensor,
    topk_weights: torch.Tensor,
    banks: dict[str, torch.Tensor],
    shared: dict[str, torch.Tensor],
    *,
    workspace=None,
    out: torch.Tensor | None = None,
    prefill: bool = False,
    sort_rows: int | None = None,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(x) if out is None else out
    rows, top_k = slots.shape
    bank_rows = banks["gate_assignments"].shape[0]
    # Expert biases (any of the three) run only on the generic path, which applies them.
    biased = any(name in banks for name in BIAS_NAMES)
    plain = problem.routewise and not biased
    candidates = (MoeCandidate(TRITON),)
    if auto and not biased:
        phase = "prefill" if prefill else "decode"
        prepared = _prepared(state, phase, rows, top_k, bank_rows)
        default = default_candidate(problem, rows, top_k, bank_rows, not prefill)
        if prepared:
            candidates = prepared
        else:
            if state.get("scope") in ("validated", "partial"):
                # Host-known gaps: a captured graph records its rows once, eager calls each time.
                key = f"{phase}:{rows}:{bank_rows}"
                state["uncovered"][key] = state["uncovered"].get(key, 0) + 1
            # Unmeasured choices stay inside the frozen workspace.
            if workspace is None or not shortfall((default,), workspace, rows=rows, top_k=top_k,
                                                  bank_rows=bank_rows,
                                                  model_num_experts=problem.num_experts):
                candidates = (default,)
    # The rounded input is staged in ``out`` until the final sum overwrites it.
    if (math.gate_up_input_rounding is not None and out is not None
            and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()):
        raise ValueError("NoWAG out must not share storage with x")
    if out is None:
        out = torch.empty_like(x)
    fused = None if plain else dict(
        group_size=problem.group_size,
        assignment_bits=problem.assignment_bits,
        down_input_group_start_lane=problem.down_input_group_start_lane,
        router_weight_on_middle=problem.router_weight_on_middle,
        activation_alpha=math.activation_alpha,
        gate_bias=banks.get("gate_bias"),
        up_bias=banks.get("up_bias"),
        down_bias=banks.get("down_bias"),
        **_kernel_math(math),
        gate_up_input_transform=(
            partial(act_quant_fp8_roundtrip, block=128, output=out)
            if math.gate_up_input_rounding is not None else None),
        middle_transform=_round_down_input if math.down_input_rounding is not None else None,
    )
    return nowag_moe_auto(
        hidden_states=x, topk_ids=slots, topk_weights=topk_weights,
        codebook=shared["codebook"], banks=banks, candidates=candidates,
        workspace=workspace, output=out, model_num_experts=problem.num_experts, fused=fused,
        outside=state["outside"],
    )
