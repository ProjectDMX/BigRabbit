"""NoWAG routed experts: the one place that chooses how they are computed.

A call runs a frozen tuple of candidates. Every candidate computes the same experts into
one shared route buffer that is summed once. With several candidates the device picks
one from the current routes before any expert work and the others exit on launch, so one
captured graph follows the routes of every replay without host readback.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from bigrabbit.kernel import moe_sum_reduce_triton
from bigrabbit.kernel.triton.moe_align import (
    moe_align_block_size,
    moe_align_block_size_adaptive,
    moe_align_block_size_adaptive_tail64,
    moe_align_select,
    uses_large_moe_align,
)

from . import cuda_ops
from .execution_profile import (
    cuda_hardware_key,
    cuda_moe_profile_ranges,
    profiled_moe_expert_rows,
    select_cuda_moe_backend,
)
from .moe_activation import NO_ACTIVATION_ROUNDING, SILU_MUL, MoeActivationMath
from .moe_ops import (
    MAX_STRUCTURAL_DOWN_BLOCK_M,
    moe_middle_workspace_layout,
    nowag_fused_moe,
    padded_down_k48_width,
    structural_down_block_m,
)
from .moe_tuning import MoeCudaLaunchPlan, select_cuda_moe_launch_plan

ROUTEWISE = "cuda_routewise"
GROUPED = "cuda_grouped"
EXACT = "cuda_exact_k48"
TRITON = "triton"


@dataclass(frozen=True)
class MoeCandidate:
    """One complete way to compute the experts and its predicted time.

    ``cuda_routewise`` runs one task per route (``num_warps``/``ctas_per_sm``);
    ``cuda_grouped`` shares decoding across four aligned routes;
    ``cuda_exact_k48`` and ``triton`` group aligned routes per expert, Exact with
    ``launch_plan``. The device keeps the first candidate with the smallest
    ``base + slope * work``, where work is the valid route count for routewise and
    the number of per-expert aligned blocks for grouped candidates; the prediction
    was measured for work in ``[work_low, work_high]``.
    """

    backend: str
    launch_plan: MoeCudaLaunchPlan | None = None
    num_warps: int = 14
    ctas_per_sm: int = 1
    base: float = 0.0
    slope: float = 0.0
    work_low: int = 0
    work_high: int = 2**31 - 1

    def __post_init__(self) -> None:
        if self.backend not in (ROUTEWISE, GROUPED, EXACT, TRITON):
            raise ValueError(f"unknown NoWAG MoE backend {self.backend!r}")
        if (self.backend == EXACT) != (self.launch_plan is not None):
            raise ValueError("an Exact-K48 candidate needs exactly a launch plan")

    def align_block(self, rows: int, top_k: int, model_num_experts: int) -> int:
        """Rows per aligned expert block; 0 when the candidate reads routes unaligned."""
        if self.backend == ROUTEWISE:
            return 0
        if self.backend == GROUPED:
            return 4
        if self.backend == TRITON:
            return structural_down_block_m(rows, top_k, model_num_experts)
        return 16 if self.launch_plan.adaptive_m_tiles else self.launch_plan.down.block_m


@dataclass(frozen=True)
class MoeProblem:
    """A routed-expert computation without its routes: what every choice keys on."""

    device_index: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    math: MoeActivationMath = MoeActivationMath()
    dtype: torch.dtype = torch.bfloat16
    group_size: int = 6
    assignment_bits: int = 12
    down_input_group_start_lane: int = 0
    pad_down_to_k48: bool = False
    assignment_layout: str = "word_major"
    router_weight_on_middle: bool = False
    # A tensor-parallel shard. One that starts on a codeword boundary (lane 0) is computed by
    # every kernel like a narrower whole expert (tests/moe/test_nowag_tp_split.py); a shard
    # starting mid-codeword is not ``plain``.
    sharded: bool = False
    # Expert biases run on the generic Triton path only.
    biased: bool = False

    @property
    def physical_intermediate_size(self) -> int:
        if not self.pad_down_to_k48:
            return self.intermediate_size
        return padded_down_k48_width(self.intermediate_size, self.down_input_group_start_lane)

    @property
    def exact(self) -> bool:
        """Exact-K48 implements this math: SiLU over D6, router weight on the output."""
        return (self.math.activation_kind == SILU_MUL and self.group_size == 6
                and not self.router_weight_on_middle and not self.biased)

    @property
    def plain(self) -> bool:
        """Plain SiLU over D6/B12 BF16 from lane 0: what every candidate computes alike."""
        m = self.math
        return (self.exact and self.assignment_bits == 12 and self.dtype == torch.bfloat16
                and m.swiglu_limit is None and m.gate_up_input_rounding == NO_ACTIVATION_ROUNDING
                and m.down_input_rounding == NO_ACTIVATION_ROUNDING
                and self.down_input_group_start_lane == 0 and not self.pad_down_to_k48
                and self.assignment_layout == "word_major")

    @property
    def routewise(self) -> bool:
        return self.plain

    def _profile_key(self) -> dict:
        return dict(device=torch.device("cuda", self.device_index), dtype=self.dtype,
                    group_size=self.group_size, assignment_bits=self.assignment_bits,
                    codebook_size=1 << self.assignment_bits)

    def _profile_shape(self, top_k: int, bank_rows: int) -> dict:
        return dict(
            num_experts=self.num_experts, physical_expert_rows=bank_rows,
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size,
            physical_intermediate_size=self.physical_intermediate_size,
            pad_down_to_k48=self.pad_down_to_k48,
            down_input_group_start_lane=self.down_input_group_start_lane,
            assignment_layout=self.assignment_layout, structural_down=True, top_k=top_k,
            **self.math.profile_identity(),
        )

    def _profile_ranges(self, kind: str, top_k: int, bank_rows: int):
        return cuda_moe_profile_ranges(kind=kind, **self._profile_key(),
                                       **self._profile_shape(top_k, bank_rows))

    def _profiled_bank_rows(self, kind: str, bank_rows: int) -> tuple[int, ...]:
        rows = profiled_moe_expert_rows(**self._profile_key(), kind=kind)
        return tuple(r for r in rows if r <= bank_rows)


def _pre_expansion_routewise(hidden_size: int, intermediate_size: int) -> bool:
    """Geometry the default 14-warp routewise launch tiled before the shape expansion: a
    128-column multiple with at most 56 Gate/Up and 14 Down 48-wide packets."""
    return (hidden_size % 128 == 0 and intermediate_size % 128 == 0
            and -(-hidden_size // 48) <= 56 and -(-intermediate_size // 48) <= 14)


# Route count up to which the pre-expansion default ran routewise without a profile.
_UNPROFILED_ROUTEWISE_ROUTES = 256


@lru_cache(maxsize=4096)
def default_candidate(problem: MoeProblem, rows: int, top_k: int, bank_rows: int,
                      decode: bool) -> MoeCandidate:
    """The choice without local measurements: a bundled measured profile, else the
    routewise range accepted before the shape expansion, else generic Triton.

    The pre-expansion range is a performance default, not a capability limit: explicit
    candidates still accept every shape the kernels compute.
    """
    if not problem.exact:
        return MoeCandidate(TRITON)
    if decode and problem.routewise:
        for low, high, warps, ctas in problem._profile_ranges("moe_decode", top_k, bank_rows):
            if low <= rows <= high:
                return MoeCandidate(ROUTEWISE, num_warps=warps, ctas_per_sm=ctas)
        if (rows * top_k <= _UNPROFILED_ROUTEWISE_ROUTES
                and _pre_expansion_routewise(problem.hidden_size, problem.intermediate_size)):
            return MoeCandidate(ROUTEWISE)
    key, shape = problem._profile_key(), problem._profile_shape(top_k, bank_rows)
    if select_cuda_moe_backend(**key, **shape, num_tokens=rows) != EXACT:
        return MoeCandidate(TRITON)
    plan = select_cuda_moe_launch_plan(
        hardware_key=cuda_hardware_key(key.pop("device")), **key, **shape, num_tokens=rows)
    return MoeCandidate(EXACT, plan)


def workspace_envelope(problem: MoeProblem, rows: int, top_k: int, *,
                       bank_rows: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Fixed workspace for calls of up to ``rows`` tokens over ``bank_rows`` bank rows.

    It bounds generic Triton, Exact-K48 where a bundled profile can run it and the
    routewise kernels in their default and profiled ranges. The budget solver bisects
    on this cost, so it does not fall as rows or bank rows grow: an Exact-K48 plan at
    fewer bank rows also bounds every larger cache.
    """
    if rows == 0:
        return {}
    routes = rows * top_k
    plans = [(bank_rows, routes, dict(
        alignment_block_m=structural_down_block_m(rows, top_k, problem.num_experts),
        compute_slabs=1, adaptive_m_tiles=False))]
    if problem.exact:
        exact_tokens = (
            (r, max((min(rows, high) for low, high, _, _ in problem._profile_ranges("moe", top_k, r)
                     if low <= rows), default=0))
            for r in problem._profiled_bank_rows("moe", bank_rows))
        plans += [(r, tokens * top_k, dict(
            alignment_block_m=MAX_STRUCTURAL_DOWN_BLOCK_M, compute_slabs=2, adaptive_m_tiles=True,
            adaptive_residual_policy=policy))
            for r, tokens in exact_tokens if tokens for policy in ("bm16", "tail64")]
    middle_rows = max(moe_middle_workspace_layout(
        num_routes=plan_routes, num_experts=experts, layer_experts=problem.num_experts,
        physical_intermediate_size=problem.physical_intermediate_size, structural_down=True,
        caller_owned_alignment_storage=False, **plan).total_rows
        for experts, plan_routes, plan in plans)
    spec = {
        "route_output": ((routes, problem.hidden_size), torch.bfloat16),
        "middle": ((middle_rows, problem.physical_intermediate_size), torch.bfloat16),
        "select": ((1,), torch.int32),
    }
    if problem.routewise:
        # The default range, and the profiled ranges a large batch cap or speculative
        # verify still takes for its small steps.
        routewise_routes = max([min(routes, _UNPROFILED_ROUTEWISE_ROUTES)] + [
            min(rows, high) * top_k for r in problem._profiled_bank_rows("moe_decode", bank_rows)
            for low, high, _, _ in problem._profile_ranges("moe_decode", top_k, r) if low <= rows])
        spec["routewise"] = ((cuda_ops.moe_small_batch_scratch_bytes(
            routewise_routes, problem.hidden_size, problem.intermediate_size),), torch.uint8)
    return spec


def align_routes(
    topk_ids: torch.Tensor,
    block_size: int,
    physical_expert_rows: int,
    *,
    alignment_storage: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if alignment_storage is None and topk_ids.numel() <= 256:
        return cuda_ops.moe_sparse_route_align(
            topk_ids=topk_ids, block_size=block_size, num_experts=physical_expert_rows
        )
    return moe_align_block_size(
        topk_ids, block_size, physical_expert_rows, alignment_storage=alignment_storage
    )


def _middle_rows(candidate: MoeCandidate, routes: int, bank_rows: int, align: int,
                 intermediate_size: int, layer_experts: int) -> int:
    plan = candidate.launch_plan
    adaptive = plan is not None and plan.adaptive_m_tiles
    return moe_middle_workspace_layout(
        num_routes=routes, num_experts=bank_rows, layer_experts=layer_experts,
        alignment_block_m=align,
        physical_intermediate_size=intermediate_size, structural_down=True,
        compute_slabs=2 if candidate.backend == EXACT else 1, adaptive_m_tiles=adaptive,
        caller_owned_alignment_storage=False,
        **({"adaptive_residual_policy": plan.adaptive_residual_policy} if adaptive else {}),
    ).total_rows


def _middle_need(candidates, aligns, routes: int, bank_rows: int, intermediate: int,
                 layer_experts: int) -> int:
    return max((_middle_rows(c, routes, bank_rows, a, intermediate, layer_experts)
                for c, a in zip(candidates, aligns) if a and c.backend != GROUPED), default=0)


def shortfall(candidates: tuple[MoeCandidate, ...], workspace: dict[str, torch.Tensor], *,
              rows: int, top_k: int, bank_rows: int, model_num_experts: int) -> int:
    """Bytes one call of ``rows`` tokens running ``candidates`` allocates beyond ``workspace``.

    Mirrors :func:`nowag_moe_auto`: a buffer too small is replaced whole while the
    workspace keeps the old one, so the whole new buffer counts.
    """
    routes = rows * top_k
    middle = workspace["middle"]
    aligns = [c.align_block(rows, top_k, model_num_experts) for c in candidates]
    need = _middle_need(candidates, aligns, routes, bank_rows, middle.shape[1], model_num_experts)
    middle_bytes = middle.numel() * middle.element_size()
    extra = 0
    if need > middle.shape[0]:
        extra = middle_bytes = need * middle.shape[1] * middle.element_size()
    if any(c.backend in (ROUTEWISE, GROUPED) for c in candidates):
        scratch = cuda_ops.moe_small_batch_scratch_bytes(
            routes, workspace["route_output"].shape[1], middle.shape[1])
        own = workspace.get("routewise")
        if (own is None or own.numel() < scratch) and middle_bytes < scratch:
            extra += -(-scratch // middle.element_size()) * middle.element_size()
    return extra


def moe_auto_workspace_spec(
    candidates: tuple[MoeCandidate, ...], *, rows: int, top_k: int, hidden_size: int,
    intermediate_size: int, bank_rows: int, model_num_experts: int,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Buffers one call over ``rows`` tokens needs; a larger buffer serves fewer rows.

    Entries may start with arbitrary contents. After a call with several candidates,
    ``select[0]`` holds the index the device ran.
    """
    routes = rows * top_k
    aligns = [c.align_block(rows, top_k, model_num_experts) for c in candidates]
    middle = max(_middle_need(candidates, aligns, routes, bank_rows, intermediate_size,
                              model_num_experts), 1)
    spec = {
        "route_output": ((routes, hidden_size), torch.bfloat16),
        "middle": ((middle, intermediate_size), torch.bfloat16),
        "select": ((1,), torch.int32),
    }
    if any(c.backend in (ROUTEWISE, GROUPED) for c in candidates):
        spec["routewise"] = ((cuda_ops.moe_small_batch_scratch_bytes(
            routes, hidden_size, intermediate_size),), torch.uint8)
    return spec


def _routewise_scratch(workspace: dict[str, torch.Tensor], middle: torch.Tensor, routes: int,
                       hidden: int, intermediate: int) -> torch.Tensor:
    need = cuda_ops.moe_small_batch_scratch_bytes(routes, hidden, intermediate)
    own = workspace.get("routewise")
    if own is not None and own.numel() >= need:
        if not getattr(own, "nowag_routewise_ready", False):
            own.zero_()  # the kernels leave their counters zero from here on
            own.nowag_routewise_ready = True
        return own
    # Past its own range the scratch borrows the grouped candidates' storage.
    if middle.numel() * middle.element_size() < need:
        middle = middle.new_empty((-(-need // middle.element_size()),))
    return middle.view(torch.uint8).flatten()[:need].zero_()


def _no_sum(route_output: torch.Tensor, output: torch.Tensor) -> None:
    pass


def nowag_moe_auto(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    codebook: torch.Tensor,
    banks: dict[str, torch.Tensor],
    candidates: tuple[MoeCandidate, ...],
    workspace: dict[str, torch.Tensor] | None,
    output: torch.Tensor,
    model_num_experts: int,
    fused: dict | None = None,
    outside: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write ``sum_k w[m,k] * expert[ids[m,k]](x[m])`` into ``output`` ``[M,H]``.

    ``ids`` index the word-major ``banks`` rows; negative ids contribute zero.
    ``codebook`` is the shared ``[4096, 6]`` table. ``workspace`` covers
    :func:`moe_auto_workspace_spec` for at least these rows, or is None to allocate
    per call; candidates past its buffers (see :func:`shortfall`) allocate new ones per
    call. With several candidates, a given int32 ``outside[0]`` becomes 1 once a call's
    routes leave the selected candidate's measured work range. ``fused`` passes other
    expert math to ``nowag_fused_moe``; the routewise kernels compute plain SiLU only.
    """
    if not 1 <= len(candidates) <= 4:
        raise ValueError("nowag_moe_auto takes one to four candidates")
    rows, top_k = topk_ids.shape
    routes = topk_ids.numel()
    hidden = hidden_states.shape[1]
    intermediate = banks["gate_output_norm"].shape[1]
    bank_rows = banks["gate_assignments"].shape[0]
    aligns = [c.align_block(rows, top_k, model_num_experts) for c in candidates]
    if fused and any(c.backend in (ROUTEWISE, GROUPED) for c in candidates):
        raise ValueError("routewise candidates compute plain SiLU experts only")
    if workspace is None:
        workspace = {name: torch.empty(shape, dtype=dtype, device=hidden_states.device)
                     for name, (shape, dtype) in moe_auto_workspace_spec(
                         candidates, rows=rows, top_k=top_k, hidden_size=hidden,
                         intermediate_size=intermediate, bank_rows=bank_rows,
                         model_num_experts=model_num_experts).items()}
    middle = workspace["middle"]
    need = _middle_need(candidates, aligns, routes, bank_rows, middle.shape[1], model_num_experts)
    if need > middle.shape[0]:
        # Past the frozen workspace grouped candidates take their middle per call; a captured
        # graph draws it from its own pool, which graph storage accounting prices.
        middle = middle.new_empty((need, middle.shape[1]))
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    # Every CUDA candidate reads FP32 route weights.
    weights = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    route_output = workspace["route_output"][:routes]
    enabled = row_counts = None
    if len(candidates) > 1:
        sorted_ids, expert_ids, enabled, row_counts = moe_align_select(
            ids, bank_rows, [(a, a, c.base, c.slope, c.work_low, c.work_high)
                             for c, a in zip(candidates, aligns)],
            workspace["select"], outside)
    if any(aligns):
        # Grouped kernels write only valid routes; the shared sum reads every route.
        route_output.masked_fill_(ids.view(-1, 1) < 0, 0.0)
    if any(c.backend in (ROUTEWISE, GROUPED) for c in candidates):
        scratch = _routewise_scratch(workspace, middle, routes, hidden, intermediate)
    large = uses_large_moe_align(routes)
    cb = codebook.unsqueeze(0)
    for i, (candidate, align) in enumerate(zip(candidates, aligns)):
        if candidate.backend in (ROUTEWISE, GROUPED):
            grouped = {}
            if candidate.backend == GROUPED:
                if row_counts is None:
                    tickets, _, count = align_routes(ids, 4, bank_rows)
                else:
                    tickets, count = sorted_ids, row_counts[i:i + 1]
                grouped = dict(sorted_tickets=tickets, num_tickets_post_padded=count)
            cuda_ops.moe_small_batch(
                hidden_states=hidden_states, topk_ids=ids, topk_weights=weights,
                codebook=codebook, banks=banks, scratch=scratch, route_output=route_output,
                num_warps=candidate.num_warps, ctas_per_sm=candidate.ctas_per_sm,
                enabled=None if enabled is None else enabled[i:i + 1], **grouped,
            )
            continue
        aligned = dict(
            align_routes=align_routes,
            align_routes_adaptive=moe_align_block_size_adaptive if large else None,
            align_routes_adaptive_tail64=moe_align_block_size_adaptive_tail64 if large else None,
        ) if row_counts is None else dict(
            align_routes=lambda *_, n=row_counts[i:i + 1]: (sorted_ids, expert_ids, n))
        nowag_fused_moe(
            hidden_states=hidden_states,
            gate_codebook=cb, gate_packed_assignments=banks["gate_assignments"],
            gate_input_norm=banks["gate_input_norm"], gate_output_norm=banks["gate_output_norm"],
            gate_in_features=hidden,
            up_codebook=cb, up_packed_assignments=banks["up_assignments"],
            up_input_norm=banks["up_input_norm"], up_output_norm=banks["up_output_norm"],
            up_in_features=hidden,
            down_codebook=cb, down_packed_assignments=banks["down_assignments"],
            down_input_norm=banks["down_input_norm"],
            down_output_norm=banks["down_output_norm"], down_in_features=intermediate,
            topk_weights=weights, topk_ids=ids, model_num_experts=model_num_experts,
            assignment_layout="word_major", validate_route_ids=False,
            gate_up_backend=candidate.backend, down_backend=candidate.backend,
            cuda_launch_plan=candidate.launch_plan, output=output,
            middle_workspace=middle, route_output_workspace=route_output,
            sum_routes=_no_sum, **aligned, **(fused or {}),
        )
    moe_sum_reduce_triton(route_output.view(rows, top_k, hidden), output)
    return output
