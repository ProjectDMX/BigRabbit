from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from bigrabbit.distributed import DistributedCommunicator, get_tp_info
from bigrabbit.layers import (
    BaseOP,
    LinearColParallelMerged,
    LinearReplicated,
    LinearRowParallel,
    MergedGemv,
    activated_forward,
    make_moe_layer,
)

from bigrabbit.kernel.triton.fp8_block_linear import Fp8BlockColMerged, Fp8BlockLinear
from bigrabbit.kernel.triton.gated_add import add_gated_, add_gated_supports

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig


class _SharedExpert(BaseOP):
    """Always-present shared SwiGLU expert of width ``shared_expert_intermediate_size``. Under
    TP a rank holds ``intermediate_size / tp`` of it and returns its partial output unreduced:
    the MoE block adds it to the routed partial and reduces once (``reduce=True``: this layer
    reduces, for a dense MLP with no block around it)."""

    def __init__(self, config: ModelConfig, hidden_size: int, intermediate_size: int,
                 reduce: bool = False):
        plan = getattr(config, "dense_precision", "source")
        if plan == "source" and get_tp_info().size > 1 and getattr(
                config, "dense_quant", "none") in ("fp8_block", "nvfp4"):
            raise NotImplementedError("a checkpoint-quantized shared expert serves at TP=1 only")
        if plan != "source":
            from bigrabbit.models.quant_linear import make_col_merged_quant, make_row_parallel_quant

            self.gate_up_proj = make_col_merged_quant(
                "none", hidden_size, [intermediate_size, intermediate_size], dense_precision=plan,
            )
            self.down_proj = make_row_parallel_quant(
                "none", intermediate_size, hidden_size, dense_precision=plan, reduce=reduce
            )
        elif config.dense_quant == "fp8_block":
            self.gate_up_proj = Fp8BlockColMerged(
                hidden_size, [intermediate_size, intermediate_size], has_bias=False
            )
            self.down_proj = Fp8BlockLinear(intermediate_size, hidden_size, has_bias=False)
        elif getattr(config, "dense_quant", "none") == "nvfp4":
            # NVFP4 checkpoint: keep the shared expert's NVFP4 weights native (W4A16).
            from bigrabbit.kernel.triton.nvfp4_linear import Nvfp4DenseColMerged, Nvfp4DenseLinear

            self.gate_up_proj = Nvfp4DenseColMerged(
                hidden_size, [intermediate_size, intermediate_size], has_bias=False
            )
            self.down_proj = Nvfp4DenseLinear(intermediate_size, hidden_size, has_bias=False)
        else:
            self.gate_up_proj = LinearColParallelMerged(
                hidden_size, [intermediate_size, intermediate_size], has_bias=False
            )
            self.down_proj = LinearRowParallel(intermediate_size, hidden_size, has_bias=False,
                                               reduce=reduce)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return activated_forward(self.down_proj, self.gate_up_proj.forward(x), "silu_mul")


class Qwen3_5DenseMLP(_SharedExpert):
    """Dense (non-MoE) SwiGLU MLP for dense Qwen3.x checkpoints (e.g. 27B): ``gate_up_proj``
    (fused gate|up) + ``down_proj`` at full ``intermediate_size``. Same structure (and quant
    dispatch) as the shared expert -- NVFP4 (W4A16) when ``dense_quant=="nvfp4"``, else bf16 --
    so it reuses ``_SharedExpert`` directly and keeps the state-dict keys flat
    (``...layers.N.mlp.{gate_up_proj,down_proj}``)."""

    def __init__(self, config: ModelConfig):
        super().__init__(config, config.hidden_size, config.intermediate_size, reduce=True)


class Fp32ExpertRouter(MergedGemv):
    """Keep the expert scores and shared gate in FP32 through top-k and sigmoid."""

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            scores = torch.mm(x, self.weight.T, out_dtype=torch.float32)
        else:
            scores = torch.nn.functional.linear(x.float(), self.weight.float())
        experts = self.parts[0].local_output_size
        return [scores[:, :experts], scores[:, experts:experts + 1]]


class Qwen3_5MoE(BaseOP):
    """Routed MoE (256 experts, top-8) plus a gated shared expert:

        out = routed(x) + sigmoid(shared_expert_gate(x)) * shared_expert(x)

    Router softmaxes over all experts, takes top-k, and renormalizes (HF semantics).
    """

    def __init__(self, config: ModelConfig, layer_id: int | None = None, experts=None, *,
                 router_type=MergedGemv, tp_sum_dtype: torch.dtype | None = None):
        weight_format = (
            "fp8_block" if getattr(config, "expert_quant", "none") == "fp8_block" else "bf16"
        )
        self.experts = experts or make_moe_layer(
            config, layer_id=layer_id, renormalize=True, weight_format=weight_format
        )
        self.gate = LinearReplicated(config.hidden_size, config.num_experts, has_bias=False)
        self.shared_expert = _SharedExpert(
            config, config.hidden_size, config.shared_expert_intermediate_size
        )
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)
        self._tp_size = get_tp_info().size
        self._tp_sum_dtype = tp_sum_dtype
        self._comm = DistributedCommunicator()
        # The router and the shared-expert gate read the same input: one GEMV serves both.
        self.router = router_type(self.gate, self.shared_expert_gate)

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        self.router.merge()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        # Compute the router + shared expert BEFORE the routed experts: the fused MoE
        # kernel may write into ``hidden_states`` in place, which would corrupt the
        # shared expert's input (HF also evaluates the shared expert first).
        router_logits, shared_gate = self.router.forward(hidden_states)
        shared = self.shared_expert.forward(hidden_states)
        # Under TP both parts are this rank's partials (the gate is whole): sum, then reduce once.
        routed = self.routed(hidden_states, router_logits, reduce=self._tp_size == 1)
        if self._tp_size > 1 and self._tp_sum_dtype is not None:
            # The weighted partials belong to one output. Round after the across-rank sum.
            out = routed + shared * shared_gate.to(self._tp_sum_dtype).sigmoid()
        elif add_gated_supports(routed):
            out = add_gated_(routed, shared, shared_gate)
        else:
            out = routed + shared * torch.sigmoid(shared_gate).to(shared.dtype)
        if self._tp_size > 1:
            out = self._comm.all_reduce(out).to(routed.dtype)
        return out.view(num_tokens, hidden_dim)

    def routed(self, hidden_states: torch.Tensor, router_logits: torch.Tensor,
               reduce: bool = True) -> torch.Tensor:
        return self.experts.forward(hidden_states=hidden_states, router_logits=router_logits,
                                    reduce=reduce)


__all__ = ["Fp32ExpertRouter", "Qwen3_5MoE", "Qwen3_5DenseMLP"]
