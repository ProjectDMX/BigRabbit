"""GLM-5.3 MoE block: a BF16 shared expert plus the top-k NVFP4 routed experts, which the
offload family serves from the expert banks (bank = layer - first_k_dense_replace)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from bigrabbit.core import get_global_ctx
from bigrabbit.kernel.triton.nvfp4_linear import Nvfp4DenseColMerged, Nvfp4DenseRowParallel
from bigrabbit.layers import BaseOP, LinearColParallelMerged, LinearRowParallel, make_moe_layer
from bigrabbit.moe.routing import mask_padded_routes, noaux_tc_topk, padded_rows

from .mlp import Glm5NextMLP

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig


class Glm5NextRouter(BaseOP):
    """``mlp.gate``: the BF16 router weight and its fp32 selection bias."""

    def __init__(self, config: ModelConfig) -> None:
        self.weight = torch.empty(config.num_experts, config.hidden_size)
        self.e_score_correction_bias = torch.empty(config.num_experts, dtype=torch.float32)
        self._config = config

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self._config
        weights, ids = noaux_tc_topk(x, self.weight, self.e_score_correction_bias,
                                     c.num_experts_per_tok, c.norm_topk_prob,
                                     c.routed_scaling_factor, c.n_group, c.topk_group)
        return mask_padded_routes(weights, ids, padded_rows(get_global_ctx().batch))


class Glm5NextMoE(BaseOP):
    """``shared(x) + sum_e w_e expert_e(x)``; each part sums its own tensor-parallel partials."""

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        width = config.moe_intermediate_size * config.n_shared_experts
        self.gate = Glm5NextRouter(config)
        if config.shared_expert_quant == "nvfp4":
            gate_up = Nvfp4DenseColMerged(config.hidden_size, [width, width])
            down = Nvfp4DenseRowParallel(width, config.hidden_size)
        else:
            gate_up = LinearColParallelMerged(config.hidden_size, [width, width], has_bias=False)
            down = LinearRowParallel(width, config.hidden_size, has_bias=False)
        self.shared_experts = Glm5NextMLP(gate_up, down, config.swiglu_limit)
        self.experts = make_moe_layer(
            config,
            layer_id=layer_id - config.first_k_dense_replace,
            extra_attrs={"swiglu_limit": config.swiglu_limit},
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The shared expert first: the BF16 grouped expert kernel overwrites its input.
        shared = self.shared_experts.forward(x)
        return self.experts.routed_forward(x, *self.gate.forward(x)) + shared


__all__ = ["Glm5NextMoE", "Glm5NextRouter"]
