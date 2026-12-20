"""DeepSeek-V4.1 MoE: sqrt-softplus router, one FP8 shared expert, 384 FP4 routed experts on
the offload cache (official ``inference/model.py`` ``Gate`` / ``Expert`` / ``MoE``)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from bigrabbit.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from bigrabbit.models.deepseek_v4.moe import DSV4OffloadMoELayer, Expert
from bigrabbit.moe.expert_format import E4M3_GROUP32_UE8M0

from .config import DeepseekV41Args


class Gate(nn.Module):
    """The correction bias picks the experts but does not scale them: the route weights are
    the unbiased scores, renormalized over the picks and multiplied by ``route_scale``."""

    def __init__(self, args: DeepseekV41Args):
        super().__init__()
        self.topk = args.n_activated_experts
        self.route_scale = args.route_scale
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim, dtype=torch.bfloat16), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor, image_route=None) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.softplus(bf16_linear_fp32(x, self.weight)).sqrt()
        corrected = scores + self.bias
        if image_route is not None:
            rows, image_bias = image_route
            corrected.index_copy_(0, rows, scores.index_select(0, rows) + image_bias)
        indices = corrected.topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)  # 1e-20 as in training
        return weights * self.route_scale, indices


class MoE(nn.Module):
    def __init__(self, layer_id: int, args: DeepseekV41Args):
        super().__init__()
        self.dim = args.dim
        self.gate = Gate(args)
        self.shared_experts = Expert(args.dim, args.moe_inter_dim, args.swiglu_limit, block=32)
        self.experts = DSV4OffloadMoELayer(layer_id, args, E4M3_GROUP32_UE8M0)

    def forward(self, x: torch.Tensor, image_route=None) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x, image_route)
        # enqueued before routed_forward: hybrid decode blocks on the CPU pool inside it
        shared = self.shared_experts(x)
        routed = self.experts.routed_forward(
            x, weights.float().contiguous(), indices.to(torch.int32).contiguous()
        )
        # routed is the fp32 route sum: the reference adds the shared expert there, rounds once
        return (routed + shared).to(x.dtype).view(shape)


__all__ = ["Gate", "MoE"]
