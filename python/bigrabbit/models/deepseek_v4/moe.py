"""DSV4 MoE: sqrtsoftplus/hash router, shared SwiGLU expert, offloaded FP4 routed
experts (GPU slot-cache / cpu / hybrid decode paths)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from bigrabbit.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from bigrabbit.kernel.triton.dsv4.swiglu import fused_swiglu
from bigrabbit.layers import OffloadMoELayer
from bigrabbit.moe.expert_format import E4M3_GROUP128_UE8M0

from .args import DeepseekV4Args
from .layers import Linear


class Gate(nn.Module):
    """MoE router: sqrtsoftplus scoring + hash routing (first ``n_hash_layers``)."""

    def __init__(self, layer_id: int, args: DeepseekV4Args):
        super().__init__()
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.vocab_size = args.vocab_size
        self.hash = layer_id < args.n_hash_layers
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim, dtype=torch.bfloat16), requires_grad=False)
        if self.hash:
            self.tid2eid = nn.Parameter(
                torch.empty(args.vocab_size, args.n_activated_experts, dtype=torch.int64), requires_grad=False
            )
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, image_bias=None):
        scores = bf16_linear_fp32(x, self.weight)
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        image = input_ids >= self.vocab_size if image_bias is not None else None
        if self.hash:
            if image is None:
                indices = self.tid2eid[input_ids]
            else:
                text_indices = self.tid2eid[input_ids.masked_fill(image, 0)]
                image_indices = (scores + image_bias).topk(self.topk, dim=-1).indices
                indices = torch.where(image[:, None], image_indices, text_indices)
        else:
            bias = self.bias if image is None else torch.where(image[:, None], image_bias, self.bias)
            indices = (scores + bias).topk(self.topk, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.score_func != "softmax":
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * self.route_scale
        return weights, indices


class Expert(nn.Module):
    """Dense SwiGLU expert (the shared expert; routed experts are offloaded FP4) over
    ``block x block`` FP8 weights."""

    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float, block: int = 128):
        super().__init__()
        self.w1 = Linear(dim, inter_dim, kind="fp8", block=block)
        self.w2 = Linear(inter_dim, dim, kind="fp8", block=block)
        self.w3 = Linear(dim, inter_dim, kind="fp8", block=block)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = fused_swiglu(self.w1(x), self.w3(x), self.swiglu_limit, x.dtype)
        return self.w2(h)


class DSV4OffloadMoELayer(OffloadMoELayer):
    """Routed FP4 experts on the shared offload cache: the base whole-layer
    streaming prefill (grouped inline-dequant GEMM for dense chunks, GEMV
    below the route crossover) and slot-cache / cpu / hybrid decode paths
    (per-route dequant GEMV). ``rounding`` is the E4M3 grid of both expert inputs
    (DeepSeek-V4 128 lanes, V4.1 32)."""

    def __init__(self, layer_id: int, args, rounding: str = E4M3_GROUP128_UE8M0):
        super().__init__(
            layer_id=layer_id,
            num_experts=args.n_routed_experts,
            top_k=args.n_activated_experts,
            hidden_size=args.dim,
            intermediate_size=args.moe_inter_dim,
            renormalize=True,
            activation="silu",
        )
        self.swiglu_limit = args.swiglu_limit
        # DSV4 experts compute on E4M3-rounded inputs (both GEMMs), and the router
        # weight scales the down input before its rounding.
        self.gate_up_input_rounding = rounding
        self.down_input_rounding = rounding
        self.router_weight_on_down_input = True


class MoE(nn.Module):
    """Sparse MoE: hash/score router -> offloaded FP4 routed experts + shared expert."""

    def __init__(self, layer_id: int, args: DeepseekV4Args):
        super().__init__()
        self.dim = args.dim
        self.gate = Gate(layer_id, args)
        self.shared_experts = Expert(args.dim, args.moe_inter_dim, args.swiglu_limit)
        self.experts = DSV4OffloadMoELayer(layer_id, args)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, image_bias=None) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x, input_ids.flatten(), image_bias)
        # Shared expert enqueued before routed_forward: hybrid decode blocks on the
        # CPU pool inside routed_forward, so this GEMM must already be on the stream
        # to overlap the CPU overflow compute.
        shared = self.shared_experts(x)
        # routed_forward may mutate the ids in place (offload decode slot remap);
        # indices.to(int32) always copies (int64 source), so no clone needed here.
        routed = self.experts.routed_forward(
            x, weights.float().contiguous(), indices.to(torch.int32).contiguous()
        )
        # FP4 experts return the fp32 route sum: the reference adds the shared expert there and
        # rounds once (other formats return the activation dtype).
        return (routed + shared).to(x.dtype).view(shape)
