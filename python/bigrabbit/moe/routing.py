"""Router components shared by target and draft forwards."""

import torch
import torch.nn.functional as F


def noaux_tc_topk(hidden, weight, bias, top_k, renormalize, scale, n_group, topk_group):
    """DeepSeek-V3 ``noaux_tc`` routing (GLM-5.2, GLM-5.3) in fp32: sigmoid scores of the router
    ``weight``; the experts are chosen on score + ``bias``, within the ``topk_group`` best of
    ``n_group`` expert groups, and weighted by their unbiased scores, renormalized (+1e-20) and
    times ``scale``. Returns fp32 weights and fresh int32 ids ``[T, top_k]``."""
    scores = F.linear(hidden.float(), weight.float()).sigmoid()
    choice = scores + bias.float()
    if n_group > 1:
        rows, experts = choice.shape
        group_scores = choice.view(rows, n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
        score_mask = group_mask.unsqueeze(-1).expand(rows, n_group, experts // n_group)
        choice = choice.masked_fill(~score_mask.reshape(rows, experts).bool(), float("-inf"))
    ids = torch.topk(choice, top_k, dim=-1)[1]
    weights = scores.gather(-1, ids)
    if renormalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return (weights * scale).contiguous(), ids.to(torch.int32).contiguous()


class SoftmaxRouter:
    def __init__(self, top_k, renormalize):
        self.top_k, self.renormalize = top_k, renormalize

    def route(self, hidden, logits, top_k=None, num_token_non_padded=None):
        from .fused import fused_topk

        top_k = self.top_k if top_k is None else top_k
        return fused_topk(hidden, logits, top_k, self.renormalize,
                          num_token_non_padded=num_token_non_padded)


ROUTERS = {"softmax": SoftmaxRouter}


def padded_rows(batch):
    """Row count past which ``batch`` is padding (graph rows, gated verify positions), or None."""
    return (batch.num_token_non_padded if batch.draft_experts is not None
            or not batch.uses_extend_path or batch.is_speculative_verify else None)


def mask_padded_routes(weights, ids, padding):
    """Padding rows route to no expert, so they fetch and compute none."""
    if padding is not None:
        padded = (torch.arange(ids.shape[0], device=ids.device) >= padding)[:, None]
        ids.masked_fill_(padded, -1)
        weights.masked_fill_(padded, 0)
    return weights, ids


def route_experts(layer, hidden, logits):
    from bigrabbit.core import get_global_ctx

    batch = get_global_ctx().batch
    return layer.router.route(hidden, logits, batch.draft_experts,
                              num_token_non_padded=padded_rows(batch))
