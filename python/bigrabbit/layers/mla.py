"""Layer pieces of GLM-5.3's latent-KV MLA attention.

``MLAAbsorption`` applies ``kv_b_proj`` by weight absorption (as in vLLM/SGLang DeepSeek):
``kv_b_proj`` maps the cached latent to each head's ``[k_nope | v]``, so instead of expanding the
latent per head the nope query moves into latent space (``q_nope @ W_uk``) and the attention
output over latent rows moves back (``o_latent @ W_uv^T``). ``IndexerLayerNorm`` is the DSA
indexer's key norm.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import BaseOP


class MLAAbsorption(BaseOP):
    """``kv_b_proj`` of ``num_heads`` heads, ``weight [heads * (qk_nope + v), kv_lora]`` in the
    checkpoint layout (the load target), applied as two per-head bf16 bmm: with tensor-core fp32
    accumulation that equals the fp32 upcast at about half the memory traffic."""

    def __init__(self, num_heads: int, kv_lora_rank: int, qk_nope_head_dim: int,
                 v_head_dim: int) -> None:
        self.num_heads = num_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.weight = torch.empty(num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank)
        self._w_uk: torch.Tensor | None = None
        self._w_uv: torch.Tensor | None = None

    def _split(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The per-head split, made once in bmm-ready layout: ``W_uk [H, qk_nope, kv_lora]``
        and ``W_uv^T [H, kv_lora, v]``."""
        if self._w_uk is None:
            w = self.weight.view(self.num_heads, self.qk_nope_head_dim + self.v_head_dim, -1)
            self._w_uk = w[:, : self.qk_nope_head_dim, :].contiguous()
            self._w_uv = w[:, self.qk_nope_head_dim :, :].transpose(1, 2).contiguous()
        return self._w_uk, self._w_uv

    def prepare_for_runtime(self) -> None:
        """Split after loading and before the KV budget is measured, so the repack is budgeted,
        and free the checkpoint layout, which nothing reads after the split. Without this call
        the first forward splits."""
        self._split()
        self.weight = None

    def absorb_query(self, q_nope: torch.Tensor) -> torch.Tensor:
        """``q_nope [T, H, qk_nope]`` -> ``[T, H, kv_lora]``."""
        return torch.bmm(q_nope.transpose(0, 1).contiguous(), self._split()[0]).transpose(0, 1)

    def project_output(self, o_latent: torch.Tensor) -> torch.Tensor:
        """``o_latent [T, H, kv_lora]`` -> ``[T, H, v]``."""
        return torch.bmm(o_latent.transpose(0, 1).contiguous(), self._split()[1]).transpose(0, 1)


class IndexerLayerNorm(BaseOP):
    """LayerNorm with bias (the indexer's ``k_norm``; RMSNorm everywhere else)."""

    def __init__(self, size: int, eps: float = 1e-6) -> None:
        self.eps = eps
        self.weight = torch.empty(size)
        self.bias = torch.empty(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


__all__ = ["IndexerLayerNorm", "MLAAbsorption"]
