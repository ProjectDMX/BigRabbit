"""GLM-5.3 MLA attention layer (layers 3, 7, ..., 43): latent MLA without RoPE plus its indexer.

The Transformers ``Glm5NextTextAttention``, served by weight absorption::

    q      = q_b_proj(q_a_layernorm(q_a_proj(x)))       [heads, qk_head_dim]
    latent = kv_a_layernorm(kv_a_proj_with_mqa(x))      [kv_lora_rank]
    o      = softmax(q W_uk . latent * qk_head_dim**-0.5) @ latent   over the selected rows
    out    = o_proj(o W_uv^T)                           [heads * v_head_dim] -> hidden

The indexer (``Glm5NextTextIndexer``) scores pooled groups of ``index_kpool`` keys. The layer
owns the weights and the projections; the ``glm_mla`` backend owns the latent history, the
pooled index, the selection and the attention. Under tensor parallelism ``q_b_proj`` and
``kv_b_proj`` hold this rank's heads and ``o_proj`` sums the ranks; everything else is
replicated.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from bigrabbit.core import get_global_ctx
from bigrabbit.distributed import get_tp_info
from bigrabbit.layers import BaseOP, LinearColParallelMerged, LinearOProj, LinearReplicated, RMSNorm
from bigrabbit.layers.mla import IndexerLayerNorm, MLAAbsorption
from bigrabbit.utils import div_even, nvtx_annotate


@dataclass(frozen=True)
class GlmIndexerInputs:
    """One forward's indexer projections, as the ``glm_mla`` backend reads them."""

    q: torch.Tensor  # [T, index_n_heads, index_head_dim]
    raw: torch.Tensor  # [T, 2 * index_head_dim]: LayerNorm(wk(x)) | compress_gate(x)
    weights: torch.Tensor  # [T, index_n_heads] fp32, index_n_heads**-0.5 folded in
    ape: torch.Tensor  # [index_kpool, index_head_dim], the gate's per-member bias


class GlmIndexer(BaseOP):
    """The DSA indexer's weights (checkpoint prefix ``self_attn.indexer``)."""

    def __init__(self, hidden_size: int, q_lora_rank: int, n_heads: int, head_dim: int,
                 kpool: int) -> None:
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.wq_b = LinearReplicated(q_lora_rank, n_heads * head_dim, has_bias=False)
        self.wk = LinearReplicated(hidden_size, head_dim, has_bias=False)
        self.k_norm = IndexerLayerNorm(head_dim)
        self.weights_proj = LinearReplicated(hidden_size, n_heads, has_bias=False)
        self.index_kpool_compress_gate = torch.empty(head_dim, hidden_size)
        self.index_kpool_compress_ape = torch.empty(kpool, head_dim)

    def forward(self, x: torch.Tensor, q_resid: torch.Tensor) -> GlmIndexerInputs:
        return GlmIndexerInputs(
            q=self.wq_b.forward(q_resid).view(-1, self.n_heads, self.head_dim),
            raw=self._raw(x),
            weights=self.weights_proj.forward(x).float() * self.n_heads**-0.5,
            ape=self.index_kpool_compress_ape,
        )

    def keys(self, x: torch.Tensor) -> GlmIndexerInputs:
        """The rows a history write stores alone: it scores nothing."""
        return GlmIndexerInputs(None, self._raw(x), None, self.index_kpool_compress_ape)

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        key = self.k_norm.forward(self.wk.forward(x))
        return torch.cat([key, F.linear(x, self.index_kpool_compress_gate)], dim=-1)


class GlmMlaAttention(BaseOP):
    def __init__(self, hidden_size: int, num_heads: int, q_lora_rank: int, kv_lora_rank: int,
                 qk_head_dim: int, v_head_dim: int, index_n_heads: int, index_head_dim: int,
                 index_kpool: int, rms_norm_eps: float, layer_id: int) -> None:
        self.layer_id = layer_id
        self.num_heads = div_even(num_heads, get_tp_info().size)
        self.qk_head_dim = qk_head_dim
        self.q_a_proj = LinearReplicated(hidden_size, q_lora_rank, has_bias=False)
        self.q_a_layernorm = RMSNorm(q_lora_rank, eps=rms_norm_eps)
        self.q_b_proj = LinearColParallelMerged(q_lora_rank, [num_heads * qk_head_dim],
                                                has_bias=False)
        self.kv_a_proj_with_mqa = LinearReplicated(hidden_size, kv_lora_rank, has_bias=False)
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=rms_norm_eps)
        self.kv_b_proj = MLAAbsorption(self.num_heads, kv_lora_rank, qk_head_dim, v_head_dim)
        self.o_proj = LinearOProj(num_heads * v_head_dim, hidden_size, has_bias=False)
        self.indexer = GlmIndexer(hidden_size, q_lora_rank, index_n_heads, index_head_dim,
                                  index_kpool)

    def prepare_for_runtime(self) -> None:
        self.kv_b_proj.prepare_for_runtime()

    @nvtx_annotate("MLA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        return self.attend(x, lambda q, latent, index: ctx.attn_backend.mla_forward(
            q, latent, index, self.layer_id, ctx.batch))

    def attend(self, x: torch.Tensor, attend) -> torch.Tensor:
        """The layer over ``x`` with ``attend(q, latent, index)`` owning the history: the
        target's backend, or the MTP layer's own."""
        q_resid = self.q_a_layernorm.forward(self.q_a_proj.forward(x))
        q = self.q_b_proj.forward(q_resid).view(-1, self.num_heads, self.qk_head_dim)
        o = attend(self.kv_b_proj.absorb_query(q), self._latent(x), self.indexer.forward(x, q_resid))
        return self.o_proj.forward(self.kv_b_proj.project_output(o).reshape(x.shape[0], -1))

    def write_history(self, x: torch.Tensor, write) -> None:
        """What later queries read of ``x``'s rows, handed to ``write(latent, index)``; no
        query runs."""
        write(self._latent(x), self.indexer.keys(x))

    def _latent(self, x: torch.Tensor) -> torch.Tensor:
        return self.kv_a_layernorm.forward(self.kv_a_proj_with_mqa.forward(x))


__all__ = ["GlmIndexerInputs", "GlmMlaAttention"]
