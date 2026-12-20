"""GLM-5.3 MLA attention backend: sparse latent attention over a pooled group index.

Serves ``AttnType.MLA_QSA`` over ``MLAQSAKVCache`` (``kvcache/qsa_pool.py``): one 512-wide
latent row per token and MLA layer -- no RoPE part -- and one pooled index key per group of 4
tokens. The KDA layers never reach this backend; an MLA layer calls :meth:`mla_forward` with its
kv_b-absorbed queries (``models/glm5_next/attention.py``). One layer's forward, ragged over
``[T, ...]`` rows, on the addressing shared with ``qsa_sparse`` (``attention/grouped_index.py``):

1. store the latent at ``batch.out_loc``;
2. pool each row's closing group of ``[key | gate]`` index rows into its slab row -- per
   channel, the keys weighted by the softmax over the group of gate + ape -- and keep the open
   group's rows on the request's linear-state slot (``OPEN_GROUP_STATE``);
3. score every complete visible group, ``sum_h w_h * relu(q_h . k) / sqrt(index_head_dim)``,
   take the top ``index_topk // 4`` and expand them to tokens plus the open group's tail;
4. attend to exactly those latent rows: ``softmax(q . c * qk_head_dim**-0.5) @ c``.

The heads are this rank's, read from the queries. Latent and index are replicated, so every
rank selects the same tokens.

Speculative verify graphs and a native MTP layer's history (``speculative/mtp.py``: one more MLA
layer of the same pool) address the same write, selection and attention through the objects
``GroupedIndexBackend`` hands out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from bigrabbit.core import Batch, get_global_ctx
from bigrabbit.models.config import FullAttentionGroupConfig, RotaryConfig, SlotStateSpec

from . import grouped_index as groups
from .base import AttentionSpec
from .grouped_index import GroupedIndexBackend, QSASparseMetadata

if TYPE_CHECKING:
    from bigrabbit.models import ModelConfig

# The [key | gate] index rows of each request's open group, on its linear-state slot.
OPEN_GROUP_STATE = "glm_open_group"
# The same for the MTP layer, whose history follows the target's layers.
MTP_OPEN_GROUP_STATE = "glm_mtp_open_group"


def glm_mla_group(layer_ids: tuple[int, ...], kv_lora_rank: int, index_head_dim: int,
                  index_kpool: int, index_topk: int, rotary_config: RotaryConfig,
                  ) -> tuple[FullAttentionGroupConfig, SlotStateSpec]:
    """What a GLM-5.3 config declares for its MLA layers: their attention group (a latent of
    ``kv_lora_rank``, one index key per ``index_kpool`` tokens, ``index_topk`` selected tokens)
    and the open-group slot state this backend keeps."""
    group = FullAttentionGroupConfig(
        name="mla", layer_ids=layer_ids, num_kv_heads=1, head_dim=kv_lora_rank,
        rotary_config=rotary_config, mla=True, index_head_dim=index_head_dim,
        num_index_layers=len(layer_ids), index_ratio=index_kpool, index_topk=index_topk,
    )
    state = SlotStateSpec(name=OPEN_GROUP_STATE, shape=(index_kpool, 2 * index_head_dim),
                          layer_ids=layer_ids)
    return group, state


class GlmMlaAttnBackend(GroupedIndexBackend):
    def __init__(self, config: ModelConfig) -> None:
        from bigrabbit.kvcache.qsa_pool import MLAQSAKVCache

        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, MLAQSAKVCache), (
            f"glm_mla backend needs an MLA QSA pool, got {type(self.kvcache).__name__}"
        )
        self.device = self.kvcache.device
        self.page_size = get_global_ctx().page_size
        self.ratio = self.kvcache.index_ratio
        (group,) = [g for g in config.attention_groups if getattr(g, "index_ratio", 1) > 1]
        self.token_topk = group.index_topk
        self.select_width = self.token_topk + self.ratio - 1
        self.sm_scale = config.attn_sm_scale
        self._idx_slot = {lid: i for i, lid in enumerate(group.layer_ids)}
        self._ring_states = {lid: OPEN_GROUP_STATE if lid < config.num_layers
                             else MTP_OPEN_GROUP_STATE for lid in group.layer_ids}
        self._block_topk_kernel = groups.resolve_block_topk()
        # decode staging (static buffers under CUDA graphs; eager decode snapshots per step)
        self._graph: dict[str, torch.Tensor] = {}

    def _ring(self, layer_id: int) -> torch.Tensor:
        """This layer's open-group rows: ``[num_state_slots, index_kpool, 2 * index_head_dim]``."""
        state = self._ring_states[layer_id]
        return get_global_ctx().linear_state_pool.slot_state(state, layer_id)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int,
                batch: Batch, attn_spec: AttentionSpec | None = None) -> torch.Tensor:
        raise NotImplementedError("glm_mla serves MLA layers only, through mla_forward")

    def mla_forward(self, q: torch.Tensor, latent: torch.Tensor, index, layer_id: int,
                    batch: Batch) -> torch.Tensor:
        """``q [T, heads, kv_lora]`` absorbed queries and ``latent [T, kv_lora]`` of this
        forward's rows; ``index`` their indexer projections (``GlmIndexerInputs``). Returns the
        attention over the selected latent rows, ``[T, heads, kv_lora]``."""
        md = groups.begin_layer(batch, self._ring(layer_id))
        self.write_history(latent, latent, index, layer_id, batch.out_loc, md)
        indices = self.select(index, md, layer_id)
        return self.attend_selected(q, indices, md, layer_id, batch)

    def keep_start(self, prefill, layer_id: int) -> None:
        """Layer ``layer_id``'s open group into the start captures of ``prefill`` (the
        forward's FLA prefill view), before the forward writes its rows."""
        prefill.keep_start(self._ring(layer_id))

    def write_history(self, k, v, index, layer_id: int, out_loc: torch.Tensor,
                      md: QSASparseMetadata) -> None:
        """Everything a later query reads of these rows: the latent ``k`` (``v`` is the same
        latent) at ``out_loc``, the pooled key of each group they close and the open group."""
        from bigrabbit.kernel.triton.qsa.compress import glm_compress_groups

        ring = self._ring(layer_id)
        self.kvcache.store_kv(k, v, out_loc, layer_id)
        glm_compress_groups(
            index.raw, ring, md.state_slots, md.token_to_req, md.cu_seqlens, md.positions,
            index.ape, self.kvcache.cmp_k_cache(self._idx_slot[layer_id]), md.cmp_rows,
        )
        groups.store_open_groups(index.raw, ring, md, self._ring_states[layer_id], layer_id)

    def select(self, index, md: QSASparseMetadata, layer_id: int) -> torch.Tensor:
        """The stored token slots each row attends: its selected groups and open-group tail."""
        return groups.select(
            index.q, self.kvcache.cmp_k_pages(self._idx_slot[layer_id]).unsqueeze(2), md,
            self._graph, self._block_topk_kernel, self.token_topk, index.weights,
        )

    def attend(self, q: torch.Tensor, tokens: torch.Tensor, md: QSASparseMetadata,
               layer_id: int, *, group_mass=None, row_slots=None) -> torch.Tensor:
        """Attention of ``q`` over the latent rows of the stored ``tokens``."""
        from bigrabbit.kernel.triton.glm_dsa_sparse import glm_dsa_sparse_attn

        rows, counts = self._latent_rows(tokens, md)
        pool = self.kvcache.k_cache(layer_id)
        # One query per request (decode, a draft step) splits each query's rows (split-k);
        # other rows are one ragged sequence.
        dim = 1 if q.shape[0] == md.seq_lens.shape[0] else 0
        o = glm_dsa_sparse_attn(
            q.unsqueeze(dim), pool.view(-1, pool.shape[-1]), rows.unsqueeze(dim), self.sm_scale,
            counts=counts.unsqueeze(dim), d_v=pool.shape[-1],
            group_mass=group_mass, row_slots=row_slots,
        )
        return o.view(q.shape)

    def _latent_rows(self, tokens: torch.Tensor,
                     md: QSASparseMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """The selected tokens' physical latent rows (-1 stays -1), and how many leading
        entries a query can use: its complete groups up to the top-k, then its tail."""
        page_size, ratio = self.page_size, self.ratio
        flat = tokens.clamp_min(0)
        offset = flat % page_size
        flat //= page_size
        flat += md.token_to_req.unsqueeze(1) * md.block_table.shape[1]
        pages = md.block_table.view(-1).index_select(0, flat.view(-1)).view_as(tokens)
        rows = (pages * page_size + offset).masked_fill_(tokens < 0, -1)
        reach = md.positions + 1
        complete = torch.minimum(reach, md.seq_lens.index_select(0, md.token_to_req)) // ratio
        counts = complete.clamp_max(self.token_topk // ratio) * ratio + reach % ratio
        return rows, counts

    # ----- CUDA graph (decode) --------------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self._graph = groups.graph_buffers(max(bs_list), self.token_topk, self._block_topk_kernel)


__all__ = ["GlmMlaAttnBackend", "MTP_OPEN_GROUP_STATE", "OPEN_GROUP_STATE", "glm_mla_group"]
