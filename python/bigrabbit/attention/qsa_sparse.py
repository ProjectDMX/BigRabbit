"""Qwen3.8-Flash-Next QSA compressed-block sparse attention backend.

Serves ``AttnType.QSA`` over ``kvcache/qsa_pool.py``: paged GQA K/V for the QSA layers and a
compressed index-key slab holding one key per ``index_ratio`` tokens. The raw index keys of a
request's open group live on its linear-state slot (``qsa_pending``), so pause, restore and
prefix snapshots carry them with the GDN state. The GDN layers never reach this backend and
the model has no dense attention layer, so :meth:`forward` is not served -- the only entry
point is :meth:`qsa_forward` (``models/qwen4_exp/attention.py``).

One QSA layer's forward, ragged over ``[T, ...]`` metadata:

1. store K/V at ``batch.out_loc``;
2. pool each row's closing group (members at positions >= ``cached_len`` come from this
   forward's raw index keys, older ones from the pending slot), zero-centered rmsnorm it and
   rope it at the group's first position, then scatter it into the slab row ``out_loc //
   index_ratio`` (rows whose group does not close land on the request's scratch row);
3. store this forward's last ``index_ratio`` raw index keys per request into the pending slot;
4. norm+rope the indexer queries at their own positions;
5. score every COMPLETE visible block, take the top ``index_budget // index_ratio`` blocks,
   expand them to token indices plus the causal tail of the open group;
6. attend to exactly those tokens.

Addressing (``attention/grouped_index.py``, shared with ``glm_mla``): ``page_size == 64`` (this
backend's ``page_sizes``), so a group never straddles a page and ``block_table[req, p] =
page_table[req, p * 64] // 64`` names both the K/V page and the block's compressed-slab page.
Decode stages that table plus the live lengths and table_idx into static buffers
(``prepare_for_replay``) so the path is CUDA-graph capturable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from bigrabbit.core import Batch, get_global_ctx

from . import grouped_index as groups
from .base import AttentionSpec
from .grouped_index import GroupedIndexBackend, QSASparseMetadata
from .qsa_prefetch import LayerHistory

if TYPE_CHECKING:
    from bigrabbit.models import ModelConfig

# Each request's raw index keys of its open group, on its linear-state slot.
QSA_PENDING_STATE = "qsa_pending"
# The same for the MTP layers, whose history follows the target's layers.
MTP_PENDING_STATE = "mtp_pending"


def _query_slices(start: int, stop: int, capacity: int, interleave: bool):
    """Share scarce gather slots across prompts instead of filling them with one prompt."""
    rows = stop - start
    if interleave and rows > capacity:
        stride = (rows + capacity - 1) // capacity
        for offset in range(stride):
            yield slice(start + offset, stop, stride)
    else:
        for offset in range(start, stop, capacity):
            yield slice(offset, min(offset + capacity, stop))


class QSASparseAttnBackend(GroupedIndexBackend):
    def __init__(self, config: ModelConfig) -> None:
        from bigrabbit.kvcache.qsa_pool import QSAKVCache

        group = [g for g in config.attention_groups if getattr(g, "index_ratio", 1) > 1]
        assert len(group) == 1, f"expected one QSA attention group, got {len(group)}"
        self.head_dim = config.head_dim
        self.index_heads = group[0].index_heads
        self.token_topk = group[0].index_topk
        self.pending_state = QSA_PENDING_STATE
        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, QSAKVCache), (
            f"qsa_sparse backend needs a QSA pool, got {type(self.kvcache).__name__}"
        )
        self.device = self.kvcache.device
        self.dtype = self.kvcache.index_dtype
        self.index_head_dim = self.kvcache.index_head_dim
        self.ratio = self.kvcache.index_ratio
        self.page_size = get_global_ctx().page_size
        assert self.page_size % self.ratio == 0, (
            f"QSA needs page_size ({self.page_size}) divisible by index_ratio ({self.ratio})"
        )
        self.select_width = self.token_topk + self.ratio - 1
        assert self.token_topk % self.ratio == 0, "QSA budget must be a whole number of blocks"
        # The sparse attend kernel bakes 1/sqrt(head_dim) into its exp2 scale.
        assert config.attn_sm_scale in (None, self.head_dim**-0.5), (
            "qsa_sparse serves the default 1/sqrt(head_dim) attention scale only"
        )
        self._idx_slot = {lid: i for i, lid in enumerate(group[0].layer_ids)}
        self.prefill_history = LayerHistory(self.kvcache, group[0].layer_ids, config.num_layers, self.select_width)
        # The MTP layers' history (ids past the target's) keeps its open group in its own state.
        self._pending_states = {lid: QSA_PENDING_STATE if lid < config.num_layers
                                else MTP_PENDING_STATE for lid in group[0].layer_ids}
        self.rotary_config = group[0].rotary_config
        self._index_cos_sin: torch.Tensor | None = None
        self._axes: torch.Tensor | None = None
        self._block_topk_kernel = groups.resolve_block_topk()
        # decode staging (static buffers under CUDA graphs; eager decode snapshots per step)
        self._graph: dict[str, torch.Tensor] = {}
        self.capture_bs: List[int] = []

    # ----- slab views ---------------------------------------------------------------------
    def _cmp_pages(self, slot: int) -> torch.Tensor:
        """The compressed slab as ``[pages, page_size // ratio, 1, dim]`` (the score kernel's
        paged layout); the scratch rows past ``cmp_scratch_base`` stay out of the view."""
        return self.kvcache.cmp_k_pages(slot).unsqueeze(2)

    def _pending(self, layer_id: int) -> torch.Tensor:
        """This layer's pending raw index keys: ``[num_state_slots, ratio, dim]``."""
        return get_global_ctx().linear_state_pool.slot_state(self._pending_states[layer_id], layer_id)

    def _index_rope_cache(self) -> torch.Tensor:
        """cos/sin table of the indexer rope: the attention's frequencies and rotary_dim over
        ``head_size`` 128. The table itself, because the indexer's norm+rope is one fused
        kernel and compressed keys rope at their group's position, not the query's."""
        if self._index_cos_sin is None:
            from bigrabbit.layers.rotary import get_rope

            rotary = self.rotary_config
            rope = get_rope(
                head_dim=self.index_head_dim,
                rotary_dim=rotary.rotary_dim,
                max_position=rotary.max_position,
                base=rotary.base,
                rope_scaling=tuple(rotary.scaling.items()) if rotary.scaling else None,
                mrope_section=getattr(rotary, "mrope_section", None),
            )
            self._index_cos_sin = rope._cos_sin_cache.to(self.device).contiguous()
            self._axes = getattr(rope, "_axes", None)
        return self._index_cos_sin

    # ----- dense layers -------------------------------------------------------------------
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "qsa_sparse serves QSA layers only (Qwen3.8-Flash-Next has no dense attention "
            "layer); the QSA layer calls qsa_forward"
        )

    # ----- QSA layers ---------------------------------------------------------------------
    def qsa_forward(
        self,
        q: torch.Tensor,  # [T, HQ, D]
        k: torch.Tensor,  # [T, KVH * D]
        v: torch.Tensor,  # [T, KVH * D]
        index,  # models.qwen4_exp.attention.QSAIndexerInputs
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        md = groups.begin_layer(batch, self._pending(layer_id))
        if self.kvcache.rope_positions is not None and self._idx_slot[layer_id] == 0:
            axes = batch.get_attn_positions()
            if axes.ndim == 1:
                axes = axes.expand(3, -1)
            self.kvcache.rope_positions.index_copy_(0, batch.out_loc.long(), axes.T.int())
        self.write_history(k, v, index, layer_id, batch.out_loc, md)
        indices = self.select(index, md, layer_id)
        return self.attend_selected(q, indices, md, layer_id, batch,
                                    verify=batch.is_speculative_verify, reqs=batch.reqs)

    def keep_start(self, prefill, layer_id: int) -> None:
        """Layer ``layer_id``'s open group into the start captures of ``prefill`` (the
        forward's FLA prefill view), before the forward writes its rows."""
        prefill.keep_start(self._pending(layer_id))

    def write_history(self, k, v, index, layer_id: int, out_loc: torch.Tensor,
                      md: QSASparseMetadata) -> None:
        """Everything a later query reads of these rows: their K/V at ``out_loc``, the
        compressed key of each group they close and the open group's raw keys."""
        self.kvcache.store_kv(k, v, out_loc, layer_id)
        self._update_index_cache(index, md, layer_id, self._idx_slot[layer_id])

    def attend(self, q: torch.Tensor, indices: torch.Tensor, md: QSASparseMetadata,
               layer_id: int, *, verify: bool = False, group_mass=None, row_slots=None, reqs=None) -> torch.Tensor:
        """Share selected host cells within a layer, keeping each query's selection order."""
        from bigrabbit.kernel.triton.qsa import qsa_sparse_paged_attention

        if self.kvcache.residency is not None:
            return self._attend_gathered(q, indices, md, layer_id, self._idx_slot[layer_id],
                                         verify or md.is_decode or md.shift != 0, group_mass, row_slots, reqs)
        return qsa_sparse_paged_attention(
            q,
            self.kvcache.k_cache(layer_id),
            self.kvcache.v_cache(layer_id),
            indices,
            md.block_table,
            md.token_to_req,
            torch.empty_like(q),
            k_scale=self.kvcache.k_scale(layer_id),
            v_scale=self.kvcache.v_scale(layer_id),
            group_mass=group_mass, row_slots=row_slots,
        )

    @property
    def _owner_count(self) -> int:
        return self.kvcache.residency.addresses.shape[1] * self.page_size

    def _gather_rows(self, rows: int) -> int:
        cache = self.kvcache.k_cache(next(iter(self._idx_slot)))
        heads, dim = cache.shape[-2:]
        scale = 2 if cache.dtype == torch.int8 else 0
        per_row = self.select_width * (2 * heads * (dim * cache.element_size() + scale)
                                      + torch.int32.itemsize)
        # Budget the temporary owner map alongside the selected K/V, outside the expert pool.
        budget = groups.LOGITS_WORKSPACE_BYTES - self._owner_count * torch.int32.itemsize
        return max(1, min(rows, budget // per_row))

    def _gather_buffers(self, rows: int):
        """One fixed workspace for the host K/V gathered per query chunk. Allocating it per
        layer call (two 66 MiB tensors, thousands of times per 32K prompt) fragmented the
        allocator until a tile's own activations no longer fit."""
        cache = self.kvcache.k_cache(next(iter(self._idx_slot)))
        heads, dim = cache.shape[-2:]
        if torch.cuda.is_current_stream_capturing():
            k, v = (groups.scratch(self._graph, name, rows, self.select_width, heads, dim,
                                   dtype=cache.dtype) for name in ("gather_k", "gather_v"))
            ks = vs = None
            if cache.dtype == torch.int8:
                ks, vs = (groups.scratch(self._graph, name, rows, self.select_width, heads,
                                         dtype=torch.bfloat16) for name in ("gather_ks", "gather_vs"))
            return k, v, ks, vs
        ws = getattr(self, "_gather_workspace", None)
        owners = self._owner_count
        if ws is None or self._owners.numel() != owners or ws[0].shape[0] < rows:
            size = max(rows, self._gather_rows(1 << 30))
            self._owners = torch.full((owners,), -1, dtype=torch.int32, device=self.device)
            self._sources = torch.empty((size, self.select_width), dtype=torch.int32, device=self.device)
            k = torch.empty((size, self.select_width, heads, dim), dtype=cache.dtype, device=self.device)
            v = torch.empty_like(k)
            ks = vs = None
            if cache.dtype == torch.int8:
                ks = torch.empty((size, self.select_width, heads), dtype=torch.bfloat16, device=self.device)
                vs = torch.empty_like(ks)
            self._gather_workspace = ws = (k, v, ks, vs)
        return tuple(b[:rows] if b is not None else None for b in ws)

    def _attend_gathered(self, q, indices, md, layer_id, slot, decode, group_mass, row_slots, reqs):
        from bigrabbit.kernel.triton.qsa import qsa_sparse_paged_attention
        from bigrabbit.kernel.triton.qsa.gather import gather_batch_kv

        residency = self.kvcache.residency
        tile = self._gather_rows(q.shape[0])
        staged = None if decode else self.prefill_history.read(slot)
        if staged is None:
            # Startup owns the scratch before a prefill can borrow the expert
            # arena. Decode graphs must handle host pages on later replays.
            sparse = decode or (residency.host_pages > 0 and not self.prefill_history.device_only)
            ranges = [(0, len(q), sparse)]
        else:
            ranges = self.prefill_history.ranges(reqs)
        if staged is None or self.prefill_history.sparse_rows:
            buffers = self._gather_buffers(tile)
        reads = residency.draft_reads if md.shift else residency.decode_reads
        out = torch.empty_like(q)
        interleave = not decode and md.block_table.shape[0] > 1
        chunks = ((chunk, sparse) for start, stop, sparse in ranges
                  for chunk in _query_slices(start, stop, tile, interleave and sparse))
        for chunk, sparse in chunks:
            requests = md.token_to_req[chunk].contiguous()
            gathered, page_map = staged if staged is not None and not sparse else (None, None)
            sources = None
            if sparse:
                gathered = tuple(b[:len(requests)] if b is not None else None for b in buffers)
                sources = self._sources[:len(requests)]
                # Nothing else uses the workspace between MTP steps. A round
                # split into chunks would only retain its last chunk.
                if not md.reuse_selection or len(q) > tile:
                    gather_batch_kv(
                        indices[chunk], md.block_table, requests, md.cu_seqlens if decode else None,
                        residency.addresses, gathered, row_offset=chunk.start, layer=slot,
                        layers=len(self._idx_slot), page_size=self.page_size, sources=sources,
                        counter=residency.read_bytes, owners=self._owners, staged=staged,
                        overlap=reads if decode else residency.prefill_reads)
            qsa_sparse_paged_attention(
                q[chunk], self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id),
                indices[chunk], md.block_table, requests, out[chunk],
                self.kvcache.k_scale(layer_id), self.kvcache.v_scale(layer_id),
                gathered=gathered, resident=residency.gpu_flags, gather_indices=sources, staged_pages=page_map,
                group_mass=(group_mass[chunk] if group_mass is not None and row_slots is None else group_mass),
                row_slots=row_slots[chunk].contiguous() if row_slots is not None else None)
        return out

    def _update_index_cache(self, index, md: QSASparseMetadata, layer_id: int, slot: int) -> None:
        """Compress each closing group into the slab, then refresh the pending keys."""
        from bigrabbit.kernel.triton.qsa import qsa_compress_groups, qsa_index_norm_rope

        rows = index.k.shape[0]
        pending = self._pending(layer_id)
        pooled = groups.scratch(self._graph, "pooled", rows, self.index_head_dim, dtype=self.dtype)
        first = groups.scratch(self._graph, "first_pos", rows, dtype=torch.int32)
        qsa_compress_groups(
            index.k, pending, md.state_slots, md.token_to_req, md.cu_seqlens, md.positions,
            self.ratio, pooled, first,
        )
        qsa_index_norm_rope(
            pooled, self.rotary_positions(md, first), self._index_rope_cache(), index.k_norm_weight, index.eps,
            self.kvcache.cmp_k_cache(slot), dest_rows=md.cmp_rows, axes=self._axes,
        )
        groups.store_open_groups(index.k, pending, md, self.pending_state, layer_id)

    def select(self, index, md: QSASparseMetadata, layer_id: int) -> torch.Tensor:
        """Score complete visible blocks, take the top-k, expand them to the stored rows."""
        from bigrabbit.kernel.triton.qsa import qsa_index_norm_rope

        rows = index.q.shape[0]
        q_index = groups.scratch(self._graph, "q_index", rows, self.index_heads,
                                 self.index_head_dim, dtype=self.dtype)
        qsa_index_norm_rope(
            index.q.view(-1, self.index_head_dim), self.rotary_positions(md, md.positions), self._index_rope_cache(),
            index.q_norm_weight, index.eps, q_index.view(-1, self.index_head_dim),
            heads=self.index_heads, axes=self._axes,
        )
        return groups.select(q_index, self._cmp_pages(self._idx_slot[layer_id]), md, self._graph,
                             self._block_topk_kernel, self.token_topk)

    # ----- CUDA graph (decode) --------------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self.capture_bs = sorted(bs_list)
        max_bs = max(bs_list)

        def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=self.device)

        self._graph = groups.graph_buffers(max_bs, self.token_topk, self._block_topk_kernel)
        self._graph.update(
            pooled=empty(max_bs, self.index_head_dim, dtype=self.dtype),
            first_pos=empty(max_bs, dtype=torch.int32),
            q_index=empty(max_bs, self.index_heads, self.index_head_dim, dtype=self.dtype),
        )
        if self.kvcache.residency is not None:
            for name, buf in zip(("gather_k", "gather_v", "gather_ks", "gather_vs"),
                                 self._gather_buffers(self._gather_rows(max_bs))):
                if buf is not None:
                    self._graph[name] = buf


__all__ = ["QSASparseAttnBackend", "QSASparseMetadata"]
