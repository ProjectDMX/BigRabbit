"""Lightning-Indexer addressing and block selection, mixed into the sparse-attention backend.

The indexer scores every compressed block a query may attend and returns the ``index_topk``
best BLOCK indices; the attention layer then maps those to global compressed rows. Both the
gather (which paged row holds block ``b``) and the selection (which blocks are causally live,
and what a pick past the live count means) are addressing, so they live here -- the module
keeps ``wq_b`` / ``weights_proj`` and hands the projections in, mirroring sglang's
``C4IndexerBackendMixin.forward_c4_indexer(..., c4_indexer=self, ...)``.

The ``-1`` a selection emits for a pick past the live count is a gather-only sentinel: the
sparse-attention kernel masks it, and it never reaches a store.
"""

from __future__ import annotations

import torch

# Query rows per top-k pass in indexer_select_prefill: bounds the masked-score temporary to
# _SELECT_ROW_CHUNK * n_blocks fp32 (32 MiB at 8K blocks).
_SELECT_ROW_CHUNK = 1024
# fp32 logits budget per scoring pass in indexer_prefill_topk (the same bound GLM DSA uses):
# an 8K-token extend chunk scores [8192, end // ratio] blocks, 1 GiB at a 128K prompt.
_PREFILL_SCORE_BYTES = 128 << 20
_PREFILL_SCORE_MIN_ROWS = 16


class IndexerBackendMixin:
    def indexer_keys(
        self, ti: int, n_blocks: int, ratio: int, layer_id: int, bsz: int
    ) -> torch.Tensor:
        """Blocks ``[0, n_blocks)`` of this request's indexer keys as a dense
        ``[bsz, n_blocks, index_head_dim]`` slab, in ascending block order.

        ``index_select`` of the pool's rows, decoded from their format to bf16: block ``b``
        lives at the arithmetic row ``full_loc(b * ratio) // ratio``, read off the request's
        LIVE full locs (prefill/extend only -- decode reads the snapshot inside the fused kernel
        instead).
        """
        from bigrabbit.kernel.triton.dsv4.kv_format import unpack_rows

        block_starts = torch.arange(0, n_blocks * ratio, ratio, device=self.device)
        rows = self.compress_rows_of(ti, block_starts, ratio)
        tier = self.pool.idx_tier[layer_id]
        keys = unpack_rows(self.compress_pool(layer_id, "idx").index_select(0, rows), tier.format, tier.dim)
        return keys.unsqueeze(0).expand(bsz, -1, -1)

    def indexer_prefill_logits(
        self, q: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor,
        round_bf16: bool = False,
    ) -> torch.Tensor:
        """Head-reduced scores ``[bsz, seqlen, n_blocks]`` over a dense key slab."""
        from bigrabbit.kernel.triton.dsv4.indexer import indexer_logits

        return indexer_logits(q, keys, weights, round_bf16=round_bf16)

    def indexer_prefill_topk(
        self, q: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor, *,
        start_pos: int, seqlen: int, ratio: int, topk: int, offset: int,
    ) -> torch.Tensor:
        """Score and select a prefill/extend range in query-row chunks.

        Same picks as ``indexer_select_prefill(indexer_prefill_logits(q, keys, weights), ...)``:
        each query row's logits are an independent head reduction, so slicing rows changes no
        bits. The fp32 logits never exceed ``_PREFILL_SCORE_BYTES`` per pass, instead of
        ``[seqlen, n_blocks]`` at once.
        """
        bsz, n_blocks = keys.shape[0], keys.shape[1]
        rows = max(_PREFILL_SCORE_MIN_ROWS, _PREFILL_SCORE_BYTES // max(bsz * n_blocks * 4, 1))
        parts = []
        for s0 in range(0, seqlen, rows):
            s1 = min(s0 + rows, seqlen)
            scores = self.indexer_prefill_logits(q[:, s0:s1], keys, weights[:, s0:s1])
            parts.append(self.indexer_select_prefill(
                scores, start_pos=start_pos + s0, seqlen=s1 - s0, ratio=ratio, topk=topk,
                offset=offset,
            ))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)

    def indexer_decode_scores(
        self, q: torch.Tensor, weights: torch.Tensor, valid: torch.Tensor, n_stage: int,
        ratio: int, layer_id: int, round_bf16: bool = False,
    ) -> torch.Tensor:
        """Head-reduced scores ``[B, n_stage]`` for a decode step, gathering each block's key off
        the decode SNAPSHOT and bounding the work by the live block count read from device
        memory (so a captured graph tracks the position, not the staged width)."""
        from bigrabbit.kernel.triton.dsv4.indexer import indexer_decode_logits

        return indexer_decode_logits(
            q, weights, self.compress_pool(layer_id, "idx"), self.snapshot(),
            valid, n_stage, ratio, fmt=self.pool.idx_tier[layer_id].format, round_bf16=round_bf16,
        )

    def indexer_scores_at(
        self, q: torch.Tensor, weights: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor,
        layer_id: int, round_bf16: bool = False,
    ) -> torch.Tensor:
        """Head-reduced scores ``[B, n]`` of each query's own keys at global pool ``rows``
        ``[B, n]`` (the first ``valid[b]`` live, the rest ``-inf``): the decode kernel reading
        the given rows instead of a snapshot."""
        from bigrabbit.kernel.triton.dsv4.indexer import indexer_decode_logits

        return indexer_decode_logits(
            q, weights, self.compress_pool(layer_id, "idx"), rows, valid, rows.shape[1], 1,
            fmt=self.pool.idx_tier[layer_id].format, round_bf16=round_bf16,
        )

    def indexer_select_prefill(
        self, scores: torch.Tensor, *, start_pos: int, seqlen: int, ratio: int, topk: int,
        offset: int,
    ) -> torch.Tensor:
        """Causal top-k over compressed blocks for a prefill/extend range.

        Query ``s`` sits at absolute position ``p = start_pos + s`` and may attend blocks
        ``[0, (p + 1) // ratio)``. Blocks past that score ``-inf`` so they lose the top-k; any
        that still get picked (a short live count) come back as ``-1``.

        Rows are selected in chunks of ``_SELECT_ROW_CHUNK`` so the masked scores never exist
        at full ``[seqlen, n_blocks]`` size: an 8K-token chunk late in a 32K prompt would
        otherwise allocate over 1 GB of temporaries (int64 block ids, fp32 mask and sum) on
        top of a cache-filled GPU.
        """
        device = scores.device
        n_blocks = scores.shape[-1]
        k = min(topk, n_blocks)
        live = ((start_pos + torch.arange(1, seqlen + 1, device=device)) // ratio).unsqueeze(1)
        blk = torch.arange(n_blocks, device=device)
        picks = torch.empty((*scores.shape[:-1], k), dtype=torch.int64, device=device)
        for r0 in range(0, seqlen, _SELECT_ROW_CHUNK):
            r1 = min(r0 + _SELECT_ROW_CHUNK, seqlen)
            row_live = live[r0:r1]
            masked = scores[..., r0:r1, :].masked_fill(blk >= row_live, float("-inf"))
            top = masked.topk(k, dim=-1)[1]
            picks[..., r0:r1, :] = torch.where(top >= row_live, -1, top + offset)
        return picks

    def indexer_select_decode(
        self, scores: torch.Tensor, *, valid: torch.Tensor, topk: int, offset: int
    ) -> torch.Tensor:
        """Top-k over a decode step's staged scores. Columns past each row's live count already
        score ``-inf`` (the scoring kernel writes them), so they sort last -- which is what lets
        the attention layer bound the sparse kernel with a single per-row count."""
        n_stage = scores.shape[-1]
        picks = scores.topk(min(topk, n_stage), dim=-1)[1]
        return torch.where(picks >= valid[:, None, None], -1, picks + offset)


__all__ = ["IndexerBackendMixin"]
