"""DeepSeek-V4.1 CSA2 attention over the DeepSeek-V4-family paged pools.

Every layer attends its own sliding window plus, when its ``compress_ratio`` is nonzero,
``index_topk`` compressed positions of the nearest preceding kv source (official
``inference/model.py`` ``Attention``). Only kv sources compress their KV, deriving the index
keys from the same latent; only index sources score those keys; the layers in between reuse
what their sources produced, handed down the stack in :class:`SharedPicks` (the official
``SharedAttentionRuntime``). The candidate source's best blocks restrict what the later index
sources may pick.

The pool stores every row in the reference precision (the attention group's row formats:
FP8 window, FP4 compressed KV and index keys), rounding it once on the way in, so this module
hands it unrounded values.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from bigrabbit.core import get_global_ctx
from bigrabbit.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from bigrabbit.kernel.triton.dsv4.compress import gated_pool
from bigrabbit.kernel.triton.dsv4.fp8_linear import act_quant_fp8_inplace, fp4_act_quant_inplace
from bigrabbit.models.deepseek_v4.layers import Linear, RMSNorm
from bigrabbit.models.deepseek_v4.ops import apply_rotary_emb, apply_rotary_emb_decode, get_freqs_cis

from .config import DeepseekV41Args

# Prefill scores at most this many (query, position) pairs at a time. A Reindex pair also
# holds its int64 position and key row, ~8x the bytes of a dense fp32 score: it takes 1/8.
_SCORE_ELEMS = 1 << 26
_REINDEX_ELEMS = _SCORE_ELEMS // 8


@dataclass
class SharedPicks:
    """One forward's attention candidates as GLOBAL pool slots, window first: ``window`` for
    the window-only layers, ``topk`` from the latest index source (with ``cmp_counts``, its
    valid compressed picks per decode row) and the candidate source's ``candidates`` blocks
    (per prefill segment, or ``[B, k]`` in decode)."""

    window: torch.Tensor
    topk: torch.Tensor | None = None
    cmp_counts: torch.Tensor | None = None
    candidates: list | torch.Tensor | None = None


def _attn():
    return get_global_ctx().attn_backend


class Compressor(nn.Module):
    """A kv source's pooling of ``compress_ratio`` consecutive tokens into one latent. Ratio 1
    is a plain projection; ratio 2 a softmax-gated pair whose first token waits in its window
    page's carry ring until the second arrives (a page holds whole pairs, so nothing carries
    across one)."""

    def __init__(self, args: DeepseekV41Args, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.ratio = args.compress_ratios[layer_id]
        self.head_dim = args.head_dim
        self.wkv = Linear(args.dim, args.head_dim, kind="bf16")
        if self.ratio > 1:
            self.wgate = Linear(args.dim, args.head_dim, kind="bf16")
        self.norm = RMSNorm(args.head_dim, args.norm_eps)

    def prefill(self, x: torch.Tensor, start: int, slots: torch.Tensor) -> tuple[torch.Tensor, int] | None:
        """``x`` ``[n, dim]`` at positions ``[start, start + n)`` -> the latents of the groups
        completing there ``[m, head_dim]`` and the first one's group index (None: no group
        completes)."""
        if self.ratio == 1:
            return self.norm(self.wkv(x)), start
        d = self.head_dim
        kv = bf16_linear_fp32(x, self.wkv.weight)
        score = bf16_linear_fp32(x, self.wgate.weight)
        if start % 2:  # the first token completes the pair whose first half waits in the carry
            carry = _attn().read_carry(self.layer_id, "attn", int(slots[0]), 2)[0]
            kv, score = torch.cat([carry[None, :d], kv]), torch.cat([carry[None, d:], score])
        m = kv.shape[0] // 2
        if kv.shape[0] % 2:  # the last token waits for its partner
            pending = torch.cat([kv[-1], score[-1]])
            _attn().write_carry(self.layer_id, "attn", int(slots[-1]), 2, pending.expand(2, -1))
        if not m:
            return None
        pairs = kv[: 2 * m].view(m, 2, d) * score[: 2 * m].view(m, 2, d).softmax(dim=1)
        return self.norm(pairs.sum(dim=1).to(x.dtype)), start // 2

    def decode(self, x: torch.Tensor, pos: torch.Tensor, window_slots: torch.Tensor):
        """One token per row -> the latent of the group it completes ``[B, head_dim]`` and
        whether it completed one ``[B]`` (graph-safe: every row computes, the caller discards)."""
        if self.ratio == 1:
            return self.norm(self.wkv(x)), torch.ones_like(pos, dtype=torch.bool)
        d = self.head_dim
        kv = bf16_linear_fp32(x, self.wkv.weight)
        score = bf16_linear_fp32(x, self.wgate.weight)
        block = _attn().read_carry_blocks(self.layer_id, "attn", window_slots, 2)
        first = block[:, 0].clone()
        even = pos % 2 == 0
        block[:, 0] = torch.where(even[:, None], torch.cat([kv, score], dim=-1), first)
        _attn().write_carry_blocks(self.layer_id, "attn", window_slots, 2, block)
        latent = gated_pool(torch.stack([first[:, :d], kv], dim=1),
                            torch.stack([first[:, d:], score], dim=1), x.dtype)
        return self.norm(latent.view(-1, d)), ~even


class Indexer(nn.Module):
    """An index source's scoring of its kv owner's index keys (official ``Indexer``); on a kv
    source it also derives those keys from the compressor latent."""

    def __init__(self, args: DeepseekV41Args, layer_id: int):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.wq_b = Linear(args.q_lora_rank, self.n_heads * self.head_dim, block=32)
        self.weights_proj = Linear(args.dim, self.n_heads, kind="bf16")
        self.weight_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.candidate_blocks = args.candidate_topk_blocks
        self.block_size = args.candidate_block_size
        if layer_id in args.kv_source_layers:
            self.wk = Linear(args.head_dim, self.head_dim, kind="bf16")
            self.k_norm = RMSNorm(self.head_dim, args.norm_eps)

    def prefill_history_bytes(self, max_len: int, ratio: int) -> int:
        """Workspace one prefill chunk's scoring can reach as its history grows to ``max_len``,
        which a probe with no history does not show: a Full indexer unpacks every index key of
        its owner (bf16, beside the packed rows it reads) and scores tiles of up to
        ``_SCORE_ELEMS`` fp32 pairs, kept with their masked copy; a Reindex layer's tiles hold
        int64 positions, safe positions and key rows besides the fp32 scores."""
        if self.uses_candidates:
            return _REINDEX_ELEMS * (3 * 8 + 4)
        return max_len // ratio * self.head_dim * 2 * 2 + _SCORE_ELEMS * 4 * 2

    def keys(self, latent: torch.Tensor) -> torch.Tensor:
        """Index keys of RoPE-free latents ``[m, head_dim]``, rotated by the caller."""
        return self.k_norm(self.wk(latent))

    def _query(self, qr: torch.Tensor, x: torch.Tensor, freqs: torch.Tensor, decode: bool):
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        rope = apply_rotary_emb_decode if decode else apply_rotary_emb
        rope(q[..., -self.rope_head_dim:], freqs)
        fp4_act_quant_inplace(q, 32)
        return q, self.weights_proj(x) * self.weight_scale

    def _at_candidates(self, candidates: torch.Tensor, live: torch.Tensor):
        """A Reindex query's positions: its candidate blocks' ``[t, blocks * block_size]`` in
        ascending order, the live ones (``< live``) first, and how many are live."""
        blocks = candidates.sort(dim=-1).values
        # an unreachable pick repeats the newest block: move repeats past every live position
        repeat = F.pad(blocks[:, 1:] == blocks[:, :-1], (1, 0))
        past = (live.max() + self.block_size) // self.block_size
        blocks = torch.where(repeat, past, blocks).sort(dim=-1).values
        pos = (blocks[:, :, None] * self.block_size
               + torch.arange(self.block_size, device=blocks.device)).flatten(1)
        return pos, (pos < live[:, None]).sum(dim=1)

    def _scores_at(self, q, weights, pos, valid, ratio: int, owner: int, ti=None, rows=None):
        """Scores ``[t, n]`` of each query's own positions ``pos`` (past the ``valid`` live ones
        they read position 0 and score ``-inf``)."""
        safe = torch.where(torch.arange(pos.shape[1], device=pos.device) < valid[:, None], pos, 0)
        key_rows = (_attn().blocks_to_global(safe, ratio, ti=ti) if rows is None
                    else _attn().blocks_to_global(safe[:, None], ratio, rows=rows).flatten(1))
        return _attn().indexer_scores_at(q, weights, key_rows, valid, owner, round_bf16=True)

    def _pick_at(self, scores: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """The ``index_topk`` best of ``pos`` (ascending, live ones a ``valid`` prefix) in position
        order, ``-1`` past the live ones."""
        cols = scores.topk(min(self.index_topk, pos.shape[-1]), dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(cols < valid[:, None], pos.gather(1, cols), -1)

    def _candidates(self, scores: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
        """Level one of the two-level top-k (official ``select_candidate_blocks``): each
        query's best blocks by their best position, the partly filled newest one always in."""
        width = scores.shape[-1]
        blocks = F.pad(scores, (0, -width % self.block_size), value=float("-inf"))
        blocks = blocks.unflatten(-1, (-1, self.block_size)).amax(dim=-1)
        newest = torch.arange(blocks.shape[-1], device=scores.device) == ((live - 1) // self.block_size)[:, None]
        top = blocks.masked_fill(newest, float("inf")).topk(min(self.candidate_blocks, blocks.shape[-1]), dim=-1)
        # a pick with nothing reachable repeats the first (newest) block instead
        return torch.where(top.values > float("-inf"), top.indices, top.indices[:, :1]).int()

    def _pick(self, scores: torch.Tensor, live: torch.Tensor):
        """``scores`` ``[t, width]`` over compressed positions, ``live`` ``[t]`` how many each
        query may see -> the ``index_topk`` best in position order (``-1`` past ``live``), and
        the candidate source's blocks."""
        width = scores.shape[-1]
        scores = scores.masked_fill(torch.arange(width, device=scores.device) >= live[:, None], float("-inf"))
        blocks = self._candidates(scores, live) if self.is_candidate_source else None
        picks = scores.topk(min(self.index_topk, width), dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(picks < live[:, None], picks, -1), blocks

    def prefill(self, x, qr, freqs, start: int, ti: int, owner: int, ratio: int, candidates):
        """One segment's queries ``[n]`` at positions ``[start, start + n)`` -> picks ``[n, k]``
        (block indices of ``owner``'s pool) and the candidate source's blocks."""
        n = x.shape[0]
        width = (start + n) // ratio
        if width == 0:
            return torch.full((n, 0), -1, dtype=torch.long, device=x.device), None
        q, weights = self._query(qr[None], x[None], freqs, decode=False)
        live = (start + torch.arange(1, n + 1, device=x.device)) // ratio
        if self.uses_candidates:  # Reindex: score only the candidate source's blocks
            span = candidates.shape[-1] * self.block_size
            tile, picks = max(1, _REINDEX_ELEMS // span), []
            for lo in range(0, n, tile):
                hi = min(n, lo + tile)
                pos, valid = self._at_candidates(candidates[lo:hi], live[lo:hi])
                scores = self._scores_at(q[0, lo:hi], weights[0, lo:hi], pos, valid, ratio, owner, ti=ti)
                picks.append(self._pick_at(scores, pos, valid))
            return torch.cat(picks), None
        keys = _attn().indexer_keys(ti, width, ratio, owner, 1)
        tile = max(1, _SCORE_ELEMS // width)
        picks, blocks = [], []
        for lo in range(0, n, tile):
            hi = min(n, lo + tile)
            scores = _attn().indexer_prefill_logits(q[:, lo:hi], keys, weights[:, lo:hi], round_bf16=True)[0]
            p, b = self._pick(scores, live[lo:hi])
            picks.append(p)
            blocks.append(b)
        return torch.cat(picks), torch.cat(blocks) if self.is_candidate_source else None

    def decode(self, x, qr, freqs_t, live, width: int, ratio: int, owner: int, candidates, rows):
        """``[B]`` decode rows (snapshot ``rows``) scored over ``width`` staged positions, or a
        Reindex layer's candidate positions -> picks ``[B, k]``."""
        B = x.shape[0]
        q, weights = self._query(qr, x, freqs_t, decode=True)
        q, weights = q.reshape(B, self.n_heads, self.head_dim), weights.reshape(B, self.n_heads)
        if self.uses_candidates:
            pos, valid = self._at_candidates(candidates, live)
            return self._pick_at(self._scores_at(q, weights, pos, valid, ratio, owner, rows=rows), pos, valid), None
        scores = _attn().indexer_decode_scores(q, weights, live, width, ratio, owner, round_bf16=True)
        return self._pick(scores.view(B, width), live)


class Attention(nn.Module):
    """Latent attention over the layer's window and, when ``compress_ratio`` > 0, the
    compressed KV of ``kv_owner`` (the nearest kv source at or below it)."""

    def __init__(self, layer_id: int, args: DeepseekV41Args):
        super().__init__()
        self.layer_id = layer_id
        self.n_heads = args.n_heads
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.o_lora_rank = args.o_lora_rank
        self.window_size = args.window_size
        self.ratio = args.compress_ratios[layer_id]
        self.kv_owner = max(s for s in args.kv_source_layers if s <= layer_id) if self.ratio else None
        self.softmax_scale = self.head_dim**-0.5

        self.attn_sink = nn.Parameter(torch.empty(self.n_heads, dtype=torch.float32), requires_grad=False)
        self.wq_a = Linear(args.dim, args.q_lora_rank, block=32)
        self.q_norm = RMSNorm(args.q_lora_rank, args.norm_eps)
        self.wq_b = Linear(args.q_lora_rank, self.n_heads * self.head_dim, block=32)
        self.wkv = Linear(args.dim, self.head_dim, block=32)
        self.kv_norm = RMSNorm(self.head_dim, args.norm_eps)
        # grouped output projection, dequantized to bf16 at load as the reference converter does
        self.wo_a = Linear(self.n_heads * self.head_dim // self.n_groups, self.n_groups * self.o_lora_rank, kind="bf16")
        self.wo_b = Linear(self.n_groups * self.o_lora_rank, args.dim, block=32)
        self.compressor = Compressor(args, layer_id) if layer_id in args.kv_source_layers else None
        self.indexer = Indexer(args, layer_id) if layer_id in args.index_source_layers else None
        # window-only layers use plain RoPE; every compressed layer the YaRN-extended one
        if self.ratio:
            original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
        else:
            original_seq_len, rope_theta = 0, args.rope_theta
        self._rope_params = (original_seq_len, rope_theta, args.rope_factor, args.beta_fast, args.beta_slow)
        self.freqs_cis: torch.Tensor | None = None

    def bind(self, pool, device: torch.device) -> None:
        # one rotary row per page-table column: no request position reaches past it
        self.freqs_cis = get_freqs_cis(
            self.rope_head_dim, pool.full_loc_map.shape[1], *self._rope_params, device
        )

    def _qkv(self, x, freqs, rope):
        rd = self.rope_head_dim
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        rope(q[..., -rd:], freqs)
        kv = self.kv_norm(self.wkv(x))
        rope(kv[..., -rd:], freqs)
        return qr, q, kv

    def _store_groups(self, latent, freqs, rope, idx_rows, cmp_rows) -> None:
        """Index keys and compressed KV of new latents, rotated to their group's first position."""
        rd = self.rope_head_dim
        keys = self.indexer.keys(latent)
        rope(keys[..., -rd:], freqs)
        rope(latent[..., -rd:], freqs)
        _attn().scatter_compressed(self.layer_id, "idx", idx_rows, keys.view(-1, keys.shape[-1]))
        _attn().scatter_compressed(self.layer_id, "attn", cmp_rows, latent.view(-1, latent.shape[-1]))

    def _wo(self, o: torch.Tensor) -> torch.Tensor:
        o = o.reshape(*o.shape[:-2], self.n_groups, -1)
        act_quant_fp8_inplace(o, 32)
        wo_a = self.wo_a.weight.view(self.n_groups, self.o_lora_rank, -1)
        return self.wo_b(torch.einsum("...gd,grd->...gr", o, wo_a).flatten(-2))

    def prefill(self, x, segments, slots, freqs, shared: SharedPicks) -> torch.Tensor:
        """``x`` ``[1, T, dim]`` of ``segments`` ``[(offset, n, table_idx, start)]``; ``slots``
        each segment's window slots; ``freqs`` ``[T, rope/2]`` this layer's per-token rotation."""
        qr, q, kv = self._qkv(x, freqs, apply_rotary_emb)
        for (off, n, _, _), seg_slots in zip(segments, slots):
            _attn().store_window(kv[0, off:off + n], self.layer_id, seg_slots)
        if self.compressor is not None:
            for (off, n, ti, start), seg_slots in zip(segments, slots):
                groups = self.compressor.prefill(x[0, off:off + n], start, seg_slots)
                if groups is not None:
                    latent, first = groups
                    block_starts = (first + torch.arange(latent.shape[0], device=x.device)) * self.ratio
                    rows = _attn().compress_rows_of(ti, block_starts, self.ratio)
                    self._store_groups(latent[None], self.freqs_cis[block_starts], apply_rotary_emb, rows, rows)
        if self.indexer is not None:
            parts, blocks = [], []
            for i, (off, n, ti, start) in enumerate(segments):
                picks, b = self.indexer.prefill(
                    x[0, off:off + n], qr[0, off:off + n], freqs[off:off + n], start, ti,
                    self.kv_owner, self.ratio,
                    shared.candidates[i] if self.indexer.uses_candidates else None,
                )
                parts.append(_attn().blocks_to_global(picks, self.ratio, ti=ti))
                blocks.append(b)
            if self.indexer.is_candidate_source:
                shared.candidates = blocks
            width = max(p.shape[-1] for p in parts)
            cmp = torch.cat([F.pad(p, (0, width - p.shape[-1]), value=-1) for p in parts])
            shared.topk = torch.cat([shared.window, cmp[None]], dim=-1).int()
        o = _attn().attend(
            q, self.layer_id, shared.topk if self.ratio else shared.window, shared.window.shape[-1],
            self.attn_sink, self.softmax_scale, kv_owner=self.kv_owner, round_probs=True,
        )
        apply_rotary_emb(o[..., -self.rope_head_dim:], freqs, True)
        return self._wo(o)

    def decode(self, x, pos, rows, stage_cap: int, wctx, shared: SharedPicks) -> torch.Tensor:
        """``x`` ``[B, 1, dim]``; ``pos`` / ``rows`` ``[B]`` positions and local snapshot rows;
        ``stage_cap`` the furthest position any row may reach (the staged width); ``wctx`` the
        layer-invariant window context (``DSV4AttnMetadata.window_ctx``)."""
        B = x.shape[0]
        window_slots, _, _ = wctx
        freqs_t = self.freqs_cis.index_select(0, pos)
        qr, q, kv = self._qkv(x, freqs_t, apply_rotary_emb_decode)
        _attn().store_window(kv.view(B, -1), self.layer_id, window_slots)
        if self.compressor is not None:
            latent, completed = self.compressor.decode(x.view(B, -1), pos, window_slots)
            # rows that completed no group write their own scratch row instead
            idx_rows = _attn().decode_compress_rows(rows, pos, self.ratio, self.layer_id, "idx", completed)
            cmp_rows = _attn().decode_compress_rows(rows, pos, self.ratio, self.layer_id, "attn", completed)
            freqs_g = self.freqs_cis.index_select(0, (pos + 1 - self.ratio).clamp_min(0))
            self._store_groups(latent.view(B, 1, -1), freqs_g, apply_rotary_emb_decode, idx_rows, cmp_rows)
        if self.indexer is not None:
            live = (pos + 1) // self.ratio
            picks, blocks = self.indexer.decode(
                x, qr, freqs_t, live, (stage_cap + 1) // self.ratio, self.ratio, self.kv_owner,
                shared.candidates, rows,
            )
            if self.indexer.is_candidate_source:
                shared.candidates = blocks
            cmp = _attn().blocks_to_global(picks.view(B, 1, -1), self.ratio, rows=rows)
            shared.topk = torch.cat([shared.window, cmp], dim=-1).int()
            # picks are in position order, so the valid ones are a prefix
            shared.cmp_counts = live.clamp(max=picks.shape[-1]).to(torch.int32).view(B, 1)
        if self.ratio:
            topk, counts = shared.topk, shared.cmp_counts
        else:
            topk, counts = shared.window, None
        o = _attn().attend(
            q, self.layer_id, topk, self.window_size, self.attn_sink, self.softmax_scale,
            cmp_counts=counts, kv_owner=self.kv_owner, round_probs=True,
        )
        apply_rotary_emb_decode(o[..., -self.rope_head_dim:], freqs_t, True)
        return self._wo(o)


__all__ = ["Attention", "Compressor", "Indexer", "SharedPicks"]
