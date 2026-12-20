"""DeepSeek-V4-Flash model (engine-native BigRabbit port of inference/model.py).

A faithful single-stream port of the reference (MLA attention with a sliding window
+ stateful KV compressors / Lightning Indexer, manifold-constrained Hyper-Connections,
sqrtsoftplus / hash MoE), wired onto BigRabbit's shared paged engine:

  - KV lives in DSV4-owned paged pools (:class:`~bigrabbit.kvcache.dsv4_paged_pool.DSV4PagedKVCache`):
    each layer's window-ring + compressed KV is a region of a shared global pool, addressed by
    per-layer slot maps. Sparse attention is a PAGED physical-slot gather:
    ``sparse_attn_paged`` reads KV directly from the two global pools (window / compressed) at
    the GLOBAL top-k slots inside the kernel, with no per-forward staging ``index_select``.
  - The model is a registered :class:`BaseLLMModel` built by ``create_model``; it is driven
    by ``ctx.batch`` (positions / input_ids), captured by the engine ``GraphRunner`` for
    decode, and freed by dropping page-table indices (no separate runner / python cursor).
  - Routed FP4 experts are served from :class:`OffloadMoeCache` (on-demand) -- the
    framework's core acceleration.

Heavy ops are BigRabbit Triton kernels. Precision matches the reference (FP8/FP4
activation quant + Hadamard rotation re-introduced; see ``ops.py`` / the dsv4 kernels).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from bigrabbit.core import get_global_ctx
from bigrabbit.distributed.info import get_tp_info
from bigrabbit.kernel.triton.mhc import hc_pre_combine
from bigrabbit.layers.mhc import hc_post, hc_pre
from bigrabbit.models.blocks import BaseLLMModel, embed_input_tokens

from .args import DeepseekV4Args
from .attention import Attention, pack_ragged_picks
from .moe import MoE

# Re-exports: keep every class/helper previously defined here importable from .model
# (external import stability; the moved definitions live in their own modules).
from .compress import Compressor, Indexer  # noqa: F401
from .layers import (  # noqa: F401
    FP8,
    Linear,
    RMSNorm,
    get_compress_topk_idxs,
    get_window_topk_idxs,
)
from .moe import Expert, Gate  # noqa: F401


@dataclass
class DSV4LayerGroupState:
    hidden: torch.Tensor
    next_layer: int
    layout: str
    decode_stage_cap: int | None = None


class Block(nn.Module):
    observe_input = None

    """Decoder block with manifold-constrained Hyper-Connections (4 residual streams)."""

    def __init__(self, layer_id: int, args: DeepseekV4Args):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)
        hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)

    def prefill_batched(self, x, input_ids, segments, flat_positions, windows, image_bias):
        # Ragged batched prefill (cu_seqlens, no padding; bs >= 1, cold and radix-hit segments
        # mixed freely). ``x`` is [1, T, hc_mult, dim] -- the requests' token streams
        # concatenated. Per-token ops (HC / norm / MoE) run batched over ALL T tokens (the
        # MoE-offload amortization win); attention runs as ONE flat cu_seqlens launch over all
        # T queries (Attention.forward_ragged), with the stateful compressor/indexer looped per
        # request. ``segments`` = [(offset, extend_len, table_idx, start_pos)] off the attention
        # metadata; ``flat_positions`` [T] = per-token ABSOLUTE position (batch.positions).
        residual = x
        x, post, comb = hc_pre(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.norm_eps, self.hc_eps, self.hc_sinkhorn_iters
        )
        if self.observe_input is not None:
            self.observe_input(x)
        x = self.attn_norm(x)
        x = self.attn.forward_ragged(x, segments, flat_positions, windows)
        x = hc_post(x, residual, post, comb)

        residual = x
        x, post, comb = hc_pre(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.norm_eps, self.hc_eps, self.hc_sinkhorn_iters
        )
        x = self.ffn_norm(x)
        x = self.ffn(x, input_ids, image_bias)
        x = hc_post(x, residual, post, comb)
        return x

    def decode_step(self, x, pos, rows, cmp_stage_cap, input_ids, wctx=None):
        residual = x
        x, post, comb = hc_pre(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.norm_eps, self.hc_eps, self.hc_sinkhorn_iters
        )
        if self.observe_input is not None:
            self.observe_input(x)
        x = self.attn_norm(x)
        x = self.attn.decode_step(x, pos, rows, cmp_stage_cap, wctx)
        x = hc_post(x, residual, post, comb)

        residual = x
        x, post, comb = hc_pre(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.norm_eps, self.hc_eps, self.hc_sinkhorn_iters
        )
        x = self.ffn_norm(x)
        x = self.ffn(x, input_ids)
        x = hc_post(x, residual, post, comb)
        return x


class Transformer(nn.Module):
    def __init__(self, args: DeepseekV4Args):
        super().__init__()
        self.args = args
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.hc_mult = hc_mult = args.hc_mult
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.embed.weight.requires_grad_(False)
        self.layers = nn.ModuleList([Block(i, args) for i in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, self.norm_eps)
        self.head = nn.Parameter(torch.empty(args.vocab_size, args.dim, dtype=torch.bfloat16), requires_grad=False)
        hc_dim = hc_mult * args.dim
        self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_head_base = nn.Parameter(torch.empty(hc_mult, dtype=torch.float32), requires_grad=False)
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32), requires_grad=False)

    def bind(self, pool, device: torch.device) -> None:
        for layer in self.layers:
            layer.attn.bind(pool, device)

    def hc_head(self, x):
        shape, dtype = x.size(), x.dtype
        dim = self.args.dim
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, self.hc_head_fn) * rsqrt
        pre = torch.sigmoid(mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
        M = shape[0] * shape[1]
        return hc_pre_combine(xf.view(M, self.hc_mult, dim), pre.view(M, self.hc_mult), dtype).view(*shape[:2], dim)

    def begin_prefill(self, input_ids):
        batch = get_global_ctx().batch
        ids = input_ids.flatten()
        if batch.mm_embeds is not None:
            # Native image IDs live beyond the text vocabulary. The router still needs the originals.
            ids = ids.index_fill(0, batch.mm_rows, 0)
        h = embed_input_tokens(self.embed, ids, batch)
        return h[None, :, None, :].repeat(1, 1, self.hc_mult, 1)

    def advance_prefill(self, h, input_ids, segments, positions, start_layer, end_layer):
        ctx = get_global_ctx()
        block_ends = ctx.batch.mm_block_ends
        ids = input_ids.flatten()
        slots, picks = [], []
        for offset, length, table, start in segments:
            bounds = None
            if block_ends is not None:
                rows = slice(offset, offset + length)
                bounds = self.visual.window_bounds(ids[rows], positions[rows], block_ends[rows],
                                                 self.args.vocab_size, self.args.window_size)
            slot, candidates = ctx.attn_backend.prefill_window(table, start, length, bounds)
            slots.append(slot)
            picks.append(candidates)
        windows = slots, pack_ragged_picks(picks, self.args.window_size)
        for i in range(start_layer, end_layer):
            bias = self.visual.routing_bias[i] if block_ends is not None else None
            h = self.layers[i].prefill_batched(h, ids, segments, positions, windows, bias)
        return h

    def prefill_batched(
        self, input_ids: torch.Tensor, segments, flat_positions: torch.Tensor,
        last_indices: torch.Tensor,
    ) -> torch.Tensor:
        # Ragged batched prefill (bs >= 1). ``input_ids`` is [1, T] -- the requests' NEW tokens
        # concatenated (cu_seqlens, no padding); each request starts at its own cached_len
        # (cold == 0, radix hit / chunk continuation > 0). Per-token ops run batched over all T
        # tokens; attention runs per request on its [offset, offset+n) segment (see Block). Each
        # request's window/cmp/idx slots + ring blocks were allocated disjointly by
        # allocate_paged, so the per-request attention never reads another request's KV/carry.
        # ``segments`` [(offset, extend_len, table_idx, start_pos)] comes off the attention
        # metadata; ``flat_positions`` [T] is the scheduler-staged batch.positions (per-token
        # ABSOLUTE position); ``last_indices`` [B] is the flattened index of each request's
        # final token -> its next-token logits row.
        h = self.begin_prefill(input_ids)
        h = self.advance_prefill(h, input_ids, segments, flat_positions, 0, len(self.layers))
        h = self.hc_head(h)
        h = self.norm(h)
        return F.linear(h[0, last_indices], self.head)  # [B, vocab]

    def decode(
        self, input_ids: torch.Tensor, pos: torch.Tensor, cmp_stage_cap: int
    ) -> torch.Tensor:
        # input_ids [B,1], pos [B] (GPU int). cmp_stage_cap = max position any row reaches; each
        # layer derives its compressed staging width = (cmp_stage_cap+1)//ratio (max valid count
        # over rows in eager; a static capture width = max_seq-1 under graph).
        #
        # Overlap safety: the global page-table rows are NOT read inside the graph. The attention
        # metadata carries a snapshot of the active rows' whole-history full locs (staged before a
        # replay); the decode derives every window/cmp/idx read slot from that snapshot IN-GRAPH by
        # LOCAL row ``rows`` = arange(B). So the next batch's allocate_paged cannot corrupt this
        # in-flight replay (it mutates only the live map).
        B = input_ids.size(0)
        rows = torch.arange(B, device=input_ids.device)
        h = self.embed(input_ids)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        # Hoist the layer-invariant per-step decode tensors (shared window-ring global slots):
        # resolved ONCE off the attention metadata (recomputed per call, so a capture records
        # the gathers -- never cache it on the metadata) and threaded
        # into every layer. They read only the shared snapshot / positions, so they are identical
        # across layers.
        wctx = get_global_ctx().batch.attn_metadata.window_ctx(pos, rows)
        for layer in self.layers:
            h = layer.decode_step(h, pos, rows, cmp_stage_cap, input_ids, wctx)
        h = self.hc_head(h)
        h = self.norm(h)
        return F.linear(h[:, -1], self.head)


class DeepseekV4ForCausalLM(BaseLLMModel):
    """Engine adapter: a registered :class:`BaseLLMModel` wrapping the DSV4 transformer.

    Built on the engine ``meta`` device then loaded via :meth:`load_state_dict` (which
    casts each incoming tensor to its parameter dtype and assigns it). KV pools, rope
    constants and compressor state are bound on the first forward.
    """

    def __init__(self, config):
        # Every rank would read and run the full routed experts, which the TP all-reduce then
        # sums again: refuse before any weight is read.
        if get_tp_info().size > 1:
            raise NotImplementedError("DeepSeek-V4 supports TP=1 only")
        self._config = config
        self._args: DeepseekV4Args = config.dsv4_args
        self._transformer = Transformer(self._args)
        if config.is_multimodal:
            from .vision import DeepseekV4Vision

            self.visual = self._transformer.visual = DeepseekV4Vision(config)
        self._bound = False

    def encode(self, item):
        return self.visual(item)

    def create_layered_execution_adapter(self, engine):
        from .layered_execution import DSV4LayeredExecutionAdapter

        return DSV4LayeredExecutionAdapter(engine)

    @property
    def layer_group_state_width(self) -> int:
        return self._args.hc_mult * self._args.dim

    @property
    def observation_layers(self):
        return self._transformer.layers

    def _ensure_bound(self) -> None:
        if self._bound:
            return
        pool = get_global_ctx().kv_cache
        self._transformer.bind(pool, pool.device)
        self._bound = True

    def mark_for_rebind(self) -> None:
        """Force a re-bind on the next forward. The model holds NO pool reference -- buffers are read
        off ctx.kv_cache via @property -- so a runtime rebuild needs no unbind; the old pool frees
        when the engine drops ctx.kv_cache. But the per-bind scratch (the indexer's arange over the
        block count, freqs) depends on the new pool's geometry, so re-derive it via _ensure_bound."""
        self._bound = False

    def _iter_offload_moe_layers(self):
        # Hook for moe.offload_cache.iter_offload_moe_layers: DSV4's MoE block (block.ffn)
        # is a bespoke nn.Module (not OffloadMoELayer), so yield its inner routed-expert
        # layer instead, whose .offload_cache the generic attach sets.
        for block in self._transformer.layers:
            yield block.ffn.experts

    def state_dict(self, *, prefix: str = "", result=None):
        result = {} if result is None else result
        for name, p in self._transformer.named_parameters():
            result[f"{prefix}.{name}" if prefix else name] = p
        return result

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        casted = {}
        for name, p in self._transformer.named_parameters():
            key = f"{prefix}.{name}" if prefix else name
            if key not in state_dict:
                raise RuntimeError(f"Missing weight for DeepSeek-V4 parameter: {key}")
            casted[name] = state_dict.pop(key).to(p.dtype)
        if state_dict and not _internal:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")
        self._transformer.load_state_dict(casted, assign=True, strict=False)

    def forward(self) -> torch.Tensor:
        self._ensure_bound()
        batch = get_global_ctx().batch
        input_ids = batch.input_ids.long()
        md = batch.attn_metadata
        if batch.uses_extend_path:
            # Ragged batched prefill (bs >= 1): each request starts from its own cached_len.
            # A cold segment (start_pos == 0) re-seeds the compressor carry register inside its
            # own attention segment; a radix hit / chunk continuation (start_pos > 0) resumes it
            # FROM THE RING. Per-token ops (embed / HC / norm / MoE) run batched over the
            # concatenated tokens; attention runs per segment so the carry / slot maps never
            # cross requests.
            return self._transformer.prefill_batched(
                input_ids.view(1, -1), md.segments, batch.positions.long(),
                md.last_indices.long(),
            )
        # DECODE (bs>=1): per-row position (GPU int tensor -> no host syncs / graph safe). The
        # compressed staging cap is the max position any row reaches (eager); a static max_seq-1
        # under graph capture (so the captured static-shape graph serves any real replay position).
        B = batch.padded_size
        pos = batch.positions.long().view(-1)[:B]
        if torch.cuda.is_current_stream_capturing():
            # Stage exactly as wide as the snapshot those columns are gathered FROM. The backend
            # sizes it to the live ceiling min(model max, KV token budget), which the scheduler
            # also admits against, so no replay can reach a column past it -- and the two stay in
            # lockstep by construction rather than by convention.
            cmp_stage_cap = md.stage_width - 1
        else:
            cmp_stage_cap = int(pos.max().item())
        return self._transformer.decode(input_ids.view(B, 1), pos, cmp_stage_cap)

    @property
    def layer_group_num_layers(self) -> int:
        return len(self._transformer.layers)

    @staticmethod
    def layer_group_state_layer(state: DSV4LayerGroupState) -> int:
        return state.next_layer

    def _decode_stage_cap(self, batch) -> int:
        rows = batch.decode_size if batch.has_prefill else batch.padded_size
        return int(batch.positions[:rows].max().item())

    def begin_layer_group_prefill(
        self,
        input_ids: torch.Tensor,
    ) -> DSV4LayerGroupState:
        self._ensure_bound()
        batch = get_global_ctx().batch
        ids = input_ids.long()
        if batch.uses_extend_path:
            hidden = self._transformer.begin_prefill(ids)
            stage_cap = self._decode_stage_cap(batch) if batch.has_decode else None
            return DSV4LayerGroupState(hidden, 0, "ragged", stage_cap)

        batch_size = batch.padded_size
        hidden = self._transformer.embed(ids.view(batch_size, 1))
        hidden = hidden.unsqueeze(2).repeat(
            1,
            1,
            self._transformer.hc_mult,
            1,
        )
        return DSV4LayerGroupState(
            hidden,
            0,
            "decode",
            self._decode_stage_cap(batch),
        )

    def advance_layer_group_prefill(
        self,
        state: DSV4LayerGroupState,
        end_layer: int,
    ) -> DSV4LayerGroupState:
        if not state.next_layer < end_layer <= self.layer_group_num_layers:
            raise ValueError(
                f"invalid layer-group range [{state.next_layer}, {end_layer}) for "
                f"{self.layer_group_num_layers} layers"
            )
        batch = get_global_ctx().batch
        input_ids = batch.input_ids.long()
        if state.layout == "ragged":
            metadata = batch.attn_metadata
            if metadata.segments is None:
                raise RuntimeError("DSV4 ragged execution is missing attention segments")
            state.hidden = self._transformer.advance_prefill(
                state.hidden, input_ids, metadata.segments, batch.positions.long(), state.next_layer, end_layer,
            )
        elif state.layout == "decode":
            batch_size = batch.padded_size
            positions = batch.positions.long().view(-1)[:batch_size]
            rows = torch.arange(batch_size, device=input_ids.device)
            stage_cap = state.decode_stage_cap
            if stage_cap is None:
                raise RuntimeError("DSV4 decode state is missing its staging cap")
            window_context = batch.attn_metadata.window_ctx(positions, rows)
            decode_ids = input_ids.view(batch_size, 1)
            for layer_id in range(state.next_layer, end_layer):
                state.hidden = self._transformer.layers[layer_id].decode_step(
                    state.hidden,
                    positions,
                    rows,
                    stage_cap,
                    decode_ids,
                    window_context,
                )
        else:
            raise RuntimeError(f"unknown DSV4 layer-group layout {state.layout!r}")
        state.next_layer = end_layer
        return state

    @staticmethod
    def layer_group_merge_states(
        decode: DSV4LayerGroupState,
        prefill: DSV4LayerGroupState,
    ) -> DSV4LayerGroupState:
        if decode.next_layer != prefill.next_layer:
            raise RuntimeError("decode and prefill states are at different layers")
        if decode.layout != "decode" or prefill.layout != "ragged":
            raise RuntimeError("DSV4 mixed execution received incompatible state layouts")
        hidden = torch.cat(
            (decode.hidden.transpose(0, 1), prefill.hidden),
            dim=1,
        )
        return DSV4LayerGroupState(
            hidden,
            decode.next_layer,
            "ragged",
            decode.decode_stage_cap,
        )

    @staticmethod
    def layer_group_split_state(
        state: DSV4LayerGroupState,
        decode_rows: int,
    ) -> tuple[DSV4LayerGroupState, DSV4LayerGroupState]:
        if state.layout != "ragged":
            raise RuntimeError("DSV4 mixed result is not in ragged layout")
        decode = DSV4LayerGroupState(
            state.hidden[:, :decode_rows].transpose(0, 1),
            state.next_layer,
            "decode",
            state.decode_stage_cap,
        )
        prefill = DSV4LayerGroupState(
            state.hidden[:, decode_rows:],
            state.next_layer,
            "ragged",
        )
        return decode, prefill

    def finish_layer_group_prefill(
        self,
        state: DSV4LayerGroupState,
        output_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if state.next_layer != self.layer_group_num_layers:
            raise ValueError(
                "cannot finish layer-group prefill before every decoder layer ran"
            )
        hidden = self._transformer.hc_head(state.hidden)
        hidden = self._transformer.norm(hidden)
        if state.layout == "decode":
            selected = hidden[:, -1]
            if output_indices is not None:
                selected = selected[output_indices]
        elif state.layout == "ragged":
            if output_indices is None:
                metadata = get_global_ctx().batch.attn_metadata
                output_indices = metadata.get_last_indices(
                    get_global_ctx().batch.size
                ).long()
            selected = hidden[0, output_indices]
        else:
            raise RuntimeError(f"unknown DSV4 layer-group layout {state.layout!r}")
        return F.linear(selected, self._transformer.head)


__all__ = ["Transformer", "DeepseekV4ForCausalLM"]
