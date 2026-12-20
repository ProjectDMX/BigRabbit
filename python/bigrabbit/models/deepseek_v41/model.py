"""DeepSeek-V4.1-Flash text model on the shared paged engine (official ``inference/model.py``
``Block`` / ``Transformer``): the token embedding expanded to ``hc_mult`` residual streams,
40 blocks of CSA2 attention and MoE between single-pass mHC read-ins and write-backs, Engram
before its layers, and the final collapse, norm and fp32 logits."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from bigrabbit.core import get_global_ctx
from bigrabbit.distributed.info import get_tp_info
from bigrabbit.layers.mhc import hc_collapse, hc_mixes, hc_post
from bigrabbit.models.blocks import BaseLLMModel, embed_input_tokens
from bigrabbit.models.deepseek_v4.layers import Linear, RMSNorm

from .attention import Attention, SharedPicks
from .config import DeepseekV41Args
from .engram import Engram
from .moe import MoE


class Block(nn.Module):
    """Attention and MoE between mHC read-ins and write-backs. Single pass: every sublayer
    collapses the streams with the mix its predecessor computed from its own input, so the
    attention uses the previous FFN's and the FFN this attention's."""

    observe_input = None

    def __init__(self, layer_id: int, args: DeepseekV41Args):
        super().__init__()
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.engram = Engram(args, layer_id) if layer_id in args.engram_layer_ids else None
        self.attn_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)
        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self._mix_eps = (args.norm_eps, args.hc_eps, args.hc_sinkhorn_iters)

    def forward(self, x, pre_mix, attend, image_route=None):
        """``x`` ``[..., hc, dim]``; ``pre_mix`` ``[N, hc]``; ``attend`` runs this layer's
        attention on its normed input. Returns the streams and the FFN's mix for the next block."""
        residual = x
        attn_pre, post, comb = hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, *self._mix_eps)
        x = hc_collapse(x, pre_mix)
        if self.observe_input is not None:
            self.observe_input(x)
        x = hc_post(attend(self.attn_norm(x)), residual, post, comb)
        residual = x
        ffn_pre, post, comb = hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, *self._mix_eps)
        x = hc_post(self.ffn(self.ffn_norm(hc_collapse(x, attn_pre)), image_route), residual, post, comb)
        return x, ffn_pre


class Transformer(nn.Module):
    def __init__(self, args: DeepseekV41Args):
        super().__init__()
        self.args = args
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.embed.weight.requires_grad_(False)
        self.layers = nn.ModuleList([Block(i, args) for i in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = Linear(args.dim, args.vocab_size, kind="bf16")
        self.engram_hash = None  # EngramHash, attached with the tables

    def begin(self, ids):
        """``ids`` ``[1, T]`` or ``[B, 1]`` -> the residual streams and the first read-in's mix,
        which takes the first stream as is."""
        hc = self.args.hc_mult
        h = embed_input_tokens(self.embed, ids.flatten(), get_global_ctx().batch)
        h = h.view(*ids.shape, -1).unsqueeze(2).repeat(1, 1, hc, 1)
        pre_mix = torch.zeros(ids.numel(), hc, dtype=torch.float32, device=h.device)
        pre_mix[:, 0] = 1.0
        return h, pre_mix

    def advance(self, h, pre_mix, start: int, end: int, engram_rows, attend):
        """Blocks ``[start, end)``; ``attend(attn, x)`` runs a layer's attention."""
        hc, dim = self.args.hc_mult, self.args.dim
        image_rows = get_global_ctx().batch.mm_rows
        for i in range(start, end):
            layer = self.layers[i]
            if layer.engram is not None:
                h = layer.engram(h.view(-1, hc, dim), engram_rows[:, layer.engram.index], image_rows).view(h.shape)
            image_route = None if image_rows is None else (image_rows, self.visual.routing_bias[i])
            h, pre_mix = layer(h, pre_mix, lambda x, attn=layer.attn: attend(attn, x), image_route)
        return h, pre_mix

    def finish(self, h, pre_mix) -> torch.Tensor:
        """The final collapse and norm, ``[N, dim]``."""
        return self.norm(hc_collapse(h, pre_mix)).view(-1, self.args.dim)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return torch.mm(h, self.head.weight.t(), out_dtype=torch.float32)

    def prefill_inputs(self, ids, segments):
        """A ragged prefill's per-forward inputs: each segment's window slots, the picks it
        starts from (the window) and the Engram rows."""
        attn = get_global_ctx().attn_backend
        slots, windows = zip(*(attn.prefill_window(ti, start, n) for _, n, ti, start in segments))
        win = attn.window_size
        shared = SharedPicks(window=torch.cat(
            [F.pad(w, (0, win - w.shape[-1]), value=-1) for w in windows], dim=1).int())
        return slots, shared, self.engram_hash.row_ids(self._ngram_windows(ids, segments))

    @staticmethod
    def prefill_attend(segments, slots, positions, shared):
        return lambda a, x: a.prefill(x, segments, slots, a.freqs_cis.index_select(0, positions), shared)

    def prefill(self, ids, segments, positions, last_indices) -> torch.Tensor:
        """Ragged prefill of ``ids`` ``[T]``, ``segments`` ``[(offset, n, table_idx, start)]``
        tiling them -> ``[B, vocab]`` logits of each segment's last token."""
        slots, shared, rows = self.prefill_inputs(ids, segments)
        h, pre_mix = self.begin(ids.view(1, -1))
        h, pre_mix = self.advance(h, pre_mix, 0, len(self.layers), rows,
                                  self.prefill_attend(segments, slots, positions, shared))
        return self.logits(self.finish(h, pre_mix)[last_indices])

    def _ngram_windows(self, ids, segments) -> torch.Tensor:
        """Each token with the ones before it, newest first (``-1`` before the sequence start);
        only a continuation reads its tokens before ``start`` from the token pool."""
        back = self.engram_hash.max_ngram - 1
        parts = []
        for req, (off, n, ti, start) in zip(get_global_ctx().batch.reqs, segments, strict=True):
            lo = max(start - back, 0)
            before = get_global_ctx().token_pool[ti, lo:start].long() if start else ids[:0]
            seq = torch.cat([ids.new_full((back - (start - lo),), -1), before, ids[off:off + n]])
            if req.mm_input is not None:
                for item in req.mm_input.items:
                    for left, right in item.offsets:
                        begin = max(0, left - start + back)
                        end = min(len(seq), right - start + back)
                        if begin < end:
                            seq[begin:end] = -1
            window = seq.unfold(0, back + 1, 1).flip(-1)
            if req.mm_input is not None:
                # A lookback reaching an image also loses all text preceding that image.
                window.masked_fill_((window < 0).cumsum(1).bool(), -1)
            parts.append(window)
        return torch.cat(parts)

    @staticmethod
    def decode_attend(pos, stage_cap: int, shared: SharedPicks | None = None):
        """``attend`` of a decode step and the picks it keeps (new ones start from the window);
        ``stage_cap`` the furthest position any row may reach (the staged compressed width)."""
        # local rows into the decode snapshot, which a replay reads instead of the live page table
        rows = torch.arange(pos.shape[0], device=pos.device)
        wctx = get_global_ctx().batch.attn_metadata.window_ctx(pos, rows)
        shared = shared or SharedPicks(window=wctx[2].int())
        return lambda a, x: a.decode(x, pos, rows, stage_cap, wctx, shared), shared

    def decode_engram_rows(self, ids, history):
        """Engram rows of one decode token per row; ``history`` ``[B, token_history]`` the tokens
        before each, newest first (the attention backend's ``token_history``)."""
        return self.engram_hash.row_ids(torch.cat([ids.view(-1, 1), history], dim=1))

    def decode(self, ids, pos, stage_cap: int) -> torch.Tensor:
        """One token per row, ``ids`` / ``pos`` ``[B]``."""
        attend, _ = self.decode_attend(pos, stage_cap)
        h, pre_mix = self.begin(ids.view(-1, 1))
        rows = self.decode_engram_rows(ids, get_global_ctx().attn_backend.token_history(pos))
        h, pre_mix = self.advance(h, pre_mix, 0, len(self.layers), rows, attend)
        return self.logits(self.finish(h, pre_mix))


@dataclass
class DSV41LayerGroupState:
    """Between layer groups: the residual streams, the next read-in's mix, the forward's picks so
    far (window, latest index source, candidate blocks) and its Engram rows; ragged: each
    segment's window slots, decode: the staged compressed width."""

    hidden: torch.Tensor
    pre_mix: torch.Tensor
    next_layer: int
    layout: str  # "ragged" | "decode"
    shared: SharedPicks
    engram_rows: torch.Tensor
    slots: tuple | None = None
    stage_cap: int | None = None


class DeepseekV41ForCausalLM(BaseLLMModel):
    """Engine adapter for the V4.1 transformer. Parameters keep their checkpoint names; the
    routed experts are served from the offload cache and the Engram tables from pinned host
    memory or their checkpoint files (:meth:`load_host_tables`)."""

    def __init__(self, config):
        # Every rank would read and run the full routed experts, which the TP all-reduce then
        # sums again: refuse before any weight is read.
        if get_tp_info().size > 1:
            raise NotImplementedError("DeepSeek-V4.1 supports TP=1 only")
        self._config = config
        self._args: DeepseekV41Args = config.dsv41_args
        self._transformer = Transformer(self._args)
        if config.is_multimodal:
            from .vision import DeepseekV41Vision

            self.visual = self._transformer.visual = DeepseekV41Vision(config)
        self._bound = False

    def encode(self, item):
        return self.visual(item)

    @property
    def observation_layers(self):
        return self._transformer.layers

    def _ensure_bound(self) -> None:
        if self._bound:
            return
        pool = get_global_ctx().kv_cache
        for layer in self._transformer.layers:
            layer.attn.bind(pool, pool.device)
        self._bound = True

    def mark_for_rebind(self) -> None:
        """A runtime rebuild changes the page-table width the rotary tables cover."""
        self._bound = False

    def _iter_offload_moe_layers(self):
        for block in self._transformer.layers:
            yield block.ffn.experts

    def create_layered_execution_adapter(self, engine):
        from .layered_execution import DSV41LayeredExecutionAdapter

        return DSV41LayeredExecutionAdapter(engine)

    def prefill_history_bytes(self, max_len: int) -> int:
        """The largest index-scoring workspace any layer's prefill chunk reaches with a history
        up to ``max_len`` (layers run one at a time)."""
        return max(layer.attn.indexer.prefill_history_bytes(max_len, layer.attn.ratio)
                   for layer in self._transformer.layers if layer.attn.indexer is not None)

    @property
    def layer_group_retained_bytes(self) -> tuple[int, int]:
        """Bytes per token kept between layer groups: from the first group on (the residual
        streams in bf16, the fp32 read-in mix, int64 Engram rows, int32 window picks), and once
        their sources ran (the int32 index picks and candidate blocks)."""
        a = self._args
        rows = len(a.engram_layer_ids) * (a.engram_max_ngram_size - 1) * a.engram_n_heads
        first = a.hc_mult * a.dim * 2 + a.hc_mult * 4 + rows * 8 + a.window_size * 4
        later = (a.window_size + a.index_topk) * 4 + a.candidate_topk_blocks * 4
        return first, later

    @property
    def layer_group_num_layers(self) -> int:
        return len(self._transformer.layers)

    @staticmethod
    def layer_group_state_layer(state: DSV41LayerGroupState) -> int:
        return state.next_layer

    def begin_layer_group_prefill(self, input_ids: torch.Tensor) -> DSV41LayerGroupState:
        self._ensure_bound()
        batch = get_global_ctx().batch
        t, ids = self._transformer, input_ids.long()
        if batch.uses_extend_path:
            slots, shared, rows = t.prefill_inputs(ids, batch.attn_metadata.segments)
            return DSV41LayerGroupState(*t.begin(ids.view(1, -1)), 0, "ragged", shared, rows, slots=slots)
        B = batch.padded_size
        ids, pos = ids.view(-1)[:B], batch.positions.long().view(-1)[:B]
        cap = int(pos.max().item())
        _, shared = t.decode_attend(pos, cap)
        rows = t.decode_engram_rows(ids, get_global_ctx().attn_backend.token_history(pos))
        return DSV41LayerGroupState(*t.begin(ids.view(B, 1)), 0, "decode", shared, rows,
                                    stage_cap=cap)

    def advance_layer_group_prefill(self, state: DSV41LayerGroupState, end_layer: int) -> DSV41LayerGroupState:
        if not state.next_layer < end_layer <= self.layer_group_num_layers:
            raise ValueError(f"invalid layer-group range [{state.next_layer}, {end_layer}) for "
                             f"{self.layer_group_num_layers} layers")
        batch = get_global_ctx().batch
        t = self._transformer
        if state.layout == "ragged":
            attend = t.prefill_attend(batch.attn_metadata.segments, state.slots,
                                      batch.positions.long(), state.shared)
        else:
            attend, _ = t.decode_attend(batch.positions.long().view(-1)[:batch.padded_size],
                                        state.stage_cap, state.shared)
        state.hidden, state.pre_mix = t.advance(state.hidden, state.pre_mix, state.next_layer,
                                                end_layer, state.engram_rows, attend)
        state.next_layer = end_layer
        return state

    def finish_layer_group_prefill(self, state: DSV41LayerGroupState, output_indices=None) -> torch.Tensor:
        if state.next_layer != self.layer_group_num_layers:
            raise ValueError("cannot finish layer-group prefill before every decoder layer ran")
        h = self._transformer.finish(state.hidden, state.pre_mix)
        if output_indices is None and state.layout == "ragged":
            batch = get_global_ctx().batch
            output_indices = batch.attn_metadata.get_last_indices(batch.size).long()
        return self._transformer.logits(h if output_indices is None else h[output_indices])

    def load_host_tables(self, engine_config, token_capacity: int) -> None:
        """Attach the Engram tables (pinned checkpoint banks, the checkpoint files read per
        lookup with ``--host-table-backend disk``, or zeros for dummy weights) and the n-gram
        hashing, which follows the tokenizer. ``token_capacity`` bounds the tokens of one
        forward."""
        from bigrabbit.layers.host_table import PinnedUVATable, ZeroTable
        from bigrabbit.utils.hf import load_tokenizer

        from .engram import EngramHash
        from .weight import load_engram_tables

        args = self._args
        t = self._transformer
        device = t.embed.weight.device
        t.engram_hash = EngramHash(args, load_tokenizer(engine_config.model_path), device)
        engrams = [(layer_id, layer.engram) for layer_id, layer in enumerate(t.layers)
                   if layer.engram is not None]
        if engine_config.use_dummy_weight:
            for _, engram in engrams:
                engram.table = ZeroTable(args.engram_head_dim)
            self._host_tables = dict(effective_backend=None, fallback_reason="dummy weights carry no table")
            return
        if engine_config.host_table_backend == "disk":
            self._attach_disk_tables(engine_config, engrams, device, token_capacity)
            return
        self._engram_tables = load_engram_tables(engine_config.model_path, args)  # owns the banks
        for (_, engram), table in zip(engrams, self._engram_tables):
            engram.table = PinnedUVATable(table.weight.tensor, table.scale.tensor, device)
        self._host_tables = dict(effective_backend="pinned", fallback_reason=None,
                                 resident_value_bytes=sum(table.weight.nbytes
                                                          for table in self._engram_tables))

    def _attach_disk_tables(self, engine_config, engrams, device, token_capacity: int) -> None:
        from bigrabbit.kernel.row_store import (
            RowStore,
            io_uring_requested,
            reader_fallback,
            resolve_sync,
        )
        from bigrabbit.layers.disk_table import DiskRowTable

        from .weight import engram_disk_tables

        args = self._args
        sources = engram_disk_tables(engine_config.model_path, args)
        self._engram_tables = sources  # own the scale banks the tables index
        io_uring = io_uring_requested()
        sync, sync_fallback = resolve_sync(device)
        heads = (args.engram_max_ngram_size - 1) * args.engram_n_heads
        tables = []
        for (layer_id, engram), src in zip(engrams, sources):
            store = RowStore([src.path], [0], [src.offset], src.num_rows, src.head_dim,
                             src.head_dim, use_io_uring=io_uring)
            # Every captured decode batch is one forward's tokens or fewer.
            engram.table = DiskRowTable(store, scale=src.scale.tensor, heads=heads, device=device,
                                        eager_token_capacity=token_capacity,
                                        graph_token_capacity=token_capacity, sync=sync)
            tables.append((layer_id, engram.index, engram.table))
        self._disk_tables = tables
        reasons = reader_fallback(tables[0][2].store, io_uring)
        if sync_fallback:
            reasons.append(sync_fallback)
        self._host_tables = dict(effective_backend="disk", fallback_reason="; ".join(reasons) or None,
                                 resident_value_bytes=0)

    def host_table_replay(self, batch):
        """Stage the disk Engram rows one decode launch over captured ``batch`` looks up: every
        physical row, padding included, hashed from the token history staged for the replay
        (the live batch is the context here, so read the captured batch's own metadata)."""
        tables = getattr(self, "_disk_tables", ())
        if not tables:  # pinned or dummy: nothing to stage
            return nullcontext()
        from bigrabbit.layers.disk_table import replay_fill

        B = batch.padded_size
        rows = self._transformer.decode_engram_rows(batch.input_ids.long().view(-1)[:B],
                                                    batch.attn_metadata.token_history[:B])
        return replay_fill([(table, rows[:, index]) for _, index, table in tables])

    def close_host_tables(self) -> None:
        for _, _, table in getattr(self, "_disk_tables", ()):
            table.close()

    def host_table_status(self) -> dict:
        tables = [dict(consumer_layer=layer_id, **table.status())
                  for layer_id, _, table in getattr(self, "_disk_tables", ())]
        return {**self._host_tables, "tables": tables}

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
                raise RuntimeError(f"Missing weight for DeepSeek-V4.1 parameter: {key}")
            casted[name] = state_dict.pop(key).to(p.dtype)
        if state_dict and not _internal:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")
        self._transformer.load_state_dict(casted, assign=True, strict=False)

    def forward(self) -> torch.Tensor:
        self._ensure_bound()
        batch = get_global_ctx().batch
        ids = batch.input_ids.long()
        md = batch.attn_metadata
        if batch.uses_extend_path:
            return self._transformer.prefill(
                ids, md.segments, batch.positions.long(), md.last_indices.long()
            )
        B = batch.padded_size
        pos = batch.positions.long().view(-1)[:B]
        # a capture serves every replay, so it stages as wide as the snapshot it gathers from
        if torch.cuda.is_current_stream_capturing():
            stage_cap = md.stage_width - 1
        else:
            stage_cap = int(pos.max().item())
        return self._transformer.decode(ids.view(-1)[:B], pos, stage_cap)


__all__ = ["DeepseekV41ForCausalLM", "Transformer"]
