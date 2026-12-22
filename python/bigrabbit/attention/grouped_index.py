"""Compressed-block index addressing shared by the QSA-style sparse backends.

``qsa_sparse`` (Qwen3.8: GQA K/V) and ``glm_mla`` (GLM-5.3: an MLA latent) keep one compressed
index key per ``index_ratio`` tokens beside 64-token pages (``kvcache/qsa_pool.py``), so a group
never straddles a page and ``block_table[req, p] = page_table[req, p * 64] // 64`` names both a
history page and the page of its compressed rows. A row whose group does not close in its forward
writes its request's scratch row ``cmp_scratch_base + table_idx``. The raw index rows of each
request's open group live on its linear-state slot as a ring of ``index_ratio`` rows, so pause,
restore and prefix snapshots carry them with the recurrent state.

Everything here is addressing over ``QSASparseMetadata``: decode staging into static CUDA-graph
buffers, the per-forward write plan, the open-group ring, and the block selection, scored in
bounded row chunks; ``GroupedIndexBackend`` is the backend half both share, with the verify-graph
and MTP-row addressing it hands out. What a group pools, how heads weigh a score and the
attention itself stay with each backend. The geometry comes from the run's pool and page table.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable

import torch
from bigrabbit.core import Batch, get_global_ctx
from bigrabbit.utils import init_logger

from .base import BaseAttnBackend, BaseAttnMetadata

logger = init_logger(__name__)

CPU_PINNED = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
# Block-score transient budget: the fp32 [rows, n_blocks] logits tile is 256 KB per row at
# a 1M-token context, so a long prefill is scored in row chunks.
LOGITS_WORKSPACE_BYTES = 128 << 20
TORCH_TOPK_ENV = "BIGRABBIT_QSA_TORCH_TOPK"


def resolve_block_topk() -> Callable | None:
    """The in-repo Triton block top-k, or None to fall back on torch.topk."""
    if os.getenv(TORCH_TOPK_ENV, "0") == "1":
        logger.info(f"block top-k: torch.topk ({TORCH_TOPK_ENV}=1)")
        return None
    from bigrabbit.kernel.triton.qsa import qsa_block_topk

    return qsa_block_topk


@dataclass
class QSASparseMetadata(BaseAttnMetadata):
    # fmt: off
    is_decode:        bool
    last_indices:     torch.Tensor  # gpu
    qo_indptr_cpu:    torch.Tensor  # cpu pinned int32 [bs+1]
    kv_len_cpu:       torch.Tensor  # cpu pinned int32 [bs]
    # Ragged per-token / per-request addressing. Decode defers these to the static graph
    # buffers (prepare_for_replay) or to a lazy eager snapshot at the first grouped layer.
    token_to_req:     torch.Tensor | None = None  # [T] int32
    cu_seqlens:       torch.Tensor | None = None  # [bs+1] int32
    seq_lens:         torch.Tensor | None = None  # [bs] int32, device_len
    table_idx:        torch.Tensor | None = None  # [bs] int32, page-table row (scratch sink)
    block_table:      torch.Tensor | None = None  # [bs, W//page_size] int32, physical page ids
    score_columns:    int | None = None  # upper bound on complete visible groups for eager prefill
    # Per-forward scatter plans, built once by the first grouped layer and reused by the rest.
    state_slots:      torch.Tensor | None = None  # [bs] int32, linear-state slot (open group)
    cmp_rows:         torch.Tensor | None = None  # [T] int32, compressed slab destination
    ring_rows:        torch.Tensor | None = None  # [T] int32, flat open-group row or -1
    positions:        torch.Tensor | None = None  # [T] int32, logical query positions
    verify_records:   tuple | None = None         # speculative verify: per-row open-group records
    snapshots:        tuple | None = None         # (rows, slots): the open group after a row
    shift:            int = 0  # storage slot - logical position of the rows' history (MTP: 1)
    reuse_selection:  bool = False  # later steps in the same draft round use the first step's KV
    # fmt: on

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


def block_base_view() -> torch.Tensor:
    """Every-``page_size``-th column of the page table: a strided VIEW, so gathering rows
    through it materializes only [bs, W/page_size]."""
    ctx = get_global_ctx()
    return ctx.page_table[:, :: ctx.page_size]


def block_table(table_idx: torch.Tensor) -> torch.Tensor:
    page_size = get_global_ctx().page_size
    return (block_base_view().index_select(0, table_idx) // page_size).to(torch.int32)


def stage_decode(graph: dict[str, torch.Tensor], md: QSASparseMetadata, bs: int,
                 table_idx: torch.Tensor, batch: Batch | None) -> None:
    """Copy this step's addressing and index-write plan into the static graph buffers
    (restaged per replay). Without a batch (capture) the plan writes the request scratch
    rows and no open-group row."""
    ctx = get_global_ctx()
    pool = ctx.kv_cache
    ratio = pool.index_ratio
    graph["block_table"][:bs].copy_(block_base_view().index_select(0, table_idx) // ctx.page_size)
    graph["kvlen"][:bs].copy_(md.kv_len_cpu.to(pool.device, non_blocking=True))
    graph["table_idx"][:bs].copy_(table_idx)
    scratch_rows = pool.cmp_scratch_base + table_idx
    if batch is None:
        graph["cmp_rows"][:bs].copy_(scratch_rows)
        graph["ring_rows"][:bs].fill_(-1)
    else:
        # One row per request: its group closes on out_loc % ratio == ratio - 1 (see
        # plan_writes), and that row is always one of the last ratio rows kept.
        out_loc = batch.out_loc.to(torch.int64)
        closing = out_loc % ratio == ratio - 1
        graph["cmp_rows"][:bs].copy_(torch.where(closing, out_loc // ratio, scratch_rows))
        graph["ring_rows"][:bs].copy_(
            batch.linear_table_idx.to(torch.int64) * ratio + batch.positions % ratio
        )
        graph["state_slots"][:bs].copy_(batch.linear_table_idx)
        graph["positions"][:bs].copy_(batch.positions)
    md.block_table = graph["block_table"][:bs]
    md.seq_lens = graph["kvlen"][:bs]
    md.table_idx = graph["table_idx"][:bs]
    md.token_to_req = graph["token_to_req"][:bs]
    md.cu_seqlens = graph["cu_seqlens"][: bs + 1]
    md.cmp_rows = graph["cmp_rows"][:bs]
    md.ring_rows = graph["ring_rows"][:bs]
    md.state_slots = graph["state_slots"][:bs]
    md.positions = graph["positions"][:bs]


def snapshot_decode(md: QSASparseMetadata, batch: Batch) -> None:
    """Eager decode: this step's rows, once per forward (the live page-table row may
    mutate for the next batch while this one runs)."""
    device = get_global_ctx().kv_cache.device
    bs = batch.padded_size
    table_idx = torch.tensor([r.table_idx for r in batch.padded_reqs], **CPU_PINNED)
    md.table_idx = table_idx.to(device, non_blocking=True)
    md.block_table = block_table(md.table_idx.to(torch.int64))
    md.seq_lens = md.kv_len_cpu.to(device, non_blocking=True)
    md.token_to_req = torch.arange(bs, dtype=torch.int32, device=device)
    md.cu_seqlens = torch.arange(bs + 1, dtype=torch.int32, device=device)


def begin_layer(batch: Batch, ring: torch.Tensor) -> QSASparseMetadata:
    """This forward's metadata, which its first grouped layer completes. An extend first keeps
    the layer's open group ``ring`` in its start captures, before the layer writes its rows."""
    md = batch.attn_metadata
    assert isinstance(md, QSASparseMetadata)
    if md.block_table is None:
        snapshot_decode(md, batch)
    if md.cmp_rows is None:
        # Eager metadata is per batch, so its first grouped layer plans for every later one.
        # Graph-bound decode never plans here: each range graph may replay alone, so its
        # plan lives in static buffers restaged before every replay (stage_decode).
        plan_index_writes(md, batch)
    if batch.fla_metadata.prefill is not None:
        batch.fla_metadata.prefill.keep_start(ring)
    return md


def plan_index_writes(md: QSASparseMetadata, batch: Batch) -> None:
    """The open group of each request rides its linear-state slot from the batch's linear
    metadata (decode rows first, then prefill rows)."""
    fla = batch.fla_metadata
    md.verify_records = batch.verify_records
    slots = fla.decode.cache_indices if fla.prefill is None else (
        fla.prefill.cache_indices if fla.decode is None
        else torch.cat([fla.decode.cache_indices, fla.prefill.cache_indices])
    )
    plan_writes(md, batch.out_loc, batch.positions, slots)


def plan_writes(md: QSASparseMetadata, out_loc: torch.Tensor, positions: torch.Tensor,
                slots: torch.Tensor) -> None:
    """Per-row slab row and open-group row (layer-invariant). Pure device arithmetic: no host
    sync, graph-capturable. A row closes its group at the group's last logical position;
    the group's compressed key goes to the slab row of that row's storage slot."""
    pool = get_global_ctx().kv_cache
    ratio = pool.index_ratio
    md.state_slots = slots
    md.positions = positions
    out_loc = out_loc.to(torch.int64)
    positions = positions.to(torch.int64)
    rows = torch.arange(out_loc.numel(), device=pool.device)
    req = md.token_to_req.to(torch.int64)
    closing = positions % ratio == ratio - 1
    active = rows < md.cu_seqlens[-1]
    scratch_rows = pool.cmp_scratch_base + md.table_idx.to(torch.int64).index_select(0, req)
    md.cmp_rows = torch.where(active, torch.where(closing, out_loc // ratio, scratch_rows), -1).to(torch.int32)
    # Only a request's last index_ratio rows survive to the next forward; the rest are
    # masked off instead of stored.
    ends = md.cu_seqlens.to(torch.int64).index_select(0, req + 1)
    keep = active & (rows >= ends - ratio)
    ring_row = slots.to(torch.int64).index_select(0, req) * ratio + positions % ratio
    md.ring_rows = torch.where(keep, ring_row, torch.full_like(ring_row, -1)).to(torch.int32)


def mtp_rows(batch: Batch, slots: torch.Tensor) -> tuple[torch.Tensor, QSASparseMetadata]:
    """The MTP rows one position behind the target's: their positions and write plan."""
    target = batch.attn_metadata
    positions = (batch.positions - 1).clamp_min(0)
    md = QSASparseMetadata(
        is_decode=False, last_indices=None, qo_indptr_cpu=None, kv_len_cpu=None,
        shift=1, token_to_req=target.token_to_req, cu_seqlens=target.cu_seqlens,
        table_idx=target.table_idx)
    plan_writes(md, batch.out_loc, positions, slots)
    return positions, md

def store_open_groups(raw: torch.Tensor, ring: torch.Tensor, md: QSASparseMetadata,
                      state: str, layer_id: int) -> None:
    """After the compression read the ring: keep each request's open group of ``raw`` index
    rows -- after every row of a speculative verify (records of slot state ``state``), else
    after the snapshot rows and live."""
    from bigrabbit.kernel.triton.qsa import qsa_store_rows, qsa_verify_rings

    if md.verify_records is not None:
        pool = get_global_ctx().linear_state_pool
        qsa_verify_rings(raw, ring, md.token_to_req, md.cu_seqlens, md.positions, md.state_slots,
                         md.verify_records, pool.verify_state(state, layer_id))
        return
    if md.snapshots is not None:
        snapshot_rows, slots = md.snapshots
        ring.index_copy_(0, slots, rings(raw, ring, md, snapshot_rows))
    # After the compression read: the ring rows this forward overwrites are exactly the
    # ones a straddling group just consumed.
    qsa_store_rows(ring, md.ring_rows, raw)


def rings(raw: torch.Tensor, ring: torch.Tensor, md: QSASparseMetadata,
          rows: torch.Tensor) -> torch.Tensor:
    """The open group's raw rows once each of ``rows`` is stored: the untouched live ring
    updated with the request's rows of this forward up to it (``qsa_verify_rings`` does the
    same for every row of a verify)."""
    ratio = get_global_ctx().kv_cache.index_ratio
    req = md.token_to_req.long()[rows]
    first = md.cu_seqlens.long()[req]
    positions = md.positions.long()
    out = ring.index_select(0, md.state_slots.long()[req])
    n = torch.arange(rows.numel(), device=raw.device)
    for back in range(ratio):
        src = (rows - back).clamp_min(0)
        column = positions[src] % ratio
        out[n, column] = torch.where((rows - back >= first).unsqueeze(1), raw[src], out[n, column])
    return out


def select(q: torch.Tensor, cmp_pages: torch.Tensor, md: QSASparseMetadata,
           graph: dict[str, torch.Tensor], kernel: Callable | None, token_topk: int,
           head_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Score every complete visible block with ``q`` (``qsa_mqa_paged``, heads weighted by
    ``head_weights``), take the top ``token_topk // ratio`` and expand them to the stored
    tokens plus the open group's causal tail: ``[rows, token_topk + ratio - 1]`` int32 token
    slots, -1 padded. ``cmp_pages`` is one layer's slab as ``[pages, page_size // ratio, 1,
    dim]``."""
    from bigrabbit.kernel.triton.qsa import expand_qsa_block_indices, qsa_mqa_paged

    ctx = get_global_ctx()
    ratio = ctx.kv_cache.index_ratio
    rows = q.shape[0]
    positions = md.positions
    k = token_topk // ratio
    columns = md.block_table.shape[1] * (ctx.page_size // ratio)
    # The exact selector breaks ties by column. Keep torch.topk's original width.
    prefill = md.score_columns is not None and kernel is not None
    if prefill:
        columns = min(columns, max(k, md.score_columns))
    width = topk_scratch_width(kernel, columns, k)
    rows_per_chunk = max(1, LOGITS_WORKSPACE_BYTES // (columns * 4))
    if prefill:
        # Startup probes prompts without history. Fit both scores and split top-k
        # candidates in that footprint or the existing decode buffers.
        cold = min(LOGITS_WORKSPACE_BYTES // 4, rows * max(k, rows // ratio)) // (columns + width)
        reuse = graph["logits"].numel() // columns if "logits" in graph else 0
        if width:
            reuse = min(reuse, graph["topk_scratch"].numel() // width) if "topk_scratch" in graph else 0
        rows_per_chunk = min(rows_per_chunk, max(1, cold, reuse))
    indices = scratch(graph, "indices", rows, token_topk + ratio - 1, dtype=torch.int32)
    capacity = min(rows, rows_per_chunk)
    scores = scratch(graph, "logits", capacity, columns, dtype=torch.float32)
    counts = scratch(graph, "visible", capacity, dtype=torch.int32)
    selected = scratch(graph, "blocks", capacity, k, dtype=torch.int32)
    workspace = scratch(graph, "topk_scratch", capacity, width, dtype=torch.int32) if width else None
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        chunk = slice(start, end)
        logits, visible, blocks = scores[:end - start], counts[:end - start], selected[:end - start]
        qsa_mqa_paged(
            q[chunk], cmp_pages, md.block_table, md.token_to_req[chunk],
            positions[chunk], md.seq_lens, ratio, logits, visible,
            block_shift=md.shift,
            head_weights=None if head_weights is None else head_weights[chunk],
            cu_seqlens=md.cu_seqlens, row_offset=start,
        )
        top_blocks(kernel, logits, visible, blocks, workspace)
        expand_qsa_block_indices(
            blocks, positions[chunk], md.seq_lens, md.token_to_req[chunk],
            ratio, token_topk, indices[chunk], shift=md.shift,
        )
    return indices


def top_blocks(kernel: Callable | None, logits: torch.Tensor, visible: torch.Tensor,
               blocks: torch.Tensor, workspace: torch.Tensor | None) -> None:
    """Top ``blocks.shape[1]`` complete blocks per row, row-relative, -1 padded."""
    block_topk = blocks.shape[1]
    if kernel is not None:
        kernel(logits, visible, blocks, workspace)
        return
    # The score kernel only writes columns below visible_blocks; mask the rest so a stale
    # row cannot win a slot. Real block scores are relu sums, never -inf.
    columns = logits.shape[1]
    column = torch.arange(columns, dtype=torch.int32, device=logits.device)
    logits.masked_fill_(column.unsqueeze(0) >= visible.unsqueeze(1), -float("inf"))
    width = min(block_topk, columns)
    values, chosen = torch.topk(logits, width, dim=-1)
    blocks[:, :width] = torch.where(values > -float("inf"), chosen.to(torch.int32), -1)
    if width < block_topk:
        blocks[:, width:] = -1


def topk_scratch_width(kernel: Callable | None, columns: int, block_topk: int) -> int:
    if kernel is None:
        return 0
    from bigrabbit.kernel.triton.qsa import qsa_block_topk_scratch_width

    return qsa_block_topk_scratch_width(columns, block_topk)


def scratch(graph: dict[str, torch.Tensor], name: str, rows: int, *shape: int,
            dtype: torch.dtype) -> torch.Tensor:
    """A per-forward transient: the static decode buffer when it is wide enough (so a
    captured graph keeps one address), otherwise a fresh allocation."""
    buffer = graph.get(name)
    if buffer is not None and (size := rows * math.prod(shape)) <= buffer.numel():
        return buffer.view(-1)[:size].view(rows, *shape)
    return torch.empty((rows, *shape), dtype=dtype, device=get_global_ctx().kv_cache.device)


def graph_buffers(max_bs: int, token_topk: int, kernel: Callable | None) -> dict[str, torch.Tensor]:
    """The static decode buffers of the addressing, the write plan and the selection."""
    ctx = get_global_ctx()
    ratio, device = ctx.kv_cache.index_ratio, ctx.kv_cache.device
    pages = -(-ctx.page_table.shape[1] // ctx.page_size)
    columns = pages * (ctx.page_size // ratio)
    chunk = max(1, min(max_bs, LOGITS_WORKSPACE_BYTES // max(columns * 4, 1)))
    workspace = topk_scratch_width(kernel, columns, token_topk // ratio)

    def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=device)

    graph = {
        "block_table": torch.zeros((max_bs, pages), dtype=torch.int32, device=device),
        "kvlen": torch.zeros(max_bs, dtype=torch.int32, device=device),
        "table_idx": torch.zeros(max_bs, dtype=torch.int32, device=device),
        "token_to_req": torch.arange(max_bs, dtype=torch.int32, device=device),
        "cu_seqlens": torch.arange(max_bs + 1, dtype=torch.int32, device=device),
        "cmp_rows": empty(max_bs, dtype=torch.int32),
        "ring_rows": empty(max_bs, dtype=torch.int32),
        "state_slots": torch.zeros(max_bs, dtype=torch.int32, device=device),
        "positions": torch.zeros(max_bs, dtype=torch.int32, device=device),
        "logits": empty(chunk, columns, dtype=torch.float32),
        "visible": empty(max_bs, dtype=torch.int32),
        "blocks": empty(max_bs, token_topk // ratio, dtype=torch.int32),
        "indices": empty(max_bs, token_topk + ratio - 1, dtype=torch.int32),
    }
    if workspace:
        graph["topk_scratch"] = empty(chunk, workspace, dtype=torch.int32)
    return graph


class GroupedIndexBackend(BaseAttnBackend):
    """What ``qsa_sparse`` and ``glm_mla`` share as backends: per-forward metadata, decode
    staging into the static buffers ``_graph``, the host plan of MTP rows, and the verify and
    MTP addressing objects below. A subclass sets ``kvcache``, ``device``, ``page_size``,
    ``ratio``, ``select_width`` and ``_graph``, and serves ``write_history``, ``select`` and
    ``attend``."""

    def attend_selected(self, q, indices, md, layer_id, batch, **options):
        observer = get_global_ctx().observer
        if (observer is None or layer_id not in observer.attention_layers
                or batch.draft_experts is not None):
            return self.attend(q, indices, md, layer_id, **options)
        # Only the last prompt row predicts a generated token. Verify windows
        # need every row until the scheduler determines the retained length.
        terminal = batch.has_prefill and not batch.is_speculative_verify
        starts = indices[:, ::4]
        slots = None
        if terminal:
            ends = md.get_last_indices(batch.size).long()
            starts = starts.index_select(0, ends)
            slots = indices.new_full((q.shape[0],), -1)
            slots[ends] = torch.arange(len(ends), device=q.device, dtype=slots.dtype)
        mass = torch.empty_like(starts, dtype=torch.float32, memory_format=torch.contiguous_format)
        out = self.attend(q, indices, md, layer_id, group_mass=mass, row_slots=slots, **options)
        observer.attention(batch, layer_id, starts, mass, terminal)
        return out

    def prepare_metadata(self, batch: Batch, *, capture_table: torch.Tensor | None = None) -> None:
        """``batch.attn_metadata`` for one forward. Decode addressing is DEFERRED: a
        graph-bound step stages it into the static buffers (``prepare_for_replay``), an eager
        step snapshots it at its first grouped layer (``begin_layer``)."""
        device = self.device
        reqs = batch.padded_reqs
        seqlens_q = [r.extend_len for r in reqs]
        is_decode = batch.is_decode_only
        qo_indptr = torch.tensor([0] + seqlens_q, **CPU_PINNED).cumsum_(0).to(torch.int32)
        kv_len = torch.tensor([r.device_len for r in reqs], **CPU_PINNED)
        last = (qo_indptr[1:].to(torch.int32) - 1).to(device, non_blocking=True)
        md = QSASparseMetadata(
            is_decode=is_decode, last_indices=last, qo_indptr_cpu=qo_indptr, kv_len_cpu=kv_len
        )
        batch.attn_metadata = md
        if capture_table is not None or not is_decode or batch.query_indptr_device is not None:
            table_idx = torch.tensor([r.table_idx for r in reqs], **CPU_PINNED)
            if batch.query_indptr_device is not None:
                md.cu_seqlens = batch.query_indptr_device
                md.token_to_req = batch.query_requests_device.int()
                md.seq_lens = batch.query_starts_device + batch.query_lengths_device
            else:
                md.cu_seqlens = qo_indptr.to(device, non_blocking=True)
                md.token_to_req = torch.repeat_interleave(
                    torch.arange(len(reqs), dtype=torch.int32, device=device),
                    md.cu_seqlens[1:] - md.cu_seqlens[:-1], output_size=sum(seqlens_q))
                md.seq_lens = kv_len.to(device, non_blocking=True)
                if not is_decode and capture_table is None:
                    # Include cached history and every decode row riding this batch.
                    visible = max(r.device_len for r in reqs) // self.ratio
                    md.score_columns = 1 << (max(1, visible) - 1).bit_length()
            md.table_idx = table_idx.to(device, non_blocking=True)
            if capture_table is None:
                md.block_table = block_table(md.table_idx.to(torch.int64))
            else:
                # Capture row numbers are synthetic. No live request owns those rows.
                md.block_table = (capture_table[:, :1] // self.page_size).expand(-1, block_base_view().shape[1])

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        bs = batch.size
        dummy = torch.full((bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64,
                           device=self.device)
        stage_decode(self._graph, batch.attn_metadata, bs, dummy, None)

    def prepare_for_replay(self, batch: Batch) -> None:
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        assert batch.active_table_idx is not None, "decode batch is missing its page-table rows"
        stage_decode(self._graph, md, batch.padded_size, batch.active_table_idx.to(torch.int64),
                     batch)

    def reset_capture(self) -> None:
        super().reset_capture()
        self._graph = {}

    def resolve_rows(self, out_flat: torch.Tensor, pending: torch.Tensor, out_loc: torch.Tensor,
                     cmp_rows: torch.Tensor) -> None:
        """Storage slots from the page table, and the closing rows' slab rows."""
        torch.index_select(get_global_ctx().page_table.view(-1), 0, out_flat, out=out_loc)
        torch.where(pending == -1, out_loc // self.ratio, pending, out=cmp_rows)

    def create_speculative_graphs(self, max_seq_len: int, max_batch_size: int):
        return QSASpeculativeGraphs(self)

    def rotary_positions(self, md: QSASparseMetadata, logical: torch.Tensor) -> torch.Tensor:
        coordinates = self.kvcache.rope_positions
        if coordinates is None:
            return logical
        from bigrabbit.kernel.triton.qsa.compress import lookup_rotary_positions

        return lookup_rotary_positions(logical, md, get_global_ctx().page_table, coordinates, self.page_size)

    def create_mtp_history(self, layer_id: int, rows: int, reqs: int, shift: int) -> QSAMTPHistory:
        return QSAMTPHistory(self, layer_id, rows, reqs, shift)

    def mtp_decode_writer(self, layer_id: int, batch: Batch):
        """The MTP row before each target decode input, stored at that input's KV slot."""
        target = batch.attn_metadata
        # A decode riding all prefill groups has not initialized its own view.
        if target.token_to_req is None:
            snapshot_decode(target, batch)
        positions, md = mtp_rows(batch, batch.linear_table_idx)
        padding = batch.positions < 1
        md.cmp_rows.masked_fill_(padding, -1)
        md.ring_rows.masked_fill_(padding, -1)
        return self.rotary_positions(md, positions), lambda k, v, index: self.write_history(
            k, v, index, layer_id, batch.out_loc, md)

    def mtp_verify_writer(self, layer_id: int, batch: Batch, retained: torch.Tensor, slots, dummy_location):
        """Write only the retained prefix's compressed keys and open-group state."""
        positions, md = mtp_rows(batch, slots)
        reqs = md.token_to_req.long()
        row = torch.arange(batch.positions.numel(), device=positions.device)
        first = md.cu_seqlens.long()[reqs]
        end = first + retained[reqs]
        active = (row < end) & (batch.positions >= 1)
        md.cmp_rows.masked_fill_(~active, -1)
        md.ring_rows = torch.where(active & (row >= end - self.ratio),
                                  slots.long()[reqs] * self.ratio + positions % self.ratio, -1).int()
        out_loc = torch.where(active, batch.out_loc, dummy_location)
        return self.rotary_positions(md, positions), lambda k, v, index: self.write_history(
            k, v, index, layer_id, out_loc, md)

    def create_mtp_draft(self, layer_id: int, rows: int, shift: int) -> QSAMTPDraft:
        return QSAMTPDraft(self, layer_id, rows, shift)


class QSASpeculativeGraphs:
    """Verify graphs: the rows' request map, lengths, page rows and write plan sit in static
    buffers restaged before each replay (a layer-range graph may replay alone, as for decode).
    A capture reads and writes only the dummy page; padding rows join the last request and
    write the scratch rows."""

    _NAMES = ("token_to_req", "cu_seqlens", "seq_lens", "table_idx", "block_table")

    def __init__(self, backend: GroupedIndexBackend) -> None:
        self.backend = backend
        self.static: dict[str, torch.Tensor] | None = None

    def _stage(self, md: QSASparseMetadata, batch: Batch) -> None:
        if self.static is None:  # the first capture is the largest
            width = -(-get_global_ctx().page_table.shape[1] // self.backend.page_size)
            self.static = {name: torch.zeros_like(getattr(md, name)) for name in self._NAMES}
            self.static["block_table"] = md.block_table.new_zeros(md.block_table.shape[0], width)
            self.static["cmp_rows"], self.static["ring_rows"] = (
                torch.zeros_like(md.token_to_req) for _ in range(2))
        bs, rows = md.seq_lens.numel(), md.token_to_req.numel()
        static = self.static
        static["token_to_req"][rows:].fill_(bs - 1)
        static["cmp_rows"][rows:].fill_(self.backend.kvcache.cmp_scratch_base)
        static["ring_rows"][rows:].fill_(-1)
        for name in self._NAMES:
            source = getattr(md, name)
            target = static[name][tuple(slice(0, n) for n in source.shape)]
            target.copy_(source)
            setattr(md, name, target)
        plan_index_writes(md, batch)
        for name in ("cmp_rows", "ring_rows"):
            target = static[name][:rows]
            target.copy_(getattr(md, name))
            setattr(md, name, target)

    def prepare_capture(self, batch: Batch, table: torch.Tensor) -> None:
        self.backend.prepare_metadata(batch, capture_table=table)
        self._stage(batch.attn_metadata, batch)

    def prepare_replay(self, batch: Batch) -> None:
        if batch.attn_metadata.seq_lens is None:
            snapshot_decode(batch.attn_metadata, batch)
        self._stage(batch.attn_metadata, batch)


class QSAMTPHistory:
    """Addressing of a native MTP layer's history rows (``speculative/mtp.py``): row ``t`` of
    a request sits at logical position ``t``, its stored row ``shift`` slots ahead. The caller
    uploads ``plan`` into int32 regions of the sizes ``regions`` names, in its one copy, and
    hands their device views back as ``view(name, n)``. Storage slots and slab rows resolve on
    the device into buffers held here, so a captured write keeps their addresses."""

    def __init__(self, backend: GroupedIndexBackend, layer_id: int, rows: int, reqs: int,
                 shift: int) -> None:
        self.backend, self.layer_id, self.shift = backend, layer_id, shift
        self.regions = dict(token_to_req=rows, positions=rows, out_flat=rows, cmp_rows=rows,
                            ring_rows=rows, cu_seqlens=reqs + 1, table_idx=reqs, state_slots=reqs,
                            firsts=reqs, seq_lens=reqs)
        self.out_loc, self.cmp_rows = (
            torch.empty(rows, dtype=torch.int32, device=backend.device) for _ in range(2))

    def plan(self, table_idx: list[int], slots: list[int], firsts: list[int],
             ends: list[int]) -> dict[str, list[int]]:
        """Upload only per-request spans; the device expands their row metadata."""
        cu = [0]
        for first, end in zip(firsts, ends, strict=True):
            cu.append(cu[-1] + end - first)
        return dict(cu_seqlens=cu, table_idx=table_idx, state_slots=slots, firsts=firsts,
                    seq_lens=ends)

    def _resolve(self, view: Callable[..., torch.Tensor], rows: int) -> None:
        import triton
        from bigrabbit.kernel.triton.speculative_metadata import history_layout_kernel

        history_layout_kernel[(view("table_idx").numel(), triton.cdiv(rows, 128))](
            view("cu_seqlens"), view("table_idx"), view("state_slots"), view("firsts"),
            view("token_to_req"), view("positions"),
            view("out_flat"), view("cmp_rows"),
            view("ring_rows") if "ring_rows" in self.regions else self.layout_ring,
            get_global_ctx().page_table.shape[1], self.backend.ratio,
            self.backend.kvcache.cmp_scratch_base, self.shift, 128)
        self.backend.resolve_rows(view("out_flat", rows), view("cmp_rows", rows),
                                  self.out_loc[:rows], self.cmp_rows[:rows])

    def writer(self, view: Callable[..., torch.Tensor], rows: int,
               snapshots: tuple | None = None) -> tuple[torch.Tensor, Callable[..., None]]:
        """The first ``rows`` uploaded rows' logical positions and their ``write(k, v,
        index)``; ``snapshots`` (rows, slots) also keeps the open group after each such row."""
        self._resolve(view, rows)
        md = QSASparseMetadata(
            is_decode=False, last_indices=None, qo_indptr_cpu=None, kv_len_cpu=None,
            shift=self.shift, token_to_req=view("token_to_req", rows),
            cu_seqlens=view("cu_seqlens"), table_idx=view("table_idx"),
            state_slots=view("state_slots"), cmp_rows=self.cmp_rows[:rows],
            ring_rows=view("ring_rows", rows), positions=view("positions", rows),
            snapshots=snapshots)
        backend, layer, out_loc = self.backend, self.layer_id, self.out_loc[:rows]
        return backend.rotary_positions(md, md.positions), lambda k, v, index: backend.write_history(k, v, index, layer, out_loc, md)


class QSAMTPDraft(QSAMTPHistory):
    """Draft-step addressing of one row per request, restaged every round (``stage``). Draft
    rows keep the open group, so they write no open-group row; the first step stores the rows
    and selects their groups, and the later steps attend over that selection."""

    def __init__(self, backend: GroupedIndexBackend, layer_id: int, rows: int, shift: int) -> None:
        super().__init__(backend, layer_id, rows, rows, shift)
        del self.regions["ring_rows"]
        self.regions["seq_lens"] = rows
        device = backend.device
        self.ring_rows = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.layout_ring = torch.empty_like(self.ring_rows)
        self.block_table = torch.zeros((rows, block_base_view().shape[1]),
                                       dtype=torch.int32, device=device)
        self.selected = torch.zeros((rows, backend.select_width), dtype=torch.int32, device=device)
        self.anchor_axes = (torch.zeros((3, rows), dtype=torch.int32, device=device)
                            if backend.kvcache.rope_positions is not None else None)

    def stage(self, view: Callable[..., torch.Tensor], rows: int) -> None:
        """The uploaded rows' storage slots, slab rows and page rows."""
        self._resolve(view, rows)
        self.block_table[:rows].copy_(block_table(view("table_idx", rows)))
        if self.anchor_axes is not None:
            md = self._metadata(view, rows)
            self.anchor_axes[:, :rows].copy_(self.backend.rotary_positions(md, md.positions))

    def rotary_positions(self, view, rows, positions, first):
        if self.anchor_axes is None:
            return positions
        anchor = self.anchor_axes[:, :rows]
        if first:
            return anchor
        # Drafts continue after the last target row, advancing all axes together.
        return (anchor.amax(0) + (positions - view("positions", rows))).expand(3, -1)

    def _metadata(self, view, rows):
        return QSASparseMetadata(
            is_decode=False, last_indices=None, qo_indptr_cpu=None, kv_len_cpu=None,
            shift=self.shift, token_to_req=view("token_to_req", rows),
            cu_seqlens=view("cu_seqlens", rows + 1), seq_lens=view("seq_lens", rows),
            table_idx=view("table_idx", rows), block_table=self.block_table[:rows],
            state_slots=view("state_slots", rows), cmp_rows=self.cmp_rows[:rows],
            ring_rows=self.ring_rows[:rows], positions=view("positions", rows))

    def attend(self, view: Callable[..., torch.Tensor], rows: int,
               first: bool) -> Callable[..., torch.Tensor]:
        """A draft step's ``attend(q, k, v, index)`` over the first ``rows`` staged rows."""
        md = self._metadata(view, rows)
        md.reuse_selection = not first
        backend, layer = self.backend, self.layer_id
        out_loc, selected = self.out_loc[:rows], self.selected[:rows]

        def attend(q, k, v, index):
            if first:
                backend.write_history(k, v, index, layer, out_loc, md)
                selected.copy_(backend.select(index, md, layer))
            return backend.attend(q, selected, md, layer)

        return attend

