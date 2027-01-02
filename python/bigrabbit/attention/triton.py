from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from bigrabbit.core import Batch, get_global_ctx

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata

if TYPE_CHECKING:
    from bigrabbit.models import ModelConfig


def _kv_splits(rows: int, window: int | None) -> int:
    """Pieces a decode row's history is cut into, each a program of its own. One row needs many
    pieces to fill the GPU, many rows fill it with few, and small pieces cost more to merge than
    they save."""
    most = 64 if window is None else min(64, window // 128)
    return max(8, min(most, 128 // rows))


def _scratch_pieces(rows: int) -> int:
    """Room for the pieces of any batch of up to ``rows`` rows."""
    return max(min(64 * rows, 128), 8 * rows)


def int8_prefill_bytes(model, tokens: int, context: int) -> int:
    """The peak of a ``tokens`` long prompt piece in ``_extend_int8``/``_extend_int4`` (both
    restore to the compute dtype): its projections and one layer's restored history.
    PyTorch keeps more, in whole segments."""
    return 8 * model.hidden_size * tokens + 4 * model.num_kv_heads * model.head_dim * context + (108 << 20)


class TritonCaptureData:
    """Only the row number and position change per request on graph replay."""

    def __init__(self, max_bs: int, device: torch.device, heads: int, head_dim: int):
        self.offsets = torch.arange(max_bs + 1, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.table_idx = torch.zeros(max_bs, dtype=torch.int64, device=device)
        shape = (_scratch_pieces(max_bs), heads)
        self.attn_logits = torch.empty((*shape, head_dim), dtype=torch.float32, device=device)
        self.attn_lse = torch.empty(shape, dtype=torch.float32, device=device)


@dataclass
class TritonMetadata(BaseAttnMetadata):
    cu_seqlens_q_gpu: torch.Tensor
    indptr: torch.Tensor
    indices: torch.Tensor
    q_to_req: torch.Tensor
    q_positions: torch.Tensor
    is_decode: bool
    prefix_lens: torch.Tensor
    max_q_len: int
    attn_logits: torch.Tensor | None = None
    attn_lse: torch.Tensor | None = None
    swa_indices: torch.Tensor | None = None
    kv_lens: List[int] | None = None  # indptr on the host, as lengths; int8 prefill splits by them
    # Decode and resident prefill read the live table. Window layers translate
    # its full-pool slots as they read them, including during graph replay.
    direct_page_table: torch.Tensor | None = None
    direct_table_idx: torch.Tensor | None = None
    direct_slot_mapping: torch.Tensor | None = None
    capture_staged: bool = False

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


class TritonAttentionBackend(BaseAttnBackend):
    verify_graphs_by_rows = True

    def __init__(self, config: ModelConfig):
        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device
        self.capture: TritonCaptureData | None = None
        self.capture_bs: List[int] = []
        self.prefill_tile_min_q = 128
        self.num_q_heads = int(getattr(config, "num_qo_heads", 1))
        kv_groups = getattr(config, "kv_cache_group_specs", lambda: ())()
        self.max_head_dim = max(
            (group.head_dim for group in kv_groups),
            default=int(getattr(config, "head_dim", 1)),
        )
        self._empty_indices = torch.empty(0, dtype=torch.int32, device=self.device)

    def _ensure_decode_scratch(
        self,
        metadata: TritonMetadata,
        bs: int,
        num_q_heads: int,
        head_dim: int,
    ) -> None:
        if (
            metadata.attn_logits is not None
            and metadata.attn_lse is not None
            and metadata.attn_logits.shape[0] >= _scratch_pieces(bs)
            and metadata.attn_logits.shape[1] >= num_q_heads
            and metadata.attn_logits.shape[2] >= head_dim
        ):
            return
        scratch_head_dim = max(self.max_head_dim, head_dim)
        metadata.attn_logits = torch.empty(
            (_scratch_pieces(bs), num_q_heads, scratch_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        metadata.attn_lse = torch.empty(
            (_scratch_pieces(bs), num_q_heads),
            dtype=torch.float32,
            device=self.device,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        from bigrabbit.kernel.triton.attention import (
            decode_paged_attention,
            extend_paged_attention,
            paged_attention,
        )

        metadata = batch.attn_metadata
        assert isinstance(metadata, TritonMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)

        k_raw = self.kvcache.k_cache(layer_id)
        v_raw = self.kvcache.v_cache(layer_id)
        kv_heads, store_dim = k_raw.shape[-2], k_raw.shape[-1]
        head_dim = q.shape[-1]
        k_scale, v_scale = self.kvcache.k_scale(layer_id), self.kvcache.v_scale(layer_id)
        quantized = k_scale is not None
        # int4 stores two nibbles per byte: the cache's last dimension is head_dim // 2.
        int4 = quantized and k_raw.dtype == torch.uint8
        assert store_dim * 2 == head_dim if int4 else store_dim == head_dim
        k_cache = k_raw.view(-1, kv_heads, store_dim)
        v_cache = v_raw.view(-1, kv_heads, store_dim)

        spec = attn_spec or AttentionSpec()
        indices = metadata.indices
        if spec.sliding_window is not None and metadata.swa_indices is not None:
            indices = metadata.swa_indices
        direct_slot_mapping = (
            metadata.direct_slot_mapping
            if spec.sliding_window is not None
            else None
        )
        scale = spec.sm_scale if spec.sm_scale is not None else q.shape[-1] ** -0.5
        if quantized:
            k_scale, v_scale = k_scale.flatten(0, 1), v_scale.flatten(0, 1)
        if metadata.is_decode and (quantized or q.dtype in (torch.float16, torch.bfloat16)):
            bs = metadata.indptr.numel() - 1
            self._ensure_decode_scratch(metadata, bs, q.shape[1], q.shape[-1])
            assert metadata.attn_logits is not None
            assert metadata.attn_lse is not None
            splits = _kv_splits(bs, spec.sliding_window)
            attn_logits, attn_lse = (
                scratch[: bs * splits].unflatten(0, (bs, splits)).transpose(1, 2)
                for scratch in (metadata.attn_logits, metadata.attn_lse)
            )
            return decode_paged_attention(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                indptr=metadata.indptr,
                indices=indices,
                q_positions=metadata.q_positions,
                attn_logits=attn_logits,
                attn_lse=attn_lse,
                max_kv_splits=splits,
                sm_scale=scale,
                sliding_window=spec.sliding_window,
                sinks=spec.sinks,
                page_table=metadata.direct_page_table,
                table_idx=metadata.direct_table_idx,
                slot_mapping=direct_slot_mapping,
                k_scale=k_scale,
                v_scale=v_scale,
            )
        if quantized:
            return (self._extend_int4 if int4 else self._extend_int8)(
                q, k.view(-1, kv_heads, head_dim), v.view(-1, kv_heads, head_dim),
                (k_cache, v_cache, k_scale, v_scale), indices, metadata, scale, spec)
        if (
            (not metadata.is_decode)
            and q.dtype in (torch.float16, torch.bfloat16)
            and (q.shape[-1] <= 256 or metadata.max_q_len >= self.prefill_tile_min_q)
        ):
            return extend_paged_attention(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                qo_indptr=metadata.cu_seqlens_q_gpu,
                kv_indptr=metadata.indptr,
                kv_indices=indices,
                prefix_lens=metadata.prefix_lens,
                max_q_len=metadata.max_q_len,
                sm_scale=scale,
                sliding_window=spec.sliding_window,
                sinks=spec.sinks,
                k_extend=k.view(q.shape[0], kv_heads, head_dim),
                v_extend=v.view(q.shape[0], kv_heads, head_dim),
                page_table=metadata.direct_page_table,
                table_idx=metadata.direct_table_idx,
                slot_mapping=direct_slot_mapping,
            )
        return paged_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            indptr=metadata.indptr,
            indices=indices,
            q_to_req=metadata.q_to_req,
            q_positions=metadata.q_positions,
            sm_scale=scale,
            sliding_window=spec.sliding_window,
            sinks=spec.sinks,
            page_table=metadata.direct_page_table,
            table_idx=metadata.direct_table_idx,
            slot_mapping=direct_slot_mapping,
        )

    def _extend_int8(self, q, k, v, cache, indices, metadata, scale, spec) -> torch.Tensor:
        """Prefill over int8 KV: restore to the compute dtype, then attend (``_extend_quantized``)."""
        from bigrabbit.kernel.triton.kv_int8 import restore_kv_int8

        return self._extend_quantized(q, k, v, cache, indices, metadata, scale, spec, restore_kv_int8)

    def _extend_int4(self, q, k, v, cache, indices, metadata, scale, spec) -> torch.Tensor:
        """Prefill over packed int4 KV: the same restore-to-compute-dtype pass as int8,
        unpacking the nibbles on the way (``kernel.triton.kv_int4.restore_kv_int4``)."""
        from bigrabbit.kernel.triton.kv_int4 import restore_kv_int4

        return self._extend_quantized(q, k, v, cache, indices, metadata, scale, spec, restore_kv_int4)

    def _extend_quantized(self, q, k, v, cache, indices, metadata, scale, spec, restore) -> torch.Tensor:
        """Every query head and every block of queries reads the whole history, so it is
        restored to the compute dtype once per layer, in a buffer of one full context
        (``restore`` is ``restore_kv_int8`` or ``restore_kv_int4``). Requests that fit it
        together share a pass. The size never varies, so the startup probe of the prefill
        tile measures what serving takes."""
        from bigrabbit.kernel.triton.attention import extend_paged_attention

        rows = get_global_ctx().page_table.shape[1]
        history = q.new_empty((2, rows, *k.shape[1:]))
        rows_in_order = torch.arange(rows, dtype=torch.int32, device=q.device)
        out = torch.empty_like(q)
        first = start = 0
        while first < len(metadata.kv_lens):
            last, end = first, start
            while last < len(metadata.kv_lens) and end + metadata.kv_lens[last] <= start + rows:
                end += metadata.kv_lens[last]
                last += 1
            indptr = metadata.indptr[first : last + 1] - start
            prefix_lens = metadata.prefix_lens[first:last]
            restore(*cache, indptr, indices[start:end], prefix_lens,
                    max(metadata.kv_lens[first:last]), *history, spec.sliding_window)
            extend_paged_attention(
                q=q,
                k_cache=history[0],
                v_cache=history[1],
                qo_indptr=metadata.cu_seqlens_q_gpu[first : last + 1],
                kv_indptr=indptr,
                kv_indices=rows_in_order,
                prefix_lens=prefix_lens,
                max_q_len=metadata.max_q_len,
                sm_scale=scale,
                sliding_window=spec.sliding_window,
                sinks=spec.sinks,
                out=out,
                k_extend=k,
                v_extend=v,
            )
            first, start = last, end
        return out

    def _layered_direct_metadata(self, batch: Batch) -> TritonMetadata:
        """Build compact resident metadata without flattening KV history."""
        reqs = batch.padded_reqs
        device = self.device
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        num_query_tokens = sum(seqlens_q)
        indptr = torch.tensor(
            [0, *seqlens_k], dtype=torch.int32, device=device
        ).cumsum_(0)
        cu_seqlens_q_gpu = torch.tensor(
            [0, *seqlens_q], dtype=torch.int32, device=device
        ).cumsum_(0)
        q_to_req = torch.repeat_interleave(
            torch.arange(len(reqs), dtype=torch.int32, device=device),
            torch.tensor(seqlens_q, dtype=torch.int64, device=device),
            output_size=num_query_tokens,
        )
        q_positions = getattr(batch, "positions", None)
        if q_positions is None:
            q_positions = torch.zeros(
                num_query_tokens, dtype=torch.int64, device=device
            )
        page_table = get_global_ctx().page_table
        table_idx = torch.tensor(
            [req.table_idx for req in reqs], dtype=torch.int64, device=device
        )
        return TritonMetadata(
            cu_seqlens_q_gpu=cu_seqlens_q_gpu,
            indptr=indptr,
            indices=self._empty_indices,
            q_to_req=q_to_req,
            q_positions=q_positions,
            is_decode=False,
            prefix_lens=torch.tensor(
                cached_lens, dtype=torch.int32, device=device
            ),
            max_q_len=max(seqlens_q),
            direct_page_table=page_table,
            direct_table_idx=table_idx,
            direct_slot_mapping=self._slot_mapping(),
        )

    def _slot_mapping(self) -> torch.Tensor | None:
        return (self.kvcache.full_to_swa_index_mapping
                if getattr(self.kvcache, "swa_paged", False) else None)

    def _decode_metadata(self, positions: torch.Tensor, table_idx: torch.Tensor,
                         capture: TritonCaptureData | None = None, *, query_indptr: torch.Tensor | None = None) -> TritonMetadata:
        # One causal query per row. The kernel derives history length from the position.
        rows = positions.numel()
        offsets = (capture.offsets[:rows + 1] if capture else
                   torch.arange(rows + 1, dtype=torch.int32, device=self.device))
        return TritonMetadata(
            cu_seqlens_q_gpu=offsets if query_indptr is None else query_indptr,
            indptr=offsets,
            indices=self._empty_indices,
            q_to_req=offsets[:-1],
            q_positions=positions,
            is_decode=True,
            prefix_lens=positions,
            max_q_len=1,
            attn_logits=capture.attn_logits if capture else None,
            attn_lse=capture.attn_lse if capture else None,
            direct_page_table=get_global_ctx().page_table,
            direct_table_idx=table_idx,
            direct_slot_mapping=self._slot_mapping(),
            capture_staged=capture is not None,
        )

    def _device_query_metadata(self, batch: Batch) -> TritonMetadata:
        """One decode row per speculative query, placed by its device position: while the previous
        round is in flight the host lengths also count the drafts it may reject. The decode
        kernel splits a long history over many programs; the extend kernel scans it in one."""
        table_idx = torch.tensor(
            [req.table_idx for req in batch.reqs], dtype=torch.int64, pin_memory=True
        ).to(self.device, non_blocking=True)
        return self._decode_metadata(
            batch.positions, table_idx[batch.query_requests_device], query_indptr=batch.query_indptr_device
        )

    def prepare_layered_prefill_metadata(self, batch: Batch) -> None:
        if not batch.has_prefill or batch.has_decode:
            raise ValueError(
                "Triton layered metadata requires a prefill-only batch"
            )
        batch.attn_metadata = self._layered_direct_metadata(batch)

    def compose_layered_metadata(
        self,
        decode: Batch,
        prefill: Batch,
        target: Batch,
    ) -> None:
        """Join prepared resident views while retaining direct page-table addressing."""
        decode_rows = sum(req.extend_len for req in decode.reqs)
        if decode_rows != decode.size:
            raise RuntimeError("layered decode requires one query row per request")
        prefill_metadata = prefill.attn_metadata
        if not isinstance(prefill_metadata, TritonMetadata):
            raise TypeError("layered Triton prefill metadata is missing")
        if prefill_metadata.direct_page_table is None:
            # A non-tiled wave may have entered through the ordinary snapshot path.
            # Convert it once; subsequent groups reuse the compact representation.
            prefill_metadata = self._layered_direct_metadata(prefill)
            prefill.attn_metadata = prefill_metadata

        cached = getattr(prefill, "_layered_triton_composed_metadata", None)
        metadata = (
            cached[1]
            if isinstance(cached, tuple)
            and len(cached) == 2
            and cached[0] == decode_rows
            else None
        )
        if metadata is None:
            cu_seqlens_q_gpu = torch.cat(
                (
                    torch.arange(
                        decode_rows + 1,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    prefill_metadata.cu_seqlens_q_gpu[1:] + decode_rows,
                )
            )
            q_to_req = torch.cat(
                (
                    torch.arange(
                        decode_rows,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    prefill_metadata.q_to_req + decode_rows,
                )
            )
            indptr = torch.empty(
                target.size + 1,
                dtype=torch.int32,
                device=self.device,
            )
            prefix_lens = torch.empty(
                target.size,
                dtype=torch.int32,
                device=self.device,
            )
            prefix_lens[decode_rows:].copy_(prefill_metadata.prefix_lens)
            table_idx = torch.empty(
                target.size,
                dtype=torch.int64,
                device=self.device,
            )
            assert prefill_metadata.direct_table_idx is not None
            table_idx[decode_rows:].copy_(
                prefill_metadata.direct_table_idx
            )
            metadata = TritonMetadata(
                cu_seqlens_q_gpu=cu_seqlens_q_gpu,
                indptr=indptr,
                indices=self._empty_indices,
                q_to_req=q_to_req,
                q_positions=target.positions,
                is_decode=False,
                prefix_lens=prefix_lens,
                max_q_len=max(1, prefill_metadata.max_q_len),
                direct_page_table=prefill_metadata.direct_page_table,
                direct_table_idx=table_idx,
                direct_slot_mapping=prefill_metadata.direct_slot_mapping,
            )
            prefill._layered_triton_composed_metadata = (
                decode_rows,
                metadata,
            )

        # The scheduler stream waits for the prior resident forward before it
        # prepares the next iteration, so these reusable buffers are no longer
        # visible to a running kernel when updated.  Only decode prefixes vary.
        metadata.indptr[0].zero_()
        torch.cumsum(
            decode.positions + 1,
            dim=0,
            out=metadata.indptr[1 : decode_rows + 1],
        )
        decode_k_rows = sum(req.device_len for req in decode.reqs)
        torch.add(
            prefill_metadata.indptr[1:],
            decode_k_rows,
            out=metadata.indptr[decode_rows + 1 :],
        )
        metadata.prefix_lens[:decode_rows].copy_(decode.positions)
        decode_table_idx = decode.active_table_idx
        if decode_table_idx is None:
            raise RuntimeError("layered decode is missing page-table rows")
        metadata.direct_table_idx[:decode_rows].copy_(decode_table_idx)
        metadata.q_positions = target.positions
        target.attn_metadata = metadata

    def prepare_metadata(self, batch: Batch) -> None:
        if getattr(batch, "query_starts_device", None) is not None:
            batch.attn_metadata = self._device_query_metadata(batch)
            return
        if batch.is_decode_only:
            table_idx = batch.active_table_idx
            if table_idx is None:
                raise RuntimeError("decode batch is missing its page-table rows")
            positions = batch.positions
            bs = batch.padded_size
            capture = self.capture if bs in self.capture_bs else None
            if capture is not None:
                table_idx = capture.table_idx[:bs].copy_(table_idx)
                positions = capture.positions[:bs].copy_(positions)
            batch.attn_metadata = self._decode_metadata(positions, table_idx, capture)
            return

        reqs = batch.padded_reqs
        device = self.device
        page_table = get_global_ctx().page_table
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        num_query_tokens = sum(seqlens_q)
        prefix_lens = torch.tensor(cached_lens, dtype=torch.int32, device=device)

        indptr = torch.tensor([0] + seqlens_k, dtype=torch.int32, device=device).cumsum_(0)
        if not any(cached_lens):
            cu_seqlens_q_gpu = indptr
        else:
            cu_seqlens_q_gpu = torch.tensor(
                [0] + seqlens_q, dtype=torch.int32, device=device
            ).cumsum_(0)
        indices = torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs])
        swa_indices = None
        if getattr(self.kvcache, "swa_paged", False):
            # INT8 prefill restores history in contiguous chunks, including the window slots.
            swa_indices = self.kvcache.translate_loc_from_full_to_swa(indices)

        q_to_req = torch.empty(num_query_tokens, dtype=torch.int32, device=device)
        offset = 0
        for req_idx, q_len in enumerate(seqlens_q):
            q_to_req[offset : offset + q_len].fill_(req_idx)
            offset += q_len

        q_positions = getattr(batch, "positions", None)
        if q_positions is None:
            q_positions = torch.zeros(num_query_tokens, dtype=torch.int64, device=device)

        batch.attn_metadata = TritonMetadata(
            cu_seqlens_q_gpu=cu_seqlens_q_gpu,
            indptr=indptr,
            indices=indices,
            q_to_req=q_to_req,
            q_positions=q_positions,
            is_decode=False,
            prefix_lens=prefix_lens,
            max_q_len=max(seqlens_q),
            swa_indices=swa_indices,
            kv_lens=seqlens_k,
        )

    def capture_stable_decode_state(self, batch: Batch) -> object | None:
        metadata = batch.attn_metadata
        if not isinstance(metadata, TritonMetadata) or not metadata.capture_staged:
            return None
        batch.positions = metadata.q_positions
        return metadata

    def restore_stable_decode_state(self, batch: Batch, state: object) -> bool:
        if not isinstance(state, TritonMetadata) or not state.capture_staged:
            return False
        batch.attn_metadata = state
        batch.positions = state.q_positions
        return True

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        self.capture = TritonCaptureData(max_bs, self.device, self.num_q_heads, self.max_head_dim)
        self.capture_bs = sorted(bs_list)

    def create_speculative_graphs(self, max_seq_len: int, max_batch_size: int):
        return TritonSpeculativeGraphs(self)

    def prepare_for_capture(self, batch: Batch) -> None:
        bs = batch.size
        capture = self.capture
        assert capture is not None and bs in self.capture_bs
        table_idx = capture.table_idx[:bs].fill_(batch.padded_reqs[0].table_idx)
        batch.attn_metadata = self._decode_metadata(capture.positions[:bs], table_idx, capture)

    def prepare_for_replay(self, batch: Batch) -> None:
        # The preparation stream already staged positions and row indices.
        assert isinstance(batch.attn_metadata, TritonMetadata) and batch.attn_metadata.capture_staged


class TritonSpeculativeGraphs:
    """Draft and verify graphs: one decode row per query, whose page-table row and position sit
    in static buffers. The captured kernels look window slots up as they run, so slots may move
    between rounds. Captures and padding rows read the dummy request, the page table's last row."""

    def __init__(self, backend: TritonAttentionBackend) -> None:
        self.backend = backend
        self.dummy = get_global_ctx().page_table.shape[0] - 1
        self.table_idx: torch.Tensor | None = None

    def prepare_capture(self, batch: Batch, page_table: torch.Tensor) -> None:
        batch.attn_metadata = metadata = self.backend._device_query_metadata(batch)
        rows = batch.positions.numel()
        if self.table_idx is None:  # the first capture is the largest
            self.table_idx = torch.full_like(metadata.direct_table_idx, self.dummy)
            self.backend._ensure_decode_scratch(
                metadata, rows, self.backend.num_q_heads, self.backend.max_head_dim)
            self.scratch = metadata.attn_logits, metadata.attn_lse
        metadata.direct_table_idx = self.table_idx[:rows]
        metadata.attn_logits, metadata.attn_lse = self.scratch

    def prepare_replay(self, batch: Batch) -> None:
        if batch.verify_staged:
            from bigrabbit.kernel.triton.verify_staging import stage_single_table

            capacity = self.table_idx.numel()
            stage_single_table[((capacity + 127) // 128,)](
                batch.num_token_non_padded, self.table_idx, batch.reqs[0].table_idx,
                self.dummy, capacity, 128, num_warps=1)
            return
        rows = batch.attn_metadata.direct_table_idx[:batch.positions.numel()]
        self.table_idx[:rows.numel()].copy_(rows)
        self.table_idx[rows.numel():].fill_(self.dummy)
