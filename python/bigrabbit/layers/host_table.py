"""Embedding tables left in pinned host memory and read row by row over UVA.

Qwen3.8-Flash-Next's PLE n-gram table and DeepSeek-V4.1's Engram tables are tens of GiB of
FP8 rows; only the rows a batch hashes to cross PCIe. The models own their hashing, scale
semantics and gating; this module owns the read and its staging buffers.
"""

from __future__ import annotations

import torch


class ZeroTable:
    """Dummy-weight stand-in: every lookup reads zeros (dummy checkpoints ship no table)."""

    def __init__(self, head_dim: int) -> None:
        self.head_dim = head_dim

    def lookup(self, row_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (row_ids.shape[0], row_ids.shape[1] * self.head_dim),
            dtype=torch.bfloat16, device=row_ids.device,
        )


class PinnedUVATable:
    """FP8 or BF16 rows in pinned host memory, gathered over UVA into a bf16 staging buffer.

    ``weight`` is the filled and pinned ``HostBank.tensor`` (``[num_rows, head_dim]``
    fp8-e4m3 or bf16). ``scale`` is either the checkpoint's tensor-wide float (PLE) or a pinned
    ``[num_rows, head_dim // 32]`` e8m0 tensor, one scale per 32 values of a row (Engram).
    A captured graph keeps one staging buffer per row count. Eager lookups let
    the current allocator reuse their storage once the rows are consumed."""

    def __init__(self, weight: torch.Tensor, scale: float | torch.Tensor, device: torch.device) -> None:
        from bigrabbit.kernel.pinned import device_ptr

        assert weight.dtype in (torch.float8_e4m3fn, torch.bfloat16) and weight.is_contiguous(), weight.dtype
        self.weight = weight  # keeps the pinned bank alive
        self.num_rows, self.head_dim = weight.shape
        self._table_ptr = device_ptr(weight)
        if isinstance(scale, torch.Tensor):
            assert scale.dtype == torch.float8_e8m0fnu and scale.is_contiguous(), scale.dtype
            assert tuple(scale.shape) == (self.num_rows, self.head_dim // 32), scale.shape
            self.scale = scale  # keeps the pinned scale bank alive
            self._scale_ptr = device_ptr(scale)
        else:
            self.scale = float(scale)
            self._scale_ptr = 0
        self._device = device
        self._output_dtype = torch.bfloat16
        self._graph_staging: dict[int, torch.Tensor] = {}

    def _stage(self, rows: int) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            buf = self._graph_staging.get(rows)
            if buf is None:
                buf = torch.empty((rows, self.head_dim), dtype=self._output_dtype, device=self._device)
                self._graph_staging[rows] = buf
            return buf
        # Retaining an eager buffer here can pin a whole prefill arena between batches.
        return torch.empty((rows, self.head_dim), dtype=self._output_dtype, device=self._device)

    def lookup(self, row_ids: torch.Tensor) -> torch.Tensor:
        """``[T, heads] int64`` global row ids -> ``[T, heads * head_dim]`` bf16 (a staging view)."""
        from bigrabbit.kernel.triton.host_rows import gather_host_rows

        rows = gather_host_rows(
            self._table_ptr, self.num_rows, self.head_dim, row_ids.reshape(-1),
            self._stage(row_ids.numel()), scale=self.scale if self._scale_ptr == 0 else 1.0,
            is_fp8=self.weight.dtype == torch.float8_e4m3fn, row_scale_ptr=self._scale_ptr,
        )
        return rows.view(row_ids.shape[0], -1)


class GgmlPinnedTable(PinnedUVATable):
    """ggml-packed rows (a GGUF table, ``[num_rows, row_bytes]`` uint8) in pinned host memory:
    the looked-up rows are gathered over UVA, then decoded into staging buffers of ``dtype``.
    (ggml ``get_rows`` takes some types only in whole 256-value super-blocks, e.g. IQ4_NL.)"""

    def __init__(self, weight: torch.Tensor, ggml_type: int, head_dim: int, device: torch.device,
                 *, dtype: torch.dtype) -> None:
        from bigrabbit.kernel import _vmm
        from bigrabbit.kernel.pinned import device_ptr

        self.weight = weight  # keeps the pinned bank alive
        self.num_rows, self.head_dim, self._ggml_type = weight.shape[0], head_dim, ggml_type
        self._rows = _vmm.view(device_ptr(weight), list(weight.shape), list(weight.stride()),
                               weight.dtype, device.index)
        self._device = device
        self._output_dtype = dtype
        self._graph_staging: dict[int, torch.Tensor] = {}

    def lookup(self, row_ids: torch.Tensor) -> torch.Tensor:
        from bigrabbit.kernel import ggml

        packed = torch.index_select(self._rows, 0, row_ids.reshape(-1))
        rows = ggml.dequantize(packed, self._ggml_type, self.head_dim, out=self._stage(packed.shape[0]))
        return rows.view(row_ids.shape[0], -1)


__all__ = ["GgmlPinnedTable", "PinnedUVATable", "ZeroTable"]
