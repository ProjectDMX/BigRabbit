"""Lookup tables left in their checkpoint files; a lookup reads only the rows it needs.

The model hashes row ids on the GPU as it does for a pinned table. Those ids are read back,
the rows are read from disk into pinned staging, and the pinned table's kernel widens and
scales them over UVA, so both backends give the same values.

An eager lookup does all of this itself. A captured graph cannot read files: before each
launch, ``replay_fill`` reads the rows its lookups will consume. With ``sync="gate"`` the
read finishes before the launch; with ``sync="wait"`` a worker thread reads while the graph
runs its earlier layers, and the captured lookup waits on a host flag the worker raises.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

# One reader thread per process: fills never overlap, so one table's staging has one writer.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="disk-table")


class DiskRowTable:
    """``store`` is a ``RowStore`` of FP8-e4m3 or BF16 rows, or of
    ggml-packed rows of ``ggml_type`` holding ``head_dim`` values each (a GGUF table), and
    is owned by this table. ``scale`` is a tensor-wide float (PLE) or a CPU ``[num_rows,
    head_dim // 32]`` e8m0 tensor, one scale per 32 values of a row (Engram), kept resident
    and gathered per lookup. Eager lookups and graph launches share one staging of
    ``max(eager, graph)_token_capacity * heads`` rows in ``dtype``; a larger lookup is an error, never
    truncated."""

    def __init__(self, store, *, scale: float | torch.Tensor, heads: int, device: torch.device,
                 eager_token_capacity: int, graph_token_capacity: int, sync: str = "gate",
                 ggml_type: int | None = None, head_dim: int | None = None,
                 dtype: torch.dtype = torch.bfloat16,
                 row_dtype: torch.dtype = torch.float8_e4m3fn) -> None:
        from bigrabbit.kernel import _vmm
        from bigrabbit.kernel.pinned import alloc_pinned_tensor, device_ptr

        self.store = store
        self.heads = heads
        self.head_dim = store.row_bytes // row_dtype.itemsize if ggml_type is None else head_dim
        self._is_fp8 = row_dtype == torch.float8_e4m3fn
        self._ggml_type = ggml_type
        self.eager_token_capacity = eager_token_capacity
        self.graph_token_capacity = graph_token_capacity
        self.sync = sync
        rows = max(eager_token_capacity, graph_token_capacity) * heads
        self._host_ids = alloc_pinned_tensor(rows, dtype=torch.int64)
        self._host_rows = alloc_pinned_tensor(rows, store.row_bytes, dtype=torch.uint8)
        self._rows_ptr = device_ptr(self._host_rows)
        self._rows_dev = _vmm.view(self._rows_ptr, list(self._host_rows.shape),
                                   list(self._host_rows.stride()), torch.uint8, device.index)
        self._block_scales = self._host_scales = None
        self._scales_ptr = 0
        if isinstance(scale, torch.Tensor):
            blocks = self.head_dim // 32
            if scale.device.type != "cpu" or scale.element_size() != 1 or not scale.is_contiguous() \
                    or tuple(scale.shape) != (store.total_rows, blocks):
                raise ValueError(f"block scales must be a contiguous CPU one-byte "
                                 f"[{store.total_rows}, {blocks}] tensor, got {scale.dtype} "
                                 f"{tuple(scale.shape)}")
            self._block_scales = scale.view(torch.uint8)
            self._host_scales = alloc_pinned_tensor(rows, blocks, dtype=torch.uint8)
            self._scales_ptr = device_ptr(self._host_scales)
            self.scale = 1.0
        else:
            self.scale = float(scale)
        self._flag = alloc_pinned_tensor(1, dtype=torch.int64)
        self._flag.zero_()
        self._flag_ptr = device_ptr(self._flag)
        self._local_ids = torch.arange(rows, device=device)
        self._out = torch.empty((rows, self.head_dim), dtype=dtype, device=device)
        self._ids_ready = torch.cuda.Event()
        self._consumed = torch.cuda.Event()  # the last GPU read of the staged rows

    def _check(self, row_ids: torch.Tensor) -> int:
        n = row_ids.numel()
        if n > self._local_ids.numel():
            raise ValueError(f"disk table lookup of {row_ids.shape[0]} tokens exceeds its "
                             f"{self._local_ids.numel() // self.heads}-token staging")
        return n

    def _read_back(self, row_ids: torch.Tensor) -> int:
        """Queue the ids' copy to the host; only the host reads ``_host_ids``."""
        n = self._check(row_ids)
        self._host_ids[:n].copy_(row_ids.reshape(-1), non_blocking=True)
        self._ids_ready.record()
        return n

    def _read_rows(self, n: int) -> None:
        self._ids_ready.synchronize()
        self._consumed.synchronize()  # the GPU still reading the previous rows
        self.store.read_rows(self._host_ids[:n], self._host_rows[:n])
        if self._block_scales is not None:
            torch.index_select(self._block_scales, 0, self._host_ids[:n], out=self._host_scales[:n])

    def _decode(self, row_ids: torch.Tensor) -> torch.Tensor:
        from bigrabbit.kernel.triton.host_rows import gather_host_rows

        n = row_ids.numel()
        if self._ggml_type is not None:
            from bigrabbit.kernel import ggml

            out = ggml.dequantize(self._rows_dev[:n], self._ggml_type, self.head_dim, out=self._out[:n])
            return out.view(row_ids.shape[0], -1)
        out = gather_host_rows(self._rows_ptr, n, self.head_dim, self._local_ids[:n],
                               self._out[:n], self.scale, is_fp8=self._is_fp8, row_scale_ptr=self._scales_ptr)
        return out.view(row_ids.shape[0], -1)

    def lookup(self, row_ids: torch.Tensor) -> torch.Tensor:
        """``[T, heads] int64`` global row ids -> ``[T, heads * head_dim]`` bf16 (a staging view)."""
        if torch.cuda.is_current_stream_capturing():
            # replay_fill stages these rows before each launch
            self._check(row_ids)
            if self.sync == "wait":
                from bigrabbit.kernel import row_store

                row_store.wait_reset(torch.cuda.current_stream(), self._flag_ptr)
            return self._decode(row_ids)
        self._read_rows(self._read_back(row_ids))
        out = self._decode(row_ids)
        self._consumed.record()
        return out

    def status(self) -> dict:
        return dict(
            value_file_bytes=self.store.total_rows * self.store.row_bytes,
            resident_scale_bytes=self._block_scales.nbytes if self._block_scales is not None else 0,
            pinned_staging_bytes=(self._host_ids.nbytes + self._host_rows.nbytes + self._flag.nbytes
                                  + (self._host_scales.nbytes if self._host_scales is not None else 0)),
            device_staging_bytes=self._local_ids.nbytes,
            output_bytes=self._out.nbytes,
            eager_token_capacity=self.eager_token_capacity,
            graph_token_capacity=self.graph_token_capacity,
            reader=self.store.io_backend(),
            sync=self.sync,
            **self.store.stats(),
        )

    def close(self) -> None:
        self._consumed.synchronize()
        self.store.close()


@contextmanager
def replay_fill(fills: list[tuple[DiskRowTable, torch.Tensor]]):
    """Stage each table's rows for one graph launch inside the block; ``fills`` pairs a
    table with the ``[T, heads]`` ids its captured lookup computes. Leaving the block joins
    the read, so a read error is raised before the launch's output is used."""
    if not fills:
        yield
        return
    counts = [table._read_back(row_ids) for table, row_ids in fills]
    if fills[0][0].sync == "gate":
        for (table, _), n in zip(fills, counts):
            table._read_rows(n)
        yield
    else:
        # Submitted before the launch: a large graph's launch can block until it finishes.
        future = _worker.submit(_fill_and_signal, fills, counts)
        try:
            yield
        finally:
            future.result()
    for table, _ in fills:
        table._consumed.record()


# Inference mode is per thread: the server forwards under it, so its staging tensors are
# inference tensors this worker may only write under it too.
@torch.inference_mode()
def _fill_and_signal(fills, counts) -> None:
    from bigrabbit.kernel import row_store

    done = 0
    try:
        for (table, _), n in zip(fills, counts):
            table._read_rows(n)
            row_store.signal(table._flag)
            done += 1
    finally:
        # A failed read still releases the remaining waits, so the launch ends and the error
        # surfaces. Exactly one signal per wait: a spare one would let the next launch run early.
        for table, _ in fills[done:]:
            row_store.signal(table._flag)


__all__ = ["DiskRowTable", "replay_fill"]
