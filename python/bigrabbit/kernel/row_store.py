"""Disk row reader (``csrc/row_store``): fixed-width rows read by id straight from checkpoint
files, and the host flag a captured graph waits on until those rows are staged."""

import os

import torch

from bigrabbit.kernel import _row_store
from bigrabbit.kernel._row_store import RowStore


def io_uring_requested() -> bool:
    """``BIGRABBIT_ROW_STORE_IO_URING=0`` selects the portable pread pool; io_uring otherwise."""
    value = os.environ.get("BIGRABBIT_ROW_STORE_IO_URING", "1")
    if value not in ("0", "1"):
        raise ValueError(f"BIGRABBIT_ROW_STORE_IO_URING must be 0 or 1, got {value!r}")
    return value == "1"


def reader_fallback(store: RowStore, io_uring: bool) -> list[str]:
    """Why ``store`` reads more slowly than requested."""
    reasons = []
    backend = store.io_backend()
    if io_uring and not backend.startswith("io_uring"):
        reasons.append("io_uring unavailable, using the pread pool")
    if "buffered" in backend:
        reasons.append("O_DIRECT unavailable on some files, using buffered reads")
    return reasons


def wait_reset(stream: torch.cuda.Stream, flag_ptr: int) -> None:
    """Enqueue WAIT(flag >= 1) then flag := 0 on ``stream`` (capturable); ``flag_ptr`` is the
    flag's device address (``kernel.pinned.device_ptr``)."""
    _row_store.memop_wait_reset(stream.cuda_stream, flag_ptr)


def signal(flag: torch.Tensor) -> None:
    """Host side: release a pending ``wait_reset`` on the pinned ``flag``."""
    _row_store.signal_flag(flag.data_ptr())


def resolve_sync(device: torch.device) -> tuple[str, str | None]:
    """``BIGRABBIT_ROW_STORE_SYNC``: ``gate`` reads before each graph launch, ``wait`` overlaps
    the read with the launch (an error where unsupported), ``auto`` (default) takes ``wait``
    where a captured stream wait works on this device. Returns (mode, fallback reason)."""
    from bigrabbit.kernel.pinned import alloc_pinned_tensor, device_ptr

    mode = os.environ.get("BIGRABBIT_ROW_STORE_SYNC", "auto")
    if mode not in ("auto", "gate", "wait"):
        raise ValueError(f"BIGRABBIT_ROW_STORE_SYNC must be auto, gate or wait, got {mode!r}")
    if mode == "gate":
        return "gate", None
    # An ordinary stream call can succeed where capture rejects it: probe a captured wait.
    flag = alloc_pinned_tensor(1, dtype=torch.int64)
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            wait_reset(torch.cuda.current_stream(), device_ptr(flag))
        flag.fill_(1)
        graph.replay()
        torch.cuda.synchronize(device)
        error = None if int(flag) == 0 else "a captured stream wait did not reset its flag"
    except RuntimeError as exc:
        error = f"captured stream waits unavailable ({exc})"
    if error is None:
        return "wait", None
    if mode == "wait":
        raise RuntimeError(f"BIGRABBIT_ROW_STORE_SYNC=wait: {error}")
    return "gate", f"{error}; reading before each graph launch"


__all__ = ["RowStore", "io_uring_requested", "reader_fallback", "resolve_sync", "signal",
           "wait_reset"]
