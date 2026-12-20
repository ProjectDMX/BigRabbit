"""The device executor of each tensor-parallel process."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

from bigrabbit.distributed import set_tp_info
from bigrabbit.gpu_select import bind_assigned_gpu
from bigrabbit.utils import init_logger

logger = init_logger(__name__)


def bind_device(config) -> tuple[torch.device, torch.cuda.Stream]:
    """Bind this rank's GPU and make a new execution stream current. Must run before CUDA starts."""
    assert not torch.cuda.is_initialized()
    set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
    _ensure_expandable_segments()  # before the first CUDA allocation
    device = bind_assigned_gpu(config.tp_info.rank)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    return device, stream


def _ensure_expandable_segments() -> None:
    """Default the CUDA allocator to expandable segments.

    The motivating case is the offload prefill, which repeatedly dequantizes
    variable-sized NVFP4 expert blocks to BF16 (a different size per layer as the
    active-expert count varies). Under that alloc/free churn the default caching
    allocator fragments badly -- reserved memory can balloon far past the actual peak
    allocation (observed ~78GiB reserved for a <30GiB working set).
    ``expandable_segments`` lets freed regions of any size be reused, keeping
    reserved ~= allocated, so it is applied to every run, not just offload ones.

    Env vars are parsed once at import and ignored if set afterwards, so we apply the
    setting via the runtime API instead. Must run before the first CUDA allocation (bind_device
    checks CUDA is not yet initialized). Any user-provided allocator config
    is respected and left untouched.
    """
    if os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        return
    try:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    except Exception as exc:  # pragma: no cover - depends on torch build
        logger.info_rank0(f"Could not enable expandable_segments ({exc}); continuing")
        return
    logger.info_rank0("Enabled expandable_segments (override via PYTORCH_ALLOC_CONF)")


class Worker:
    """Owns this rank's GPU, its execution and preparation streams, and the execution flow
    built on them. The flow submits its device work inside ``execution_stream``."""

    def __init__(self, config, build: Callable[[object, Worker], object]):
        self.device, self.execution = bind_device(config)
        # Prepare metadata while the previous forward is still running.
        self.stream = torch.cuda.Stream(device=self.device)
        self._execution_ctx = torch.cuda.stream(self.execution)
        torch.cuda.set_stream(self.stream)
        self.flow = build(config, self)

    def wait_for_execution(self) -> None:
        """Order writes on the preparation stream after all launched readers, including
        the batch launched one step ahead of the output we are about to commit."""
        self.stream.wait_stream(self.execution)
        self.flow.release_inputs()

    def execution_stream(self):
        self.execution.wait_stream(self.stream)
        return self._execution_ctx

    def drain(self) -> None:
        """Wait until all submitted device work has completed, before memory is reclaimed."""
        torch.cuda.synchronize(self.device)

    def shutdown(self) -> None:
        self.drain()
        self.flow.shutdown()
