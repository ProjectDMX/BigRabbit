import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
ext = pytest.importorskip(
    "bigrabbit.kernel._pinned_tensor",
    reason="pinned-tensor extension not built",
    exc_type=ImportError,
)


def test_pinned_mapped_device_ptr_is_host_ptr():
    t = ext.alloc_pinned_tensor([4096], torch.uint8)
    assert ext.host_device_ptr(t.data_ptr()) == t.data_ptr()


def test_pageable_memory_is_rejected():
    t = torch.empty(4096, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="cudaHostGetDevicePointer"):
        ext.host_device_ptr(t.data_ptr())
