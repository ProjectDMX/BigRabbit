"""Import during opt-in test setup so compilation happens before requests."""

import torch
import tvm_ffi

_module = tvm_ffi.cpp.load_inline(
    "tvm_oom_probe",
    cpp_sources="""
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

tvm::ffi::Tensor allocate(tvm::ffi::TensorView sample) {
    return tvm::ffi::Tensor::FromEnvAlloc(
        TVMFFIEnvTensorAlloc, {64LL << 30}, sample.dtype(), sample.device());
}
""",
    functions=["allocate"],
)


def exhaust(device):
    sample = torch.zeros(1, dtype=torch.uint8, device=device)
    return _module.allocate(sample)
