"""Hardware checks shared by the model picker and direct server startup."""

from __future__ import annotations

import ctypes
import os
from uuid import UUID

import pynvml as nv

from .gpu_select import format_gpu_uuid, is_gpu_index, is_gpu_uuid, resolve_gpu_uuids, visible_gpu_index
from .nvml import read


def visible_mask() -> list[str] | None:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return None
    count = read(nv.nvmlDeviceGetCount)
    entries = []
    for entry in map(str.strip, mask.split(",")):
        if not is_gpu_uuid(entry) and (not is_gpu_index(entry) or (count and int(entry) >= count)):
            break
        entries.append(entry)
    return entries


def _cuda_uuids(indices: tuple[str, ...]) -> tuple[str, ...] | None:
    """Resolve visible ordinals through the driver without creating a CUDA context."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0):
            return None
        device = ctypes.c_int()
        raw = ctypes.create_string_buffer(16)
        uuids = []
        for index in indices:
            if driver.cuDeviceGet(ctypes.byref(device), int(index)):
                return None
            if driver.cuDeviceGetUuid_v2(raw, device):
                return None
            uuids.append(format_gpu_uuid(UUID(bytes=raw.raw)))
        return tuple(uuids)
    except (AttributeError, OSError):
        return None


def _before_ampere(handle) -> bool:
    capability = read(nv.nvmlDeviceGetCudaComputeCapability, handle) if handle is not None else None
    return capability is not None and capability[0] < 8


def gpu_problem(gpu: tuple[str, ...], tp_size: int = 1) -> str | None:
    if tp_size < 1:
        raise ValueError("--tp-size must be at least 1.")
    mask = visible_mask()
    if mask == []:
        return "CUDA_VISIBLE_DEVICES hides all NVIDIA GPUs. Choose a visible GPU or unset CUDA_VISIBLE_DEVICES."
    devices = gpu or tuple(str(i) for i in range(tp_size))
    if mask is not None and (
        len(devices) > len(mask) or any(is_gpu_index(d) and int(d) >= len(mask) for d in devices)
    ):
        raise ValueError(f"--gpu {','.join(devices)}: only {len(mask)} GPU(s) visible through CUDA_VISIBLE_DEVICES.")
    driver = read(nv.nvmlSystemGetDriverVersion)
    if driver and int(driver.split(".")[0]) < 580:
        return f"NVIDIA driver {driver} is too old. Install driver 580 or newer for CUDA 13."
    count = read(nv.nvmlDeviceGetCount)
    use_cuda = count is None
    if use_cuda:
        # Some containers expose CUDA devices without NVML.
        import torch

        count = torch.cuda.device_count()
    if not count:
        return "No NVIDIA GPU detected. Check that nvidia-smi lists a GPU and driver 580 or newer."
    if len(devices) > count:
        return f"Requested {len(devices)} GPUs but only {count} detected. Check --gpu and --tp-size."
    selected = resolve_gpu_uuids(devices) if gpu or mask else None
    if selected and mask and is_gpu_index(mask[0]) and is_gpu_uuid(devices[0]):
        visible = _cuda_uuids(tuple(map(str, range(len(mask)))))
        if visible is not None and not set(selected).issubset(visible):
            raise ValueError(f"--gpu {','.join(devices)}: GPU not visible through CUDA_VISIBLE_DEVICES.")
    if use_cuda:
        try:
            indices = [int(d) if is_gpu_index(d) else visible_gpu_index(d) for d in devices]
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        if len(set(indices)) != len(indices):
            raise ValueError(f"--gpu {','.join(devices)}: the same GPU appears twice")
        if max(indices) >= count:
            raise ValueError(f"--gpu {','.join(devices)}: only {count} GPU(s) visible to CUDA.")
        unsupported = any(torch.cuda.get_device_capability(i)[0] < 8 for i in indices)
    else:
        if selected is None:
            # CUDA ordinals need not follow NVML order. Count possible matches before asking CUDA.
            pre_ampere = sum(_before_ampere(read(nv.nvmlDeviceGetHandleByIndex, i)) for i in range(count))
            unsupported = count - pre_ampere < len(devices)
            if pre_ampere and not unsupported and is_gpu_index(devices[0]):
                selected = _cuda_uuids(devices)
        if selected is not None:
            unsupported = any(_before_ampere(read(nv.nvmlDeviceGetHandleByUUID, uuid)) for uuid in selected)
    if unsupported:
        return "BigRabbit needs an NVIDIA Ampere or newer GPU (compute capability 8.0 or higher)."
    return None


if __name__ == "__main__":
    # Run switch checks in the model interpreter. The supervisor stays CUDA-free.
    import argparse

    from .gpu_select import add_gpu_arguments, check_gpu_count

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_gpu_arguments(parser)
    args, _ = parser.parse_known_args()
    check_gpu_count(parser, args.gpu, args.tensor_parallel_size)
    try:
        if problem := gpu_problem(args.gpu, args.tensor_parallel_size):
            raise SystemExit(problem)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
