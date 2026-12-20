"""NVML device visible to CLI subprocesses launched by the public start tests."""

import os
from types import SimpleNamespace


class NVMLError(Exception):
    pass


def nvmlInit():
    pass


def nvmlShutdown():
    pass


def nvmlSystemGetDriverVersion():
    return os.environ.get("TEST_DRIVER_VERSION", "580.95.05")


def nvmlDeviceGetCount():
    return int(os.environ.get("TEST_GPU_COUNT", "1"))


def nvmlDeviceGetHandleByIndex(index):
    if index >= nvmlDeviceGetCount():
        raise NVMLError()
    return index


def _is_t4(handle):
    return handle == 1 and os.environ.get("TEST_SECOND_GPU_T4")


def nvmlDeviceGetCudaComputeCapability(handle):
    return (7, 5) if _is_t4(handle) else (9, 0)


def nvmlDeviceGetName(handle):
    return "Tesla T4" if _is_t4(handle) else "NVIDIA H100 80GB HBM3"


def nvmlDeviceGetMemoryInfo(handle):
    memory = (16 if _is_t4(handle) else 80) << 30
    return SimpleNamespace(total=memory, free=memory, used=0)
