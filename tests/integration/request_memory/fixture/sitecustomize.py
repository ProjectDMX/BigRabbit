"""Only for the 24 GiB test server. An empty flag uses the defaults, or write 'MiB N'."""

import math
import os
import time
from functools import wraps
from pathlib import Path


if path := os.getenv("BIGRABBIT_OOM_FLAG"):
    import torch

    flag = Path(path)
    defaults = os.getenv("BIGRABBIT_OOM_MIB", "128"), os.getenv("BIGRABBIT_OOM_NTH", "1")
    limit = default_limit = float(defaults[0]) * 2**20
    seen = next_probe = 0
    original = torch.empty

    if os.getenv("BIGRABBIT_OOM_TVM") == "1":
        from tvm_oom import exhaust
    else:
        def exhaust(device):
            return original(64 * 2**30, dtype=torch.uint8, device=device)

    def failure_device(size, device):
        global seen, next_probe, limit
        # Probe small allocations at most 20 Hz until a decode override is armed.
        if size < limit and time.monotonic() < next_probe:
            return
        next_probe = time.monotonic() + 0.05
        if not flag.exists():
            seen, limit = 0, default_limit
            return
        mib, nth = flag.read_text().split() or defaults
        limit = float(mib) * 2**20
        device = torch.get_default_device() if device is None else torch.device(device)
        if size >= limit and device.type == "cuda":
            seen += 1
            if seen == int(nth):
                flag.unlink()
                seen, limit = 0, default_limit
                return device

    @wraps(original)
    def empty(*args, **kwargs):
        shape = args or (kwargs["size"],)
        if isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        dtype = kwargs.get("dtype") or torch.get_default_dtype()
        device = failure_device(math.prod(shape) * dtype.itemsize, kwargs.get("device"))
        if device is not None:
            return exhaust(device)
        return original(*args, **kwargs)

    torch.empty = empty
