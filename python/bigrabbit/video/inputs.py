"""Reference tensors for reproducible video benchmarks."""

from functools import wraps
from hashlib import sha256
from io import BytesIO

import numpy as np
import torch


def load_reference(path, shapes, *, metrics=None, digest_key=None):
    """Load only numeric arrays, with one named entry per modality."""
    data = path.read_bytes()
    if metrics is not None:
        metrics[digest_key] = sha256(data).hexdigest()
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(shapes):
            raise ValueError(f"{path} must contain exactly {sorted(shapes)}")
        arrays = {}
        for name, shape in shapes.items():
            value = archive[name]
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{path}: {name} must be finite float32 with shape {shape}")
            arrays[name] = torch.from_numpy(value)
    return arrays


def check_schedule(scheduler, expected, name, metrics):
    """Check the actual sampling points before the first model forward."""
    initialize = scheduler.set_timesteps

    @wraps(initialize)
    def checked(*args, **kwargs):
        result = initialize(*args, **kwargs)
        if not torch.equal(scheduler.sigmas.cpu(), expected):
            raise ValueError(f"{name} sigma schedule differs from the reference")
        metrics.setdefault("validated_schedules", []).append(name)
        return result

    scheduler.set_timesteps = checked
