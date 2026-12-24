"""Run one complete offline video request on one GPU."""

from __future__ import annotations

from importlib.metadata import version
import json
import resource
import time
from pathlib import Path

import torch

from bigrabbit.video import VideoRequest, select
from bigrabbit.worker.worker import Worker


def generate(request: VideoRequest) -> Path:
    start = time.perf_counter()
    worker = Worker(request, select(request.model))
    try:
        with torch.inference_mode(), worker.execution_stream():
            return worker.flow.generate()
    finally:
        worker.shutdown()
        if request.metrics:
            metrics = worker.flow.metrics
            metrics.update(model=str(request.model), seed=request.seed, steps=request.steps,
                           requested_execution=request.execution, dtype="bf16",
                           request_seconds=time.perf_counter() - start,
                           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                           gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                           cuda_version=torch.version.cuda, torch_version=torch.__version__,
                           diffusers_version=version("diffusers"), transformers_version=version("transformers"))
            request.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
