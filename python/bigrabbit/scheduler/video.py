"""Run serial video requests on one GPU."""

from __future__ import annotations

from importlib.metadata import version
import json
import resource
import time
from pathlib import Path

import torch

from bigrabbit.video import VideoRequest, select
from bigrabbit.video.execution import GraphCache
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


class VideoCache:
    """Graphs must be released before the pinned weights and device slots they reference."""

    def __init__(self, capacity):
        self.graphs = GraphCache(capacity)
        self.transformer = None

    def shutdown(self):
        self.graphs.entries.clear()
        self.transformer = None


class VideoSession:
    """One fixed checkpoint and execution mode, called serially on the worker thread."""

    tp_info = VideoRequest.tp_info

    def __init__(self, model: Path, execution: str, capacity: int, *,
                 vae_dtype=None, noise_file=None, validate_schedule=None):
        self.options = {"vae_dtype": vae_dtype, "noise_file": noise_file, "validate_schedule": validate_schedule}
        self.implementation = select(model)
        self.model = model
        self.execution = execution
        self.worker = Worker(self, lambda config, worker: VideoCache(capacity))

    def shutdown(self):
        self.worker.shutdown()

    def generate(self, output: Path, **params):
        start = time.perf_counter()
        request = VideoRequest(self.model, output=output, execution=self.execution, **self.options, **params)
        pipeline = self.implementation(request, self.worker)
        pipeline.cache = self.worker.flow
        with torch.inference_mode(), self.worker.execution_stream():
            try:
                pipeline.generate()
            except BaseException:
                try:
                    self.worker.drain()
                    pipeline.shutdown()
                finally:
                    self.shutdown()
                raise
        metrics = pipeline.metrics
        metrics.update(graph_cache_entries=len(self.worker.flow.graphs.entries), request_seconds=time.perf_counter() - start)
        return metrics
