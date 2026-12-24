"""Per-request video stages with optional worker-owned transformer storage."""

from functools import wraps
import gc
import time

import torch
from accelerate import init_empty_weights

from .execution import ForwardRunner
from .inputs import check_schedule, load_reference
from .weights import load


class VideoPipeline:
    vae_dtype = torch.float32
    modalities = ("video",)
    defaults: tuple[int, int, int, int]

    def __init__(self, request, worker):
        self.request, self.worker = request, worker
        self.active = None
        self.cache = None
        self.runner = None
        self.scheduler_events = []
        w, h, f, self.fps = self.defaults
        self.width, self.height, self.frames = request.width or w, request.height or h, request.frames or f
        self.metrics = dict(width=self.width, height=self.height, frames=self.frames, fps=self.fps,
                            execution=request.execution, forwards=0)

        if request.vae_dtype:
            self.vae_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[request.vae_dtype]
        self.metrics.update(vae_dtype=str(self.vae_dtype).split(".")[-1], output_format=request.output.suffix[1:],
                            matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32)
        self.schedules = {}
        if request.validate_schedule:
            count = request.steps + self.sigma_offset
            self.schedules = load_reference(
                request.validate_schedule, {k: (count,) for k in self.modalities},
                metrics=self.metrics, digest_key="schedule_sha256",
            )

    def transformer(self, cls, layers, *, recapture_after_first=False):
        start = time.perf_counter()
        hit = self.cache is not None and self.cache.transformer is not None
        if hit:
            dit, stream = self.cache.transformer
        else:
            folder = self.request.model / "transformer"
            config = cls.load_config(folder, local_files_only=True)
            with init_empty_weights(include_buffers=False):
                dit = cls.from_config(config)
            dit.rope.to(self.worker.device)
            stream = load(dit, layers, folder, self.worker.device, mode=self.request.execution)
            if self.cache is not None:
                self.cache.transformer = dit, stream
        self.active = dit
        self.metrics.update(dit_cache_hit=hit, dit_load_s=time.perf_counter() - start,
                            pinned_bytes=stream.host_bytes if stream else 0,
                            slot_bytes=stream.device_bytes if stream else 0)

        if stream and self.request.execution == "streamed-cyclic" and not stream.cyclic:
            self.metrics.update(execution="streamed-eager", fallback="odd layer count")
        self.runner = ForwardRunner(dit, stream, self.metrics, recapture_after_first=recapture_after_first,
                                    cache=self.cache.graphs if self.cache is not None else None)
        return dit

    def scheduler(self, scheduler, name="video"):
        if self.schedules:
            check_schedule(scheduler, self.schedules[name], name, self.metrics)
        if self.request.metrics is None and self.cache is None:
            return scheduler
        step = scheduler.step

        @wraps(step)
        def timed_step(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = step(*args, **kwargs)
            end.record()
            self.scheduler_events.append((start, end))
            return result

        scheduler.step = timed_step
        return scheduler

    def write(self, frames, **kwargs):
        if self.request.output.suffix == ".webm":
            from .webm import encode_webm as encode_video
        else:
            from diffusers.utils import encode_video

        start = time.perf_counter()
        encode_video(frames, self.fps, str(self.request.output), **kwargs)
        self.metrics["write_s"] = time.perf_counter() - start

    def stage(self, name, fn, *args):
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            out = fn(*args)
            self.worker.drain()
        except Exception as exc:
            self.metrics["failed_stage"] = name
            exc.add_note(f"{type(self).__name__} {name} stage failed")
            raise
        finally:
            self.metrics[name] = dict(seconds=time.perf_counter() - start,
                                      allocated_bytes=torch.cuda.max_memory_allocated(),
                                      reserved_bytes=torch.cuda.max_memory_reserved())
        self.shutdown()
        # Diffusers hooks may retain a reference to their own model.
        gc.collect()
        return out

    def shutdown(self):
        if self.runner:
            self.runner.close()
            self.metrics["scheduler_ms"] = sum(a.elapsed_time(b) for a, b in self.scheduler_events)
            self.runner = None
        self.active = None
