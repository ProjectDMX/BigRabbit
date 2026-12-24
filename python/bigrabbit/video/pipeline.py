"""One request owns one model stage at a time."""

from functools import wraps
import gc
import time

import torch

from .execution import ForwardRunner
from .weights import load


class VideoPipeline:
    defaults: tuple[int, int, int, int]

    def __init__(self, request, worker):
        self.request, self.worker = request, worker
        self.active = None
        self.runner = None
        self.scheduler_events = []
        w, h, f, self.fps = self.defaults
        self.width, self.height, self.frames = request.width or w, request.height or h, request.frames or f
        self.metrics = dict(width=self.width, height=self.height, frames=self.frames, fps=self.fps,
                            execution=request.execution, forwards=0)

    def bind(self, dit, layers, *, recapture_after_first=False):
        start = time.perf_counter()
        stream = load(dit, layers, self.request.model / "transformer", self.worker.device,
                      mode=self.request.execution)
        self.metrics.update(dit_load_s=time.perf_counter() - start,
                            pinned_bytes=stream.host_bytes if stream else 0,
                            slot_bytes=stream.device_bytes if stream else 0)

        if stream and self.request.execution == "streamed-cyclic" and not stream.cyclic:
            self.metrics.update(execution="streamed-eager", fallback="odd layer count")
        self.runner = ForwardRunner(dit, stream, self.metrics, recapture_after_first=recapture_after_first)

    def scheduler(self, scheduler):
        if self.request.metrics is None:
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
