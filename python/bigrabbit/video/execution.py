"""DiT capture and replay on fixed transformer storage."""

from functools import wraps
import logging
import time

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

logger = logging.getLogger(__name__)


def _signature(value):
    if isinstance(value, torch.Tensor):
        return value.shape, value.stride(), value.dtype, value.device
    if isinstance(value, (str, int, float, bool, type(None))):
        return type(value), value
    raise TypeError(f"unsupported graph input {type(value).__name__}")


class GraphCache:
    """Small LRU per worker. Tree specs support equality but needn't be hashable."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("graph cache size must be positive")
        self.capacity = capacity
        self.entries = []

    def prepare(self, runner, values, spec):
        metrics = runner.metrics
        key = (metrics["width"], metrics["height"], metrics["frames"], spec,
               [_signature(v) for v in values])
        for i in range(len(self.entries)):
            if self.entries[i][0] == key:
                _, graph, inputs, outputs = self.entries[i]
                self.entries.append(self.entries.pop(i))
                runner.spec, runner.signature = key[-2:]
                runner.graph, runner.inputs, runner.outputs = graph, inputs, outputs
                if runner.stream and not runner.events:
                    # H3 already primed block zero in its eager first pass.
                    runner.stream.reset()
                    runner.stream.prime()
                metrics["graph_cache_hit"] = True
                return
        if len(self.entries) == self.capacity:
            # Previous requests are drained before the next request starts.
            self.entries.pop(0)
            metrics["graph_evictions"] = 1
        runner._capture(values, spec)
        self.entries.append((key, runner.graph, runner.inputs, runner.outputs))


class ForwardRunner:
    """Fixed model and storage for one pipeline stage. Unbind before releasing weights."""

    def __init__(self, model, stream, metrics, *, recapture_after_first=False, cache=None):
        self.cache = cache
        self.recapture_after_first = recapture_after_first
        self.model = model
        self.stream = stream
        self.metrics = metrics
        self.graph = None
        self.events = []
        self.forward = model.forward

        # H3 selects layout arguments by inspecting the signature.
        @wraps(self.forward)
        def run(*args, **kwargs):
            return self(*args, **kwargs)

        model.forward = run

    def _capture(self, values, spec):
        self.spec = spec
        self.signature = [_signature(v) for v in values]
        self.inputs = [v.clone() if isinstance(v, torch.Tensor) else v for v in values]
        args, kwargs = tree_unflatten(self.inputs, spec)
        start = time.perf_counter()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.forward(*args, **kwargs)
            if self.stream:
                self.stream.reset()
                self.stream.prime()
        side.synchronize()
        self.metrics["warmup_s"] = self.metrics.get("warmup_s", 0) + (time.perf_counter() - start)
        start = time.perf_counter()
        graph = torch.cuda.CUDAGraph()
        # Rejoin outstanding copies before capture_end, even on a Python
        # exception between streamed layers. Discard the incomplete graph.
        with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
            try:
                self.outputs = self.forward(*args, **kwargs)
            except BaseException:
                if self.stream:
                    self.stream.cancel()
                raise
        if self.stream:
            self.stream.reset()
            self.stream.prime()
        torch.cuda.current_stream().synchronize()
        self.metrics["capture_s"] = self.metrics.get("capture_s", 0) + (time.perf_counter() - start)
        self.graph = graph
        self.metrics["graph_captures"] = self.metrics.get("graph_captures", 0) + 1

    def _fallback(self, reason):
        logger.warning("Video graph disabled: %s", reason)
        self.metrics["fallback"] = reason
        self.metrics["execution"] = "resident-eager" if not self.stream else (
            "streamed-cyclic" if self.stream.cyclic else "streamed-eager")
        torch.cuda.synchronize()
        self.graph = None
        if self.stream:
            self.stream.reset()

    def __call__(self, *args, **kwargs):
        # H3's first call has a shared timestep. Only the two-timestep
        # layout repeats, so serve the first call eagerly on the cyclic stream.
        first = self.cache is not None and self.recapture_after_first and not self.events
        if not first and self.metrics["execution"].endswith("-graph"):
            values, spec = tree_flatten((args, kwargs))
            try:
                if self.graph is None:
                    if self.cache is None:
                        self._capture(values, spec)
                    else:
                        self.cache.prepare(self, values, spec)
                elif self.spec != spec or self.signature != [_signature(v) for v in values]:
                    if self.cache is None and self.recapture_after_first and len(self.events) == 1 and self.spec == spec:
                        # Replays return clones. Drain the first replay before retiring
                        # its storage, then warm up and prime for the steady layout.
                        torch.cuda.current_stream().synchronize()
                        self.graph = None
                        self._capture(values, spec)
                    else:
                        self._fallback("input layout or execution arguments changed")
            except (RuntimeError, TypeError) as exc:
                self._fallback(str(exc))

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if self.graph is None:
            out = self.forward(*args, **kwargs)
        else:
            for dst, src in zip(self.inputs, values):
                if isinstance(dst, torch.Tensor):
                    dst.copy_(src)
            self.graph.replay()
            self.metrics["graph_replays"] = self.metrics.get("graph_replays", 0) + 1
            # Both models request tuples. CFG retains one prediction across a second replay.
            out = tuple(t.clone() for t in self.outputs)
        end.record()
        self.events.append((start, end))
        self.metrics["forwards"] += 1
        return out

    def close(self):
        self.model.forward = self.forward
        if self.stream:
            self.stream.reset()
        self.graph = None
        self.metrics["forward_ms"] = [a.elapsed_time(b) for a, b in self.events]
        if self.stream:
            extra = self.stream.first_bytes if self.stream.cyclic and self.events else 0
            self.metrics.update(terminal_prefetch_bytes=extra,
                                live_h2d_bytes=len(self.events) * self.stream.host_bytes + extra)
