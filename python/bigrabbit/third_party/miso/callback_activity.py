"""Bounded activity telemetry for callbacks outside the batched scoring path.

An opaque callback can update state without producing a score. Its elapsed time
is therefore neither a ready-input cost profile nor removable queued work.
Only the single consumer calls programs; readers never acquire a lock held by
the program and snapshots retain no input tensors or request state.
"""
import threading
import time


class CallbackActivity:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._active = None
        self._calls = self._failures = 0
        self._seconds = 0.

    def call(self, probe, method, *args):
        started = self.clock()
        with self._lock:
            if self._active is not None:
                raise RuntimeError("probe callbacks require a single consumer")
            self._active = (probe.name, method, started)
        failed = True
        try:
            result = getattr(probe, method)(*args)
            failed = False
            return result
        finally:
            elapsed = max(0., self.clock() - started)
            with self._lock:
                self._calls += 1
                self._failures += int(failed)
                self._seconds += elapsed
                self._active = None

    def snapshot(self):
        with self._lock:
            active = self._active
            result = dict(calls=self._calls, failures=self._failures,
                          seconds=self._seconds, active=None)
        if active is not None:
            name, method, started = active
            result["active"] = dict(monitor=name, method=method,
                                    started_at=started,
                                    elapsed_ms=max(0., self.clock() - started) * 1000.)
        return result

    def pressure(self, sample):
        result = dict(sample)
        activity = self.snapshot()
        result["callback_activity"] = activity
        active = activity["active"]
        if active is not None:
            result["inflight"] = result.get("inflight", 0) + 1
            result["inflight_ms"] = max(result.get("inflight_ms", 0.), active["elapsed_ms"])
            result["inflight_started_at"] = active["started_at"]
            # The ready queue may be fully profiled, but a callback ahead of it
            # has unknown remaining runtime. Do not predict completion or
            # advertise the running callback as a reduction candidate.
            result.update(inflight_expected_end=None, forecast_complete=False,
                          queued_compute_seconds=None, latest_start_at=None)
            if "compute_window_complete" in result:
                result["compute_window_complete"] = False
        return result
