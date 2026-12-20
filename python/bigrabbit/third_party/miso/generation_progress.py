"""Public output progress, separate from the producer's scheduled input rows."""
from dataclasses import dataclass
import math
import threading
import time


@dataclass(frozen=True)
class Progress:
    prompt_tokens: int
    generated_tokens: int
    observed_at: float
    seconds_per_token: float | None = None
    finished: bool = False

    @property
    def position(self):
        return self.prompt_tokens + self.generated_tokens - 1

    def estimate(self, position, now):
        # Without a measured rate there is no basis for intentional delay.
        if self.finished or self.seconds_per_token is None:
            return now
        return self.observed_at + (position - self.position) * self.seconds_per_token


class GenerationProgress:
    """Short-lock scalar sensor; no GPU operations or scoring on the writer.

    Counts are cumulative for a single output sequence. Call forget only after
    tail scores have drained. A repeated sample does not move its time anchor.
    """
    def __init__(self, *, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._requests = {}
        self._revision = 0

    def update(self, samples, *, observed_at=None):
        """Atomically record (request ID, prompt count, generated count, finished)."""
        samples = tuple(samples)
        clock_now = self.clock()
        if not math.isfinite(clock_now):
            raise ValueError("invalid progress clock")
        with self._lock:
            updates = {}
            for rid, prompt, generated, finished in samples:
                now = clock_now if observed_at is None else observed_at.get(rid, clock_now)
                if type(now) not in (int, float) or not math.isfinite(now) or now < 0 or now > clock_now:
                    raise ValueError("invalid observation timestamp")
                if (not isinstance(rid, str) or not rid or rid in updates or
                        type(prompt) is not int or prompt < 0 or
                        type(generated) is not int or generated < 0 or
                        type(finished) is not bool):
                    raise ValueError("invalid or duplicate request progress")
                old = self._requests.get(rid)
                rate = None if old is None else old.seconds_per_token
                if old is not None:
                    if (prompt != old.prompt_tokens or generated < old.generated_tokens or
                            now < old.observed_at or
                            (old.finished and (not finished or generated != old.generated_tokens))):
                        raise ValueError("request progress must be monotonic; retire before ID reuse")
                    if generated == old.generated_tokens and finished == old.finished:
                        updates[rid] = old
                        continue
                    if generated > old.generated_tokens and old.generated_tokens > 0 and now > old.observed_at:
                        rate = (now - old.observed_at) / (generated - old.generated_tokens)
                updates[rid] = Progress(prompt, generated, now, rate, finished)
            changed = any(self._requests.get(rid) != value for rid, value in updates.items())
            if changed:
                self._requests.update(updates)
                self._revision += 1
            return changed

    def snapshot(self, request_ids):
        with self._lock:
            return self._revision, {rid: self._requests[rid] for rid in set(request_ids)
                                    if rid in self._requests}

    def forget(self, request_ids):
        with self._lock:
            for rid in request_ids:
                if self._requests.pop(rid, None) is not None:
                    self._revision += 1

    def finish(self, request_ids):
        """Cancellation ends known progress without fabricating output tokens."""
        from dataclasses import replace
        with self._lock:
            for rid in request_ids:
                old = self._requests.get(rid)
                if old is not None and not old.finished:
                    self._requests[rid] = replace(old, finished=True)
                    self._revision += 1

    def clear(self):
        with self._lock:
            self._requests.clear()
            self._revision += 1

    def stamp(self, event):
        """Record score-publication freshness, not application read latency."""
        _, samples = self.snapshot((event.req_id,))
        sample = samples.get(event.req_id)
        if sample is None:
            return
        event.delivery_position = sample.position
        event.progress_ts_us = int(sample.observed_at * 1e6)
        event.request_finished_at_score = sample.finished
        if event.end_token > 0:
            event.token_lag = max(0, sample.position - (event.end_token - 1))
            if event.deadline_class == "streaming" and event.deadline_tokens is not None:
                event.token_budget_missed = sample.position >= event.end_token - 1 + event.deadline_tokens
