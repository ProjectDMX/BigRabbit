"""In-memory ring of recent API requests for the desktop Logs tab.

A bounded deque + a monotonic all-time cursor: clients pull incrementally with
``?since=<next_cursor>``. Records are appended by an HTTP middleware; p95 (for /v1/stats)
reads the same ring. Purely in-process — request_logger.py still owns the on-disk JSONL."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field

from starlette.requests import ClientDisconnect

from bigrabbit.metrics_report import format_request
from bigrabbit.utils import init_logger

logger = init_logger(__name__, "FrontendAPI")


@dataclass
class RequestRecord:
    ts: str
    method: str
    path: str
    status: int | None
    model: str | None
    duration_ms: int
    ttft_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    stream: bool | None
    error: str | None
    cached_prompt_tokens: int = 0
    outcome: str = "successful"
    decode_ms: float | None = None
    decode_tps: float | None = None
    prefill_tokens: int | None = None
    prefill_ms: float | None = None
    prefill_tps: float | None = None
    prefill_compute_tps: float | None = None
    id: str | None = None  # the response's own id, for matching a client's turn to this record
    engine: dict | None = None  # summed engine records of its generations
    client_id: str | None = None  # the client's own id for the request, when it sent one
    engine_pending: bool = False  # a generation still owes its terminal reply (and engine report)


class RequestRing:
    def __init__(self, capacity: int = 512) -> None:
        self._buf: "deque[tuple[int, RequestRecord]]" = deque(maxlen=capacity)
        self._next = 0  # all-time monotonic cursor (survives eviction)
        self.outcomes = dict.fromkeys(("successful", "rejected", "failed", "cancelled"), 0)

    def add(self, rec: RequestRecord) -> None:
        self._buf.append((self._next, rec))
        self._next += 1
        self.outcomes[rec.outcome] += 1

    def since(self, cursor: int, limit: int) -> tuple[list[dict], int]:
        """Return records with id >= cursor (up to limit) and the next cursor to poll with.
        If limit truncates the result set, next_cursor is the cursor of the last returned record.
        Only when all matched records are returned may next_cursor be self._next (the all-time count)."""
        matched = [(idx, rec) for idx, rec in self._buf if idx >= cursor]
        out = [asdict(rec) for idx, rec in matched[:limit]]

        # If we got fewer results than matched, we were truncated by limit
        if len(out) < len(matched):
            # next_cursor is the cursor of the last returned record + 1
            last_returned_idx = matched[len(out) - 1][0]
            next_cursor = last_returned_idx + 1
        else:
            # All matched records were returned
            next_cursor = self._next

        return out, next_cursor

    def latencies(self) -> dict:
        records = [rec for _idx, rec in self._buf]
        return {
            "e2e_ms": _latency_summary([rec.duration_ms for rec in records]),
            "ttft_ms": _latency_summary([rec.ttft_ms for rec in records if rec.ttft_ms is not None]),
        }

    def p95_ms(self) -> int:
        return self.latencies()["e2e_ms"]["p95"]

    def ttft_mean_ms(self) -> int:
        return round(self.latencies()["ttft_ms"]["mean"])

    def count(self) -> int:
        return self._next


def _latency_summary(values: list[int]) -> dict:
    values = sorted(values)
    count = len(values)
    return {
        "count": count,
        "mean": round(sum(values) / count, 1) if count else 0,
        **{f"p{p}": values[max(0, math.ceil(p / 100 * count) - 1)] if count else 0
           for p in (50, 95, 99)},
    }


# ------------------------------------------------------------------ module singleton
_RING = RequestRing()


def record_request(rec: RequestRecord) -> None:
    _RING.add(rec)


def requests_since(cursor: int, limit: int) -> tuple[list[dict], int]:
    return _RING.since(cursor, limit)


def requests_p95_ms() -> int:
    return _RING.p95_ms()


def requests_ttft_mean_ms() -> int:
    return _RING.ttft_mean_ms()


def requests_count() -> int:
    return _RING.count()


def reset() -> None:
    """Test helper: clear the singleton ring."""
    global _RING
    _RING = RequestRing()


def request_latencies() -> dict:
    return _RING.latencies()


def request_outcomes() -> dict:
    return {"completed": _RING.count(), **_RING.outcomes}


@dataclass
class GenerationTiming:
    prompt_tokens: int = 0
    output_tokens: int = 0
    prefill_started_at: float | None = None
    prefill_tokens: int | None = None
    first_output_at: float | None = None
    last_output_at: float | None = None
    engine: dict | None = None


@dataclass
class RequestProgress:
    record: RequestRecord
    started: float
    first_token_at: float | None = None
    submitted: bool = False
    open_uids: set[int] = field(default_factory=set)  # submitted, terminal reply not yet seen
    cancelled: bool = False
    response_complete: bool = False
    closed: bool = False
    generations: dict[int, GenerationTiming] = field(default_factory=dict)

    def observe(self, reply, now: float) -> None:
        finished = getattr(reply, "finished", False)
        if finished:
            self.open_uids.discard(reply.uid)
        if reply.engine_record is not None:
            # Re-inserted: the generations' order is then the order their engine reports ended.
            generation = self.generations.pop(reply.uid, None) or GenerationTiming()
            self.generations[reply.uid] = generation
            generation.engine = reply.engine_record
        if self.closed:
            if finished:  # a cancellation's acknowledgement arrives after the record was filed
                self._summarize_engine()
            return
        self.record.prompt_tokens += reply.prompt_tokens_delta
        self.record.cached_prompt_tokens += reply.cached_tokens
        self.record.completion_tokens += reply.completion_tokens_delta
        if reply.prompt_tokens_delta or reply.completion_tokens_delta:
            generation = self.generations.setdefault(reply.uid, GenerationTiming())
            generation.prompt_tokens += reply.prompt_tokens_delta
            if reply.prefill_started_at_s is not None:
                generation.prefill_started_at = reply.prefill_started_at_s
            if reply.prefill_tokens is not None:
                generation.prefill_tokens = reply.prefill_tokens
        if reply.completion_tokens_delta:
            if self.first_token_at is None:
                self.first_token_at = now
            generation.output_tokens += reply.completion_tokens_delta
            if reply.sampled_at_s is not None:
                if generation.first_output_at is None:
                    generation.first_output_at = reply.sampled_at_s
                generation.last_output_at = reply.sampled_at_s
        if reply.error:
            self.record.error = reply.error

    def _summarize_engine(self) -> None:
        records = [g.engine for g in self.generations.values() if g.engine is not None]
        if records:
            self.record.engine = _engine_summary(records, self.started)
        # Only a terminal reply carries the engine report; one without it (a tokenizer
        # error, a dead backend) means none will come.
        self.record.engine_pending = bool(self.open_uids)

    def finish_timing(self) -> None:
        self._summarize_engine()
        outputs = [g for g in self.generations.values() if g.output_tokens]
        self.record.decode_ms, self.record.decode_tps = _speed(
            self.record.completion_tokens,
            [g.last_output_at - g.first_output_at if g.first_output_at is not None else None
             for g in outputs],
        )
        prompts = [g for g in self.generations.values() if g.prompt_tokens]
        if any(g.prefill_tokens is None for g in prompts):
            return
        self.record.prefill_tokens = sum(g.prefill_tokens for g in prompts)
        spans = [g.first_output_at - g.prefill_started_at
                 if g.first_output_at is not None and g.prefill_started_at is not None else None
                 for g in prompts]
        self.record.prefill_ms, self.record.prefill_tps = _speed(self.record.prompt_tokens, spans)
        _, self.record.prefill_compute_tps = _speed(self.record.prefill_tokens, spans)


_ENGINE_SUMS = ("output_tokens", "computed_tokens", "draft_tokens", "accepted_draft_tokens", "graph_steps",
                "eager_steps", "paused", "restored", "recompute")


def _engine_summary(records: list[dict], started: float) -> dict:
    """``records`` in the order they ended: the last one carries the end state."""
    firsts = [r["first_token_at_s"] for r in records if r["first_token_at_s"] is not None]
    last = records[-1]
    return {**{key: sum(r[key] for r in records) for key in _ENGINE_SUMS},
            # The scheduler stamps with the same host monotonic clock as ``started``.
            "first_token_ms": round((min(firsts) - started) * 1000, 3) if firsts else None,
            "controller": last["controller"], "target": last["target"]}


def _short_error(body: bytes) -> str:
    """The message of an error response body (OpenAI, Anthropic or FastAPI validation shape)."""
    try:
        doc = json.loads(body)
    except ValueError:
        return body[:200].decode(errors="replace")
    error = doc.get("error", doc.get("detail", doc)) if isinstance(doc, dict) else doc
    if isinstance(error, dict):
        error = error.get("message", error)
    elif isinstance(error, list):  # FastAPI validation: one entry per field
        error = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error)
    return str(error)[:200]


def correlate(response_id: str | None, client_id: str | None = None) -> str | None:
    """Record the id a generation response carries; returns it."""
    if (progress := current_request.get()) is not None:
        progress.record.id = response_id
        progress.record.client_id = client_id
    return response_id


def _speed(tokens: int, spans: list[float | None]) -> tuple[float | None, float | None]:
    if not spans or any(span is None for span in spans):
        return None, None
    seconds = sum(spans)
    # A positive-work constituent without a measurable interval cannot contribute a speed.
    rate = round(tokens / seconds, 1) if all(span > 0 for span in spans) else None
    return round(seconds * 1000, 6), rate


current_request: ContextVar[RequestProgress | None] = ContextVar("generation_request", default=None)
_GENERATION_PATHS = {"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/generate"}


class RequestMetricsMiddleware:
    """Observe the whole HTTP response; worker messages supply tokens, never SSE chunks."""

    def __init__(self, app, get_state):
        self.app, self.get_state = app, get_state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in _GENERATION_PATHS:
            return await self.app(scope, receive, send)
        state = self.get_state()
        record = RequestRecord(
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            method=scope["method"], path=scope["path"], status=None,
            model=state.config.served_model_name, duration_ms=0, ttft_ms=None,
            prompt_tokens=0, completion_tokens=0, stream=False, error=None,
        )
        progress = RequestProgress(record, time.monotonic())
        context = current_request.set(progress)

        async def observed_receive():
            message = await receive()
            if message["type"] == "http.disconnect" and not progress.response_complete:
                progress.cancelled = True
            return message

        async def observed_send(message):
            if message["type"] == "http.response.start":
                record.status = message["status"]
                headers = dict(message.get("headers", ()))
                record.stream = headers.get(b"content-type", b"").startswith(b"text/event-stream")
            await send(message)
            if message["type"] != "http.response.body":
                return
            if record.error is None and record.status is not None and record.status >= 400:
                record.error = _short_error(message.get("body", b""))
            if not message.get("more_body", False):
                progress.response_complete = True

        try:
            await self.app(scope, observed_receive, observed_send)
        except (asyncio.CancelledError, ClientDisconnect):
            progress.cancelled = not progress.response_complete
            raise
        except Exception as exc:
            record.error = str(exc)
            # Starlette's outer error handler sends the unhandled-error 500.
            if record.status is None:
                record.status = 500
            raise
        finally:
            progress.closed = True
            progress.finish_timing()
            record.duration_ms = int((time.monotonic() - progress.started) * 1000)
            if progress.first_token_at is not None:
                record.ttft_ms = int((progress.first_token_at - progress.started) * 1000)
            if progress.cancelled:
                record.outcome = "cancelled"
            elif record.outcome == "failed":
                pass
            elif record.status is not None and (400 <= record.status < 500 or
                    (record.status == 503 and not progress.submitted)):
                record.outcome = "rejected"
            elif record.error or record.status is None or record.status >= 500:
                record.outcome = "failed"
            else:
                record.outcome = "successful"
            record_request(record)
            logger.info(format_request(asdict(record)))
            current_request.reset(context)
