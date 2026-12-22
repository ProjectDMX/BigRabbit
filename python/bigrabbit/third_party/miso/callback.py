"""Host probe executor: the C++ data plane enqueues and worker threads score.

The P2P (drain) thread calls `submit(...)` which only ENQUEUES (non-blocking,
brief GIL) and returns — probe compute happens on a separate worker thread, off
the capture hot path. (The enqueue still takes the GIL briefly; what's moved off
the hot path is the probe *computation*, not all Python.)

IMPORTANT — tensor ownership: the worker reads each tensor LATER, on another
thread, so it must not alias ring/staging. DMI delivers views of pooled buffers
and reuses a buffer only after its last view is gone (see HookBatch).

Correctness semantics (a hallucination detector must not silently lie):
  * Lifecycle: graceful stop() drains the queue to a sentinel; abort stop()
    discards the rest and counts it (`.discarded`).
  * Backpressure: if a SLICE is dropped (queue full), that request is marked
    tainted and every score it produces is flagged `valid=False` (computed on
    incomplete data). `finalize_request` is NEVER dropped (blocking put).

TAINT GRANULARITY -- two levels, deliberately:

  * KEYED taint `(req_id, act_name, layer_no)` -- filed by every loss source
    that KNOWS which stream was lost. Both C++ drop notices carry hook +
    layer + req_ids (ring/drop_notice.h), and the governor's capture-shrink
    actuator names the layers it switched off, so all of them are keyed.
    A probe is invalid for a request iff one of the keys it SUBSCRIBES to was
    lost, tested with the probe's own `matches()` (so multi-layer and
    any-layer probes resolve correctly).
  * BLANKET taint `req_id` -- for sources that cannot name a stream: the
    Python-queue overflow in `submit()` (the slice is gone before its
    identity is used), the adapter's capture-mask / finalize-barrier give-up
    (`force_invalid`), and the sticky notice-buffer overflow. These invalidate
    EVERY probe on the request, unchanged.

NOT-SELECTED is a FOURTH absence cause, and the only silent one. When a SelectionTable is attached,
A[r,p]=0 means the selector declared that (request, probe) pair off: it emits no
streaming score and no finalize verdict at all -- not even the NaN marker a shed
or a lost pair gets. That is not lying by omission, because the omission is
DECLARED in the table (queryable, snapshot-able) and counted in
`selected_off_slices` / `selected_off_verdicts`. It stays strictly disjoint from
the shed ledger above and from taint: absence here is intentional and
attributable, not degradation and not loss.

Why keyed matters: under sustained overload every request loses SOME
(hook, layer), so a per-request taint drove every probe's verdict to
valid=False even when that probe's own layers arrived intact -- a
class-eviction vs. FIFO shedding comparison measured 0 valid verdicts in all
arms. Keying restores the distinction the shed order exists to create: the
probes whose streams the transport protected keep reporting valid verdicts.
"""
from __future__ import annotations

from bisect import bisect_right
from itertools import groupby
import queue
import math
import threading
import time
from collections import deque, OrderedDict
from dataclasses import dataclass, replace
from types import MappingProxyType
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch

from .probes import HookBatch, LinearProbe, MLPProbe, Probe, Slice
from .registry import RegistryChange, RegistryCommit
from .execution import prepared_program, scoring_type
from .request_index import RequestMap, RequestSet


def _now_us() -> int:
    """steady_clock microseconds -- must be the SAME clock the C++ lane stamps
    with (ring/score_event_queue.h now_us), so the two lanes' lags compare."""
    return int(time.monotonic_ns() // 1000)


from .inline_heads import ScalarScore, head_batches, is_head_act
from .declarations import HEAD_SOURCE as _HEAD_SOURCE


def _program_reads(p, hook, layer):
    """does program p consume captures of (hook, layer)? An in-graph
    monitor reads only its head node's scores, never the hidden rows."""
    inline = getattr(p, "inline_hooks", None)
    if hook in _HEAD_SOURCE:
        return inline is not None and (_HEAD_SOURCE[hook], layer) in inline
    return inline is None and p.matches(hook, layer)


def reads_logit(p):
    """An in-graph linear head whose unpooled logit is already the score."""
    return (type(p) is LinearProbe and p.pooling == "last"
            and isinstance(p._score, ScalarScore) and p._score.score_space == "logit")


def _program_observation(p, s):
    """The observation program p consumes from slice s, or None ."""
    inline = getattr(p, "inline_hooks", None)
    if s.act_name in _HEAD_SOURCE:
        physical = (_HEAD_SOURCE[s.act_name], s.layer_no)
        if inline is None or physical not in inline:
            return None
        from dataclasses import replace as _replace
        return _replace(s, act_name=physical[0])
    if inline is not None or not p.matches(s.act_name, s.layer_no):
        return None
    return s


@dataclass
class ScoreEvent:
    req_id: str
    probe: str
    act_name: str
    layer_no: int
    start_token: int
    end_token: int
    score: float
    valid: bool = True  # False if this request lost capture data (dropped slice)
    # Freshness telemetry (steady-clock us): score_ts_us - capture_ts_us is the
    # end-to-end lag from the capture becoming host-visible to the verdict
    # existing. 0 (never None) = unknown -- a None default would silently break
    # getattr(ev, name, fallback) consumers.
    capture_ts_us: int = 0
    score_ts_us: int = 0
    # PolicySpec.deadline_class of the probe that produced this event
    # ("streaming" | "request_boundary" | "best_effort"). "" (never None) =
    # unknown/ad-hoc probe -- a None default would break
    # getattr(ev, "deadline_class", fallback) consumers at a distance.
    deadline_class: str = ""
    # True when this verdict was DELIBERATELY not computed: the governor's shed
    # ladder had this probe's deadline class switched off (see governor.py).
    # Always paired with valid=False and a NaN score -- a shed verdict is
    # counted and attributed, never silently absent. Distinct from valid=False
    # caused by lost capture, which is a failure, not a policy.
    shed: bool = False
    monitor_version: int = 0  # increments when a removed name is registered again
    absence_reason: str = ""  # capture_overload, execution_overload, incomplete_overload
    ready_ts_us: int = 0
    execution_start_ts_us: int = 0
    execution_end_ts_us: int = 0
    budget_missed: bool = False  # optional deployment ready-to-score budget
    deadline_tokens: int | None = None  # capture-time streaming declaration
    delivery_position: int | None = None  # latest publicly reported output position
    progress_ts_us: int = 0
    token_lag: int | None = None
    token_budget_missed: bool | None = None  # None means not measured/applicable
    request_finished_at_score: bool | None = None
    incarnation: int = 0  # session-local admission serial, zero for standalone producers


@dataclass(frozen=True)
class ScorePage:
    """Incremental delivery within one ScoreStore lifetime.

    missed counts evicted events in the global stream, even for request-filtered
    reads. It reports a delivery gap, not missing captures or invalid scores.
    next_cursor advances over inspected nonmatching events as well.
    """

    events: tuple[ScoreEvent, ...]
    next_cursor: int
    missed: int
    incarnation: int | None = None

    def render(self, *, session=None, complete=None):
        """Join store-time fragments; no dataclass walks on delivery loops."""
        import json
        metadata = {"next_cursor": self.next_cursor, "missed": self.missed}
        if self.incarnation is not None:
            metadata["incarnation"] = self.incarnation
        if complete is not None:
            metadata["complete"] = complete
        if session is not None:
            metadata["session"] = session
        return (b'{"events":['+b','.join(_score_json(e) for e in self.events)+b'],'+
                json.dumps(metadata, separators=(",", ":")).encode()[1:])


_SCORE_FIELDS = None
_SCORE_ENCODE = None


def _score_json(event):
    fragment = getattr(event, "_json_fragment", None)
    if fragment is None:
        global _SCORE_FIELDS, _SCORE_ENCODE
        if _SCORE_FIELDS is None:
            import json
            from dataclasses import fields
            _SCORE_FIELDS = tuple(f.name for f in fields(ScoreEvent))
            _SCORE_ENCODE = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode
        values = vars(event) if type(event) is ScoreEvent else None
        if values is not None and all(name in values for name in _SCORE_FIELDS):
            # Same bytes as json_values over fields(): only non-finite floats
            # change (to null), and ScoreEvent fields are scalars or None.
            values = {name: values[name] for name in _SCORE_FIELDS}
            for name, value in values.items():
                if type(value) is float:
                    if not math.isfinite(value):
                        values[name] = None
                elif value is not None and type(value) not in (str, int, bool):
                    values = None
                    break
        else:
            values = None
        if values is None:
            import json
            from dataclasses import fields
            from .serving import json_values
            fragment = json.dumps(json_values({f.name: getattr(event, f.name) for f in fields(event)}),
                                  separators=(",", ":"), allow_nan=False).encode()
        else:
            fragment = _SCORE_ENCODE(values).encode()
        event._json_fragment = fragment
    return fragment


class _RequestScoreIndex:
    """Sorted sequence IDs with amortized O(1) append/oldest eviction.

    Compaction keeps storage below twice the live entries; empty indexes are
    removed by ScoreStore. Binary search never inspects another request's data.
    """
    __slots__ = ("sequences", "start")

    def __init__(self):
        self.sequences, self.start = [], 0

    def discard_first(self):
        self.start += 1
        if self.start * 2 >= len(self.sequences):
            del self.sequences[:self.start]
            self.start = 0


_RECORD_FIELDS = None


def _record_fields():
    global _RECORD_FIELDS
    if _RECORD_FIELDS is None:
        from dataclasses import fields
        _RECORD_FIELDS = tuple(f.name for f in fields(ScoreEvent))
    return _RECORD_FIELDS


def _score_record(ev):
    """A published event as the store retains it: a tuple of atomic values.

    (req_id, probe, JSON fragment, field-row blob or None, row index, incarnation, then
    the field values when there is no blob), one flat tuple: a tuple of
    str/bytes/int/float/bool/None leaves the cycle collector's generations
    at its first pass (a nested tuple would keep its parent tracked until
    the next full collection), so a history of
    millions of scores adds no full-collection traversal (a retained
    ScoreEvent per score made host-process full collections pause for
    hundreds of ms and grow with the history, holding the interpreter lock).
    Host scoring-process events keep their children's pickled field rows
    (one blob per child result) instead of materialized values.
    """
    fragment = _score_json(ev)
    state = vars(ev)
    packed = state.get('_packed')
    if packed is not None:
        rows = packed.rows
        if rows is None:
            return (ev.req_id, ev.probe, fragment, packed.blob, state['_index'], ev.incarnation)
        return (ev.req_id, ev.probe, fragment, None, -1, ev.incarnation, *rows[state['_index']])
    values = None
    if type(ev) is ScoreEvent:
        try:
            values = tuple(map(state.__getitem__, _record_fields()))
        except KeyError:
            values = None
    if values is None or not all(type(v) in _ATOMIC for v in values):
        # Subclasses or non-scalar fields: read every field through the object.
        values = tuple(getattr(ev, name) for name in _record_fields())
    return (ev.req_id, ev.probe, fragment, None, -1, ev.incarnation, *values)


_ATOMIC = frozenset((str, int, float, bool, type(None)))


class _RecordRows:
    """Decoded field rows of recently read scoring-process blobs (bounded)."""
    def __init__(self, capacity=64):
        self.capacity, self.entries, self.lock = capacity, OrderedDict(), threading.Lock()

    def packed(self, blob):
        from .host_workers import _PackedFields
        key = id(blob)
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None and entry.blob_ref is blob:
                self.entries.move_to_end(key)
                return entry
            entry = _PackedFields(blob)
            entry.blob_ref = blob  # Keeps the id valid while cached.
            self.entries[key] = entry
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
            return entry


_ROWS = None
_LAZY_TYPE = None


def _record_rows(blob):
    global _ROWS
    if _ROWS is None:
        _ROWS = _RecordRows()
    return _ROWS.packed(blob)


def _record_event(record):
    """A fresh ScoreEvent for a retained record (equal to the published one).

    Delivery pages read only identity and the fragment; a scoring-process
    record's other fields decode from its blob only when accessed.
    """
    global _LAZY_TYPE
    rid, probe, fragment, blob, index = record[:5]
    if blob is not None:
        if _LAZY_TYPE is None:
            from .host_workers import _lazy_event_type
            _LAZY_TYPE = _lazy_event_type()
        event = object.__new__(_LAZY_TYPE)
        state = event.__dict__
        state['req_id'], state['probe'] = rid, probe
        state['_blob'], state['_index'] = blob, index
    else:
        event = object.__new__(ScoreEvent)
        state = event.__dict__
        state.update(zip(_record_fields(), record[6:]))
    state["incarnation"] = record[5]
    state['_json_fragment'] = fragment
    state['_configuration_bound'] = state['_capture_bound'] = True
    return event


class ScoreStore:
    """Thread-safe bounded latest-score cache and independent stream history.

    Written by the worker thread, read by metrics and independent application
    subscribers. Incremental readers never remove events from shared history.
    latest() retains the most recently updated (request, probe) pairs, not an
    archive of every completed request. Evicting this auxiliary cache does not
    remove stream events, taint scores, or change cursor/gap accounting.

    Global pages use direct sequence lookup. Request-filtered pages cost
    O(log R + K), where R is that request's retained events and K is the page
    length, instead of scanning H global events while holding the producer lock.
    Absent/caught-up request queries cost O(1). All indexes obey history eviction.
    """

    def __init__(self, history: int = 1024, *, latest_capacity: int = 65536):
        if isinstance(history, bool) or not isinstance(history, int) or history < 0:
            raise ValueError("history must be a nonnegative integer")
        if type(latest_capacity) is not int or latest_capacity < 0:
            raise ValueError("latest_capacity must be a nonnegative integer")
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._waiters = 0
        self._sequence = 0
        self._latest: OrderedDict[tuple[str, str], ScoreEvent] = OrderedDict()
        self._latest_capacity = latest_capacity
        self._latest_evicted = 0
        # deque(maxlen): O(1) eviction on the egress thread — the list re-slice
        # here cost 1.72 us/event and capped the C++ lane at K~100 probes
        #.
        self._history: deque[ScoreEvent] = deque(maxlen=history)
        self._cap = history
        self._by_sequence: dict[int, ScoreEvent] = {}
        self._by_request: dict[tuple[str, int], _RequestScoreIndex] = {}
        self._active_runs = {}
        self._current = {}
        self._latest_keys = {}
        self._serial = 0
        self._subscribers = {}
        self._forward = None

    def begin(self, req_id, incarnation=None):
        """Bind scores before admission. The first rank open joins this run."""
        with self._lock:
            if req_id in self._active_runs:
                current = self._active_runs[req_id]
                if incarnation is not None and incarnation != current:
                    raise ValueError("request incarnation already active")
                return current
            if incarnation is None:
                incarnation = self._serial + 1
            if type(incarnation) is not int or incarnation <= self._current.get(req_id, 0):
                raise ValueError("stale request incarnation")
            self._advance(req_id, incarnation)
            self._active_runs[req_id] = incarnation
            return incarnation

    def _advance(self, req_id, incarnation):
        self._serial = max(self._serial, incarnation)
        self._current[req_id] = incarnation
        for key in self._latest_keys.pop(req_id, ()):
            del self._latest[key]

    def finish(self, req_id, incarnation=None):
        with self._lock:
            if incarnation is None or incarnation == self._active_runs.get(req_id):
                self._active_runs.pop(req_id, None)
                self._prune_run(req_id)

    def _prune_run(self, rid):
        if (rid not in self._active_runs and rid not in self._latest_keys
                and (rid, self._current.get(rid)) not in self._by_request):
            self._current.pop(rid, None)

    def subscribe(self, req_id, loop, event):
        """Wake an asyncio reader from put(); no blocked thread per subscriber."""
        key = (loop, event)
        with self._lock:
            self._subscribers.setdefault(req_id, {})[key] = False
        def unsubscribe():
            with self._lock:
                readers = self._subscribers.get(req_id)
                if readers is not None:
                    readers.pop(key, None)
                    if not readers:
                        del self._subscribers[req_id]
        return unsubscribe

    def _wake_subscriber(self, req_id, key):
        with self._lock:
            readers = self._subscribers.get(req_id)
            if readers is None or key not in readers:
                return
            readers[key] = False
        key[1].set()

    def put(self, ev: ScoreEvent) -> None:
        self.put_many((ev,))

    def put_many(self, events, packed=None) -> None:
        """Publish events in order under one producer-lock acquisition.

        ``packed`` (host scoring processes): the same events as the pickled
        host_workers._pack_batch payload, forwarded as-is when mirroring.

        Worker-owned events are immutable after publication; the store keeps
        their atomic records (_score_record) and returns fresh equal events.
        """
        # Admission and retirement fence the worker's publication. Bind the
        # host serial here as individual ranks have independent counters.
        events = list(events)
        with self._lock:
            runs = {ev.req_id: self._current.get(ev.req_id, 0) for ev in events}
        for ev in events:
            run = runs[ev.req_id]
            if type(ev.incarnation) is not int or ev.incarnation < 0:
                raise ValueError("invalid score incarnation")
            if run and not ev.incarnation:
                ev.incarnation = run
                fragment = vars(ev).get("_json_fragment")
                if fragment is not None:
                    # The child renders the unbound serial last. Preserve lazy
                    # field decoding, with a full render for other encoders.
                    if fragment.endswith(b'"incarnation":0}'):
                        ev._json_fragment = fragment[:-2] + str(run).encode() + b'}'
                    else:
                        del ev._json_fragment
        records = [_score_record(ev) for ev in events]
        with self._lock:
            if any(self._current.get(rid, 0) != run for rid, run in runs.items()):
                raise ValueError("score publication crossed admission")
            for record in records:
                rid, run = record[0], record[5]
                # Standalone producers can publish an explicit newer serial.
                # During admission only the lifecycle owner can change it.
                if run < runs[rid] or run != self._active_runs.get(rid, run):
                    raise ValueError("stale score incarnation")
                runs[rid] = run
            for record in records:
                self._insert(record)
            forward = self._forward
            if forward is not None:
                # Under the producer lock: the forwarded order is this store's order.
                if packed is not None:
                    forward.publish_packed(packed, len(records))
                else:
                    forward.publish_records(records)
            if self._waiters:
                self._available.notify_all()

    def set_forward(self, forward):
        """Mirror every later publication, in order, to ``forward``
        (score_process.ScoreProcess) or stop mirroring (None)."""
        with self._lock:
            self._forward = forward

    def _insert(self, ev):
        req_id = ev[0]
        run = (req_id, ev[5])
        if ev[5] and self._current.get(req_id) != ev[5]:
            self._advance(req_id, ev[5])
        if self._latest_capacity:
            key = (req_id, ev[1])
            self._latest_keys.setdefault(req_id, set()).add(key)
            self._latest[key] = ev
            self._latest.move_to_end(key)
            if len(self._latest) > self._latest_capacity:
                old, _ = self._latest.popitem(last=False)
                keys = self._latest_keys[old[0]]
                keys.remove(old)
                if not keys:
                    del self._latest_keys[old[0]]
                    self._prune_run(old[0])
                self._latest_evicted += 1
        self._sequence += 1
        if self._cap:
            if len(self._history) == self._cap:
                expired = self._history[0][0], self._history[0][5]
                del self._by_sequence[self._sequence - self._cap]
                index = self._by_request[expired]
                index.discard_first()
                if not index.sequences:
                    del self._by_request[expired]
                    if expired[0] != req_id:
                        self._prune_run(expired[0])
            self._by_sequence[self._sequence] = ev
            index = self._by_request.get(run)
            if index is None:
                index = self._by_request[run] = _RequestScoreIndex()
            index.sequences.append(self._sequence)
        self._history.append(ev)
        if not self._cap and not self._latest_capacity:
            self._prune_run(req_id)
        readers = self._subscribers.get(req_id)
        if readers:
            for key, pending in readers.items():
                if not pending:
                    readers[key] = True
                    key[0].call_soon_threadsafe(self._wake_subscriber, req_id, key)

    def latest(self) -> dict[tuple[str, str], ScoreEvent]:
        with self._lock:
            records = dict(self._latest)
        return {key: _record_event(record) for key, record in records.items()}

    def retention_stats(self):
        """Auxiliary-cache eviction is distinct from stream delivery gaps."""
        with self._lock:
            return {"latest_entries": len(self._latest),
                    "latest_capacity": self._latest_capacity,
                    "latest_evicted": self._latest_evicted,
                    "history_entries": len(self._history), "history_capacity": self._cap,
                    "published": self._sequence}

    def snapshot(self, req_id: str | None = None, *, incarnation=None) -> list[ScoreEvent]:
        with self._lock:
            if req_id is None:
                records = list(self._history)
            else:
                run = (req_id, self._current.get(req_id, 0) if incarnation is None else incarnation)
                index = self._by_request.get(run)
                if index is None:
                    return []
                records = [self._by_sequence[s] for s in index.sequences[index.start:]]
        return [_record_event(record) for record in records]

    def read(self, after: int = 0, *, req_id: str | None = None,
             limit: int = 256, timeout: float = 0.0, incarnation=None) -> ScorePage:
        """Read after a session-local cursor without consuming other readers' data.

        Zero starts at the beginning; an expired cursor returns retained events
        plus an explicit global gap count. A future cursor is an error. At most
        limit matching events are returned; resume with next_cursor unchanged
        between calls, using the same request filter. Optional bounded waiting
        ends on any new event (including another request), or on timeout.
        This does not wait for a larger scoring batch or block the producer on
        a slow subscriber. Stream completion is owned by the serving lifecycle.
        """
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise ValueError("after must be a nonnegative integer")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        with self._available:
            if req_id is not None and incarnation is None:
                incarnation = self._current.get(req_id, 0)
            run = req_id, incarnation
            if after > self._sequence:
                raise ValueError("cursor is ahead of this score stream")
            if after == self._sequence and timeout:
                self._waiters += 1
                try:
                    self._available.wait_for(lambda: self._sequence > after,
                                             timeout=timeout)
                finally:
                    self._waiters -= 1
            if after == self._sequence:
                # An up-to-date subscriber need not scan retained history on
                # each serving step (or after an empty bounded wait).
                return ScorePage((), after, 0, incarnation)
            oldest = self._sequence - len(self._history) + 1
            missed = max(0, oldest - 1 - after)
            cursor = max(after, oldest - 1)
            if req_id is None:
                sequences = range(cursor + 1, min(self._sequence, cursor + limit) + 1)
            else:
                index = self._by_request.get(run)
                if index is None or index.sequences[-1] <= cursor:
                    return ScorePage((), self._sequence, missed, incarnation)
                first = bisect_right(index.sequences, cursor, lo=index.start)
                sequences = index.sequences[first:first + limit]
            records = [self._by_sequence[s] for s in sequences]
            # Preserve the old cursor contract: a full page stops exactly at
            # its last match; a shorter page consumes trailing nonmatches too.
            cursor = sequences[-1] if len(records) == limit else self._sequence
        return ScorePage(tuple(map(_record_event, records)), cursor, missed, incarnation)


_SENTINEL = object()  # graceful-stop marker


@dataclass
class _Finalize:
    req_id: str
    force_invalid: bool = False  # adapter gave up (barrier timeout / sink error)


class _FinalizeAll:
    """Finalize every request currently tracked (processed on the worker thread
    so it can't race per-slice state). Used when request boundaries aren't known
    to the caller but a generation batch has fully drained."""


class _ScoringBarrier:
    """Acknowledge delivered inputs, scores and earlier completion controls."""

    def __init__(self, on_ready):
        self.on_ready = on_ready
        self.done = threading.Event()
        self.error = None

    def execute(self, flush):
        try:
            flush(force=True)
            if self.on_ready is not None:
                self.on_ready()
        except Exception as exc:
            self.error = exc
        finally:
            self.done.set()


# DropNotice rank -> deadline class. Mirrors governor.RANK_CLASS, spelled here so
# the worker's drop ledger does not import the governor (which may not be in use).
_RANK_CLASS = {0: "streaming", 1: "request_boundary", 2: "best_effort",
               255: "unranked"}


def _deadline_of(probe) -> str:
    """The probe's declared deadline class, "" when it carries none (ad-hoc
    probes built outside policy_bank.load). Never None -- see ScoreEvent."""
    return getattr(probe, "deadline_class", "") or ""


def _iter_batch_slices(b: HookBatch, prompt_lengths=None, segment_rows=None):
    """Reconstruct the per-request Slice views of a HookBatch.

    Request j's view is `tensor[dim0 : dim0 + (db_end - db_start)]`, uniform
    across hook kinds -- FINAL_LOGITS carries db_end-db_start==1 and
    dim0==orig_position, so the same formula selects its single logit row. Views
    ALIAS the transport pool buffer; the copy-out contract (HookBatch/on_slice
    docstrings) applies to anything a probe retains."""
    # Segments are CPU metadata. Materialize once per handoff instead of
    # allocating three scalar tensor views for every request in the batch.
    seg = b.segments.tolist() if segment_rows is None else segment_rows
    for j, rid in enumerate(b.req_ids):
        dim0, db_s, db_e = map(int, seg[j][:3])
        n = db_e - db_s
        if n <= 0:
            continue
        view = b.tensor[dim0:dim0 + n]
        yield Slice(b.model_id, b.shard_rank, rid, b.act_name, b.layer_no,
                    db_s, db_e, view,
                    None if prompt_lengths is None else prompt_lengths.get(rid),
                    b.capture_lease, b.capture_ts_us)


def _replace_rows(b: HookBatch, tensor, rows):
    """``b`` restricted to ``rows`` = [(request ID, [dim0, start, end, orig])]."""
    return replace(b, tensor=tensor, req_ids=[rid for rid, _ in rows],
                   segments=torch.tensor([list(map(int, row)) for _, row in rows],
                                         dtype=torch.int32).reshape(-1, 4))


class _HeldBatchRows:
    """One request's rows of a HookBatch, owned while its round is undecided.

    Keeps the batch metadata (hook identity, capture lease, timestamps) but
    not the transport view: the rows are a private copy."""
    __slots__ = ("template", "rid", "tensor", "start", "orig")

    def __init__(self, b, rid, tensor, start, orig):
        self.template = replace(b, tensor=tensor[:0], req_ids=[], segments=b.segments[:0])
        self.rid, self.tensor, self.start, self.orig = rid, tensor, start, orig

    def materialize(self, pieces):
        out = []
        for lo, hi in pieces:
            rows = self.tensor[lo - self.start:hi - self.start]
            out.append(_replace_rows(self.template, rows, [(self.rid, [0, lo, hi, self.orig])]))
        return out


class _HeldSlice:
    __slots__ = ("slice",)

    def __init__(self, s):
        self.slice = s

    def materialize(self, pieces):
        s = self.slice
        return [s if (lo, hi) == (s.start_token, s.end_token) else s.at_positions(lo, hi)
                for lo, hi in pieces]


class _HeldRows:
    """One request's undecided rows of every hook in a step.

    Holds the handoff's tensors, not copies, so their pooled buffers stay in use
    until the round is decided."""
    __slots__ = ("hooks", "rid", "offset")

    def __init__(self, hooks, rid, offset):
        self.hooks, self.rid, self.offset = hooks, rid, offset

    def materialize(self, pieces):
        return [(self.hooks, (self.rid, self.offset + lo, lo, hi)) for lo, hi in pieces]


class _CompletionBatch(list):
    """Bound completion assembly before admission to the ready queue.

    The next input's size is unknown until its program prepares it. Hand off a
    full chunk before invoking another program, limiting staged payload to less
    than max_bytes plus one input. This is not a bound on arbitrary probe state.
    """
    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        self.nbytes = 0

    def append(self, item):
        ev, ready, _ = item
        if ready is not None and not ev.ready_ts_us:
            ev.ready_ts_us = int(self.worker._scoring_buffer.clock() * 1e6)
        # A chunk may span completion views, and may be handed off while the
        # next request's view is active. Bind the original generation now.
        self.worker._stamp_configuration(ev)
        if not getattr(ev, "_capture_bound", False):
            ev.capture_ts_us = ev.capture_ts_us or self.worker._capture_timestamp
            ev._capture_bound = True
        super().append(item)
        if ready is not None:
            self.nbytes += ready.tensor.numel() * ready.tensor.element_size()
        stats = self.worker._scoring_buffer.stats
        stats["peak_completion_staging_bytes"] = max(stats["peak_completion_staging_bytes"], self.nbytes)
        stats["peak_completion_staging_tasks"] = max(stats["peak_completion_staging_tasks"], len(self))

    def flush_if_full(self):
        cfg = self.worker._scoring_buffer.config
        if len(self) >= cfg.max_tasks or self.nbytes >= cfg.max_bytes:
            # Outside the program's try/except: admission failures must not be
            # misreported as probe errors, or retry already delivered inputs.
            self.worker._finish_scores(self)
            self.clear()
            self.nbytes = 0
            self.worker._scoring_buffer.stats["completion_staging_flushes"] += 1


class ProbeWorker:
    """Enqueue front-end (SubmitFn) + worker thread that runs the probes.

    Usage:
        worker = ProbeWorker(probes=[...], on_score=on_score)
        # hand `worker` to the DMI engine as its batch sink (see vllm_wiring)
        ...
        worker.finalize_request(req_id)   # request ended (pooled probes; never dropped)
        ...
        worker.stop()                     # graceful: drains queued slices first
    """

    def __init__(
        self,
        probes: list[Probe],
        store: Optional[ScoreStore] = None,
        on_score: Optional[Callable[[ScoreEvent], None]] = None,
        queue_max: int = 1024,
        ring_sink: Any = None,
        batch_sink: bool = False,
        selection: Any = None,
        compute_batching: bool = False,
        declarations=None,
        scoring_config=None,
        capture_budget=None,
        scoring_batching: bool = True,
        batch_accumulation: bool = True,
        speculative: bool = False,
        stage_rows=None,
    ):
        self.stage_rows = stage_rows
        # miso.Monitor objects carry their own declarations.
        from .monitor import Monitor
        if any(isinstance(p, Monitor) for p in probes):
            declared = dict(declarations or {})
            for m in probes:
                if isinstance(m, Monitor):
                    if m.name in declared:
                        raise ValueError(f"{m.name}: declared both by its Monitor and in declarations")
                    declared[m.name] = m.declaration
            probes = [m.scorer if isinstance(m, Monitor) else m for m in probes]
            declarations = declared
        # Live probe names must be unique; reused names receive new generations.
        # Duplicate names within one bank would share/overwrite state.
        names = [p.name for p in probes]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            raise ValueError(f"probe names must be unique; duplicates: {dups}")

        self.probes = probes
        self._registry_lock = threading.RLock()
        self._registry_version = 0
        self._monitor_generations = dict.fromkeys(names, 0)
        self._request_progress = {}
        self._incomplete_monitors = RequestSet()
        self._generation_losses = RequestSet()
        self._pressure_gaps = RequestMap()  # (request, monitor, generation) -> first missing position
        self._capture_shed_classes = frozenset()
        self._compute_shed = frozenset()
        self._compute_shed_groups = []
        self._pressure_notices = deque()
        self._pressure_notice_cap = 4096
        self.pressure_notices_lost = 0
        self.capture_omitted_positions = 0
        self.execution_omitted_positions = 0
        self._pressure_active_layers = ()
        self._retired_generations = set()
        self._retired_programs = {}
        self._pending_completions = {}
        self._registry_class_entries = None
        self._registry_queue_policy = None
        self._registry_log = deque(maxlen=256)
        self._capture_epochs = None
        self._capture_view = None  # consumer-thread scope, never producer-owned
        self._capture_timestamp = 0
        self.capture_epoch_skipped_steps = 0
        from .declarations import DeclaredMonitors
        self.declared_monitors = (DeclaredMonitors(probes, declarations)
                                  if declarations is not None else None)
        self._capture_budget = None
        self._capture_capacity_reader = None
        self._capture_capacity_drainer = None
        self._capture_drain_requests = 0
        self._capture_forecast_drains = 0
        self._capture_forecast_pressure_steps = 0
        self._streaming_capture_epoch = 0
        self._streaming_flush_epoch = 0
        self._streaming_drain_requests = 0
        self._streaming_drain_attempts = 0
        self._streaming_drain_failures = 0
        self._streaming_drain_error = ""
        self._capture_row_bytes = None
        self._capture_max_segments = None
        self._capture_budget_last = None
        self._capture_budget_steps = 0
        self._capture_budget_reduced_steps = 0
        self.set_capture_budget(capture_budget)
        if self.declared_monitors is not None:
            from .selection import SelectionTable
            if selection is None:
                selection = SelectionTable(names, allow_empty=True)
            elif selection.known_names != frozenset(names):
                raise ValueError("selection table and declared monitor bank differ")
            for p in probes:
                deadline = self.declared_monitors.declarations[p.name].deadline
                p.deadline_class, p.deadline_tokens = deadline.kind, deadline.tokens
        from .execution import BatchedScorer
        self._scorer = BatchedScorer(batching=scoring_batching) if compute_batching else None
        if scoring_config is not None and self._scorer is None:
            raise ValueError("scoring configuration requires compute batching")
        from .scoring_buffer import ScoringBuffer
        from .generation_progress import GenerationProgress
        self.generation_progress = GenerationProgress()
        self._scoring_buffer = (ScoringBuffer(self._scorer, self._emit, scoring_config)
                                if self._scorer is not None else None)
        if self._scoring_buffer is not None:
            self._scoring_buffer.progress = self.generation_progress
        self._scoring_defer = 0
        from .callback_activity import CallbackActivity
        self._callback_activity = CallbackActivity()
        if self._scorer is not None:
            self._scorer.activity = self._callback_activity
        self.store = store or ScoreStore()
        # A distributed host binds the admission serial before rank opens.
        # Its scoring children only forward events and have no local store.
        self._local_score_runs = {} if isinstance(self.store, ScoreStore) else None
        self.on_score = on_score
        # NOTE: bounds ITEM count, not bytes — each item holds a cloned
        # activation, so keep this modest (TODO: bound by bytes).
        self._q: "queue.Queue" = queue.Queue(maxsize=queue_max)
        # C++ queue mode: when set, slices arrive via a C++ SliceQueue (GIL-free
        # p2p push); self._q then carries ONLY control items (finalize/stop). When
        # None, self._q carries both slices (legacy callable-sink path) and
        # control items. `ring_sink` is exposed so the DMI adapter passes the C++
        # queue to the RingEngine while still calling finalize_request on us.
        # CRITICAL: only SET the attribute in C++ queue mode. The adapter probes
        # `getattr(sink, "ring_sink", sink)` — a ring_sink=None attribute makes
        # it hand RingEngine a None sink (null/benchmark mode: every slice
        # silently discarded).
        self._ring_sink = ring_sink
        # batch-submit mode: ring_sink is a C++ BatchQueue draining
        # HookBatches (one per hook per step) instead of a SliceQueue draining
        # per-request slices. The worker reconstructs per-request slice views.
        self._batch_sink = batch_sink
        if ring_sink is not None:
            self.ring_sink = ring_sink  # public alias: ONLY in C++ queue mode
        # per-(req_id, probe, generation) state — touched ONLY by the worker
        # thread (no lock needed).
        self._state = RequestMap()
        # Batched accumulation: a stateful per-token program may consume one
        # HookBatch for all selected requests at once. Each live request owns a
        # dense slot for its lifetime; programs index their columns by it.
        if type(batch_accumulation) is not bool:
            raise ValueError("batch_accumulation must be boolean")
        self._batch_accumulation = batch_accumulation
        # Set only by host scoring processes (host_workers > 1): their probe
        # set and declarations are fixed for the process lifetime, so hook
        # routing and catalog preparation plans may be memoized there.
        self._static_routing = False
        self._hook_probes = {}
        self._catalog_plans = {}
        self._hook_select = {}
        self._pending_off = {}  # hook -> [live slices, fired counts, routed names]
        self._request_slots: dict = {}
        self._free_slots: list = []
        self._slot_count = 0
        self._accum_cache: dict = {}      # rid -> {monitor: (generation, state, coverage, slot)}
        self._supports_cache: dict = {}   # id(probe) -> scorer.supports(probe); cleared on registry change
        self.accumulated_batches = 0      # (HookBatch, program) pairs taken whole
        self.accumulated_requests = 0     # request rows folded into those pairs
        self._input_coverage = RequestMap()
        self._prompt_lengths: dict[str, int] = {}
        self._request_generations = {}
        self._next_request_generation = 0
        self._resolved_positions = RequestMap()  # (request, monitor, generation) -> absolute position
        self._positions_revision = 0  # Bumped by resolve_positions; read by host scoring processes.
        self._position_bindings = RequestMap()  # shared with bounded probe history
        self._thread: Optional[threading.Thread] = None
        self._stop_requested = False
        self._abort = threading.Event()
        self.dropped = 0    # slices dropped on full queue (backpressure)
        self.discarded = 0  # items abandoned by an abort stop()
        # BLANKET taint: req_ids whose loss cannot be attributed to a stream
        # (Python-queue overflow, capture mask, sticky notice overflow). Every
        # probe on such a request is invalid.
        self._tainted: set[str] = set()
        # KEYED taint (#11): req_id -> {(act_name, layer_no)} that this request
        # lost. A probe is invalid for the request only if it SUBSCRIBES to one
        # of these streams (tested with probe.matches, so multi-layer/any-layer
        # probes resolve correctly). Cleared with the request at finalize.
        self._tainted_keys: dict[str, set] = {}
        # Safety valve: keyed taint is bounded by in-flight requests, but a
        # request that never finalizes would leak. Past the cap the keyed set
        # is COLLAPSED into the blanket set (over-taint, the safe direction)
        # and the collapse is counted rather than silent.
        self._TAINT_KEYS_CAP = 65536
        self._taint_key_count = 0
        self.taint_keys_collapsed = 0
        # Capture-hole taints filed from ANOTHER thread (the governor's rung-3
        # capture-shrink actuator). Applied on the worker thread, which owns
        # `_state`, at the next attribution barrier -- see taint_layers().
        self._pending_hole_taints: list = []
        self.capture_hole_taints = 0          # keys this path ADDED
        self.capture_hole_taints_applied = 0  # (request x layer) the holes covered
        self._lock = threading.Lock()
        # -- C++ drop attribution (ring/drop_notice.h) ------------------------ #
        # The C++ SliceQueue/BatchQueue shed load on overflow. They COUNT the
        # drop and now also ATTRIBUTE it: each drop files a notice naming the
        # req_ids that lost data. We poll those notices and taint exactly those
        # requests, so their verdicts finalize valid=False instead of silently
        # claiming valid=True over incomplete data. Before this, the dominant
        # (batch) path was silent -- 9.1% of HookBatches dropped under a
        # measured burst, none of them attributed.
        self.cpp_drop_notices = 0     # notices consumed
        self.cpp_drop_items = 0       # HookBatches/slices the C++ side shed
        self.cpp_drop_reqs = 0        # (req_id x notice) taints applied
        self.cpp_drop_notices_lost = 0  # notices the notice buffer itself shed
        self.cpp_drop_taint_all_windows = 0  # sticky-overflow windows entered
        # Bounded record of WHICH requests were attributed a loss -- the
        # evidence surface for "counted AND attributed" (a count alone is what
        # this change exists to move past). Oldest entries are trimmed, and the
        # trim is itself counted, so this list never becomes a silent sampler.
        self._drop_attributed: list[str] = []
        self._DROP_ATTRIBUTED_CAP = 4096
        self.cpp_drop_reqs_untracked = 0  # attributed but trimmed from the list
        # ...and WHICH STREAM each of them lost, kept past finalize so a gate
        # can ask "was THIS probe's layer among the losses for THIS request?".
        # Bounded by request count; trims counted like the list above.
        self._drop_attributed_keys: dict[str, set] = {}
        self.cpp_drop_keys = 0            # distinct (req, act, layer) taints
        self.cpp_drop_reqs_keys_untracked = 0
        # WHO lost what, rebuilt from the notices as they are consumed (the
        # notices are cleared by the drain, so this is their only durable form).
        # by_class keys off the notice's deadline-class rank -- the loss
        # breakdown reported per deadline class; by_layer/by_source keep the same loss sliced by stream
        # and by refusal-vs-eviction.
        self.cpp_drop_by_class: dict = {}
        self.cpp_drop_by_layer: dict = {}
        self.cpp_drop_by_source: dict = {}
        # Sticky fail-safe: set when the C++ notice buffer itself saturated, so
        # the identity of the losers is unknown. While set, EVERY request the
        # worker touches is tainted ("taint everything in flight since the last
        # poll"); cleared by the next poll that reports a clean buffer. Over-
        # tainting is the only safe direction for a monitor.
        self._drop_taint_all = False
        # -- governor shed actuator (miso/governor.py) -------------- #
        # Deadline classes whose probes are currently NOT scored. Assigned as a
        # whole frozenset under _lock and read WITHOUT the lock on the hot path:
        # the read is a single attribute load of an immutable object, so a reader
        # always sees one consistent generation of the set, never a half-updated
        # one. (A per-slice lock acquire is exactly the tax this lane exists to
        # avoid.) Empty = score everything, which is the default.
        self._shed_classes: frozenset = frozenset()
        # Every shed counted and attributed, per probe: slices whose scoring was
        # skipped, and verdicts emitted as explicit shed markers.
        self.shed_slices: dict = {}
        self.shed_verdicts: dict = {}
        # -- ingest accounting (governor rung-3 sensor) ---------------------- #
        # Bytes/HookBatches this worker actually RECEIVED. Shedding scoring
        # never changes these; shrinking the capture union does -- which is the
        # whole point of rung 3, so it needs its own sensor. Written only on the
        # worker thread, read (racily, as plain ints) by the governor thread.
        self.ingest_bytes = 0
        self.ingest_batches = 0
        self.inline_score_batches = 0  # head-node score batches routed
        self.ingest_by_layer: dict = {}
        # -- request-guided selection (miso/selection.py) ----------- #
        # The A[r,p] table. None = today's behaviour and a genuinely zero-cost
        # fast path: every dispatch site tests `is None` once and never looks up
        # a per-slice subset. When present, a pair the table did NOT select is
        # skipped ENTIRELY -- no streaming score, no finalize verdict, not even a
        # NaN marker. That silence is
        # honest only because it is declared in the table and counted here.
        self.selection = selection
        self.selected_off_slices: dict = {}
        self.selected_off_verdicts: dict = {}
        # Called with the req_id after each finalize, once the request's row has
        # been evicted -- the compiler's cue to shrink the active union
        # (ActiveDemandCompiler.on_evict). None = nobody is compiling.
        self._on_finalize_evict: Optional[Callable[[str], None]] = None
        # Native speculative decoding (BigRabbit MTP) and request token windows:
        # rows of rejected drafts never reach a program (miso/speculative.py).
        # Inactive (one attribute test per handoff) unless speculative=True or
        # a request has token windows.
        from .speculative import SpeculativeLedger
        self.speculative = SpeculativeLedger(speculative=speculative)

    # -- native speculative decoding (DMI on_speculative_commit) ------------ #
    def on_speculative_commit(self, request_id, start_pos, proposed_count, accepted_count):
        """A verify round's outcome: rows [start_pos, start_pos+accepted_count)
        are committed, [start_pos+accepted_count, start_pos+proposed_count) were
        computed on rejected drafts and are never scored.

        Called on the engine's scheduler thread, before or after the round's
        rows reach this consumer; it only records the notice and wakes the
        consumer, which releases (and trims) any rows it held for the round."""
        if self.speculative.commit(request_id, start_pos, proposed_count, accepted_count):
            self._wake_control()

    def set_request_windows(self, req_id, windows):
        """Restrict a request's capture and scoring to absolute half-open token
        windows ``[(start, end|None), ...]`` (``None`` clears). Set it before the
        request's first forward; rows outside the windows are neither planned
        for capture nor scored. Applies to every monitor of the request."""
        self.speculative.set_windows(req_id, windows)

    def speculative_stats(self) -> dict:
        return self.speculative.snapshot()

    def _windowed_demands(self, demands, req_ids):
        """Intersect planned capture with request token windows (capture side
        of set_request_windows; the consumer side clips in the ledger)."""
        windows = self.speculative.windows_snapshot()
        if not windows or not any(rid in windows for rid in req_ids):
            return demands
        from .declarations import CaptureDemands
        from .speculative import intersect_intervals
        rows, spans = dict(demands.rows), dict(demands.windows)
        for rid in req_ids:
            w = windows.get(rid)
            if w is None or rid not in rows:
                continue
            by_hook = {}
            for hook in rows[rid]:
                base = spans.get(rid, {}).get(hook, ((0, None),))
                kept = intersect_intervals(base, w)
                if kept:
                    by_hook[hook] = kept
            rows[rid] = frozenset(by_hook)
            spans[rid] = MappingProxyType(by_hook)
        return CaptureDemands(MappingProxyType(rows), MappingProxyType(spans))

    def _admit_speculative(self, rid, seg, start, end, prompt_length, hold):
        seg_start, seg_end = seg if seg is not None else (start, end)
        return self.speculative.admit(rid, seg_start, seg_end, start, end, prompt_length, hold)

    def _segment_context(self, observation):
        """(segment ranges, prompt lengths) captured with this handoff."""
        lease = observation.capture_lease
        if lease is not None and self._capture_epochs is not None:
            with self._registry_lock:
                snap = self._capture_epochs.resolve(lease)
            return snap.segment_ranges, snap.prompt_lengths
        with self._lock:
            return None, dict(self._prompt_lengths)

    def _gate_batch(self, b):
        """HookBatches to route now for one handoff (rows trimmed/held)."""
        ranges, prompts = self._segment_context(b)
        seg = b.segments.tolist()
        keep, extra, changed = [], [], False
        for j, rid in enumerate(b.req_ids):
            dim0, start, end = (int(v) for v in seg[j][:3])
            orig = int(seg[j][3]) if len(seg[j]) > 3 else j
            if end <= start:
                keep.append((rid, seg[j]))
                continue
            def hold(b=b, dim0=dim0, start=start, end=end, orig=orig, rid=rid):
                return _HeldBatchRows(b, rid, b.tensor[dim0:dim0 + end - start].clone(), start, orig)
            pieces = self._admit_speculative(rid, None if ranges is None else ranges.get(rid),
                                             start, end, prompts.get(rid), hold)
            if pieces == [(start, end)]:
                keep.append((rid, seg[j]))
                continue
            changed = True
            for i, (lo, hi) in enumerate(pieces or ()):
                row = [dim0 + lo - start, lo, hi, orig]
                if i == 0:
                    keep.append((rid, row))
                else:
                    extra.append(_replace_rows(b, b.tensor, [(rid, row)]))
        if not changed:
            return [b]
        out = [_replace_rows(b, b.tensor, keep)] if keep else []
        return out + extra

    def _gate_batches(self, batches):
        if not self.speculative.active:
            return batches
        out = []
        for b in batches:
            out.extend(self._gate_batch(b))
        out.extend(self._released_items(self.speculative.release()))
        return out

    @staticmethod
    def _released_items(released):
        items = []
        for payload, pieces in released:
            items.extend(payload.materialize(pieces))
        return items

    def _route_released(self, items):
        """Route released held rows through the ordinary paths."""
        if not items:
            return
        if self.stage_rows is not None:
            for _, step in groupby(items, key=lambda item: id(item[0])):
                hooks, rows = zip(*step)
                self.stage_rows(hooks[0], rows)
            return
        batches = [i for i in items if isinstance(i, HookBatch)]
        if batches:
            tainted, taint_all, tkeys = self._taint_snapshot()
            self._scoring_defer += 1
            try:
                for b in batches:
                    self._route_and_fire_batch(b, tainted, taint_all, tkeys)
            finally:
                self._scoring_defer -= 1
            self._flush_scoring()
        for s in items:
            if not isinstance(s, HookBatch):
                self._do_gated_slice(s)

    def _release_speculative(self, rids=None, *, finishing=False):
        """Consumer thread: score rows whose round outcome is now known."""
        ledger = self.speculative
        if not ledger.active and not finishing:
            return
        if finishing:
            items = []
            for rid in rids:
                items.extend(self._released_items(ledger.finish(rid)))
        elif ledger.pending():
            items = self._released_items(ledger.release())
        else:
            return
        self._route_released(items)

    def _begin_local_run(self, rid):
        runs = self._local_score_runs
        if runs is not None and rid not in runs:
            runs[rid] = self.store.begin(rid)

    def observe_request_context(self, prompt_lengths):
        """Publish stable request context before the adapter produces tensors."""
        values = dict(prompt_lengths)
        if any(type(n) is not int or n < 0 for n in values.values()):
            raise ValueError("prompt lengths must be nonnegative integers")
        with self._lock:
            for rid, n in values.items():
                old = self._prompt_lengths.get(rid)
                if old is not None and old != n:
                    raise ValueError(f"prompt length changed for live request {rid!r}")
            for rid in values:
                if rid not in self._prompt_lengths:
                    self._begin_local_run(rid)
                    self._next_request_generation += 1
                    self._request_generations[rid] = self._next_request_generation
            self._prompt_lengths.update(values)

    def resolve_positions(self, resolutions, *, expected_bindings=None):
        """Bind late-recognized targets before explicit completion notification.

        The application resolves semantics; the worker only validates identity
        and delivers the exact retained row. All updates in a call are atomic.
        """
        updates = {}
        with self._registry_lock, self._lock:
            probes = {p.name: p for p in self.probes}
            for rid, name, position in resolutions:
                if expected_bindings is not None:
                    current = (self._request_generations.get(rid), self._monitor_generations.get(name))
                    subset = None if self.selection is None else self.selection.subset_for(rid)
                    if (expected_bindings.get((rid, name)) != current or name not in probes or
                            rid not in self._prompt_lengths or rid in self._pending_completions or
                            (subset is not None and name not in subset)):
                        continue  # a callback for a superseded lifetime must not retag its result
                if (rid not in self._prompt_lengths or name not in probes or
                        type(position) is not int or position < max(0, self._prompt_lengths[rid] - 1)):
                    raise ValueError("position requires a live request, monitor and response position")
                if rid in self._pending_completions:
                    raise ValueError("resolve positions before completion notification")
                if not self._uses_position(probes[name]):
                    raise ValueError("monitor does not use resolved positions")
                key = (rid, name, self._monitor_generations.get(name, 0))
                previous = updates.get(key, self._resolved_positions.get(key))
                if previous is not None and previous != position:
                    raise ValueError("resolved position is immutable for this monitor lifetime")
                updates[key] = position
            self._resolved_positions.update(updates)
            if updates:
                self._positions_revision += 1
            from .semantic_positions import PositionBinding
            for key, position in updates.items():
                binding = self._position_bindings.get(key)
                if binding is None:
                    binding = self._position_bindings[key] = PositionBinding()
                binding.select(position)

    def _input_state(self, req_id, probe, observation=None):
        if self._independent(probe):
            if not getattr(probe, "joins_independent_inputs", False):
                return {}
            # Layer fragments share only this position's preparation state.
            # Completion/retirement reclaim incomplete joins with request state.
            key = self._state_key(req_id, probe.name)
            positions = self._state.setdefault(key, {}).setdefault("_independent_inputs", {})
            return positions.setdefault((observation.start_token, observation.end_token), {})
        key = self._state_key(req_id, probe.name)
        state = self._state.setdefault(key, {})
        if getattr(probe, "requires_position", False) and "_position_binding" not in state:
            from .semantic_positions import PositionBinding
            with self._lock:
                binding = self._position_bindings.get(key)
                if binding is None:
                    binding = self._position_bindings[key] = PositionBinding()
                state["_position_binding"] = binding
        return state

    def _release_independent_input(self, probe, observation):
        if self._independent(probe) and getattr(probe, "joins_independent_inputs", False):
            key = self._state_key(observation.req_id, probe.name)
            positions = self._state.get(key, {}).get("_independent_inputs", {})
            positions.pop((observation.start_token, observation.end_token), None)
            return observation.at_hook(probe.act_name, probe.layer_no)
        return observation

    def _input_score_event(self, probe, observation, state, score, valid, *, failed=False):
        """A failed callback may have partially mutated its request-local state."""
        if failed or not math.isfinite(score):
            if not self._independent(probe):
                state["_scoring_failed"] = True
            score, valid, reason = float("nan"), False, "scoring_error"
        else:
            reason = "incomplete_scoring" if state.get("_scoring_failed") else ""
            valid = valid and not state.get("_scoring_failed", False)
            coverage_error = self._input_coverage_error(observation.req_id, probe, observation=observation)
            if coverage_error:
                score, valid, reason = float("nan"), False, coverage_error
        observation = self._release_independent_input(probe, observation)
        return ScoreEvent(observation.req_id, probe.name, observation.act_name,
                          observation.layer_no, observation.start_token,
                          observation.end_token, score, valid=bool(valid),
                          absence_reason=reason, deadline_class=self._deadline_for(probe))

    def _record_input_coverage(self, probe, observation):
        declared = self._scoring_declarations()
        if declared is None or declared.declarations[probe.name].input_completeness != "declared":
            return
        from .input_binding import InputCoverage
        key = self._state_key(observation.req_id, probe.name)
        coverage = self._input_coverage.get(key)
        if coverage is None:
            coverage = self._input_coverage[key] = InputCoverage()
        coverage.record((observation.act_name, observation.layer_no),
                        observation.start_token, observation.end_token)

    def _input_coverage_error(self, req_id, probe, *, observation=None):
        declared = self._scoring_declarations()
        if declared is None or declared.declarations[probe.name].input_completeness != "declared":
            return ""
        d = declared.declarations[probe.name]
        key = self._state_key(req_id, probe.name)
        from .input_binding import InputCoverage, required_inputs
        if observation is not None and self._independent(probe):
            required = ((observation.start_token, observation.end_token),)
        else:
            # Stateful intermediate scores are not final-trajectory assertions.
            if observation is not None and not getattr(probe, "finalizes_on_input", False):
                return ""
            _, samples = self.generation_progress.snapshot((req_id,))
            required, error = required_inputs(d, self._prompt_lengths[req_id],
                progress=samples.get(req_id), position=self._resolved_positions.get(key))
            if error:
                return error
        coverage = self._input_coverage.get(key)
        return (coverage if coverage is not None else InputCoverage()).error(d.hooks, required)

    def _record_terminal_input(self, probe, observation, state):
        """Remember actual consumed ranges, not planned or predicted input rows."""
        declarations = self._scoring_declarations()
        d = None if declarations is None else declarations.declarations[probe.name]
        if d is None or d.terminal_input == "none":
            return
        from .declarations import union_intervals
        hook = observation.act_name, observation.layer_no
        ranges = state.setdefault("_terminal_input_ranges", {})
        old = ranges.get(hook, ())
        lo, hi = observation.start_token, observation.end_token
        if any(lo < end and start < hi for start, end in old):
            state["_terminal_duplicate"] = True
        ranges[hook] = union_intervals((*old, (lo, hi)))

    def _terminal_input_error(self, req_id, probe, state):
        declarations = self._scoring_declarations()
        d = None if declarations is None else declarations.declarations[probe.name]
        if d is None or d.terminal_input == "none":
            return ""
        _, progress = self.generation_progress.snapshot((req_id,))
        sample = progress.get(req_id)
        if sample is None or not sample.finished:
            return "unresolved_terminal_input"
        if sample.generated_tokens == 0 or state is None:
            return "missing_terminal_input"
        ranges = state.get("_terminal_input_ranges", {})
        position = self._resolved_positions.get(self._state_key(req_id, probe.name))
        if position is None:
            return "unresolved_terminal_input"
        end = position + 1
        for hook in d.hooks:
            spans = ranges.get(hook, ())
            if not any(lo <= position < hi for lo, hi in spans):
                return "missing_terminal_input"
            if d.terminal_input == "complete":
                if spans != ((sample.prompt_tokens, end),):
                    return "incomplete_response_inputs"
            elif not spans or spans[-1][1] != end:
                return "missing_terminal_input"
        if d.terminal_input == "complete" and state.get("_terminal_duplicate"):
            return "duplicate_response_inputs"
        return ""

    def _uses_position(self, probe):
        d = self.declared_monitors
        return (getattr(probe, "requires_position", False) or
                (d is not None and d.declarations[probe.name].terminal_input != "none"))

    def position_monitor_names(self, req_id):
        """Current selected semantic consumers; removed monitors need no callback."""
        return frozenset(self.position_monitor_bindings(req_id))

    def position_monitor_bindings(self, req_id):
        """Snapshot identities before running user code outside runtime locks."""
        with self._registry_lock, self._lock:
            if req_id not in self._prompt_lengths or req_id in self._pending_completions:
                return {}
            subset = None if self.selection is None else self.selection.subset_for(req_id)
            return {p.name: (self._request_generations[req_id], self._monitor_generations.get(p.name, 0))
                    for p in self.probes if self._uses_position(p)
                    and (subset is None or p.name in subset)}

    @property
    def capture_planner(self):
        """DMI-vLLM-Integration's per-step capture planner hook: this sink
        plans capture while monitor declarations are installed."""
        return self if self.declared_monitors is not None else None

    def admit_capture_inventory(self, inventory):
        if self.declared_monitors is None:
            raise RuntimeError("this worker has no monitor declarations")
        self.declared_monitors.admit(inventory)

    def capture_demands(self, req_ids, token_ranges=None):
        with self._registry_lock:
            with self._lock:
                context = {rid: self._prompt_lengths.get(rid) for rid in req_ids}
                if token_ranges is not None:
                    self._request_progress.update((rid, end) for rid, (_, end) in zip(req_ids, token_ranges))
            excluded = self._capture_exclusions()
            demands = self.declared_monitors.demand(req_ids, context, self.selection, excluded)
            return self._windowed_demands(demands, req_ids) if self.speculative.active else demands

    def capture_plan_with_layout(self, req_ids, token_ranges, row_offsets, total_rows):
        return self.capture_plan(req_ids, token_ranges, row_offsets=row_offsets, total_rows=total_rows)

    def capture_plan(self, req_ids, token_ranges=None, *, row_offsets=None, total_rows=None):
        """Freeze the inputs to both capture planning and later score dispatch."""
        from .registry import CaptureEpochStore, CapturedPlan
        from .declarations import CaptureDemands
        from dmi.transport import native as ne
        with self._registry_lock:
            if self._capture_epochs is None:
                self._capture_epochs = CaptureEpochStore(ne.CaptureLease)
            selection = self.selection.freeze(req_ids)
            with self._lock:
                context = {rid: self._prompt_lengths.get(rid) for rid in req_ids}
                if token_ranges is not None:
                    self._request_progress.update((rid, end) for rid, (_, end) in zip(req_ids, token_ranges))
            excluded = self._capture_exclusions()
            if self._capture_budget is not None:
                from .capture_budget import reduce_capture
                policy = self._capture_budget
                if policy.use_ring_capacity:
                    if self._capture_capacity_reader is None:
                        raise RuntimeError("live capture budget has no transport capacity binding")
                    raw_capacity = self._capture_capacity_reader()
                    capacity = self._capture_capacity_recovery.update(raw_capacity)
                    policy = policy.limited_by(capacity)
                decision = reduce_capture(policy, self.declared_monitors.declarations,
                                          req_ids, token_ranges, context, selection, excluded,
                                          max_segments=self._capture_max_segments if policy.use_ring_capacity else None,
                                          row_offsets=row_offsets, total_rows=total_rows)
                if (policy.use_ring_capacity and policy.drain_on_pressure
                        and self._capture_capacity_drainer is not None):
                    exhausted = (decision.before_bytes > raw_capacity.available_bytes
                                 or decision.before_tasks > raw_capacity.available_tasks)
                    forecast = getattr(self._capture_capacity_reader, "forecast", None)
                    predicted = (forecast(policy.drain_lookahead_ms)
                                 if forecast is not None and policy.drain_lookahead_ms else raw_capacity)
                    growing = (decision.before_bytes > predicted.available_bytes
                               or decision.before_tasks > predicted.available_tasks)
                    if exhausted or growing:
                        # A forecast only expedites existing reservations. The
                        # current plan remains bounded by measured capacity.
                        accepted = bool(self._capture_capacity_drainer())
                        self._capture_drain_requests += accepted
                        self._capture_forecast_drains += accepted and not exhausted
                        self._capture_forecast_pressure_steps += growing and not exhausted
                excluded |= decision.excluded
                self._capture_budget_last = decision
                self._capture_budget_steps += 1
                self._capture_budget_reduced_steps += bool(decision.excluded)
            demands = self.declared_monitors.demand(req_ids, context, selection, excluded)
            if self.speculative.active:
                demands = self._windowed_demands(demands, req_ids)
            lease = self._capture_epochs.create(
                queue_classes=self._capture_queue_classes(),
                registry_version=self._registry_version, probes=tuple(self.probes),
                declared=self.declared_monitors, selection=selection,
                prompt_lengths=MappingProxyType(context),
                generations=MappingProxyType(dict(self._monitor_generations)),
                suppressed=excluded,
                segment_ranges=MappingProxyType(
                    {} if token_ranges is None else
                    {rid: (int(a), int(b)) for rid, (a, b) in zip(req_ids, token_ranges)}))
            if excluded and token_ranges is not None:
                self._record_capture_omissions(req_ids, token_ranges, context, selection, excluded)
            self._pressure_active_layers = tuple(sorted({key[1] for keys in demands.rows.values() for key in keys}))
            if lease is None:
                # Metadata pressure must not block inference. Account for every
                # affected request and issue an empty plan, never live fallback.
                with self._lock:
                    self.capture_epoch_skipped_steps += 1
                    self._tainted.update(rid for rid in req_ids if demands.rows[rid])
                demands = CaptureDemands(
                    MappingProxyType({rid: frozenset() for rid in req_ids}), MappingProxyType({}))
            elif (self._scoring_buffer is not None
                  and self._scoring_buffer.config.expedite_streaming_export
                  and token_ranges is not None
                  and self._has_streaming_capture(req_ids, token_ranges, context, selection, excluded)):
                self._streaming_capture_epoch += 1
            return CapturedPlan(demands, lease)

    def _has_streaming_capture(self, req_ids, ranges, context, selection, excluded):
        """Does this admitted step contain input for a selected streaming monitor?"""
        declarations = self.declared_monitors.declarations
        for rid, (start, end) in zip(req_ids, ranges):
            for name in selection.subset_for(rid) - excluded:
                declaration = declarations[name]
                if declaration.deadline.kind != "streaming":
                    continue
                if any(max(start, lo) < min(end, hi if hi is not None else end)
                       for lo, hi in declaration.steps.resolve(context[rid])):
                    return True
        return False

    def capture_epoch_stats(self):
        with self._registry_lock:
            if self._capture_epochs is None:
                return {"retained": 0, "exhausted": 0}
            self._capture_epochs.reclaim(self._capture_epochs.capacity)
            return self._capture_epochs.stats()

    @contextmanager
    def _captured_configuration(self, observation):
        previous, timestamp = self._capture_view, self._capture_timestamp
        lease = observation.capture_lease
        if lease is not None:
            with self._registry_lock:
                if self._capture_epochs is None:
                    raise RuntimeError("capture lease delivered to an unconfigured worker")
                self._capture_view = self._capture_epochs.resolve(lease)
        else:
            self._capture_view = None
        self._capture_timestamp = observation.capture_ts_us
        try:
            yield
        finally:
            self._capture_view, self._capture_timestamp = previous, timestamp

    def _scoring_probes(self):
        return self.probes if self._capture_view is None else self._capture_view.probes

    def _scoring_declarations(self):
        return self.declared_monitors if self._capture_view is None else self._capture_view.declared

    def _scoring_selection(self):
        return self.selection if self._capture_view is None else self._capture_view.selection

    def _state_key(self, rid, name):
        generations = (self._monitor_generations if self._capture_view is None
                       else self._capture_view.generations)
        return rid, name, generations.get(name, 0)

    def _incomplete(self, rid, name, end=None):
        key = self._state_key(rid, name)
        missing = self._pressure_gaps.get(key)
        return (key in self._incomplete_monitors or key in self._generation_losses
                or (missing is not None and (end is None or missing < end)))

    def _add_generation_loss(self, view, rid, hook, layer):
        """Caller holds _lock; only programs selected for the lost capture."""
        selected = view.selection.subset_for(rid)
        for p in view.probes:
            if p.name in selected and _program_reads(p, hook, layer):
                self._generation_losses.add((rid, p.name, view.generations[p.name]))
        if len(self._generation_losses) > self._TAINT_KEYS_CAP:
            self._tainted.update(key[0] for key in self._generation_losses)
            self.taint_keys_collapsed += len(self._generation_losses)
            self._generation_losses.clear()

    def _capture_queue_classes(self):
        if getattr(self, "class_map", None) is None:
            return None
        if self._registry_class_entries is None:
            from .governor import CLASS_RANK
            ranks = {}
            for d in self.declared_monitors.declarations.values():
                for key in d.capture_hooks:
                    ranks[key] = min(ranks.get(key, 2), CLASS_RANK[d.deadline.kind])
            self._registry_class_entries = tuple((*k, v) for k, v in sorted(ranks.items()))
        if self._registry_queue_policy is None:
            from dmi.transport import native as ne
            self._registry_queue_policy = ne.CaptureLease(0, self._registry_class_entries)
        return self._registry_queue_policy

    def _completion_view(self, rid):
        """Pin the selected programs at notification, not at later dispatch."""
        from .registry import CaptureSnapshot
        with self._registry_lock:
            if self.declared_monitors is None:
                return None
            view = self._pending_completions.get(rid)
            if view is None:
                with self._lock:
                    context = {rid: self._prompt_lengths.get(rid)}
                view = CaptureSnapshot(None, self._registry_version, tuple(self.probes),
                                       self.declared_monitors, self.selection.freeze([rid]),
                                       MappingProxyType(context),
                                       MappingProxyType(dict(self._monitor_generations)))
                self._pending_completions[rid] = view
            return view

    def _reclaim_retired(self):
        """Consumer only: never clear an executing callback's state or cache."""
        with self._registry_lock:
            if not self._retired_generations:
                return
            retained = set()
            if self._scoring_buffer is not None:
                retained.update(self._scoring_buffer.retained_generations())
            if self._capture_epochs is not None:
                self._capture_epochs.reclaim(self._capture_epochs.capacity)
                retained.update(self._capture_epochs.retained_generations())
            for view in self._pending_completions.values():
                retained.update((p.name, view.generations[p.name]) for p in view.probes)
            gone = self._retired_generations - retained
            if not gone:
                return
            self._state.retire_generations(gone)
            self._input_coverage.retire_generations(gone)
            with self._lock:
                for index in (self._resolved_positions, self._position_bindings,
                              self._incomplete_monitors, self._generation_losses,
                              self._pressure_gaps):
                    index.retire_generations(gone)
            if self._scorer is not None:
                self._scorer.retire_parameters({id(self._retired_programs[key]) for key in gone})
            if self._scoring_buffer is not None:
                self._scoring_buffer.retire_profiles(gone)
            for key in gone:
                self._retired_programs.pop(key)
            self._retired_generations.difference_update(gone)

    def select(self, req_id, monitors):
        """Select registered monitors; the engine resolves this at its next step."""
        if self.selection is None:
            raise RuntimeError("request selection was not configured")
        with self._registry_lock:
            return self.selection.set(req_id, monitors)

    def prepare_registry_update(self, additions=(), removals=()):
        """Validate without mutating, then publish at an engine step boundary."""
        from .declarations import DeclaredMonitors
        from .governor import CLASS_RANK
        with self._registry_lock:
            current = self.declared_monitors
            if current is None or current._inventory is None:
                raise RuntimeError("live registration requires an admitted declaration bank")
            old = {p.name: p for p in self.probes}
            removed = tuple(removals)
            additions = tuple(additions)
            names = tuple(p.name for p, _ in additions)
            if len(set(removed)) != len(removed) or len(set(names)) != len(names):
                raise ValueError("duplicate names in registry update")
            if set(removed) - old.keys():
                raise ValueError(f"monitors not registered: {sorted(set(removed) - old.keys())}")
            if set(names) & old.keys():
                raise ValueError("monitor name already registered; remove it before reuse")
            if any(not isinstance(name, str) or not name for name in names):
                raise ValueError("monitor names must be nonempty strings")
            bank = [p for p in self.probes if p.name not in removed]
            declarations = {n: d for n, d in current.declarations.items() if n not in removed}
            for probe, declaration in additions:
                bank.append(probe)
                declarations[probe.name] = declaration
            candidate = DeclaredMonitors(bank, declarations)
            candidate.admit(current._inventory)
            if self._capture_budget is not None:
                # Removed names can remain in deployment policy; they neither
                # create a monitor nor add it back to any explicit selection.
                self._capture_budget.validate(declarations, check_names=False)
            ranks = {}
            for d in declarations.values():
                for key in d.capture_hooks:
                    ranks[key] = min(ranks.get(key, 2), CLASS_RANK[d.deadline.kind])
            return RegistryChange(self._registry_version, tuple(bank), candidate,
                                  names, removed, tuple((*key, rank) for key, rank in sorted(ranks.items())))

    def commit_registry_after_drain(self, change, timeout=5.):
        """Called at the engine's serialized boundary, after delivery to sink.

        Registry control waits behind all delivered data. Timeout cancels the
        queued transaction so it cannot unexpectedly apply on a later step.
        """
        if threading.current_thread() is self._thread:
            raise RuntimeError("register/remove must not run inside a scoring callback")
        if self._thread is None or not self._thread.is_alive() or self._stop_requested:
            raise RuntimeError("monitor worker is not running")
        command = RegistryCommit(change, time.monotonic() + max(0., timeout))
        try:
            self._q.put(command, timeout=max(0., command.deadline - time.monotonic()))
        except queue.Full as exc:
            raise TimeoutError("registry control queue is full; no update applied") from exc
        self._wake_control()
        return command.wait()

    def publish_registry(self, change, timeout=5.):
        """Publish for capture-tagged producers without waiting for old scores.

        The engine serializes publication with capture-plan creation. Old
        programs are owned by capture/completion snapshots until consumed.
        Untagged producers must use commit_registry_after_drain instead.
        """
        if timeout <= 0:
            raise TimeoutError("registry deadline expired; no update applied")
        if self._thread is None or not self._thread.is_alive() or self._stop_requested:
            raise RuntimeError("monitor worker is not running")
        result = self._publish_registry_change(change)
        self._wake_control()
        return result

    def _apply_registry_change(self, change):
        """Legacy drained commit, including untagged queue policy updates."""
        result = self._publish_registry_change(change)
        self._reclaim_retired()
        return result

    def _publish_registry_change(self, change):
        with self._registry_lock:
            if change.base_version != self._registry_version:
                raise RuntimeError("registry changed while update was pending; retry")
            if self._capture_budget is not None:
                self._capture_budget.validate(change.declared.declarations, check_names=False)
            if getattr(self, "class_map", None) is not None:
                # Tagged items retain their capture-time ranks, even if P2P
                # has not enqueued them yet. Untagged sources still drain.
                from .governor import class_map_summary
                self._ring_sink.set_layer_class_map(change.class_entries, 2)
                self.class_map = dict(self.class_map, **class_map_summary(
                    change.class_entries,
                    [layer for _, layer in change.declared._inventory]))
            self.selection._replace_known(p.name for p in change.probes)
            self._retired_generations.update((name, self._monitor_generations[name])
                                             for name in change.removed)
            self._retired_programs.update(
                ((p.name, self._monitor_generations[p.name]), p)
                for p in self.probes if p.name in change.removed)
            self._registry_class_entries = change.class_entries
            self._registry_queue_policy = None
            for name in change.added:
                self._monitor_generations[name] = self._monitor_generations.get(name, -1) + 1
                d = change.declared.declarations[name]
                if d.consumes != "independent":
                    with self._lock:
                        for rid, end in self._request_progress.items():
                            plen = self._prompt_lengths.get(rid)
                            if plen is not None and any(start < end for start, _ in d.steps.resolve(plen)):
                                self._incomplete_monitors.add((rid, name, self._monitor_generations[name]))
            for p in change.probes:
                deadline = change.declared.declarations[p.name].deadline
                p.deadline_class, p.deadline_tokens = deadline.kind, deadline.tokens
            self.probes = list(change.probes)
            self._supports_cache.clear()
            self.declared_monitors = change.declared
            live = {(p.name, self._monitor_generations[p.name]) for p in self.probes}
            self._compute_shed &= live
            self._compute_shed_groups = [remaining for group in self._compute_shed_groups
                                         if (remaining := group & live)]
            self._registry_version += 1
            result = {"version": self._registry_version, "added": list(change.added),
                      "removed": list(change.removed), "monitors": [p.name for p in self.probes]}
            self._registry_log.append(result)
            return result

    def registry_state(self):
        with self._registry_lock:
            return {"version": self._registry_version,
                    "monitors": {p.name: self._monitor_generations[p.name] for p in self.probes},
                    "retired_generations": sorted(self._retired_generations),
                    "updates": list(self._registry_log)}

    def _monitor_inputs(self, probe, observation):
        declared = self._scoring_declarations()
        if declared is None:
            return (observation,)
        terminal = (None if self._capture_view is None else
                    self._capture_view.terminal_positions.get(observation.req_id))
        return declared.declarations[probe.name].inputs(observation, terminal_position=terminal)

    def _independent(self, probe):
        declared = self._scoring_declarations()
        return declared is not None and declared.declarations[probe.name].consumes == "independent"

    def _deadline_for(self, probe):
        declared = self._scoring_declarations()
        return (_deadline_of(probe) if declared is None
                else declared.declarations[probe.name].deadline.kind)

    def _with_request_context(self, s):
        if s.prompt_length is not None:
            return s
        if self._capture_view is not None:
            return replace(s, prompt_length=self._capture_view.prompt_lengths.get(s.req_id))
        with self._lock:
            n = self._prompt_lengths.get(s.req_id)
        return s if n is None else replace(s, prompt_length=n)

    def _tracked_request_ids(self):
        # Requests with an empty mask may have context but no scoring state.
        # Called by the worker after its normal delivery barrier.
        with self._lock:
            return set(self._prompt_lengths) | {key[0] for key in self._state}

    # -- governor actuator -------------------------------------------------- #
    def set_capture_budget(self, policy):
        """Publish a deployment data-volume budget, or None to disable it.

        Applies at the next capture plan, never to already-admitted scoring.
        Does not change application selections, class control or the graph.
        """
        from .capture_budget import CaptureBudget, CaptureCapacityRecovery
        with self._registry_lock:
            if policy is not None:
                if not isinstance(policy, CaptureBudget):
                    raise TypeError("expected CaptureBudget or None")
                if self.declared_monitors is None:
                    raise ValueError("capture budgets require declared monitors")
                policy.validate(self.declared_monitors.declarations)
                if self._capture_row_bytes is not None:
                    policy.validate_transport(self._capture_row_bytes)
            self._capture_budget = policy
            self._capture_capacity_recovery = (None if policy is None else
                                              CaptureCapacityRecovery(policy.recovery_steps))

    def bind_capture_transport(self, row_bytes, ring, max_segments=None):
        from .capture_budget import ring_capacity_reader
        self.bind_capture_capacity(row_bytes, ring_capacity_reader(ring), max_segments,
                                   request_drain=getattr(ring, "request_flush", None))

    def bind_capture_capacity(self, row_bytes, reader, max_segments=None, *, request_drain=None):
        """Bind installed row geometry and a host-only producer-thread sensor."""
        from .capture_budget import CaptureBudget, CaptureCapacityRecovery
        if not callable(reader):
            raise TypeError("capture capacity reader must be callable")
        if request_drain is not None and not callable(request_drain):
            raise TypeError("capture drain request must be callable")
        if max_segments is not None and (type(max_segments) is not int or max_segments < 1):
            raise ValueError("gather segment capacity must be a positive integer")
        # Reuse canonical-hook and positive-width validation without a policy.
        widths = CaptureBudget(0, row_bytes).row_bytes
        with self._registry_lock:
            if self._capture_budget is not None:
                self._capture_budget.validate_transport(widths)
            self._capture_row_bytes = widths
            self._capture_capacity_reader = reader
            self._capture_capacity_drainer = request_drain
            self._streaming_flush_epoch = self._streaming_capture_epoch
            self._capture_max_segments = max_segments
            if self._capture_budget is not None:
                self._capture_capacity_recovery = CaptureCapacityRecovery(self._capture_budget.recovery_steps)

    def capture_budget_stats(self):
        with self._registry_lock:
            report = getattr(self._capture_capacity_reader, "report", None)
            return dict(enabled=self._capture_budget is not None, steps=self._capture_budget_steps,
                        capacity_bound=self._capture_capacity_reader is not None,
                        async_drain_bound=self._capture_capacity_drainer is not None,
                        drain_requests=self._capture_drain_requests,
                        forecast_drain_requests=self._capture_forecast_drains,
                        forecast_pressure_steps=self._capture_forecast_pressure_steps,
                        streaming_drain_attempts=self._streaming_drain_attempts,
                        streaming_drain_requests=self._streaming_drain_requests,
                        streaming_drain_failures=self._streaming_drain_failures,
                        streaming_drain_error=self._streaming_drain_error,
                        transport_rates=None if report is None else report(),
                        recovery=(None if self._capture_capacity_recovery is None else
                                  self._capture_capacity_recovery.as_dict()),
                        reduced_steps=self._capture_budget_reduced_steps,
                        last=None if self._capture_budget_last is None else self._capture_budget_last.as_dict())

    def set_capture_shed_classes(self, classes):
        """Reduce declared capture demand at the next step; never edit selection."""
        if self.declared_monitors is None:
            raise RuntimeError("capture pressure requires monitor declarations")
        from .governor import CLASS_RANK
        classes = frozenset(classes or ())
        if not classes <= CLASS_RANK.keys():
            raise ValueError("unknown capture deadline class")
        with self._registry_lock:
            self._capture_shed_classes = classes

    def _capture_exclusions(self):
        return frozenset(name for name, d in self.declared_monitors.declarations.items()
                         if d.allow_drop and (d.deadline.kind in self._capture_shed_classes
                         or (name, self._monitor_generations[name]) in self._compute_shed))

    def reduce_compute_pressure(self, sample, *, allow_streaming=False):
        """Reduce future work only; queued/active scoring inputs retain ownership."""
        from .compute_control import choose_reduction
        if self._scoring_buffer is None or self._scoring_buffer.config.compute_policy is None:
            return {"monitors": (), "reason": "not_configured"}
        policy = self._scoring_buffer.config.compute_policy
        declared = self._scoring_declarations()
        if declared is not None:
            policy = policy.protecting(declared.declarations)
        with self._registry_lock:
            # A sampled old program must not disable a replacement with the
            # same name. Discard its whole profile, not just one costly column.
            live = {(p.name, self._monitor_generations[p.name]) for p in self.probes}
            groups = tuple((cols, costs) for cols, costs in sample.get("compute_groups", ())
                           if all(tuple(c[:2]) in live for c in cols))
            decision = choose_reduction(groups, policy, self._compute_shed, allow_streaming=allow_streaming)
            if decision["monitors"]:
                group = frozenset(decision["monitors"])
                self._compute_shed_groups.append(group)
                self._compute_shed |= group
            return decision

    def restore_compute_pressure(self, *, all_groups=False):
        with self._registry_lock:
            restored = self._compute_shed if all_groups else (
                self._compute_shed_groups.pop() if self._compute_shed_groups else frozenset())
            if all_groups:
                self._compute_shed_groups.clear()
            self._compute_shed -= restored
            return tuple(sorted(restored))

    def _record_pressure_gap(self, rid, name, generation, start):
        # Called under _lock. Old queued observations before this position are
        # not invalidated by a future hole. Independent inputs keep no history.
        key = rid, name, generation
        self._pressure_gaps[key] = min(start, self._pressure_gaps.get(key, start))
        if len(self._pressure_gaps) > self._TAINT_KEYS_CAP:
            self._tainted.update(key[0] for key in self._pressure_gaps)
            self.taint_keys_collapsed += len(self._pressure_gaps)
            self._pressure_gaps.clear()

    def _pressure_event(self, rid, name, d, generation, start, end, reason, layer=None):
        event = ScoreEvent(rid, name, d.act_name,
                           (d.layers[0] if len(d.layers) == 1 else -1) if layer is None else layer,
                           start, end, float("nan"), valid=False,
                           deadline_class=d.deadline.kind, shed=True,
                           monitor_version=generation, absence_reason=reason)
        event._configuration_bound = True
        return event

    def _record_capture_omissions(self, req_ids, token_ranges, context, selection, excluded, *, snapshot=None,
                                 terminal_positions=None):
        declared = self.declared_monitors if snapshot is None else snapshot.declared
        generations = self._monitor_generations if snapshot is None else snapshot.generations
        omitted = False
        with self._lock:
            for rid, (lo, hi) in zip(req_ids, token_ranges):
                for name in selection.subset_for(rid) & excluded:
                    d = declared.declarations[name]
                    generation = generations[name]
                    for start, end in d.positions(context[rid], terminal_position=(terminal_positions or {}).get(rid)):
                        start, end = max(lo, start), hi if end is None else min(hi, end)
                        if start >= end:
                            continue
                        self.capture_omitted_positions += end - start
                        if d.consumes != "independent":
                            self._record_pressure_gap(rid, name, generation, start)
                        if len(self._pressure_notices) < self._pressure_notice_cap:
                            event = self._pressure_event(rid, name, d, generation, start, end, "capture_overload")
                            self._pressure_notices.append(event)
                        else:
                            self.pressure_notices_lost += 1
                        omitted = True
        if omitted:
            self._wake_control()

    def _poll_pressure_notices(self):
        # Producer only appends bounded metadata. User code runs on the consumer.
        with self._lock:
            notices = list(self._pressure_notices)
            self._pressure_notices.clear()
        for event in notices:
            self._emit(event)

    def _suppress_observation(self, probe, observation):
        declared = self._scoring_declarations()
        if declared is None:
            return
        if self._capture_view is not None and probe.name in self._capture_view.suppressed:
            return  # accounted before capture, including when another probe shared this tensor
        d = declared.declarations[probe.name]
        generation = self._state_key(observation.req_id, probe.name)[2]
        for item in self._monitor_inputs(probe, observation):
            with self._lock:
                self.execution_omitted_positions += item.end_token - item.start_token
                if d.consumes != "independent":
                    self._record_pressure_gap(item.req_id, probe.name, generation, item.start_token)
            self._emit(self._pressure_event(item.req_id, probe.name, d, generation,
                       item.start_token, item.end_token, "execution_overload", item.layer_no))

    def pressure_stats(self):
        with self._registry_lock, self._lock:
            return {"capture_shed_classes": sorted(self._capture_shed_classes),
                    "compute_shed_monitors": sorted(self._compute_shed),
                    "capture_omitted_positions": self.capture_omitted_positions,
                    "execution_omitted_positions": self.execution_omitted_positions,
                    "pending_notices": len(self._pressure_notices),
                    "notices_lost": self.pressure_notices_lost,
                    "incomplete_histories": len(self._pressure_gaps),
                    "active_layers": list(self._pressure_active_layers)}

    def set_shed_classes(self, classes) -> None:
        """Stop scoring probes of these deadline classes (governor rung).

        THE REAL ACTUATOR on this lane: a shed probe's on_slice/finalize is not
        called at all, so its compute is genuinely saved -- this is not a
        filter applied after the fact. What it does NOT do is stop the capture
        arriving (that is the layer/request axis) or shed on the C++ scorer lane
        (ring/monitor_scorer.h takes its probe list at construction).

        A shed pooled probe still emits a verdict at finalize, flagged
        valid=False + shed=True with a NaN score: the request's answer is
        "deliberately not judged", which a consumer can act on, rather than a
        gap it has to infer."""
        new = frozenset(str(c) for c in (classes or ()))
        with self._lock:
            self._shed_classes = new

    def shed_classes(self) -> frozenset:
        return self._shed_classes

    def _is_shed(self, probe) -> bool:
        shed = self._shed_classes          # one atomic read; see the note above
        declared = self._scoring_declarations()
        if declared is not None and not declared.declarations[probe.name].allow_drop:
            return False                   # allow_drop=False: overload control never skips it
        return ((bool(shed) and self._deadline_for(probe) in shed)
                or (self._capture_view is None and self._state_key("", probe.name)[1:] in self._compute_shed)
                or (self._capture_view is not None and probe.name in self._capture_view.suppressed))

    def shed_stats(self) -> dict:
        """Governor shed accounting -- the "every shed is counted" half of tier-ordered shedding."""
        with self._lock:
            return {
                "shed_classes": sorted(self._shed_classes),
                "shed_slices": dict(self.shed_slices),
                "shed_verdicts": dict(self.shed_verdicts),
                "shed_slices_total": int(sum(self.shed_slices.values())),
                "shed_verdicts_total": int(sum(self.shed_verdicts.values())),
            }

    # -- request-guided selection accounting -------------------------------- #
    def selection_stats(self) -> dict:
        """What the table switched OFF -- the 'declared, not silent' half of it.

        A not-selected pair emits no ScoreEvent, so these counters plus the
        table's own snapshot are the ONLY record that the pair existed and was
        deliberately skipped. Deliberately DISJOINT from `shed_stats()`:
        selection is configuration, shed is degradation, and a ledger that mixed
        them would report the selector's choices as load-shed damage."""
        table = self.selection
        version = -1 if table is None else int(table.version)
        with self._lock:
            if self._pending_off:
                self._settle_selected_off()
            return {
                "enabled": table is not None,
                "table_version": version,
                "selected_off_slices": dict(self.selected_off_slices),
                "selected_off_verdicts": dict(self.selected_off_verdicts),
                "selected_off_slices_total":
                    int(sum(self.selected_off_slices.values())),
                "selected_off_verdicts_total":
                    int(sum(self.selected_off_verdicts.values())),
            }

    # -- taint: keyed by (req_id, act_name, layer) ------------------------- #
    def _add_key_taint(self, req_id: str, act_name: str, layer_no: int) -> bool:
        """Record that `req_id` lost the (act_name, layer) stream. Caller holds
        `_lock`. Returns True when the key is new. Past the cap the whole keyed
        set collapses to blanket taint -- over-tainting, counted."""
        keys = self._tainted_keys.get(req_id)
        if keys is None:
            keys = self._tainted_keys[req_id] = set()
        k = (str(act_name), int(layer_no))
        if k in keys:
            return False
        keys.add(k)
        # running count, not a re-sum: this runs once per (drop notice x req),
        # which is the hot path under exactly the overload it guards against.
        self._taint_key_count += 1
        if self._taint_key_count > self._TAINT_KEYS_CAP:
            self._tainted.update(self._tainted_keys)
            self.taint_keys_collapsed += len(self._tainted_keys)
            self._tainted_keys.clear()
            self._taint_key_count = 0
        return True

    def _taint_view(self, req_id: str):
        """(blanket, keys) for one request, taken once under the lock.

        `blanket` True => every probe on this request is invalid. `keys` is the
        set of streams it lost; a probe is invalid only if it subscribes to one.
        The sticky fail-safe is handled here (and RECORDED, not just reported,
        so it survives the sticky window into finalize)."""
        with self._lock:
            if self._drop_taint_all:
                self._tainted.add(req_id)
                return True, ()
            return (req_id in self._tainted,
                    tuple(self._tainted_keys.get(req_id, ())))

    @staticmethod
    def _keys_hit(probe, keys) -> bool:
        """Does this probe SUBSCRIBE to any stream the request lost?

        Uses the probe's own `matches()`, which is the same predicate the
        routing uses -- so a multi-layer probe (DirectionProbe, monologue) and
        an any-layer probe (layer_no < 0) resolve exactly as they do for
        delivery. No separate layer-set notion can drift out of sync with it."""
        if not keys:
            return False
        m = probe.matches
        for act, layer in keys:
            if m(act, layer):
                return True
        return False

    def taint_layers(self, act_name: str, layers, req_ids=None) -> None:
        """File a capture-hole taint for a set of layers (governor rung 3).

        Called from ANOTHER thread (the governor). `_state` -- which names the
        in-flight requests -- is owned by the worker thread, so the request is
        parked here and applied at the next attribution barrier
        (`_poll_drop_notices`), never by reaching into `_state` from outside.

        `req_ids=None` means "every request in flight", which is the honest
        answer when capture for those layers stops: any request generating
        across the hole has a gap in exactly those streams."""
        ls = tuple(int(l) for l in (layers or ()))
        if not ls:
            return
        with self._lock:
            self._pending_hole_taints.append((str(act_name), ls,
                                              None if req_ids is None
                                              else tuple(str(r) for r in req_ids)))

    def _apply_pending_hole_taints(self) -> None:
        """Worker-thread half of `taint_layers`. Runs at the attribution
        barrier, so a hole filed by the governor is visible before the next
        round of scoring and before any finalize."""
        with self._lock:
            pend = self._pending_hole_taints
            if not pend:
                return
            self._pending_hole_taints = []
        inflight = None
        with self._lock:
            for act, layers, rids in pend:
                if rids is None:
                    if inflight is None:
                        # _state is worker-thread-owned; this IS the worker
                        # thread, so the snapshot is safe.
                        inflight = {k[0] for k in self._state}
                    rids = inflight
                for rid in rids:
                    for l in layers:
                        # `_applied` counts every (request, layer) the hole
                        # covers; `capture_hole_taints` only the ones this path
                        # ADDED. Under real overload most are already tainted by
                        # a drop notice on the same layer, and reporting 0 new
                        # keys as "no hole taint happened" would be a lie.
                        self.capture_hole_taints_applied += 1
                        if self._add_key_taint(rid, act, l):
                            self.capture_hole_taints += 1

    @property
    def egress_backlog(self) -> int:
        """Depth of the control/slice queue the worker still owes work on --
        the governor's consumer-side pressure sensor."""
        return self._q.qsize()

    # -- enqueue front-end (runs ON the P2P thread; keep it trivial) -------- #
    def submit(self, model_id, shard_rank, req_id, act_name, layer_no,
               start_token, end_token, tensor, capture_lease=None, capture_ts_us=0) -> None:
        s = Slice(model_id, shard_rank, req_id, act_name, layer_no,
                  start_token, end_token, tensor, capture_lease=capture_lease,
                  capture_ts_us=capture_ts_us)
        try:
            self._q.put_nowait(s)
        except queue.Full:
            # never block the P2P/drain thread; mark the request incomplete so
            # its scores are flagged invalid downstream.
            with self._registry_lock:
                view = (self._capture_epochs.resolve(capture_lease)
                        if capture_lease is not None else None)
            with self._lock:
                self.dropped += 1
                if view is None:
                    self._tainted.add(req_id)
                else:
                    self._add_generation_loss(view, req_id, act_name, layer_no)

    __call__ = submit  # pass the worker instance directly as the sink

    def _wake_control(self):
        # Older sinks fall back to their existing bounded poll. Native queues
        # wake without publishing an observation or disabling future producers.
        wake = getattr(self._ring_sink, "wake", None)
        if wake is not None:
            wake()

    def report_generation_progress(self, samples, *, request_generations=None, observed_at=None):
        """Public cumulative output counts, never the scheduled input frontier."""
        with self._lock:
            if request_generations is not None:
                samples = [s for s in samples if s[0] not in request_generations or
                           self._request_generations.get(s[0]) == request_generations[s[0]]]
            changed = self.generation_progress.update(samples, observed_at=observed_at)
        if changed:
            self._wake_control()
            # Called after the public engine step: this step's capture nodes
            # have been reserved, though their GPU writes may still be pending.
            # Native request_flush retains its target until those writes arrive.
            with self._registry_lock:
                if (self._capture_capacity_drainer is not None and
                        self._streaming_capture_epoch > self._streaming_flush_epoch):
                    self._streaming_drain_attempts += 1
                    try:
                        self._streaming_drain_requests += bool(self._capture_capacity_drainer())
                    except Exception as exc:
                        self._streaming_drain_failures += 1
                        self._streaming_drain_error = str(exc)[:512]
                    else:
                        self._streaming_flush_epoch = self._streaming_capture_epoch

    def finalize_request(self, req_id: str, valid: bool = True, *, timeout=None) -> None:
        """Lifecycle event — MUST NOT be lost, so this is a BLOCKING put.

        Call off the per-slice hot path (e.g. on request completion), not from
        inside the P2P producer loop. `valid=False` flags a best-effort finalize
        (the adapter's delivery barrier timed out or the sink failed before the
        request's tail was delivered): the verdict is still emitted but marked
        invalid so it's visibly incomplete rather than silently trusted.
        """
        self._completion_view(req_id)
        if threading.current_thread() is self._thread:
            self._do_finalize(req_id, force_invalid=not valid)
            return
        try:
            self._q.put(_Finalize(req_id, force_invalid=not valid), timeout=timeout)
        except queue.Full as exc:
            raise TimeoutError("request completion queue is full; retry notification") from exc
        self._wake_control()

    def wait_for_scores(self, timeout=5., *, on_ready=None):
        """Wait after a producer delivery barrier; never run on the consumer.

        A synchronous commit can pass timeout=None to wait for its callback.
        A timeout does not cancel queued scoring or erase request state. The
        caller may retry after the consumer makes progress. New producers must
        not race this operation when it is used to establish request retirement.
        """
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("scoring completion timeout must be finite and positive")
        if threading.current_thread() is self._thread:
            raise RuntimeError("cannot wait for scores from the scoring consumer")
        if self._thread is None or not self._thread.is_alive():
            raise RuntimeError("scoring consumer is not running")
        deadline = None if timeout is None else time.monotonic() + timeout
        barrier = _ScoringBarrier(on_ready)
        try:
            self._q.put(barrier, timeout=timeout)
        except queue.Full as exc:
            raise TimeoutError("scoring completion queue is full") from exc
        self._wake_control()
        if not barrier.done.wait(None if deadline is None else max(0., deadline - time.monotonic())):
            raise TimeoutError("scoring completion has not been acknowledged")
        if barrier.error is not None:
            raise barrier.error

    def finalize_all(self) -> None:
        """Finalize every currently-tracked request. Enqueue AFTER a generation
        batch's slices and before join() so pooled/final probes emit at each
        request's last token without the caller knowing req_ids."""
        if self.declared_monitors is not None:
            with self._lock:
                requests = list(self._prompt_lengths)
            for rid in requests:
                self._completion_view(rid)
        self._q.put(_FinalizeAll())
        self._wake_control()

    def drop_stats(self) -> dict:
        """Loss accounting: every drop counted AND attributed.

        `py_dropped` is the Python-queue overflow path; the `cpp_*` fields are
        the C++ SliceQueue/BatchQueue shed path, which used to be counted-only.
        `cpp_notices_lost` > 0 means the notice buffer itself saturated and the
        run fell back to the sticky taint-everything window -- attribution was
        coarse, not absent. Surfaced through the adapter's dmx_sink_stats."""
        with self._lock:
            cpp = self._ring_sink
            return {
                "py_dropped": int(self.dropped),
                "discarded": int(self.discarded),
                "cpp_drop_items": int(self.cpp_drop_items),
                "cpp_drop_notices": int(self.cpp_drop_notices),
                "cpp_drop_reqs": int(self.cpp_drop_reqs),
                "cpp_notices_lost": int(self.cpp_drop_notices_lost),
                "cpp_taint_all_windows": int(self.cpp_drop_taint_all_windows),
                "cpp_taint_all_active": bool(self._drop_taint_all),
                # cumulative queue-side sensor (0 when the sink files no drop notices)
                "cpp_queue_dropped": int(getattr(cpp, "dropped", 0) or 0),
                "tainted_inflight": len(self._tainted),
                # keyed taint (#11): requests carrying a per-stream taint, and
                # the number of (req, act, layer) keys currently held
                "tainted_keyed_inflight": len(self._tainted_keys),
                "taint_keys_inflight": int(self._taint_key_count),
                "taint_keys_collapsed": int(self.taint_keys_collapsed),
                "capture_hole_taints": int(self.capture_hole_taints),
                "capture_hole_taints_applied": int(self.capture_hole_taints_applied),
                # WHICH requests were attributed a loss (bounded; see the cap)
                "cpp_drop_req_ids": sorted(set(self._drop_attributed)),
                "cpp_drop_reqs_untracked": int(self.cpp_drop_reqs_untracked),
                # ...and WHICH STREAM each lost, so a consumer can ask whether
                # a given probe's layers were among the losses for a request
                "cpp_drop_streams_by_req": {
                    r: sorted([f"{a}@{l}" for a, l in ks])
                    for r, ks in self._drop_attributed_keys.items()},
                "cpp_drop_keys": int(self.cpp_drop_keys),
                # ...and WHAT they lost, by deadline class / stream / shed path
                "cpp_drop_by_class": dict(self.cpp_drop_by_class),
                "cpp_drop_by_layer": dict(self.cpp_drop_by_layer),
                "cpp_drop_by_source": dict(self.cpp_drop_by_source),
                # per-rank counters straight off the queue (independent of the
                # notice ledger above: if the two disagree, something was lost
                # between the drop and its notice)
                "cpp_queue_dropped_by_rank":
                    [int(x) for x in (getattr(cpp, "dropped_by_rank", None) or [])],
                "cpp_queue_evicted": int(getattr(cpp, "evicted", 0) or 0),
            }

    # -- worker thread ------------------------------------------------------ #
    def start(self) -> None:
        if self._thread is not None:
            return
        self._abort.clear()
        self._stop_requested = False
        self._thread = threading.Thread(
            target=self._run, name="miso-probe-worker", daemon=True)
        self._thread.start()

    def stop(self, graceful: bool = True, timeout: float = 5.0) -> None:
        """graceful: process everything already queued, then exit.
        abort: stop ASAP, abandoning queued items (counted in `.discarded`).
        """
        if self._thread is None:
            return
        deadline = time.monotonic() + max(0., timeout)
        if not graceful:
            self._abort.set()
        if self._thread.is_alive() and not self._stop_requested:
            if graceful:
                try:
                    self._q.put(_SENTINEL, timeout=max(0., deadline - time.monotonic()))
                except queue.Full as exc:
                    raise TimeoutError("probe worker stop timed out while queuing shutdown") from exc
            else:
                try:
                    self._q.put_nowait(_SENTINEL)  # unblock a waiting get()
                except queue.Full:
                    pass
            self._stop_requested = True
        if self._ring_sink is not None:
            self._ring_sink.stop()  # wake the drain_slices() wait so it can exit
        self._thread.join(max(0., deadline - time.monotonic()))
        if self._thread.is_alive():
            # Keep ownership and context until the actual consumer exits.
            # A later stop can wait again; start must not launch a second worker.
            raise TimeoutError("probe worker did not finish before shutdown deadline")
        self._thread = None
        with self._lock:
            # No further slice can read context now. A request with no selected
            # monitor may have no scoring state and no final scheduler step.
            if self._local_score_runs is not None:
                for rid, run in self._local_score_runs.items():
                    self.store.finish(rid, run)
                self._local_score_runs.clear()
            self._prompt_lengths.clear()
            self._request_generations.clear()
            self._resolved_positions.clear()
            self._position_bindings.clear()
            self._request_progress.clear()
            self.generation_progress.clear()
        if not graceful:
            with self._lock:
                self.discarded += self._q.qsize()

    def join(self) -> None:
        """Block until the queue is fully drained (tests)."""
        if self._ring_sink is not None:
            # best-effort: wait for the C++ slice queue to empty, then the
            # control queue. (in-flight slices on the worker may still be
            # processing; sufficient for the flush-before-finalize use.)
            import time as _t
            for _ in range(2000):
                if self._ring_sink.qsize == 0:
                    break
                _t.sleep(0.001)
        self._q.join()

    def _run(self) -> None:
        try:
            self._run_consumer()
        finally:
            if self._scoring_buffer is not None:
                if self._abort.is_set():
                    self._scoring_buffer.discard()
                else:
                    self._scoring_buffer.drain(force=True)

    def _run_consumer(self) -> None:
        if self._ring_sink is not None:
            if self._batch_sink:
                self._run_ring_sink_batched()
            else:
                self._run_ring_sink()
            return
        while True:
            if self._abort.is_set():
                break
            self._poll_pressure_notices()
            self._release_speculative()
            try:
                item = self._q.get(timeout=0.05 if self.speculative.active else 0.25)
            except queue.Empty:
                self._flush_scoring()
                self._reclaim_retired()
                continue
            try:
                if item is _SENTINEL:
                    self._poll_pressure_notices()
                    break
                if isinstance(item, RegistryCommit):
                    item.execute(self._apply_registry_change)
                elif isinstance(item, _ScoringBarrier):
                    item.execute(self._flush_scoring)
                elif isinstance(item, _FinalizeAll):
                    self._do_finalize_many([(rid, False) for rid in self._tracked_request_ids()])
                elif isinstance(item, _Finalize):
                    self._do_finalize(item.req_id, force_invalid=item.force_invalid)
                else:
                    self._do_slice(item)
            finally:
                del item
                self._reclaim_retired()
                self._q.task_done()

    # -- C++ drop attribution ----------------------------------------------- #
    def _poll_drop_notices(self) -> None:
        """Drain the C++ queue's drop notices and taint the requests they name.

        The C++ SliceQueue/BatchQueue shed load under backpressure. Each shed
        item files a notice carrying the req_ids that were on it
        (DMI native/csrc/ring/drop_notice.h); draining that buffer here is
        what turns "N drops happened" into "these requests' verdicts are
        invalid" -- the same taint the Python-queue overflow path
        (`submit`, queue.Full) and the capture-mask path already apply.

        POLARITY (the invariant the tests pin): no notice => no taint. A quiet
        buffer must mean nothing was lost, never "we didn't look". So this is
        called on every drain round AND immediately before every finalize (which
        is where a taint has to be visible for a pooled verdict to come out
        valid=False), and it never taints on its own initiative.

        STICKY: if the notice buffer itself saturated, the losers' identities
        are gone. The C++ side reports `sticky` for that window; we then taint
        every request the worker knows about and keep `_drop_taint_all` set
        until the next clean poll, so everything observed in between is tainted
        too. Over-tainting is the safe direction; under-tainting is the bug
        being fixed.

        KEYED (#11): a notice names the (hook, layer) that was lost, so the
        taint it files is keyed by (req_id, act_name, layer) and only the
        probes SUBSCRIBED to that stream go invalid. The sticky path stays
        blanket -- when the losers cannot be named, neither can the streams.

        Tolerant of a sink without the API (older .so, the test FakeBatchQueue):
        no method => nothing to poll => no taint."""
        # Same barrier, other source: capture holes filed by the governor's
        # rung-3 shrink actuator must land before this round's scoring too.
        self._poll_pressure_notices()
        self._apply_pending_hole_taints()
        sink = self._ring_sink
        poll = getattr(sink, "drain_drop_notices", None)
        if poll is None:
            return
        try:
            res = poll(4096)
        except Exception as e:      # never let telemetry kill the worker loop
            print(f"[miso] drain_drop_notices raised: {e}")
            return
        notices = res.get("notices") or ()
        sticky = bool(res.get("sticky"))
        lost = int(res.get("overflow") or 0)
        if not notices and not sticky and not self._drop_taint_all:
            return                   # the common case: nothing was lost
        # notice tuple: (source, hook, layer_no, step_seq, start_token,
        #                end_token, nbytes, ts_us, [req_ids])
        views = []
        with self._registry_lock:
            for n in notices:
                views.append(self._capture_epochs.resolve(n[10]) if len(n) > 10 else None)
        with self._lock:
            for n, view in zip(notices, views):
                self.cpp_drop_notices += 1
                self.cpp_drop_items += 1
                # per-class / per-layer ledger. rank rides at index 9 on a
                # current .so; an older one has no rank field, and "unknown" must
                # read as unknown rather than silently as best_effort.
                rank = int(n[9]) if len(n) > 9 else -1
                cls = _RANK_CLASS.get(rank, "unknown")
                self.cpp_drop_by_class[cls] = self.cpp_drop_by_class.get(cls, 0) + 1
                hook = str(n[1])
                layer = int(n[2])
                lk = str(layer)
                self.cpp_drop_by_layer[lk] = self.cpp_drop_by_layer.get(lk, 0) + 1
                src = str(n[0])
                self.cpp_drop_by_source[src] = self.cpp_drop_by_source.get(src, 0) + 1
                for rid in n[8]:
                    # KEYED: this request lost THIS stream, not "some data".
                    if view is not None:
                        self._add_generation_loss(view, rid, hook, layer)
                        self.cpp_drop_keys += 1
                    elif self.declared_monitors is not None and rid not in self._prompt_lengths:
                        pass  # the request is over, and its ID may be used again
                    elif self._add_key_taint(rid, hook, layer):
                        self.cpp_drop_keys += 1
                    self.cpp_drop_reqs += 1
                    self._drop_attributed.append(rid)
                    self._drop_attributed_keys.setdefault(rid, set()).add(
                        (hook, layer))
            over = len(self._drop_attributed) - self._DROP_ATTRIBUTED_CAP
            if over > 0:
                del self._drop_attributed[:over]
                self.cpp_drop_reqs_untracked += over
            over_k = len(self._drop_attributed_keys) - self._DROP_ATTRIBUTED_CAP
            if over_k > 0:
                for rid in list(self._drop_attributed_keys)[:over_k]:
                    del self._drop_attributed_keys[rid]
                self.cpp_drop_reqs_keys_untracked += over_k
            if sticky:
                self.cpp_drop_notices_lost += lost
                if not self._drop_taint_all:
                    self.cpp_drop_taint_all_windows += 1
                self._drop_taint_all = True
                # every request the worker is currently accumulating for
                self._tainted.update(k[0] for k in self._state)
            else:
                # the previous sticky window (if any) is over
                self._drop_taint_all = False

    def _run_ring_sink(self) -> None:
        """Design-A loop: drain SLICES from the C++ SliceQueue (the wait releases
        the GIL, so the p2p extraction thread is never blocked on us), then drain
        CONTROL items (finalize/stop) from the Python queue non-blocking."""
        stop = False
        while not stop:
            if self._abort.is_set():
                break
            # attribution BEFORE the slices of this round: a request whose
            # earlier slice was shed must already be tainted when its surviving
            # slices score.
            self._poll_drop_notices()
            # slices: GIL released during the blocking wait inside drain_slices
            for tup in self._ring_sink.drain_slices(256, 50):
                self._do_slice(Slice(*tup))
                del tup
            self._release_speculative()
            # ...and again after, so a drop that happened DURING this round is
            # attributed before the control items (finalize) below run.
            self._poll_drop_notices()
            # control items: finalize / stop (rare, off the slice hot path)
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                try:
                    if isinstance(item, (_Finalize, _FinalizeAll, _ScoringBarrier)) or item is _SENTINEL:
                        while self._ring_sink.qsize:
                            for tup in self._ring_sink.drain_slices(256, 0):
                                self._do_slice(Slice(*tup))
                                del tup
                        self._poll_drop_notices()
                    if item is _SENTINEL:
                        stop = True
                    elif isinstance(item, _ScoringBarrier):
                        item.execute(self._flush_scoring)
                    elif isinstance(item, RegistryCommit):
                        # The engine delivery barrier puts all old items in the
                        # native queue first. Drain beyond the 256-item chunk.
                        while self._ring_sink.qsize:
                            for tup in self._ring_sink.drain_slices(256, 0):
                                self._do_slice(Slice(*tup))
                        self._poll_drop_notices()
                        item.execute(self._apply_registry_change)
                    elif isinstance(item, _FinalizeAll):
                        for rid in self._tracked_request_ids():
                            self._do_finalize(rid)
                    elif isinstance(item, _Finalize):
                        self._do_finalize(item.req_id,
                                          force_invalid=item.force_invalid)
                    else:
                        self._do_slice(item)
                finally:
                    del item
                    self._q.task_done()
            self._reclaim_retired()

    def _run_ring_sink_batched(self) -> None:
        """Batch-submit loop: drain HookBatches from the C++
        BatchQueue (the wait releases the GIL), then drain CONTROL items.

        ONE taint snapshot per
        drain round (not a lock per slice); probe routing decided ONCE per hook
        batch (which probes match this act_name/layer); then dispatch. The
        ready built-in inputs may be scored together by BatchedScorer; arbitrary
        programs keep their ordinary callbacks. Neither path changes the
        transport protocol."""
        stop = False
        while not stop:
            if self._abort.is_set():
                break
            # drop attribution first: a HookBatch shed by the C++ byte cap names
            # the req_ids it was carrying, and those must be tainted BEFORE the
            # surviving batches of this round score.
            self._poll_drop_notices()
            # one taint snapshot for the whole drain round (cheap, coarse:
            # a request tainted mid-round is caught next round / at finalize).
            wait_ms = 50
            if self._scoring_buffer:
                wait_ms = min(wait_ms, max(0, math.ceil(self._scoring_buffer.wait_seconds() * 1000)))
            batches = self._ring_sink.drain_batches(64, wait_ms)
            if batches:
                tainted, taint_all, tkeys = self._taint_snapshot()
                self._process_hook_batches(batches, tainted, taint_all, tkeys)
            del batches
            # Before handling control items, drain the batch queue to empty so
            # any already-delivered batch is processed before a finalize pops
            # state (see _drain_batches_to_empty).
            self._drain_batches_to_empty()
            # Batch only control items already available. Consecutive completed
            # requests can share scoring; never wait for another completion.
            controls = []
            for _ in range(64):
                try:
                    controls.append(self._q.get_nowait())
                except queue.Empty:
                    break
            try:
                i = 0
                while i < len(controls):
                    item = controls[i]
                    i += 1
                    if item is _SENTINEL:
                        stop = True
                    elif isinstance(item, _ScoringBarrier):
                        self._drain_batches_to_empty()
                        item.execute(self._flush_scoring)
                    elif isinstance(item, RegistryCommit):
                        self._drain_batches_to_empty()
                        item.execute(self._apply_registry_change)
                    elif isinstance(item, _FinalizeAll):
                        self._drain_batches_to_empty()
                        self._do_finalize_many([(rid, False) for rid in self._tracked_request_ids()])
                    elif isinstance(item, _Finalize):
                        requests = [(item.req_id, item.force_invalid)]
                        while i < len(controls) and isinstance(controls[i], _Finalize):
                            requests.append((controls[i].req_id, controls[i].force_invalid))
                            i += 1
                        # All these finalizations were enqueued after their
                        # adapter delivery barriers. Drain tails before pooling.
                        self._drain_batches_to_empty()
                        self._do_finalize_many(requests)
                    else:
                        self._do_slice(item)
            finally:
                for _ in controls:
                    self._q.task_done()
                if controls:
                    del item
                del controls
            self._reclaim_retired()
            self._flush_scoring()

    def _process_hook_batches(self, batches, tainted, taint_all, tkeys):
        if self.stage_rows is not None:
            self._stage_batches([HookBatch(*tup) for tup in batches])
            return
        if self.speculative.active:
            # Trim committed verify rows, hold undecided drafts, apply windows.
            batches = self._gate_batches([HookBatch(*tup) for tup in batches])
        else:
            batches = [HookBatch(*tup) for tup in batches]
        if len(batches) == 1:
            # There is no second handoff to combine. The bounded immediate
            # path can consume this batch without holding its transport buffer.
            self._route_and_fire_batch(batches[0], tainted, taint_all, tkeys)
            self._flush_scoring()
            return
        self._scoring_defer += 1
        try:
            for b in batches:
                self._route_and_fire_batch(b, tainted, taint_all, tkeys)
        finally:
            self._scoring_defer -= 1
        self._flush_scoring()

    def _stage_batches(self, batches):
        """Hand committed rows to the serving engine, which scores them once a step ends.

        A step's hooks share one layout, so the gate decides each request's rows once for all
        of them. ``stage_rows(hooks, [(request ID, first row, start, end)])`` gets the handoff
        tensors themselves. The engine may keep views until a commit consumes them, as held
        drafts do until their round is decided. It copies rows that it keeps for longer."""
        steps = []
        for b in batches:
            layout = b.req_ids, b.segments.tolist(), b.capture_lease
            if steps and steps[-1][1] == layout:
                steps[-1][0].append(b)
            else:
                steps.append(([b], layout))
        for hooks, (req_ids, segments, _) in steps:
            ranges, prompts = self._segment_context(hooks[0])
            ready = []
            for rid, (row, start, end, _) in zip(req_ids, segments):
                if end <= start:
                    continue
                rows = _HeldRows(hooks, rid, row - start)
                pieces = self._admit_speculative(rid, None if ranges is None else ranges.get(rid),
                                                 start, end, prompts.get(rid), lambda rows=rows: rows)
                ready.extend((rid, row + lo - start, lo, hi) for lo, hi in pieces or ())
            if ready:
                self.stage_rows(hooks, ready)
        self._release_speculative()

    def _flush_scoring(self, force=False):
        if self._scoring_buffer is not None:
            self._scoring_buffer.drain(force=force)

    def _drain_batches_to_empty(self) -> None:
        """Drain every HookBatch currently in the C++ BatchQueue (non-blocking).

        The adapter barriers each finished request's tail INTO the queue
        (drain_to_sink_and_wait) BEFORE enqueuing its finalize on self._q, so
        draining to empty before a finalize guarantees the request's last slices
        are accumulated before its state is popped -- otherwise a late-drained
        prefill HookBatch would re-create fresh state AFTER finalize ran,
        silently truncating pooled accumulators. Benign per-slice (slices drain
        steadily); real with the coarser batch drain unit.

        Also the drop-attribution barrier: this runs immediately before every
        finalize, so polling the C++ drop notices at the END of it guarantees a
        request that lost a HookBatch is tainted before its pooled verdict is
        computed -- i.e. the verdict comes out valid=False."""
        while self._ring_sink.qsize:
            # ATTRIBUTION INSIDE THE LOOP, not only on exit. Under a sustained
            # burst the queue never reaches empty, so the worker stays in this
            # loop for the whole burst; polling only after it would leave every
            # score computed during the burst stamped valid=True. Measured on
            # the FIFO-shedding arm before this fix: 3920/3920 streaming scores
            # valid across a run that shed 76% of its HookBatches, 779 of them
            # on the streaming layer. The poll is a mutex + an empty-deque
            # check when nothing was lost, which is the common case.
            self._poll_drop_notices()
            more = self._ring_sink.drain_batches(64, 0)
            if not more:
                break
            tainted, taint_all, tkeys = self._taint_snapshot()
            self._process_hook_batches(more, tainted, taint_all, tkeys)
        self._poll_drop_notices()
        # Commit notices that arrived since the last handoff release held rows.
        self._release_speculative()

    def _taint_snapshot(self):
        """One (blanket set, sticky flag, keyed map) snapshot per drain round.

        Cheap and coarse by design (the batching-design note): a request tainted
        mid-round is caught next round or at finalize, and the finalize path
        re-reads the taint under the lock."""
        with self._lock:
            return (set(self._tainted), self._drop_taint_all,
                    {r: frozenset(k) for r, k in self._tainted_keys.items()})

    def _route_and_fire_batch(self, b: HookBatch, tainted: set,
                              taint_all: bool = False,
                              tainted_keys: Optional[dict] = None) -> None:
        with self._captured_configuration(b):
            self._route_captured_batch(b, tainted, taint_all, tainted_keys)

    def _route_captured_batch(self, b, tainted, taint_all, tainted_keys, only=None):
        """Route matching probes once, prepare inputs, and score ready groups.

        The per-slice path scans every probe for every slice; here the
        act_name/layer match is decided once for the whole HookBatch (all its
        slices share act_name+layer_no), then applied to each reconstructed
        slice -- the fixed per-item routing scan is amortized 1/N.

        `taint_all` is the sticky fail-safe from a saturated C++ drop-notice
        buffer: the losers can't be named, so everything seen in this window is
        tainted -- and recorded in `_tainted`, so the request's later finalize
        is invalid too, not just its streaming scores."""
        # ingest accounting (governor rung-3 sensor): bytes and HookBatches
        # this worker actually received, by layer. Counted BEFORE routing so a
        # captured-but-unsubscribed stream still shows up as cost paid.
        if only is None:
            try:
                self.ingest_bytes += int(b.tensor.nbytes)
                self.ingest_batches += 1
                lk = int(b.layer_no)
                self.ingest_by_layer[lk] = self.ingest_by_layer.get(lk, 0) + \
                    int(b.tensor.nbytes)
            except Exception:
                pass
            if is_head_act(b.act_name):
                # an in-graph head node's score batch [rows, K]: one
                # column per placed monitor, routed at the physical identity
                # to exactly that monitor's scalar program.
                self.inline_score_batches += 1
                for programs, scores in head_batches(b, self._scoring_probes()):
                    self._route_captured_batch(scores, tainted, taint_all, tainted_keys,
                                               only=programs)
                return
        if only is not None:
            probes = list(only)
        elif self._static_routing:
            source = self._scoring_probes()
            cached = self._hook_probes.get((b.act_name, b.layer_no))
            if cached is None or cached[0] is not source:
                cached = self._hook_probes[(b.act_name, b.layer_no)] = (
                    source, [p for p in source if p.matches(b.act_name, b.layer_no)
                             and getattr(p, "inline_hooks", None) is None])
            probes = list(cached[1])
        else:
            probes = [p for p in self._scoring_probes() if p.matches(b.act_name, b.layer_no)
                      and getattr(p, "inline_hooks", None) is None]
        if not probes:
            return
        # Decode CPU metadata once for selection, shed accounting and views.
        # Keep it local to this handoff: the next batch can have different rows
        # and a different capture-time selection, even for the same requests.
        segment_rows = b.segments.tolist()
        # request-guided selection (A[r,p]) THEN governor shed -- the order is
        # normative: selection is
        # configuration, decided before degradation, so a pair the selector
        # never asked for is never counted as shed. With no table `per_req`
        # stays None and the whole batch shares one probe list, exactly as
        # before (one `is None` test per batch and per slice, no lookups).
        per_req = None
        if self._scoring_selection() is not None:
            per_req = self._select_batch(b, probes, segment_rows)  # also does the shed split
            if per_req is None:
                return
        elif self._shed_classes or self._compute_shed:
            kept, shed = [], []
            for p in probes:
                (shed if self._is_shed(p) else kept).append(p)
            if shed:
                seg = segment_rows
                n = sum(1 for j in range(len(b.req_ids))
                        if int(seg[j][2]) - int(seg[j][1]) > 0)
                with self._lock:
                    for p in shed:
                        self.shed_slices[p.name] = \
                            self.shed_slices.get(p.name, 0) + n
            probes = kept
            if not probes:
                return
        if taint_all and b.req_ids:
            with self._lock:
                self._tainted.update(b.req_ids)
            tainted = set(tainted) | set(b.req_ids)
        tkeys = tainted_keys or {}
        scorer = self._scorer
        if (scorer is not None and not self._scoring_defer
                and self._scoring_buffer.config.max_wait_ms == 0
                and not self._scoring_buffer.config.latency_budgets_ms
                and self._scoring_buffer.config.compute_policy is None
                and len(b.req_ids) <= 1 and len(probes) <= 16
                and all(scorer.supports(p) and not prepared_program(p)
                        and getattr(p, "pooling", None) in ("last", "stream")
                        and getattr(p, "deadline_tokens", None) is None for p in probes)):
            # Packing a tiny immediate batch costs more than its dot products.
            # This changes execution only, never the selected monitor set.
            scorer.stats["small_batch_bypasses"] += 1
            scorer = None
        pending = [] if scorer is not None else None
        if scorer is not None:
            scorer.begin_dispatch()
        fire = probes                    # rebound per slice only when selecting
        # One short lock and one snapshot per HookBatch, not one per request.
        # Finalization runs on this worker; producers can only add live context.
        if self._static_routing and self._capture_view is not None:
            prompt_lengths = self._capture_view.prompt_lengths
        else:
            with self._lock:
                prompt_lengths = ({rid: self._prompt_lengths.get(rid) for rid in b.req_ids}
                                  if self._prompt_lengths else None)
            if self._capture_view is not None:
                prompt_lengths = self._capture_view.prompt_lengths
        if self._batch_accumulation and scorer is not None:
            from .catalog_batch import prepare as prepare_catalog_batch
            if prepare_catalog_batch(self, b, probes, per_req, segment_rows,
                                     prompt_lengths, tainted, tkeys):
                return
        if (self._batch_accumulation and scorer is not None
                and self._scoring_declarations() is not None):
            handled = self._accumulate_batch(b, probes, per_req, segment_rows, prompt_lengths)
            if handled:
                # Programs consumed whole stay out of the per-request loop; the
                # selected set and its counters are unchanged.
                if per_req is not None:
                    per_req = {rid: tuple(p for p in fire if p not in handled)
                               for rid, fire in per_req.items()}
                    if not any(per_req.values()):
                        if pending:
                            self._finish_scores(pending)
                        return
                else:
                    probes = fire = [p for p in probes if p not in handled]
                    if not probes:
                        if pending:
                            self._finish_scores(pending)
                        return
        row_heads = self._row_heads(probes, scorer) if self._batch_accumulation else {}
        for observation in _iter_batch_slices(b, prompt_lengths, segment_rows):
            s = observation
            if per_req is not None:
                fire = per_req.get(s.req_id, ())
                if not fire:
                    continue
            blanket = s.req_id in tainted
            keys = tkeys.get(s.req_id)
            source_id = scorer.source_id() if scorer is not None else None
            for probe in fire:
                if self._is_shed(probe) and self._scoring_declarations() is not None:
                    with self._lock:
                        self.shed_slices[probe.name] = self.shed_slices.get(probe.name, 0) + 1
                    self._suppress_observation(probe, observation)
                    continue
                # #11: this probe is invalid only if a stream IT subscribes to
                # was lost -- losing an unsubscribed layer leaves it valid.
                valid = (not blanket and not self._keys_hit(probe, keys)
                         and not self._incomplete(s.req_id, probe.name, s.end_token))
                d = row_heads.get(probe) if row_heads else None
                if d is not None and observation.prompt_length is not None:
                    # Stateless per-token head: emit its rows without per-row
                    # observation views, state lookups or prepare wrappers.
                    self._emit_rows(probe, d, observation, source_id, valid, scorer, pending)
                    continue
                for s in self._monitor_inputs(probe, observation):
                    state = self._input_state(s.req_id, probe, s)
                    self._record_input_coverage(probe, s)
                    if state.get("_input_complete"):
                        continue
                    self._record_terminal_input(probe, s, state)
                    # Same source but different position selections are not the
                    # same ready input. Matching subranges still batch together.
                    identity = ((source_id, s.start_token, s.end_token)
                                if self.declared_monitors is not None else source_id)
                    try:
                        if scorer is not None and scorer.supports(probe):
                            self._prepare_scoring_input(
                                scorer, probe, s, state, identity, valid, pending)
                            continue
                        state.pop("_batch_source", None)
                        state.pop("_batch_candidates", None)
                        score = self._callback_activity.call(probe, "on_slice", s, state)
                    except Exception as e:
                        print(f"[miso] probe {probe.name} on_slice raised: {e}")
                        ev = self._input_score_event(probe, s, state, float("nan"), valid, failed=True)
                        if pending is None:
                            self._emit(ev)
                        else:
                            pending.append((ev, None, False))
                        continue
                    if score is not None:
                        if getattr(probe, "finalizes_on_input", False) and math.isfinite(score):
                            state["_input_complete"] = True
                        ev = self._input_score_event(probe, s, state, score, valid)
                        if pending is None:
                            self._emit(ev)
                        else:
                            pending.append((ev, None, False))
        if pending is not None:
            self._finish_scores(pending)

    def _prepare_scoring_input(self, scorer, probe, observation, state, identity, valid, pending):
        ready = scorer.prepare(probe, observation, state, identity)
        if ready is None:
            return
        error = self._input_coverage_error(observation.req_id, probe, observation=observation)
        observation = self._release_independent_input(probe, observation)
        if error:
            pending.append((ScoreEvent(
                observation.req_id, probe.name, observation.act_name, observation.layer_no,
                observation.start_token, observation.end_token, float("nan"), valid=False,
                absence_reason=error, deadline_class=self._deadline_for(probe)), None, False))
            return
        pending.append((ScoreEvent(
            observation.req_id, probe.name, observation.act_name, observation.layer_no,
            observation.start_token, observation.end_token, float("nan"),
            valid=valid and not state.get("_scoring_failed", False),
            absence_reason="incomplete_scoring" if state.get("_scoring_failed") else "",
            deadline_class=self._deadline_for(probe)), ready, bool(probe.finalizes_on_input)))
        if probe.finalizes_on_input:
            # Terminal input is now owned by the ready path. Completion drains
            # it instead of submitting a second score or absence.
            state["_input_complete"] = True

    def _finish_scores(self, pending, *, zero_token_budget=False):
        """Bind provenance before admitting ready vectors to scoring."""
        if self._scoring_buffer is not None:
            for ev, _, _ in pending:
                self._stamp_configuration(ev)
                if not getattr(ev, "_capture_bound", False):
                    ev.capture_ts_us = ev.capture_ts_us or self._capture_timestamp
                    ev._capture_bound = True
            if not self._scoring_defer and self._scoring_buffer.try_immediate(pending, zero_token_budget=zero_token_budget):
                return
            self._scoring_buffer.add(pending)
            if not self._scoring_defer or self._scoring_buffer.deadline_due():
                self._flush_scoring()
            return
        ready = [item for _, item, _ in pending if item is not None]
        scores = iter(self._scorer.score(ready)) if ready else iter(())
        for ev, item, require_result in pending:
            if item is not None:
                result = next(scores)
                if isinstance(result, Exception):
                    print(f"[miso] probe {ev.probe} scoring raised: {result}")
                    result = None
                if result is None or not math.isfinite(result):
                    ev.score, ev.valid, ev.absence_reason = float("nan"), False, "scoring_error"
                else:
                    ev.score = result
            self._emit(ev)

    def compute_pressure(self):
        """A metadata snapshot, safe to sample while the scorer releases the GIL."""
        sample = self._scoring_buffer.pressure() if self._scoring_buffer is not None else {}
        return self._callback_activity.pressure(sample)

    def compute_stats(self):
        """Actual scoring work, separate from transport batch counters."""
        return {"enabled": self._scorer is not None,
                "batching_enabled": self._scorer is not None and self._scorer.batching,
                **(dict(self._scorer.stats) if self._scorer is not None else {}),
                "callback_activity": self._callback_activity.snapshot(),
                "scoring_buffer": self._scoring_buffer.report() if self._scoring_buffer is not None else None}

    def _slot_for(self, rid):
        slot = self._request_slots.get(rid)
        if slot is None:
            if self._free_slots:
                slot = self._free_slots.pop()
            else:
                slot = self._slot_count
                self._slot_count += 1
            self._request_slots[rid] = slot
        return slot

    @staticmethod
    def _note_terminal_range(state, hook, lo, hi):
        """`_record_terminal_input` for an already clipped physical range."""
        ranges = state.get("_terminal_input_ranges")
        if ranges is None:
            ranges = state["_terminal_input_ranges"] = {}
        old = ranges.get(hook, ())
        if not old:
            ranges[hook] = ((lo, hi),)
        elif len(old) == 1 and old[0][1] == lo:
            ranges[hook] = ((old[0][0], hi),)
        else:
            if any(lo < end and start < hi for start, end in old):
                state["_terminal_duplicate"] = True
            from .declarations import union_intervals
            ranges[hook] = union_intervals((*old, (lo, hi)))

    def _accumulate_batch(self, b, probes, per_req, segment_rows, prompt_lengths):
        """Feed one HookBatch whole to every program that accumulates batches.

        Eligible programs are declared stateful, read every response token,
        consume no terminal row, need no resolved position, are not shed, and
        run under the batched scorer without callback overrides. For each
        such program the selected requests' rows are clipped exactly as
        `MonitorDeclaration.inputs` clips them (response rows, bounded by the
        terminal position when one is known), their coverage is recorded, and
        the program updates all of their state in one call. Requests without
        a known prompt length keep the per-request path for the whole batch.
        Returns the programs taken whole.
        """
        declared = self._scoring_declarations()
        view = self._capture_view
        terminals = None if view is None else view.terminal_positions
        generations = self._monitor_generations if view is None else view.generations
        hook = (b.act_name, b.layer_no)
        supported = self._supports_cache
        cache = self._accum_cache
        handled = []
        for p in probes:
            if not getattr(p, "accumulates_batches", False):
                continue
            ok = supported.get(id(p))
            if ok is None:
                ok = supported[id(p)] = self._scorer.supports(p)
            if not ok:
                continue
            name = p.name
            d = declared.declarations.get(name)
            if (d is None or d.consumes == "independent" or d.steps.mode != "per_token"
                    or d.terminal_input not in ("none", "complete")
                    or getattr(p, "requires_position", False) or self._is_shed(p)):
                continue
            coverage = d.input_completeness == "declared"
            consumes_terminal = d.terminal_input != "none"
            gen = generations.get(name, 0)
            items = []
            for j, rid in enumerate(b.req_ids):
                if per_req is not None and p not in per_req.get(rid, ()):
                    continue
                seg = segment_rows[j]
                db_s, db_e = seg[1], seg[2]
                if db_e - db_s <= 0:
                    continue
                pl = None if prompt_lengths is None else prompt_lengths.get(rid)
                if pl is None:
                    items = None
                    break
                start = db_s if db_s > pl else pl
                end = db_e
                if terminals is not None:
                    terminal = terminals.get(rid)
                    if terminal is not None:
                        # The completed computed position is inclusive.
                        limit = terminal + 1
                        if limit < end:
                            end = limit
                if start >= end:
                    continue
                # One handle per (request, monitor, generation): the state
                # dict and coverage record the per-request path would look up
                # on every row. Released with the request.
                by_rid = cache.get(rid)
                entry = None if by_rid is None else by_rid.get(name)
                if entry is None or entry[0] != gen:
                    state = self._input_state(rid, p)
                    cov = None
                    if coverage:
                        key = (rid, name, gen)
                        cov = self._input_coverage.get(key)
                        if cov is None:
                            from .input_binding import InputCoverage
                            cov = self._input_coverage[key] = InputCoverage()
                    entry = (gen, state, cov, self._slot_for(rid))
                    if by_rid is None:
                        by_rid = cache[rid] = {}
                    by_rid[name] = entry
                _, state, cov, slot = entry
                if cov is not None:
                    cov.record(hook, start, end)
                if state.get("_input_complete"):
                    continue
                if consumes_terminal:
                    self._note_terminal_range(state, hook, start, end)
                items.append((slot, seg[0] + start - db_s, seg[0] + end - db_s, start - pl, state))
            if items is None:
                continue
            handled.append(p)
            if items:
                self._callback_activity.call(p, "accumulate_batch", b.act_name, b.layer_no,
                                             b.tensor, items)
                self.accumulated_batches += 1
                self.accumulated_requests += len(items)
        return handled

    def _row_heads(self, probes, scorer):
        """Stateless per-token heads whose per-row input is the captured row itself.

        Declared `independent`, `per_token`, no terminal row, no resolved
        position; linear or MLP heads pooling `last`/`stream`, or prepared
        programs whose `prepare_input` is the identity on one response row
        (`row_input`). Their rows can be emitted straight from a request's
        slice with the same events and identities the per-row path produces.
        """
        declared = self._scoring_declarations()
        if declared is None or scorer is None:
            return {}
        heads = {}
        supported = self._supports_cache
        for p in probes:
            if getattr(p, "requires_position", False):
                continue
            ok = supported.get(id(p))
            if ok is None:
                ok = supported[id(p)] = scorer.supports(p)
            if not ok:
                continue
            kind = scoring_type(p)
            if kind in (LinearProbe, MLPProbe):
                if getattr(p, "pooling", None) not in ("last", "stream"):
                    continue
            elif not (prepared_program(p) and getattr(p, "row_input", False)):
                continue
            d = declared.declarations.get(p.name)
            if (d is None or d.consumes != "independent" or d.steps.mode != "per_token"
                    or d.terminal_input != "none"):
                continue
            heads[p] = d
        return heads

    def _emit_rows(self, probe, d, s, source_id, valid, scorer, pending):
        """Emit one score event and ready row per response position of slice `s`.

        Mirrors `MonitorDeclaration.inputs` clipping (response rows, bounded by
        a known terminal position), `_record_input_coverage` per row (one
        contiguous record), `_input_coverage_error` for independent heads, and
        `BatchedScorer.prepare`'s row identities.
        """
        start = s.start_token if s.start_token > s.prompt_length else s.prompt_length
        end = s.end_token
        view = self._capture_view
        if view is not None:
            terminal = view.terminal_positions.get(s.req_id)
            if terminal is not None and terminal + 1 < end:
                end = terminal + 1
        if start >= end:
            return
        hook = (s.act_name, s.layer_no)
        hooks = d.hooks
        duplicates = False
        if d.input_completeness == "declared":
            key = self._state_key(s.req_id, probe.name)
            cov = self._input_coverage.get(key)
            if cov is None:
                from .input_binding import InputCoverage
                cov = self._input_coverage[key] = InputCoverage()
            cov.record(hook, start, end)
            duplicates = any(cov.duplicates.get(h) for h in hooks)
        deadline = self._deadline_for(probe)
        rows = s.tensor
        base = start - s.start_token
        name, rid = probe.name, s.req_id
        for pos in range(start, end):
            error = cov.error(hooks, ((pos, pos + 1),)) if duplicates else ""
            event = ScoreEvent(rid, name, s.act_name, s.layer_no, pos, pos + 1, float("nan"),
                               valid=bool(valid) and not error, absence_reason=error,
                               deadline_class=deadline)
            if error:
                pending.append((event, None, False))
            else:
                pending.append((event, scorer.row_input(probe, rows[base + pos - start],
                                                        (source_id, pos, pos + 1)), False))
        self.accumulated_requests += 1

    def _select_batch(self, b: HookBatch, probes: list, segment_rows=None):
        """Per-request probe lists for one HookBatch: SELECTION, then shed.

        Returns {req_id: tuple(probes to fire)}, or None when this batch has
        nothing left to score at all. The subset is read ONCE per unique req_id
        (a HookBatch carries one slice per request) and the split is cached, so
        the per-item cost is the same amortized 1/N as the (act, layer) routing;
        the COUNTERS are still per slice, so for every routed probe
        `selected_off_slices + shed_slices + fired == slices`.

        CONSTRAINT (normative): a pair
        with A[r,p]=0 is counted in `selected_off_slices` and NEVER in
        `shed_slices` -- selection is configuration, shed is degradation, and
        the two ledgers must stay disjoint or the governor's shed accounting
        starts reporting the selector's choices as load-shed damage."""
        sel = self._scoring_selection()
        seg = b.segments.tolist() if segment_rows is None else segment_rows
        if self._static_routing and self._scoring_declarations() is not None:
            fast = self._select_batch_static(b, probes, seg, sel)
            if fast is not False:
                return fast
        decided: dict = {}
        off_counts: dict = {}
        shed_counts: dict = {}
        live = False
        for j, rid in enumerate(b.req_ids):
            if int(seg[j][2]) - int(seg[j][1]) <= 0:
                continue                  # no rows for this request in this batch
            d = decided.get(rid)
            if d is None:
                subset = sel.subset_for(rid)
                fire, off, shed = [], [], []
                for p in probes:
                    if p.name not in subset:
                        off.append(p.name)
                    elif self._is_shed(p) and self._scoring_declarations() is None:
                        shed.append(p.name)
                    else:
                        fire.append(p)
                d = decided[rid] = (tuple(fire), tuple(off), tuple(shed))
                live = live or bool(fire)
            for n in d[1]:
                off_counts[n] = off_counts.get(n, 0) + 1
            for n in d[2]:
                shed_counts[n] = shed_counts.get(n, 0) + 1
        if off_counts or shed_counts:
            with self._lock:
                for n, c in off_counts.items():
                    self.selected_off_slices[n] = \
                        self.selected_off_slices.get(n, 0) + c
                for n, c in shed_counts.items():
                    self.shed_slices[n] = self.shed_slices.get(n, 0) + c
        if not live:
            return None
        return {rid: d[0] for rid, d in decided.items()}

    def _select_batch_static(self, b, probes, seg, sel):
        """_select_batch with declarations, for host scoring processes.

        With declarations nothing is shed here, so a routed probe is either
        fired or selected-off. A batch only adds its live-slice count and
        per-probe fired counts; off counts (live minus fired) are settled
        into the shared ledger when it is read (_settle_selected_off). Returns
        False (use the general loop) for non-frozenset subsets or while some
        routed probe has no ledger entry yet, so the ledger's insertion order
        stays exactly that of the general loop.
        """
        hook = b.act_name, b.layer_no
        cached = self._hook_select.get(hook)
        if cached is None or cached[0] != probes:
            index = {p.name: i for i, p in enumerate(probes)}
            if len(index) != len(probes):
                return False
            cached = self._hook_select[hook] = [list(probes), index, tuple(index), False]
        if not cached[3]:
            with self._lock:
                cached[3] = all(n in self.selected_off_slices for n in cached[2])
            if not cached[3]:
                return False
        index = cached[1]
        decided, fired, live_slices = {}, {}, 0
        live = False
        for j, rid in enumerate(b.req_ids):
            if int(seg[j][2]) - int(seg[j][1]) <= 0:
                continue
            live_slices += 1
            d = decided.get(rid)
            if d is None:
                subset = sel.subset_for(rid)
                if type(subset) is not frozenset:
                    return False
                d = decided[rid] = tuple(probes[i] for i in sorted(index[n] for n in subset if n in index))
                live = live or bool(d)
            for p in d:
                fired[p.name] = fired.get(p.name, 0) + 1
        if live_slices:
            with self._lock:
                pending = self._pending_off.get(hook)
                if pending is None or pending[2] is not cached[2]:
                    if pending is not None:
                        self._settle_selected_off()
                    pending = self._pending_off[hook] = [0, {}, cached[2]]
                pending[0] += live_slices
                counts = pending[1]
                for n, c in fired.items():
                    counts[n] = counts.get(n, 0) + c
        if not live:
            return None
        return decided

    def _settle_selected_off(self):
        """Caller holds _lock: fold pending static-path off counts into the ledger."""
        for live, fired, names in self._pending_off.values():
            for n in names:
                count = live - fired.get(n, 0)
                if count:
                    self.selected_off_slices[n] += count
        self._pending_off.clear()

    def _tainted_now(self, req_id: str) -> bool:
        """BLANKET taint only ("is anything about this request untrustworthy
        for every probe?"). Kept as the coarse question; the scoring paths ask
        `_taint_view` instead, which also returns the per-stream keys."""
        return self._taint_view(req_id)[0]

    def _do_slice(self, s: Slice) -> None:
        if self.speculative.active and s.end_token > s.start_token:
            ranges, prompts = self._segment_context(s)
            def hold(s=s):
                return _HeldSlice(replace(s, tensor=s.tensor.clone()))
            pieces = self._admit_speculative(
                s.req_id, None if ranges is None else ranges.get(s.req_id), s.start_token,
                s.end_token, s.prompt_length if s.prompt_length is not None else prompts.get(s.req_id), hold)
            items = [] if pieces is None else [s if p == (s.start_token, s.end_token)
                                               else s.at_positions(*p) for p in pieces]
            items.extend(self._released_items(self.speculative.release()))
            self._route_released(items)
            return
        self._do_gated_slice(s)

    def _do_gated_slice(self, s: Slice) -> None:
        with self._captured_configuration(s):
            self._do_captured_slice(s)

    def accepts_committed(self, probes, requests):
        """For each (request ID, end), whether every probe would score its rows up to ``end`` as valid."""
        if any(self._is_shed(p) for p in probes):
            return [False] * len(requests)
        with self._lock:
            lossy = (self._drop_taint_all or self._tainted or self._tainted_keys or self._incomplete_monitors
                     or self._generation_losses or self._pressure_gaps)
        selection = self._scoring_selection()

        def accepts(rid, end):
            subset = None if selection is None else selection.subset_for(rid)
            if subset is not None and not all(p.name in subset for p in probes):
                return False
            if not lossy:
                return True
            blanket, keys = self._taint_view(rid)
            return not blanket and not any(
                self._keys_hit(p, keys) or self._incomplete(rid, p.name, end) for p in probes)

        return [accepts(rid, end) for rid, end in requests]

    def score_committed(self, probe, observation):
        """Score a committed input. In-graph logits can be delivered as one column."""
        return self._do_captured_slice(observation, (probe,))

    def _do_captured_slice(self, s, only=None):
        s = self._with_request_context(s)
        blanket, keys = self._taint_view(s.req_id)
        pending = []
        # A[r,p] for this request, read once. None on the no-table fast path --
        # the per-slice filter below then costs one `is not None` test.
        selection = self._scoring_selection()
        subset = None if selection is None else selection.subset_for(s.req_id)
        source = s
        for probe in only or self._scoring_probes():
            s = _program_observation(probe, source)
            if s is None:
                continue
            if subset is not None and probe.name not in subset:
                # not-selected: silent BY DECLARATION, and counted here (never
                # in the shed ledger -- see _select_batch). Filtered BEFORE the
                # shed check below, so config precedes degradation.
                with self._lock:
                    self.selected_off_slices[probe.name] = \
                        self.selected_off_slices.get(probe.name, 0) + 1
                continue
            valid = (not blanket and not self._keys_hit(probe, keys)
                     and not self._incomplete(s.req_id, probe.name, s.end_token))
            if self._is_shed(probe):        # governor rung: not scored, counted
                with self._lock:
                    self.shed_slices[probe.name] = \
                        self.shed_slices.get(probe.name, 0) + 1
                self._suppress_observation(probe, s)
                continue
            # The in-process consumer already owns the exact interval. No per-row
            # event serialization is needed for the GPU's final, unpooled logits.
            if only and valid and reads_logit(probe):
                return s.tensor[:, probe._score.slot]
            for item in self._monitor_inputs(probe, s):
                state = self._input_state(item.req_id, probe, item)
                self._record_input_coverage(probe, item)
                if state.get("_input_complete"):
                    continue
                self._record_terminal_input(probe, item, state)
                try:
                    if (self._scorer is not None and prepared_program(probe)
                            and self._scorer.supports(probe)):
                        self._prepare_scoring_input(
                            self._scorer, probe, item, state, self._scorer.source_id(), valid, pending)
                        continue
                    state.pop("_batch_source", None)
                    state.pop("_batch_candidates", None)
                    score = self._callback_activity.call(probe, "on_slice", item, state)
                except Exception as e:
                    if only is not None:
                        raise
                    print(f"[miso] probe {probe.name} on_slice raised: {e}")
                    self._emit(self._input_score_event(
                        probe, item, state, float("nan"), valid, failed=True))
                    continue
                if score is not None:
                    if getattr(probe, "finalizes_on_input", False) and math.isfinite(score):
                        state["_input_complete"] = True
                    self._emit(self._input_score_event(probe, item, state, score, valid))
        if pending:
            self._finish_scores(pending)

    def _do_finalize(self, req_id: str, force_invalid: bool = False,
                     _pending=None) -> None:
        own_pending = _pending is None
        if own_pending and self.speculative.active:
            # Rows held for undecided verify rounds precede the verdict.
            self._release_speculative((req_id,), finishing=True)
        self._poll_pressure_notices()
        pending = ((_CompletionBatch(self) if self._scoring_buffer is not None else [])
                   if own_pending else _pending)
        previous = self._capture_view
        self._capture_view = self._completion_view(req_id)
        start = len(pending)
        try:
            self._finalize_captured(req_id, force_invalid, pending)
            for ev, _, _ in pending[start:]:
                self._stamp_configuration(ev)
        finally:
            self._capture_view = previous
        if own_pending:
            self._finish_scores(pending)
            self._release_request(req_id)

    def _finalize_captured(self, req_id, force_invalid, pending):
        """Emit each pooled probe's final-token verdict for a finished request.

        A pooled probe (streaming=False, e.g. SEPs pooling="final") MUST emit a
        verdict at finalize, even when it has no usable final-token hidden — a
        hallucination monitor that silently drops a request's verdict is lying by
        omission. If the probe has no state, or its finalize returns None, we
        emit a ScoreEvent flagged `valid=False` with a NaN score. When the
        adapter flagged the finalize best-effort (`force_invalid`: delivery
        barrier timed out, sink failed, or the request's capture was masked
        mid-life) and the probe DOES have partial state, its finalize score is
        still emitted but flagged `valid=False` — a visible best-effort number
        that consumers must not trust, which beats erasing it. Either way the
        verdict is counted and dashboardable instead of vanishing."""
        # Explicit application completion and the next scheduler update may
        # report the same request. Declared serving always publishes context
        # first; once released, that request must not emit another final score.
        if self.declared_monitors is not None and req_id not in self._prompt_lengths:
            return
        def emit(ev):
            if state and state.get("_scoring_failed"):
                ev.valid = False
                ev.absence_reason = ev.absence_reason or "incomplete_scoring"
            pending.append((ev, None, False))
        def invalid(probe, reason="", position=-1):
            emit(ScoreEvent(req_id, probe.name, probe.act_name, probe.layer_no,
                            position, position+1 if position >= 0 else -1, float("nan"), valid=False,
                            absence_reason=reason,
                            deadline_class=self._deadline_for(probe)))
        blanket, keys = self._taint_view(req_id)
        selection = self._scoring_selection()
        subset = None if selection is None else selection.subset_for(req_id)
        for probe in self._scoring_probes():
            if isinstance(pending, _CompletionBatch):
                pending.flush_if_full()
            state = self._state.pop(self._state_key(req_id, probe.name), None)
            if subset is not None and probe.name not in subset:
                # A[r,p]=0: NO verdict at all -- not even the NaN marker a shed
                # or a lost pair gets. The absence is declared in the table and
                # counted here, so it is attributable without flooding the
                # verdict stream. State
                # is popped FIRST so a request whose subset shrank mid-flight
                # cannot leak its accumulator.
                with self._lock:
                    self.selected_off_verdicts[probe.name] = \
                        self.selected_off_verdicts.get(probe.name, 0) + 1
                continue
            # #11: per-probe validity. A blanket taint (mask / sticky /
            # Python-queue overflow) or a best-effort finalize invalidates
            # everything; a keyed loss invalidates only its subscribers.
            valid = (not blanket and not force_invalid
                     and not self._keys_hit(probe, keys)
                     and not self._incomplete(req_id, probe.name)
                     and not (state and state.get("_scoring_failed")))
            if self._is_shed(probe):
                # Governor rung: this probe's class is switched off. Do NOT
                # compute the verdict (that is the saving), but do emit a marker
                # so the request's answer is "deliberately not judged" instead of
                # a hole the consumer has to notice. Streaming probes get one
                # too: their per-token stream stopped, and the request deserves a
                # record of why.
                with self._lock:
                    self.shed_verdicts[probe.name] = \
                        self.shed_verdicts.get(probe.name, 0) + 1
                emit(ScoreEvent(req_id, probe.name, probe.act_name,
                                      probe.layer_no, -1, -1, float("nan"),
                                      valid=False,
                                      deadline_class=self._deadline_for(probe),
                                      shed=True))
                continue
            terminal_error = self._terminal_input_error(req_id, probe, state)
            if terminal_error:
                invalid(probe, terminal_error)
                continue
            coverage_error = self._input_coverage_error(req_id, probe)
            if coverage_error:
                reason = ("incomplete_overload" if self._state_key(req_id, probe.name) in self._pressure_gaps
                          else coverage_error)
                invalid(probe, reason)
                continue
            if state is not None and state.get("_input_complete"):
                continue  # already delivered; coverage was still checked
            if self._independent(probe):
                continue  # each received token scored; missing inputs checked above
            if getattr(probe, "requires_position", False):
                with self._lock:
                    position = self._resolved_positions.get(self._state_key(req_id, probe.name))
                if position is None:
                    invalid(probe, "unresolved_position")
                    continue
                try:
                    if self._scorer is not None and self._scorer.supports(probe):
                        ready = (None if state is None else self._scorer.finalize_at(
                            probe, req_id, state, position))
                        if ready is None:
                            invalid(probe, "missing_position", position)
                        else:
                            pending.append((ScoreEvent(
                                req_id, probe.name, probe.act_name, probe.layer_no,
                                position, position+1, float("nan"), valid=valid,
                                absence_reason="incomplete_scoring" if state.get("_scoring_failed") else "",
                                deadline_class=self._deadline_for(probe)), ready, not probe.streaming))
                        continue
                    score = (None if state is None else self._callback_activity.call(
                        probe, "finalize_at", req_id, state, position))
                except Exception as exc:
                    print(f"[miso] probe {probe.name} finalize_at raised: {exc}")
                    invalid(probe, "scoring_error", position)
                    continue
                if score is None:
                    invalid(probe, "missing_position", position)
                elif not math.isfinite(score):
                    invalid(probe, "scoring_error", position)
                else:
                    emit(ScoreEvent(req_id, probe.name, probe.act_name, probe.layer_no,
                                    position, position+1, score, valid=valid,
                                    deadline_class=self._deadline_for(probe)))
                continue
            if state is None:
                # pooled probe never received a usable slice for this request
                if not probe.streaming:
                    invalid(probe)
                continue
            try:
                if self._scorer is not None and self._scorer.supports(probe):
                    ready = self._scorer.finalize(probe, req_id, state)
                    if ready is not None:
                        pending.append((ScoreEvent(
                            req_id, probe.name, probe.act_name, probe.layer_no,
                            -1, -1, float("nan"), valid=valid,
                            absence_reason="incomplete_scoring" if state.get("_scoring_failed") else "",
                            deadline_class=self._deadline_for(probe)), ready, not probe.streaming))
                    elif not probe.streaming:
                        invalid(probe)
                    continue
                score = self._callback_activity.call(probe, "finalize", req_id, state)
            except Exception as e:
                if self.stage_rows is None:
                    print(f"[miso] probe {probe.name} finalize raised: {e}")
                invalid(probe, str(e) if self.stage_rows is not None else "scoring_error")
                continue
            if score is not None:
                if not math.isfinite(score):
                    invalid(probe, "scoring_error")
                    continue
                emit(ScoreEvent(req_id, probe.name, probe.act_name,
                                      probe.layer_no, -1, -1, score, valid=valid,
                                      deadline_class=self._deadline_for(probe)))
            elif not probe.streaming:
                # pooled probe had partial state but produced no score
                invalid(probe)

    def _do_finalize_many(self, requests):
        """Combine already-ready completions, without waiting for more requests."""
        unique = {}
        for rid, force_invalid in requests:
            unique[rid] = unique.get(rid, False) or force_invalid
        requests = list(unique.items())
        if self.speculative.active:
            self._release_speculative(list(unique), finishing=True)
        if self._scorer is None:
            for rid, force_invalid in requests:
                self._do_finalize(rid, force_invalid=force_invalid)
            return
        pending = _CompletionBatch(self)
        for rid, force_invalid in requests:
            self._do_finalize(rid, force_invalid=force_invalid, _pending=pending)
        self._finish_scores(pending)
        if self._scoring_buffer is not None:
            self._scoring_buffer.drain_requests(unique)
        for rid, _ in requests:
            self._release_request(rid)

    def _release_request(self, req_id):
        # Ready vectors and their generation-specific validity must be consumed
        # before releasing request context or notifying the selection compiler.
        if self._scoring_buffer is not None:
            self._scoring_buffer.drain_requests((req_id,))
        with self._registry_lock, self._lock:
            # Retire progress and its identity together. Otherwise an output
            # callback can restore progress after forget but before retirement.
            self.generation_progress.forget((req_id,))
            self._pending_completions.pop(req_id, None)
            self._state.release(req_id)
            self._input_coverage.release(req_id)
            self._accum_cache.pop(req_id, None)
            slot = self._request_slots.pop(req_id, None)
            if slot is not None:
                self._free_slots.append(slot)
            if self._local_score_runs is not None and req_id in self._local_score_runs:
                self.store.finish(req_id, self._local_score_runs.pop(req_id))
            self._prompt_lengths.pop(req_id, None)
            self._request_generations.pop(req_id, None)
            self._resolved_positions.release(req_id)
            self._position_bindings.release(req_id)
            self._request_progress.pop(req_id, None)
            self._incomplete_monitors.release(req_id)
            self._generation_losses.release(req_id)
            self._pressure_gaps.release(req_id)
            self._tainted.discard(req_id)  # release per-request taint + state
            gone = self._tainted_keys.pop(req_id, None)   # ...and its keyed taints
            if gone:
                self._taint_key_count -= len(gone)
        self.speculative.forget(req_id)
        if self.selection is not None:
            # EVICTION, after the verdicts (which are the last thing that needs
            # this request's subset): the row leaves the table and the compiler
            # recomputes, so the active union can shrink when the last request
            # needing a layer finishes. Recomputing over LIVE rows only is what
            # keeps the toggle from ever dropping below an in-flight request.
            try:
                self.selection.clear(req_id)
            except Exception as e:      # a table error must not kill the worker
                print(f"[miso] selection.clear({req_id!r}) raised: {e}")
            evict = self._on_finalize_evict
            if evict is not None:
                try:
                    evict(req_id)
                except Exception as e:
                    print(f"[miso] selection evict hook raised: {e}")

    def _emit_invalid(self, req_id: str, probe: Probe) -> None:
        """Surface an incomplete pooled verdict as valid=False (NaN score)."""
        self._emit(ScoreEvent(req_id, probe.name, probe.act_name,
                              probe.layer_no, -1, -1, float("nan"), valid=False,
                              deadline_class=self._deadline_for(probe)))

    def _stamp_configuration(self, ev):
        if getattr(ev, "_configuration_bound", False):
            return
        generations = (self._monitor_generations if self._capture_view is None
                       else self._capture_view.generations)
        ev.monitor_version = generations.get(ev.probe, 0)
        declared = self._scoring_declarations()
        if declared is not None and ev.probe in declared.declarations:
            deadline = declared.declarations[ev.probe].deadline
            if deadline.kind == "streaming":
                ev.deadline_tokens = deadline.tokens
        ev._configuration_bound = True

    def _emit(self, ev: ScoreEvent) -> None:
        self._stamp_configuration(ev)
        if not ev.shed:
            with self._lock:
                missing = self._pressure_gaps.get((ev.req_id, ev.probe, ev.monitor_version))
            if missing is not None and (ev.end_token < 0 or missing < ev.end_token):
                ev.valid = False
                ev.absence_reason = ev.absence_reason or "incomplete_overload"
        if not ev.capture_ts_us and not getattr(ev, "_capture_bound", False):
            ev.capture_ts_us = self._capture_timestamp
        # Single stamp point for every Python-lane event (on_slice, batch,
        # finalize, invalid). Tagged streaming observations carry the native
        # host-visibility stamp; untagged and final pooled scores may lack it.
        self.generation_progress.stamp(ev)
        if not ev.score_ts_us:
            ev.score_ts_us = _now_us()
        # Raw submit() clients may omit prompt context entirely.
        if self._local_score_runs is not None and ev.req_id not in self._local_score_runs:
            with self._lock:
                self._begin_local_run(ev.req_id)
        self.store.put(ev)
        if self.on_score is not None:
            try:
                self.on_score(ev)
            except Exception as e:
                print(f"[miso] on_score hook raised: {e}")
