"""Tier-ordered shedding under host compute overload.

Monitoring is shed in a fixed order derived from each monitor's delivery class,
and every loss is counted and attributed. Three mechanisms meet here:

  1. Class tagging on the transport (``build_layer_class_map``,
     ``install_class_map``). A HookBatch is delivered to every monitor that
     subscribes to its (act_name, layer), so the transport ranks a stream by the
     most urgent class among its subscribers (streaming < request_boundary <
     best_effort). Unsubscribed streams rank best_effort.

  2. Class-ordered eviction (DMI ``ring/batch_queue.h``). With the class map
     installed, an arriving batch evicts the least urgent queued batch instead
     of the queue dropping the newcomer. Each eviction files a drop notice, so
     ordering changes who loses, never whether the loss is attributed.

  3. The windowed ladder (``Governor``). The governor samples queue pressure
     every window and, under sustained pressure, steps down a ladder declared
     up front: rung 0 scores everything, rung 1 stops best-effort monitors,
     rung 2 also stops request-boundary monitors, and rung 3 also stops
     streaming monitors (only with ``allow_streaming_shed``). Stepping back up
     requires consecutive clean windows (hysteresis).

``CaptureShrinker`` additionally switches off, at the producer, layers that no
surviving monitor reads, through the in-process node-toggle surface, and
restores them before scoring resumes. It is off by default
(``DMX_GOVERNOR_CAPTURE_SHRINK``) because it changes what the engine exports.

The governor runs only when enabled (``dmx_governor=1`` or ``DMX_GOVERNOR=1``).
"""
from __future__ import annotations

import os
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

# Shed order. Lower rank = more urgent = shed LATER. Mirrors
# DMI native/csrc/ring/drop_notice.h (kRankStreaming/...); the two must not
# drift, so the C++ side is the authority and this is its Python spelling.
RANK_STREAMING = 0
RANK_REQUEST_BOUNDARY = 1
RANK_BEST_EFFORT = 2
RANK_UNSET = 255  # a path that does not rank (SliceQueue notices)

CLASS_RANK = {
    "streaming": RANK_STREAMING,
    "request_boundary": RANK_REQUEST_BOUNDARY,
    "best_effort": RANK_BEST_EFFORT,
}
RANK_CLASS = {v: k for k, v in CLASS_RANK.items()}
RANK_NAMES = [RANK_CLASS[r] for r in (0, 1, 2)]

# The ladder, declared once. Index = rung; value = classes NOT scored at that
# rung. Monotone by construction (each rung is a superset of the previous), so
# "shed order" is a property of this table, not of the loop that walks it.
LADDER: tuple = (
    frozenset(),
    frozenset({"best_effort"}),
    frozenset({"best_effort", "request_boundary"}),
    frozenset({"best_effort", "request_boundary", "streaming"}),
)
# Highest rung reachable without allow_streaming_shed. "never streaming until
# last" is enforced here, not by hoping the pressure never gets that high.
MAX_RUNG_PROTECTED = 2
MAX_RUNG = len(LADDER) - 1


# --------------------------------------------------------------------------- #
# 1. class tagging on the transport                                           #
# --------------------------------------------------------------------------- #

def _probe_layers(probe) -> list:
    """Every layer this probe subscribes to.

    Single-layer probes carry `layer_no`; multi-layer ones (DirectionProbe,
    monologue) carry `layers` and override matches(). `layer_no < 0` means "any
    layer", which only resolves against a known capture set."""
    layers = getattr(probe, "layers", None)
    if layers:
        return [int(x) for x in layers]
    return [int(getattr(probe, "layer_no", -1))]


def _probe_class(probe) -> str:
    """The probe's declared deadline class, defaulting to the most sheddable.

    An ad-hoc probe built outside `policy_bank.load` carries "" -- it declared
    no deadline, so it gets none. Defaulting an undeclared probe to `streaming`
    would let anything opt out of shedding by omission."""
    dc = getattr(probe, "deadline_class", "") or ""
    return dc if dc in CLASS_RANK else "best_effort"


def build_layer_class_map(probes: Iterable, capture_layers=None,
                          default_rank: int = RANK_BEST_EFFORT) -> list:
    """(act_name, layer) -> rank, from the loaded bank. The startup derivation.

    rank = the MOST URGENT class among the probes subscribed to that stream: a
    HookBatch is delivered to all of them at once, so shedding it costs the
    strictest deadline on the list. (This is the same "coverage, not fusion"
    property the multi-signal story rests on, seen from the scheduler's side.)

    `capture_layers` -- what the engine will actually export -- is needed only
    to expand `layer_no < 0` ("any layer") probes; without it such a probe
    contributes no entries and its stream falls to `default_rank`, which is
    reported by `class_map_summary` rather than silently assumed.

    Returns a list of (act_name, layer_no, rank) tuples, sorted for determinism.
    Layers nobody subscribes to are deliberately ABSENT: the C++ map's
    `default_rank` covers them, which keeps the map tiny (entries = subscribed
    streams, not captured layers).
    """
    caps = sorted({int(x) for x in capture_layers}) if capture_layers else []
    best: dict = {}
    for p in probes:
        act = getattr(p, "act_name", "") or ""
        if not act:
            continue
        rank = CLASS_RANK[_probe_class(p)]
        layers = _probe_layers(p)
        if any(l < 0 for l in layers):
            layers = caps if caps else []
        for l in layers:
            key = (act, int(l))
            if key not in best or rank < best[key]:
                best[key] = rank
    return sorted((act, layer, rank) for (act, layer), rank in best.items())


def class_map_summary(entries, capture_layers=None,
                      default_rank: int = RANK_BEST_EFFORT) -> dict:
    """Human/artifact-readable view of the installed map (for the run record)."""
    by_rank: dict = {name: [] for name in RANK_NAMES}
    for act, layer, rank in entries:
        by_rank[RANK_CLASS[rank]].append(layer)
    caps = sorted({int(x) for x in capture_layers}) if capture_layers else []
    named = {int(l) for _, l, _ in entries}
    return {
        "entries": len(entries),
        "layers_by_class": {k: sorted(v) for k, v in by_rank.items()},
        "default_rank": int(default_rank),
        "default_class": RANK_CLASS.get(int(default_rank), "best_effort"),
        # captured-but-unsubscribed streams: they ride the default rank, and
        # under class ordering they are the first thing evicted.
        "unsubscribed_layers": sorted(l for l in caps if l not in named),
    }


def install_class_map(ring_sink, probes, capture_layers=None,
                      class_eviction: bool = True,
                      default_rank: int = RANK_BEST_EFFORT) -> Optional[dict]:
    """Push the derived map into a C++ BatchQueue. No-op on a sink without it.

    Returns the summary dict when installed, None when the sink predates class-ordered eviction
    (older .so, SliceQueue, test fake) -- a missing surface must read as "not
    installed", never as "installed and doing nothing".
    """
    setter = getattr(ring_sink, "set_layer_class_map", None)
    if setter is None:
        return None
    entries = build_layer_class_map(probes, capture_layers=capture_layers,
                                    default_rank=default_rank)
    setter(entries, default_rank)
    toggle = getattr(ring_sink, "set_class_eviction", None)
    if toggle is not None:
        toggle(bool(class_eviction))
    out = class_map_summary(entries, capture_layers, default_rank)
    out["class_eviction"] = bool(class_eviction)
    return out


def __getattr__(name):
    if name in {"HOOK_TYPE_HIDDEN", "marginal_layers", "CaptureShrinker"}:
        from .compat import layer_shrinker
        return getattr(layer_shrinker, name)
    raise AttributeError(name)


# --------------------------------------------------------------------------- #
# 3. the windowed ladder                                                      #
# --------------------------------------------------------------------------- #

def _env_int(env, key, default):
    try:
        return int(env.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_float(env, key, default):
    try:
        return float(env.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_bool(env, key, default=False):
    v = env.get(key)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


class DeclaredCaptureController:
    """The governor changes exclusions; the declaration provider owns actuation.

    No second layer actuator competes with request/token-level capture planning.
    The next plan combines this state with the application's current selection.
    """
    def __init__(self, worker):
        self.worker = worker
        self.transitions = deque(maxlen=256)

    def available(self):
        return bool(getattr(self.worker, "capture_pressure_bound", False))

    @property
    def active_layers(self):
        return self.worker._pressure_active_layers

    def apply(self, classes):
        classes = frozenset(classes or ())
        before = self.worker._capture_shed_classes
        self.worker.set_capture_shed_classes(classes)
        if before != classes:
            self.transitions.append({"classes": sorted(classes), "ts": time.time()})
        return {"changed": before != classes, "applies": "next_capture_plan"}

    def restore(self):
        return self.apply(())

    def report(self):
        return {"surface": "declaration-owned per-step capture provider",
                "armed": self.available(), "events": list(self.transitions),
                **self.worker.pressure_stats()}


@dataclass
class GovernorConfig:
    """Conservative by default: OFF, and never sheds streaming.

    Every threshold is a knob rather than a constant because the right values
    are deployment-specific; the ORDER is not a knob, which is the point.
    """
    enabled: bool = False
    window_ms: int = 100
    # drops observed within one window that count as pressure. 1 = "any loss at
    # all is pressure" -- the honest default for a monitor whose whole claim is
    # that losses are visible.
    drop_threshold: int = 1
    # retained/max byte fraction that counts as pressure on its own (the queue
    # is about to start shedding, so act before it does).
    bytes_hi_frac: float = 0.90
    ring_hi_frac: float = 0.90
    # egress backlog (control-queue depth) that counts as pressure. 0 = ignore.
    backlog_threshold: int = 0
    up_windows: int = 2      # consecutive pressured windows before stepping DOWN a rung
    down_windows: int = 3    # consecutive clean windows before stepping back UP (hysteresis)
    allow_streaming_shed: bool = False
    max_windows_kept: int = 4096
    # rung-3 actuator tier (#12): also switch OFF the capture layers no
    # surviving probe subscribes to. OFF by default -- it changes what the
    # ENGINE exports, not just what the monitor computes, so it must be asked
    # for. DMX_GOVERNOR_CAPTURE_SHRINK=1.
    capture_shrink: bool = False
    # Optional deployment thresholds, not inferred probe requirements. Zero
    # disables age-based pressure; explicit scoring budgets still report risk.
    scoring_wait_hi_ms: float = 0.
    scoring_run_hi_ms: float = 0.
    ingress_wait_hi_ms: float = 0.
    # Optional low watermarks. None preserves legacy single-threshold recovery.
    bytes_lo_frac: Optional[float] = None
    ring_lo_frac: Optional[float] = None
    scoring_wait_lo_ms: Optional[float] = None
    scoring_run_lo_ms: Optional[float] = None
    ingress_wait_lo_ms: Optional[float] = None

    def __post_init__(self):
        for value in (self.scoring_wait_hi_ms, self.scoring_run_hi_ms, self.ingress_wait_hi_ms):
            if not math.isfinite(value) or value < 0:
                raise ValueError("scoring pressure thresholds must be finite and nonnegative")
        for low, high in ((self.bytes_lo_frac, self.bytes_hi_frac),
                          (self.ring_lo_frac, self.ring_hi_frac),
                          (self.scoring_wait_lo_ms, self.scoring_wait_hi_ms),
                          (self.scoring_run_lo_ms, self.scoring_run_hi_ms),
                          (self.ingress_wait_lo_ms, self.ingress_wait_hi_ms)):
            if low is not None and (not math.isfinite(low) or low < 0 or low > high):
                raise ValueError("recovery thresholds must be finite, nonnegative and no greater than pressure thresholds")

    @classmethod
    def from_env(cls, env=None, **overrides) -> "GovernorConfig":
        env = os.environ if env is None else env
        cfg = cls(
            enabled=_env_bool(env, "DMX_GOVERNOR", False),
            window_ms=_env_int(env, "DMX_GOVERNOR_WINDOW_MS", 100),
            drop_threshold=_env_int(env, "DMX_GOVERNOR_DROP_THRESHOLD", 1),
            bytes_hi_frac=_env_float(env, "DMX_GOVERNOR_BYTES_HI_FRAC", 0.90),
            ring_hi_frac=_env_float(env, "DMX_GOVERNOR_RING_HI_FRAC", 0.90),
            backlog_threshold=_env_int(env, "DMX_GOVERNOR_BACKLOG", 0),
            up_windows=_env_int(env, "DMX_GOVERNOR_UP_WINDOWS", 2),
            down_windows=_env_int(env, "DMX_GOVERNOR_DOWN_WINDOWS", 3),
            allow_streaming_shed=_env_bool(env, "DMX_GOVERNOR_ALLOW_STREAMING_SHED",
                                           False),
            capture_shrink=_env_bool(env, "DMX_GOVERNOR_CAPTURE_SHRINK", False),
            scoring_wait_hi_ms=_env_float(env, "DMX_GOVERNOR_SCORING_WAIT_MS", 0.),
            scoring_run_hi_ms=_env_float(env, "DMX_GOVERNOR_SCORING_RUN_MS", 0.),
            **{field: float(env[key]) for field, key in (
                ("bytes_lo_frac", "DMX_GOVERNOR_BYTES_LO_FRAC"),
                ("ring_lo_frac", "DMX_GOVERNOR_RING_LO_FRAC"),
                ("scoring_wait_lo_ms", "DMX_GOVERNOR_SCORING_WAIT_LO_MS"),
                ("scoring_run_lo_ms", "DMX_GOVERNOR_SCORING_RUN_LO_MS")) if key in env},
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg

    def max_rung(self) -> int:
        return MAX_RUNG if self.allow_streaming_shed else MAX_RUNG_PROTECTED

    def as_dict(self) -> dict:
        return dict(enabled=self.enabled, window_ms=self.window_ms,
                    drop_threshold=self.drop_threshold,
                    bytes_hi_frac=self.bytes_hi_frac,
                    ring_hi_frac=self.ring_hi_frac,
                    backlog_threshold=self.backlog_threshold,
                    up_windows=self.up_windows, down_windows=self.down_windows,
                    allow_streaming_shed=self.allow_streaming_shed,
                    capture_shrink=self.capture_shrink,
                    scoring_wait_hi_ms=self.scoring_wait_hi_ms,
                    scoring_run_hi_ms=self.scoring_run_hi_ms,
                    ingress_wait_hi_ms=self.ingress_wait_hi_ms,
                    ingress_wait_lo_ms=self.ingress_wait_lo_ms,
                    bytes_lo_frac=self.bytes_lo_frac, ring_lo_frac=self.ring_lo_frac,
                    scoring_wait_lo_ms=self.scoring_wait_lo_ms,
                    scoring_run_lo_ms=self.scoring_run_lo_ms,
                    max_rung=self.max_rung())


@dataclass
class WindowRecord:
    """One governor window: what it saw, what it decided, and why."""
    seq: int
    ts: float
    drops: int                    # in THIS window (delta of the cumulative sensor)
    drops_by_rank: tuple = (0, 0, 0)
    evicted: int = 0
    qsize: int = 0
    retained_bytes: int = 0
    max_bytes: int = 0
    notices_pending: int = 0
    egress_backlog: int = 0
    pressure: bool = False
    reasons: tuple = ()
    rung: int = 0                 # rung AFTER this window's decision
    shed_classes: tuple = ()
    changed: bool = False
    pressure_streak: int = 0
    clean_streak: int = 0
    # rung-3 sensors: what the worker actually INGESTED in this window (bytes /
    # HookBatches), and how many layers were exported while it did. Shedding
    # scoring never moves these; shrinking the capture union does -- which is
    # exactly the claim rung 3 has to demonstrate.
    ingest_bytes: int = 0
    ingest_batches: int = 0
    active_layers: int = 0
    ring_used_bytes: int = 0
    ring_capacity_bytes: int = 0
    compute_queued: int = 0
    compute_inflight: int = 0
    ready_wait_ms: float = 0.
    inflight_ms: float = 0.
    ingress_wait_ms: float = 0.
    ingress_batches: int = 0
    compute_budget_at_risk: bool = False
    compute_forecast_complete: bool = False
    compute_action: dict | None = None
    recovery_holds: tuple = ()

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["drops_by_rank"] = list(self.drops_by_rank)
        d["reasons"] = list(self.reasons)
        d["shed_classes"] = list(self.shed_classes)
        d["recovery_holds"] = list(self.recovery_holds)
        return d


class Governor:
    """Windowed shed ladder. The decision core (`observe`) is pure and
    deterministic; the thread only supplies a clock and a sensor read.

    sensors() must return a dict of CUMULATIVE counters:
        dropped, dropped_by_rank, evicted, qsize, retained_bytes, max_bytes,
        notices_pending, egress_backlog
    The governor differences them itself, so a sensor that silently resets
    (a fresh queue) shows up as a non-negative delta rather than a huge one.

    actuator must expose set_shed_classes(iterable[str]) -- ProbeWorker does.
    """

    def __init__(self, config: Optional[GovernorConfig] = None,
                 sensors: Optional[Callable[[], dict]] = None,
                 actuator=None, log: Optional[Callable[[str], None]] = None,
                 shrinker=None):
        self.config = config or GovernorConfig()
        self._sensors = sensors
        self._actuator = actuator
        self._shrinker = shrinker
        self._log = log if log is not None else (
            lambda m: print(f"[governor] {m}", flush=True))
        self.rung = 0
        self.pressure_streak = 0
        self.clean_streak = 0
        self._compute_pressure_streak = 0
        self._compute_clean_streak = 0
        self.seq = 0
        self.windows: deque = deque(maxlen=self.config.max_windows_kept)
        self.transitions: list = []
        self._prev: dict = {}
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- the decision core (pure; unit-tested without a thread) ------------- #
    def observe(self, sample: dict) -> WindowRecord:
        """Consume one window's CUMULATIVE sensor sample; step the ladder."""
        cfg = self.config
        prev = self._prev
        self._prev = dict(sample)

        def delta(key):
            # max(0, ...) so a counter that restarts (new queue) reads as 0, not
            # as a giant negative or a spurious burst.
            return max(0, int(sample.get(key, 0) or 0) - int(prev.get(key, 0) or 0))

        drops = delta("dropped")
        pr = tuple(int(a or 0) for a in (sample.get("dropped_by_rank") or (0, 0, 0)))
        pp = tuple(int(a or 0) for a in (prev.get("dropped_by_rank") or (0, 0, 0)))
        drops_by_rank = tuple(max(0, a - b) for a, b in zip(pr, pp + (0,) * 3))

        retained = int(sample.get("retained_bytes", 0) or 0)
        max_bytes = int(sample.get("max_bytes", 0) or 0)
        backlog = int(sample.get("egress_backlog", 0) or 0)
        pending = int(sample.get("notices_pending", 0) or 0)

        reasons = []
        if prev and drops >= cfg.drop_threshold and cfg.drop_threshold > 0:
            reasons.append(f"drops={drops}>={cfg.drop_threshold}")
        if max_bytes > 0 and retained >= cfg.bytes_hi_frac * max_bytes:
            reasons.append(f"bytes={retained}/{max_bytes}>={cfg.bytes_hi_frac:g}")
        if cfg.backlog_threshold > 0 and backlog >= cfg.backlog_threshold:
            reasons.append(f"backlog={backlog}>={cfg.backlog_threshold}")
        ring_used = max(0, int(sample.get("ring_used_bytes", 0) or 0))
        ring_cap = max(0, int(sample.get("ring_capacity_bytes", 0) or 0))
        if ring_cap and ring_used >= cfg.ring_hi_frac * ring_cap:
            reasons.append(f"ring={ring_used}/{ring_cap}>={cfg.ring_hi_frac:g}")
        transport_pressure = bool(reasons)
        transport_holds = []
        if (cfg.bytes_lo_frac is not None and max_bytes > 0
                and retained > cfg.bytes_lo_frac * max_bytes):
            transport_holds.append("queue_above_recovery")
        if (cfg.ring_lo_frac is not None and ring_cap > 0
                and ring_used > cfg.ring_lo_frac * ring_cap):
            transport_holds.append("ring_above_recovery")
        compute_reason_start = len(reasons)
        compute = sample.get("compute_pressure") or {}
        ready_wait = float(compute.get("ready_wait_ms", 0.))
        inflight_ms = float(compute.get("inflight_ms", 0.))
        ingress_wait = float(compute.get("ingress_wait_ms", 0.))
        if cfg.ingress_wait_hi_ms > 0 and ingress_wait >= cfg.ingress_wait_hi_ms:
            reasons.append(f"ingress_wait_ms={ingress_wait:g}>={cfg.ingress_wait_hi_ms:g}")
        if cfg.scoring_wait_hi_ms > 0 and ready_wait >= cfg.scoring_wait_hi_ms:
            reasons.append(f"compute_wait_ms={ready_wait:g}>={cfg.scoring_wait_hi_ms:g}")
        if cfg.scoring_run_hi_ms > 0 and inflight_ms >= cfg.scoring_run_hi_ms:
            reasons.append(f"compute_run_ms={inflight_ms:g}>={cfg.scoring_run_hi_ms:g}")
        if compute.get("budget_at_risk", False):
            reasons.append("compute_budget_at_risk")
        compute_holds = []
        if (cfg.ingress_wait_hi_ms > 0 and cfg.ingress_wait_lo_ms is not None
                and ingress_wait > cfg.ingress_wait_lo_ms):
            compute_holds.append("ingress_wait_above_recovery")
        if (cfg.scoring_wait_hi_ms > 0 and cfg.scoring_wait_lo_ms is not None
                and ready_wait > cfg.scoring_wait_lo_ms):
            compute_holds.append("ready_wait_above_recovery")
        if (cfg.scoring_run_hi_ms > 0 and cfg.scoring_run_lo_ms is not None
                and inflight_ms > cfg.scoring_run_lo_ms):
            compute_holds.append("scoring_run_above_recovery")
        pressure = bool(reasons)
        compute_control = bool(compute.get("compute_reduction_enabled")) and callable(
            getattr(self._actuator, "reduce_compute_pressure", None))
        compute_action = self._observe_compute(
            compute, len(reasons) > compute_reason_start,
            recoverable=not compute_holds) if compute_control else None
        # Opt-in marginal control handles compute pressure without also
        # disabling an entire deadline class. Transport retains its own ladder.
        ladder_pressure = transport_pressure if compute_control else pressure
        ladder_recoverable = not (transport_holds or (compute_holds if not compute_control else []))

        if ladder_pressure:
            self.pressure_streak += 1
            self.clean_streak = 0
        elif ladder_recoverable:
            self.clean_streak += 1
            self.pressure_streak = 0
        else:
            self.clean_streak = self.pressure_streak = 0

        before = self.rung
        top = cfg.max_rung()
        if ladder_pressure and self.pressure_streak >= cfg.up_windows and self.rung < top:
            self.rung += 1
            self.pressure_streak = 0     # re-earn the next rung
        elif (not ladder_pressure and ladder_recoverable and self.clean_streak >= cfg.down_windows
              and self.rung > 0):
            self.rung -= 1
            self.clean_streak = 0        # re-earn the next step up

        self.seq += 1
        rec = WindowRecord(
            seq=self.seq, ts=float(sample.get("ts", time.time())),
            drops=drops, drops_by_rank=drops_by_rank, evicted=delta("evicted"),
            qsize=int(sample.get("qsize", 0) or 0), retained_bytes=retained,
            max_bytes=max_bytes, notices_pending=pending, egress_backlog=backlog,
            pressure=pressure, reasons=tuple(reasons), rung=self.rung,
            shed_classes=tuple(sorted(LADDER[self.rung])),
            changed=(self.rung != before or bool(compute_action and (
                compute_action.get("monitors") or compute_action.get("restored")))),
            pressure_streak=self.pressure_streak, clean_streak=self.clean_streak,
            ingest_bytes=delta("ingest_bytes"),
            ingest_batches=delta("ingest_batches"),
            active_layers=(len(self._shrinker.active_layers)
                           if self._shrinker is not None else 0),
            ring_used_bytes=ring_used, ring_capacity_bytes=ring_cap,
            compute_queued=int(compute.get("queued", 0)),
            compute_inflight=int(compute.get("inflight", 0)),
            ready_wait_ms=ready_wait, inflight_ms=inflight_ms,
            ingress_wait_ms=ingress_wait, ingress_batches=int(compute.get("ingress_batches", 0)),
            compute_budget_at_risk=bool(compute.get("budget_at_risk", False)),
            compute_forecast_complete=bool(compute.get("forecast_complete", False)),
            compute_action=compute_action,
            recovery_holds=tuple(transport_holds + compute_holds),
        )
        self.windows.append(rec)
        if self.rung != before:
            direction = "SHED" if self.rung > before else "RESTORE"
            self._log(f"{direction} rung {before}->{self.rung} "
                      f"shed={sorted(LADDER[self.rung]) or 'nothing'} "
                      f"(drops={drops} by_rank={list(drops_by_rank)} "
                      f"q={rec.qsize} bytes={retained}/{max_bytes} "
                      f"backlog={backlog} why={reasons or 'clean'})")
            self._apply(before)
            # stamp the post-decision capture width on the record that caused it
            if self._shrinker is not None:
                rec.active_layers = len(self._shrinker.active_layers)
        if rec.changed:
            self.transitions.append(rec.as_dict())
        return rec

    def _observe_compute(self, sample, pressured, *, recoverable=True):
        """One measured reduction per sustained window; reverse-order recovery."""
        if pressured:
            self._compute_pressure_streak += 1
            self._compute_clean_streak = 0
        elif recoverable:
            self._compute_clean_streak += 1
            self._compute_pressure_streak = 0
        else:
            self._compute_clean_streak = self._compute_pressure_streak = 0
        try:
            if pressured and self._compute_pressure_streak >= self.config.up_windows:
                self._compute_pressure_streak = 0
                return self._actuator.reduce_compute_pressure(
                    sample, allow_streaming=self.config.allow_streaming_shed)
            if not pressured and recoverable and self._compute_clean_streak >= self.config.down_windows:
                self._compute_clean_streak = 0
                return {"restored": self._actuator.restore_compute_pressure()}
        except Exception as error:
            self._log(f"compute control failed: {error}")
            return {"error": str(error)}
        return None

    def _apply(self, before: Optional[int] = None) -> None:
        """Actuate the new rung. ORDER IS THE CONTRACT.

        Shedding MORE (rung up): stop scoring first, then drop the capture --
        never drop capture a probe is still being scored on.
        Restoring (rung down, and teardown): bring the capture back FIRST, then
        resume scoring -- a probe must never be re-enabled onto a hole. The
        default (`before=None`, e.g. `stop()`) takes the restore order, which
        is the safe one.
        """
        shed = LADDER[self.rung]
        shedding_more = before is not None and self.rung > before
        if shedding_more:
            self._set_shed(shed)
            self._shrink(shed)
        else:
            self._shrink(shed)
            self._set_shed(shed)

    def _set_shed(self, shed) -> None:
        if self._actuator is None:
            return
        setter = getattr(self._actuator, "set_shed_classes", None)
        if setter is None:
            return
        try:
            setter(shed)
        except Exception as e:      # an actuator fault must not kill the loop
            self._log(f"actuator set_shed_classes raised: {e}")

    def _shrink(self, shed) -> None:
        """Rung-3 tier: move the exported layer set to what the survivors need."""
        if self._shrinker is None or not self.config.capture_shrink:
            return
        try:
            self._shrinker.apply(shed)
        except Exception as e:
            self._log(f"capture shrinker raised: {e}")

    # -- the thread --------------------------------------------------------- #
    def start(self) -> None:
        if self._thread is not None or not self.config.enabled:
            return
        if self._sensors is None:
            raise ValueError("Governor.start() needs a sensors callable")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="miso-governor",
                                        daemon=True)
        self._thread.start()
        self._log(f"started {self.config.as_dict()}")

    def stop(self, timeout: float = 2.0) -> None:
        """Stop stepping and hand the bank back UN-shed.

        The restore is unconditional, not conditional on a thread having run:
        "the governor is no longer in control" must always mean "everything is
        scored again". Leaving the bank shed after the governor is gone would be
        a silent permanent degradation with nothing left to lift it."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("governor did not stop before its deadline")
            self._thread = None
        self.rung = 0
        self.pressure_streak = 0
        self.clean_streak = 0
        self._apply()
        self._compute_pressure_streak = self._compute_clean_streak = 0
        restore_compute = getattr(self._actuator, "restore_compute_pressure", None)
        if restore_compute is not None:
            restore_compute(all_groups=True)

    def _run(self) -> None:
        period = max(0.001, self.config.window_ms / 1000.0)
        while not self._stop.wait(period):
            try:
                sample = self._sensors()
            except Exception as e:
                # A missing observation is neither a pressured nor a clean
                # window. Keep the current limits, but break both streaks.
                self.pressure_streak = self.clean_streak = 0
                self._compute_pressure_streak = self._compute_clean_streak = 0
                self._log(f"sensor read raised: {e}")
                continue
            try:
                self.observe(sample)
            except Exception as e:
                self._log(f"observe raised: {e}")

    # -- reporting ---------------------------------------------------------- #
    def actuator_reality(self) -> dict:
        """What this governor can ACTUALLY do in this process. Reported into the
        run artifact so a figure can never over-claim the mechanism.

        `capture_toggle` is True only when the tier is ARMED (config) AND the
        in-process toggle surface actually resolved -- "configured" is not
        "actuating", and this number goes straight into the artifact."""
        act = self._actuator
        shr = self._shrinker
        return {
            "python_probe_shed": hasattr(act, "set_shed_classes"),
            "cpp_scorer_shed": False,   # LinearScorerBank has no mutation surface
            "transport_shed_order": getattr(act, "class_map", None) is not None,
            "capture_toggle": bool(self.config.capture_shrink and shr is not None
                                   and shr.available()),
        }

    def report(self) -> dict:
        by_rung: dict = {}
        for w in self.windows:
            by_rung[w.rung] = by_rung.get(w.rung, 0) + 1
        out = {
            "config": self.config.as_dict(),
            "final_rung": self.rung,
            "windows": len(self.windows),
            "windows_at_rung": {str(k): v for k, v in sorted(by_rung.items())},
            "pressured_windows": sum(1 for w in self.windows if w.pressure),
            "transitions": list(self.transitions),
            "actuators": self.actuator_reality(),
            "window_log": [w.as_dict() for w in self.windows],
        }
        if self._shrinker is not None:
            out["capture_shrink"] = dict(self._shrinker.report(),
                                         enabled=bool(self.config.capture_shrink))
        return out


# --------------------------------------------------------------------------- #
# sensors                                                                     #
# --------------------------------------------------------------------------- #

def batch_queue_sensors(ring_sink, worker=None) -> Callable[[], dict]:
    """Sensor closure over a C++ BatchQueue (+ the worker's egress backlog).

    Every field is read defensively: a sink that predates class-ordered eviction has no per-rank
    counters, and the governor must degrade to "drops only", not crash."""
    def read() -> dict:
        by_rank = getattr(ring_sink, "dropped_by_rank", None) or (0, 0, 0)
        engine_pressure = getattr(worker, "engine_pressure", None)
        pressure = {} if engine_pressure is None else engine_pressure()
        compute_pressure = getattr(worker, "compute_pressure", None)
        return {
            "ts": time.time(),
            "dropped": int(getattr(ring_sink, "dropped", 0) or 0),
            "dropped_by_rank": tuple(int(x) for x in by_rank),
            "evicted": int(getattr(ring_sink, "evicted", 0) or 0),
            "qsize": int(getattr(ring_sink, "qsize", 0) or 0),
            "retained_bytes": int(getattr(ring_sink, "retained_bytes", 0) or 0),
            "max_bytes": int(getattr(ring_sink, "max_bytes", 0) or 0),
            "notices_pending": int(getattr(ring_sink, "drop_notices_pending", 0) or 0),
            "egress_backlog": int(getattr(worker, "egress_backlog", 0) or 0),
            # rung-3 sensors: what the consumer actually received. Cumulative,
            # differenced by the governor like every other field.
            "ingest_bytes": int(getattr(worker, "ingest_bytes", 0) or 0),
            "ingest_batches": int(getattr(worker, "ingest_batches", 0) or 0),
            "ring_used_bytes": int(pressure.get("ring_used_bytes", 0)),
            "ring_capacity_bytes": int(pressure.get("ring_capacity_bytes", 0)),
            "compute_pressure": {} if compute_pressure is None else compute_pressure(),
        }
    return read


def attach_governor(worker, ring_sink=None, config: Optional[GovernorConfig] = None,
                    start: bool = True, shrinker=None) -> Governor:
    """Build a Governor over `worker` + its C++ queue and (by default) start it.

    Attached as `worker.governor` so teardown paths can find it. Does nothing
    unless the config says enabled -- start() is a no-op when it is off.

    `shrinker` arms the rung-3 capture tier; it still only fires when
    `config.capture_shrink` is on (DMX_GOVERNOR_CAPTURE_SHRINK=1)."""
    cfg = config or GovernorConfig.from_env()
    sink = ring_sink if ring_sink is not None else getattr(worker, "ring_sink", None)
    gov = Governor(cfg, sensors=batch_queue_sensors(sink, worker), actuator=worker,
                   shrinker=shrinker)
    worker.governor = gov
    if start:
        gov.start()
    return gov
