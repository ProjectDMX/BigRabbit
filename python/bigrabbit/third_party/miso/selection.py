"""Request-guided probe selection: the `A[r, p]` table and its demand compiler.

The selection table records `A[r,p] in {0,1}`. Declared serving uses it to
resolve per-HookPoint token rows; the legacy compiler below also supports a
shared request mask and layer toggle.

What is NORMATIVE here:

  * NOT-SELECTED IS NOT SHED AND NOT TAINT. `A[r,p] = 0` means the selector
    DECLARED that pair off, so the pair produces NO ScoreEvent at all -- no
    streaming score, no NaN finalize marker. This is not lying by omission: the
    omission is recorded in the table (queryable, snapshot-able) and counted in
    the worker's `selected_off_*` telemetry, whereas a SHED pair (governor,
    degradation) still emits a marker and a LOST pair (drop/mask) still emits
    valid=False. Merging the three destroys exactly the distinction each exists
    to make.
  * REFUSAL, NOT SILENT IGNORE. A write naming a probe outside the loaded bank
    raises ValueError: a selector typo that silently selected nothing would be
    indistinguishable from a deliberate "score nothing".
  * FAIL-OPEN IS DECLARED. An unknown request gets the DEFAULT subset, which is
    ALL out of the box. Absence of a row never means "score nothing" unless
    somebody set the default to nothing.
  * REGISTRY OWNS AVAILABLE NAMES. Selection never creates a monitor. The
    declared runtime may replace the known-name set as part of a drained bank
    transaction. The legacy ActiveDemandCompiler still has a fixed bank.
  * LEGACY CAPTURE IS A RECTANGLE. The shared-table path captures selected
    requests at the union of their layers. Per-hook tables remove that
    over-capture; the consumer still filters exact (request, monitor) inputs.

No GPU / DMI / vLLM imports: this is a pure control-plane module and its
actuators arrive as injected callables, so the whole thing is unit-testable with
stub functions (tests/test_selection_table.py).
"""
from __future__ import annotations

import threading
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Iterable, Optional


class _AllProbes:
    """Sentinel subset meaning "every probe in the registered bank".

    Supports `name in ALL`, so the consumer's hot-path filter stays a single
    `probe.name in subset` test whether the subset is a frozenset or this --
    no isinstance() branch on the dispatch path. Truthy, so "the default is
    non-empty" (the fail-open test the compiler folds into `capture_new`) reads
    the same for ALL and for an explicit subset.
    """

    __slots__ = ()

    def __contains__(self, name) -> bool:
        return True

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return "ALL"


ALL = _AllProbes()


@dataclass(frozen=True)
class FrozenSelection:
    selected: object
    version: int

    def subset_for(self, req_id):
        return self.selected[str(req_id)]

    def rows(self):
        return self.selected, frozenset(), self.version

    @staticmethod
    def resolve(subset):
        return subset


class SelectionTable:
    """The `A[r, p]` activation table: which probes each request selects.

    WHO fills it -- app metadata, an external classifier, an internal dispatcher
    -- is deliberately outside the platform. This is the mechanism; selection
    policy lives in the harness that writes it.

    CONSTRAINTS:
      * Thread-safe under one lock. Writes are rare (per request), reads are one
        dict lookup per (request, batch).
      * Every written name is validated against `known_names` (the loaded
        bank's PROBE names -- `probe.name`, which is what the consumer
        dispatches on, not the policy name). Unknown name => ValueError.
      * `version` bumps on every write that CHANGES the table. A no-op write
        must not look like a reconfiguration, because the compiler uses the
        version as its recompute cadence.
      * A subset is a frozenset of probe names, or the ALL sentinel. The EMPTY
        subset is meaningful and distinct from an absent row: empty = "score
        nothing for this request" (and its capture can be masked), absent =
        "unknown request, apply the default".
    """

    def __init__(self, known_names: Iterable[str], default=ALL, *, allow_empty=False):
        known = frozenset(str(n) for n in known_names)
        if not known and not allow_empty:
            raise ValueError(
                "SelectionTable needs the registered bank's probe names to "
                "validate writes against; got an empty set (pass "
                "[p.name for p in probes])")
        self._known = known
        self._lock = threading.Lock()
        self._rows: dict = {}
        self._default = self._validated(default)
        self._version = 0

    # -- validation --------------------------------------------------------- #
    def _validated(self, probe_names):
        """ALL, or a frozenset of names that all exist in the bank (else raise)."""
        if probe_names is ALL:
            return ALL
        subset = frozenset(str(n) for n in probe_names)
        unknown = sorted(subset - self._known)
        if unknown:
            raise ValueError(
                f"unknown probe name(s) {unknown} -- select from the registered bank: "
                f"{sorted(self._known)}")
        return subset

    # -- writes ------------------------------------------------------------- #
    def set(self, req_id: str, probe_names) -> int:
        """Write one request's subset (ALL or an iterable of probe names).

        Returns the table version after the write. Overwriting a row with the
        same subset is not a mutation and does not bump the version."""
        rid = str(req_id)
        with self._lock:
            subset = self._validated(probe_names)
            if rid in self._rows and self._rows[rid] == subset:
                return self._version
            self._rows[rid] = subset
            self._version += 1
            return self._version

    def clear(self, req_id: str) -> bool:
        """Evict one request's row (called at finalize). True if a row went.

        Eviction is what lets the active union SHRINK: the compiler recomputes
        over live rows only, so the last request needing a layer takes that
        layer's capture with it when it finishes."""
        rid = str(req_id)
        with self._lock:
            if rid not in self._rows:
                return False
            del self._rows[rid]
            self._version += 1
            return True

    def set_default(self, probe_names) -> int:
        """The subset applied to requests with no row (ALL = fail open)."""
        with self._lock:
            default = self._validated(probe_names)
            if default == self._default:
                return self._version
            self._default = default
            self._version += 1
            return self._version

    def _replace_known(self, names):
        """Registry commit only: prune removed names without changing ALL.

        Existing explicit subsets do not acquire newly registered monitors.
        Empty rows stay empty; removal followed by reuse of a name does not
        resurrect an old explicit selection. Caller serializes the registry
        and capture plan around this transaction.
        """
        known = frozenset(names)
        with self._lock:
            if known == self._known:
                return self._version
            self._rows = {rid: subset if subset is ALL else subset & known
                          for rid, subset in self._rows.items()}
            if self._default is not ALL:
                self._default &= known
            self._known = known
            self._version += 1
            return self._version

    # -- reads -------------------------------------------------------------- #
    def get(self, req_id: str):
        """This request's own subset, or None when it has no row (= unknown)."""
        with self._lock:
            return self._rows.get(str(req_id))

    def subset_for(self, req_id: str):
        """The subset that APPLIES to this request: its row, else the default.

        This is the consumer's dispatch question, so it never returns None --
        an unknown request resolves to the declared default (ALL out of the
        box), never to a silent zero."""
        with self._lock:
            row = self._rows.get(str(req_id))
            return self._default if row is None else row

    def resolve(self, subset) -> frozenset:
        """Expand a subset to concrete names (ALL -> the whole known bank)."""
        return self._known if subset is ALL else frozenset(subset)

    def rows(self) -> tuple:
        """(rows, default, version), taken atomically -- the compiler's input.

        `snapshot()` is the JSON-able audit form; this one keeps the ALL
        sentinel and the frozensets intact for the union fold."""
        with self._lock:
            return dict(self._rows), self._default, self._version

    def freeze(self, req_ids):
        """Concrete per-request subsets from one table generation, including ALL."""
        with self._lock:
            selected = {}
            for rid in req_ids:
                row = self._rows.get(str(rid), self._default)
                selected[str(rid)] = self._known if row is ALL else row
            return FrozenSelection(MappingProxyType(selected), self._version)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def default(self):
        with self._lock:
            return self._default

    @property
    def known_names(self) -> frozenset:
        return self._known

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)

    def snapshot(self) -> dict:
        """JSON-able audit dump: the record that a not-selected pair's silence
        was DECLARED. Ship it alongside the run's verdicts."""
        with self._lock:
            return {
                "version": self._version,
                "default": ("ALL" if self._default is ALL
                            else sorted(self._default)),
                "requests": {r: ("ALL" if s is ALL else sorted(s))
                             for r, s in self._rows.items()},
                "known_probes": sorted(self._known),
            }


def bank_layers_from_probes(probes, capture_layers=None) -> dict:
    """{probe.name: frozenset(layers)} -- the compiler's layer demand map.

    Keyed by PROBE name because that is what the table selects on and what the
    consumer dispatches on. (`engine_config.declared_layers` is the same
    computation on the POLICY side, keyed by policy name -- "seps" there is
    "seps@L18" here, so the two key spaces are not interchangeable; pass an
    explicit map if your bank's probe names ARE policy names.)

    Layer resolution goes through the governor's ONE resolver so the compiler's
    union can never drift from the shrinker's. A layer-agnostic probe
    (layer_no < 0, no `layers`) subscribes to everything the engine exports and
    is REFUSED without `capture_layers`: letting it claim no layers would let
    the active union shrink out from under a live probe -- a silent hole, which
    is the failure mode this whole module exists to avoid.
    """
    from .governor import _probe_layers      # repo-local, no cycle

    caps = sorted({int(x) for x in capture_layers}) if capture_layers else []
    out = {}
    for p in probes:
        name = str(getattr(p, "name", ""))
        ls = [int(x) for x in _probe_layers(p)]
        if any(l < 0 for l in ls):
            if not caps:
                raise ValueError(
                    f"probe {name!r} subscribes to ANY layer (layer_no < 0) -- "
                    f"pass capture_layers so its demand resolves to a real set; "
                    f"an unresolved any-layer probe would let the active union "
                    f"shrink below what it reads")
            ls = list(caps)
        out[name] = frozenset(ls)
    return out


class ActiveDemandCompiler:
    """Fold the table into the two actuators: request mask + layer toggle.

    Bound to actuators at wiring time and driven by the table's `version`
    cadence (on write, on eviction). Both actuators arrive as plain callables,
    so this is unit-testable with stubs and imports nothing from DMI.

        set_request_mask_fn(allowlist, capture_new)   # None allowlist = ALL
        set_active_hooks_fn(sorted_layers)            # opaque; the injector
                                                      # owns the hook-type/pair
                                                      # encoding

    CONSTRAINTS:
      * `recompute()` is idempotent and serialized (one call in flight; a
        second caller waits and then recomputes from fresh table state).
      * The layer toggle is called ONLY when the union CHANGED -- and only the
        SUCCESSFULLY APPLIED union counts as applied, so a failed toggle is
        retried by the next recompute instead of being remembered as done.
      * TOGGLE FLOOR: the union is computed over LIVE rows, so it can never
        drop below what an in-flight request needs. Eviction happens at
        finalize, after that request's last capture.
      * REQUEST-AXIS CAPTURE SAVING REQUIRES A STRICT (EMPTY) DEFAULT. With a
        non-empty default the mask goes out as the ALL sentinel, so an empty
        row still costs capture and is enforced at the consumer only. The
        snapshot-based allowlist cannot mask it without also masking in-flight
        UNKNOWN requests the default promised to score. State this wherever the
        request axis's capture saving is claimed.
      * An actuator that raises is warned about ONCE and then tolerated: the
        previous mask/toggle stays in force, which can only OVER-capture, and
        the consumer's (r,p) filter stays exact either way. A monitor that
        stopped serving because a reconfiguration RPC failed would be trading a
        cost problem for a coverage problem.
      * Every name the table can select MUST have a layer entry, or construction
        is refused: a probe with no declared demand contributes no layers, so
        the union would shrink out from under it -- silently.
    """

    def __init__(self, table: SelectionTable, bank_layers: dict,
                 set_request_mask_fn: Optional[Callable] = None,
                 set_active_hooks_fn: Optional[Callable] = None,
                 floor_layers=(),
                 log: Optional[Callable[[str], None]] = None,
                 *, bank_hooks: Optional[dict] = None,
                 set_hook_request_selection_fn: Optional[Callable] = None,
                 token_windows: Optional[dict] = None):
        self.table = table
        self.bank_layers = {str(k): frozenset(int(l) for l in v)
                            for k, v in dict(bank_layers).items()}
        missing = sorted(set(table.known_names) - set(self.bank_layers))
        if missing:
            raise ValueError(
                f"bank_layers is missing the capture demand of {missing} -- "
                f"every selectable probe must declare its layers or the active "
                f"union can shrink below what it reads")
        self.floor_layers = frozenset(int(l) for l in (floor_layers or ()))
        self._mask_fn = set_request_mask_fn
        self._hooks_fn = set_active_hooks_fn
        self._hook_mask_fn = set_hook_request_selection_fn
        if token_windows is not None and self._hook_mask_fn is None:
            raise ValueError("token_windows requires a per-hook selection actuator")
        self._token_windows = deepcopy(token_windows)
        self._window_version = 0
        self._applied_hook_version = None
        self.bank_hooks = ({str(name): frozenset(tuple(h) for h in hooks)
                            for name, hooks in bank_hooks.items()}
                           if bank_hooks is not None else {})
        if self._hook_mask_fn is not None:
            if set_request_mask_fn is not None:
                raise ValueError("use either shared or per-hook request selection, not both")
            missing = set(table.known_names) - set(self.bank_hooks)
            if missing:
                raise ValueError(f"bank_hooks missing probe demands: {sorted(missing)}")
            for name, hooks in self.bank_hooks.items():
                if (any(len(h) != 2 or any(type(v) is not int for v in h) for h in hooks)
                        or {h[1] for h in hooks} != set(self.bank_layers[name])):
                    raise ValueError(f"bank_hooks and bank_layers disagree for {name!r}")
            if self.floor_layers:
                raise ValueError("per-hook selection requires explicit probe demands, not floor_layers")
        self._log = log if log is not None else (
            lambda m: print(f"[selection] {m}", flush=True))
        self._lock = threading.RLock()
        self._closed = False
        self._warned: set = set()
        # last COMPUTED demand (telemetry) vs last APPLIED union (change gate).
        self.demand_probes: frozenset = frozenset()
        self.demand_layers: frozenset = frozenset()
        self.applied_layers: Optional[frozenset] = None
        self.keep_requests: tuple = ()
        self.capture_new: Optional[bool] = None
        self.version = -1
        self.recomputes = 0
        self.toggle_calls = 0
        self.mask_calls = 0
        self.errors: list = []

    # -- the fold ----------------------------------------------------------- #
    def close(self) -> None:
        """Quiesce selection actuators before their serving engine is stopped.

        Taking the recompute lock waits for an in-flight update. Late finalize
        callbacks may still evict table rows, but cannot call a retired adapter.
        """
        with self._lock:
            self._closed = True

    def set_token_windows(self, token_windows: Optional[dict]) -> dict:
        """Replace absolute position filters and apply the current selection.

        The per-hook actuator validates the complete snapshot before publishing
        it. None removes all position filters; a per-hook empty list selects no
        positions. Replacements and finalize-driven replanning use the same
        lock and snapshot, so a later recompute cannot restore older filters.
        An application must call this before the positions it needs execute;
        this cannot recover earlier or cached-prefix states.
        """
        candidate = deepcopy(token_windows)
        with self._lock:
            if self._closed:
                raise RuntimeError("selection compiler is closed")
            if self._hook_mask_fn is None:
                raise ValueError("token_windows requires a per-hook selection actuator")
            old, version = self._token_windows, self._window_version
            if candidate != old:
                self._token_windows = candidate
                self._window_version += 1
            try:
                return self.recompute()
            except Exception:
                # A transport/acknowledgement failure may leave remote state
                # uncertain. Restore desired state, but force the next call to
                # reapply it rather than trusting the old success version.
                self._token_windows, self._window_version = old, version
                self._applied_hook_version = None
                raise

    def recompute(self) -> dict:
        """Recompute the active demand and push it at the actuators.

        1. active probes = union of live rows' subsets, plus the default when it
           is non-empty (an unknown request may arrive at any moment and would
           be scored per the default, so its layers must be captured);
        2. union layers = union of the active probes' declared layers + floor;
        3. keep_requests = rows with a NON-EMPTY subset; capture_new = the
           default is non-empty. The allowlist ACTUALLY sent is `keep` only
           under a strict (empty) default; a non-empty default sends the ALL
           sentinel, because the engine's allowlist is snapshot-based and would
           silently truncate an in-flight UNKNOWN request the default promised
           to score (see the comment on the call);
        4. the layer toggle fires only if the union changed.
        """
        with self._lock:
            if self._closed:
                return {"closed": True}
            rows, default, version = self.table.rows()
            active = set()
            for subset in rows.values():
                active |= self.table.resolve(subset)
            if default:
                active |= self.table.resolve(default)
            layers = set(self.floor_layers)
            for name in active:
                layers |= self.bank_layers.get(name, frozenset())
            keep = tuple(sorted(r for r, s in rows.items() if s))
            masked = tuple(sorted(r for r, s in rows.items() if not s))
            capture_new = bool(default)

            self.recomputes += 1
            self.version = version
            self.demand_probes = frozenset(active)
            self.demand_layers = frozenset(layers)
            self.keep_requests = keep
            self.capture_new = capture_new

            rec = {"version": version, "probes": sorted(active),
                   "layers": sorted(layers), "keep_requests": list(keep),
                   "masked_requests": list(masked), "capture_new": capture_new,
                   "layers_changed": False, "mask_called": False,
                   "toggle_called": False}

            hook_version = (version, self._window_version)
            rec["hook_request_selection_called"] = False
            if self._hook_mask_fn is not None and hook_version != self._applied_hook_version:
                def hook_union(subset):
                    union = set()
                    for name in self.table.resolve(subset):
                        union.update(self.bank_hooks[name])
                    return sorted(union)
                # One full snapshot preserves absent-versus-empty semantics,
                # including unknown requests already in flight. No global
                # request mask/taint is needed for declared non-selection.
                hook_rows = {rid: hook_union(subset) for rid, subset in rows.items()}
                try:
                    args = (hook_rows, hook_union(default))
                    if self._token_windows is not None:
                        args += (self._token_windows,)
                    self._hook_mask_fn(*args)
                except Exception as exc:
                    # A stale narrow snapshot may UNDER-capture a new selection.
                    # Unlike legacy best-effort actuators, do not swallow this.
                    self.errors.append(("hook_request_selection", repr(exc)))
                    self._applied_hook_version = None
                    raise RuntimeError("per-hook capture selection was not applied") from exc
                self._applied_hook_version = hook_version
                rec["hook_request_selection_called"] = True

            # -- request axis. Called on every recompute: the allowlist names
            # LIVE requests, so it changes whenever traffic does and there is no
            # stable "unchanged" to skip on.
            #
            # A NON-EMPTY DEFAULT FORCES THE ALL SENTINEL (allowlist=None). The
            # engine's allowlist is SNAPSHOT-based: `capture_new` fails open
            # only for requests that arrive AFTER the call, so an unknown
            # request already in flight is dropped by the next recompute -- and
            # every eviction is a recompute, so it happens within a few steps of
            # real traffic. That truncation is SILENT for a streaming probe (no
            # marker is emitted when capture just stops), which is exactly the
            # lying-by-omission this module exists to prevent, and it breaks the
            # promise a non-empty default makes ("an unknown request is scored
            # per the default"). So while a default is in force the only correct
            # allowlist is ALL: the empty rows' capture is NOT saved
            # (over-capture, and the consumer filter still scores them nothing),
            # which is the safe half of the trade. Masking empty rows under a
            # non-empty default needs the per-step mask PROVIDER
            # (`adaptor.set_request_mask_provider`), which answers from the
            # step's own request list instead of from a snapshot -- future work,
            # and the only way to get both halves.
            # [serving-verified: tests/test_selection_serving.py caught the
            #  in-flight case; an out-of-table request lost 5 of its 8 slices.]
            if self._mask_fn is not None:
                allowlist = None if capture_new else list(keep)
                rec["allowlist"] = allowlist
                rec["mask_called"] = True
                self.mask_calls += 1
                self._actuate("request_mask",
                              lambda: self._mask_fn(allowlist, capture_new))

            # -- layer axis. On CHANGE only (the toggle is cheap, not free).
            target = frozenset(layers)
            if target != self.applied_layers:
                rec["layers_changed"] = True
                if self._hooks_fn is None:
                    self._warn_once(
                        "no_layer_toggle",
                        "no layer-toggle actuator bound -- capture stays at the "
                        "registered union; the consumer filter is still exact, "
                        "so this over-captures rather than under-captures")
                else:
                    rec["toggle_called"] = True
                    self.toggle_calls += 1
                    if self._actuate("layer_toggle",
                                     lambda: self._hooks_fn(sorted(target))):
                        self.applied_layers = target
            rec["applied_layers"] = (None if self.applied_layers is None
                                     else sorted(self.applied_layers))
            return rec

    def on_evict(self, req_id: Optional[str] = None) -> dict:
        """Finalize hook (`ProbeWorker._on_finalize_evict`): the row is gone, so
        recompute -- this is where the union actually shrinks."""
        with self._lock:
            if req_id is not None and self._token_windows is not None:
                rid = str(req_id)
                if rid in self._token_windows:
                    self._token_windows = {r: w for r, w in self._token_windows.items() if r != rid}
                    self._window_version += 1
            return self.recompute()

    # -- actuator plumbing -------------------------------------------------- #
    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self._log(msg)

    def _actuate(self, what: str, call) -> bool:
        try:
            call()
            return True
        except Exception as e:
            self.errors.append((what, repr(e)))
            self._warn_once(
                what,
                f"{what} actuator FAILED ({e!r}) -- keeping the previous "
                f"mask/toggle and serving on (over-capture is safe; the "
                f"consumer's (request, probe) filter stays exact)")
            return False

    def report(self) -> dict:
        """Run-record view: what the platform is actually capturing, and why."""
        return {
            "version": int(self.version),
            "recomputes": int(self.recomputes),
            "active_probes": sorted(self.demand_probes),
            "demand_layers": sorted(self.demand_layers),
            "applied_layers": (None if self.applied_layers is None
                               else sorted(self.applied_layers)),
            "floor_layers": sorted(self.floor_layers),
            "keep_requests": list(self.keep_requests),
            "capture_new": self.capture_new,
            "mask_calls": int(self.mask_calls),
            "toggle_calls": int(self.toggle_calls),
            "mask_actuator": self._mask_fn is not None,
            "toggle_actuator": self._hooks_fn is not None,
            "errors": list(self.errors),
            # v1 honesty: capture is `selected requests x UNION of their
            # layers`, not a per-request layer set (see the module docstring).
            "capture_shape": ("per_hook_request_spans" if self._hook_mask_fn is not None
                              else "rectangle(requests x union_layers)"),
        }
