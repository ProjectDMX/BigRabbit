"""Marginal batch-cost decisions for future monitoring work, not queued eviction.

Profiles describe the consumer's bounded ready window. No tensor, scoring lock,
or model call is needed on the controller. Unknown shapes remain unknown.
"""
from __future__ import annotations
from dataclasses import dataclass, field, fields, replace
import math
from types import MappingProxyType
from typing import TYPE_CHECKING

from .declarations import protected_names
from .distributed_capacity import DistributedCapturePolicy
from .governor import Governor, GovernorConfig

if TYPE_CHECKING:
    from .scoring_buffer import ScoringConfig

# Shedding tiers, first shed first: monitors without a latency target before
# within_steps(k) (streaming) monitors. allow_drop=False monitors are never shed.
SHED_TIER = {"best_effort": 0, "request_boundary": 1, "streaming": 2}


@dataclass(frozen=True)
class ComputePolicy:
    priorities: dict = field(default_factory=dict)  # higher = preserve longer
    protected: frozenset = frozenset()

    def __post_init__(self):
        priorities, protected = dict(self.priorities), frozenset(self.protected)
        if any(not isinstance(n, str) or not n or type(p) is not int
               for n, p in priorities.items()):
            raise ValueError("compute priorities require names and integer levels")
        if any(not isinstance(n, str) or not n for n in protected):
            raise ValueError("compute protection requires monitor names")
        object.__setattr__(self, "priorities", MappingProxyType(priorities))
        object.__setattr__(self, "protected", protected)

    def protecting(self, declarations):
        """This policy with every ``allow_drop=False`` declaration protected."""
        protected = protected_names(declarations, self.protected)
        return self if protected == self.protected else replace(self, protected=protected)


def choose_reduction(groups, policy, excluded=(), *, allow_streaming=False):
    """Choose one positive marginal saving: delivery tier, then user priority,
    then the largest measured saving.

    A group is (columns, costs): columns contain (name, version, deadline class),
    and costs[k] is a measured duration for the same family/row count with k
    heads. costs[0] is exactly zero. Evaluate singles and tier/priority prefixes
    of shared groups so flat-cost kernels need not be split one consumer at a time.
    Never divide a whole batch's cost by its probe count or interpolate a shape.
    """
    excluded = frozenset(excluded)
    tier = {tuple(c[:2]): SHED_TIER.get(c[2], 0) for cols, _ in groups for c in cols}
    eligible = {tuple(c[:2]) for cols, _ in groups for c in cols
                if tuple(c[:2]) not in excluded and c[0] not in policy.protected
                and (allow_streaming or c[2] != "streaming")}
    order = lambda key: (tier[key], policy.priorities.get(key[0], 0))
    candidates = {frozenset((key,)) for key in eligible}
    for columns, _ in groups:
        owners = {tuple(c[:2]) for c in columns} & eligible
        prefix = set()
        for level in sorted({order(key) for key in owners}):
            prefix.update(key for key in owners if order(key) == level)
            candidates.add(frozenset(prefix))
    choices, unknown = [], 0
    for candidate in candidates:
        saving = 0.
        for columns, costs in groups:
            before = sum(tuple(c[:2]) not in excluded for c in columns)
            after = sum(tuple(c[:2]) not in excluded | candidate for c in columns)
            if before == after:
                continue
            if costs[before] is None or costs[after] is None:
                unknown += 1
                break
            saving += costs[before] - costs[after]
        else:
            if math.isfinite(saving) and saving > 0:
                level = max(order(key) for key in candidate)
                choices.append(((*level, -saving, len(candidate), tuple(sorted(candidate))),
                                candidate, saving))
    if not choices:
        return dict(monitors=(), estimated_saved_seconds=None,
                    reason="unprofiled" if unknown else "no_positive_reduction")
    _, candidate, saving = min(choices)
    return dict(monitors=tuple(sorted(candidate)), estimated_saved_seconds=saving,
                reason="measured_ready_window")


def _object(value, allowed, name):
    if not isinstance(value, dict) or set(value)-allowed:
        raise ValueError(f"{name} requires an object with known fields")
    return dict(value)


def _names(options):
    if "priorities" in options and not isinstance(options["priorities"], dict):
        raise ValueError("priorities must map monitor names to integer levels")
    if "protected" in options:
        names = options["protected"]
        if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("protected must list monitor names")


@dataclass(frozen=True)
class PressureSettings:
    capture: DistributedCapturePolicy | None
    scoring: ScoringConfig
    governor: GovernorConfig | None

    @classmethod
    def parse(cls, value):
        from .scoring_buffer import ScoringConfig
        opts = {} if value is None else _object(value, {"capture", "scoring", "compute"}, "pressure")
        capture = None
        if opts.get("capture") is not None:
            raw = _object(opts["capture"], {f.name for f in fields(DistributedCapturePolicy)}, "capture")
            _names(raw)
            capture = DistributedCapturePolicy(**raw)
        scoring = _object(opts.get("scoring", {}),
            {"max_tasks", "max_bytes", "max_rows", "max_wait_ms", "policy", "latency_budgets_ms", "max_profiles"}, "scoring")
        if "max_wait_ms" in scoring:
            v = scoring["max_wait_ms"]
            if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
                raise ValueError("max_wait_ms must be finite and nonnegative")
        budgets = scoring.get("latency_budgets_ms", {})
        if (not isinstance(budgets, dict) or any(not isinstance(n, str) or not n or
                type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for n, v in budgets.items())):
            raise ValueError("latency budgets require monitor names and positive milliseconds")
        governor, policy = None, None
        if opts.get("compute") is not None:
            raw = _object(opts["compute"], {"priorities", "protected", "window_ms", "up_windows", "down_windows",
                "scoring_wait_hi_ms", "scoring_wait_lo_ms", "scoring_run_hi_ms", "scoring_run_lo_ms",
                "ingress_wait_hi_ms", "ingress_wait_lo_ms",
                "allow_streaming_shed", "max_windows_kept"}, "compute")
            _names(raw)
            policy = ComputePolicy(raw.pop("priorities", {}), raw.pop("protected", ()))
            for name in ("window_ms", "up_windows", "down_windows", "max_windows_kept"):
                if name in raw and (type(raw[name]) is not int or raw[name] < 1):
                    raise ValueError(f"{name} must be a positive integer")
            if "allow_streaming_shed" in raw and type(raw["allow_streaming_shed"]) is not bool:
                raise ValueError("allow_streaming_shed must be boolean")
            for name in ("scoring_wait_hi_ms", "scoring_run_hi_ms", "scoring_wait_lo_ms", "scoring_run_lo_ms",
                         "ingress_wait_hi_ms", "ingress_wait_lo_ms"):
                if name in raw and raw[name] is not None and type(raw[name]) not in (float, int):
                    raise ValueError("compute thresholds require numbers")
            governor = GovernorConfig(enabled=True, **raw)
        return cls(capture, ScoringConfig(**scoring, compute_policy=policy), governor)

    def controller(self, worker):
        if self.governor is None:
            return None
        # Owned async deployment loop calls observe on the runtime control owner.
        # Do not start Governor's legacy thread or bind a local transport sensor.
        return Governor(self.governor, actuator=worker, log=lambda message: None)


def poll_pressure(runtime, controller, settings):
    runtime._check_owner()
    sample = runtime.host.compute_pressure()
    if not sample.get("compute_reduction_enabled"):
        raise RuntimeError("compute controller requires a configured scoring policy")
    record = controller.observe({"compute_pressure": sample})
    if record.compute_action and "error" in record.compute_action:
        raise RuntimeError("compute pressure action failed: "+record.compute_action["error"])
    limit = controller.config.max_windows_kept
    if len(controller.transitions) > limit:
        del controller.transitions[:-limit]
    epoch = runtime.host.sync_pressure(runtime.llm, timeout=runtime.control_timeout)
    return {"samples": controller.seq, "last": record.as_dict(), "published_epoch": epoch,
            "protected": sorted(settings.scoring.compute_policy.protected)}
