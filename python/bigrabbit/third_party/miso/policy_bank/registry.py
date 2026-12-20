"""Policy registry: each policy registers a PolicySpec; the shared upper layer
(eval / serve) selects policies by name and never imports a policy directly.

A trusted importable Python module registers a PolicySpec at import time.
List external modules in the deployment configuration under `policy_modules`.
The spec describes which layers and steps to capture for the probe.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Optional

from ..probes import Probe
from ..model_contract import ModelContract, LLAMA31_8B


class DeadlineClass(str, Enum):
    """WHEN a policy's output must exist to be worth producing.

    The scheduling axis the platform reasons about: not "how fast
    is the probe" (that is cost_tier) but "what deadline does its consumer
    have". A str-Enum so it drops straight into JSON / Prometheus labels.

      streaming        the verdict is per-token and only useful while the
                       request is still generating (live steer / early kill);
                       freshness budget in `deadline_tokens`.
      request_boundary one verdict per request, due when the request finishes
                       (gate the answer, log it, route a retry). Late = useless
                       for THIS request, so the deadline is the response.
      best_effort      no serving deadline: offline/analytics consumers accept
                       the verdict whenever it lands, so it is the first thing
                       a loaded system should shed.
    """

    STREAMING = "streaming"
    REQUEST_BOUNDARY = "request_boundary"
    BEST_EFFORT = "best_effort"

    def __str__(self) -> str:      # keep f-strings / labels on the VALUE
        return str(self.value)


@dataclass
class PolicySpec:
    name: str
    load: Callable[..., Probe]            # load(artifact=None, **kw) -> ready Probe
    default_artifact: Optional[str] = None
    # capture requirement (see reference_probe_capture_requirements):
    #   act_name : which captured activation (e.g. "blocks.hook_resid_pre")
    #   layers   : list[int] of layers needed
    #   steps    : "final" (one verdict/request) | "per_token" (every decode token)
    #   needs    : "resid" | "logits" | "attention"
    capture: dict = field(default_factory=dict)
    kind: str = "verdict"                 # "verdict" | "monitor"
    description: str = ""
    # Legacy artifact descriptors retained for external inventory tools.
    # Execution and placement use probe capabilities and declarations.
    backends: tuple = ("python",)
    cpp_kind: Optional[str] = None        # "linear" | "mlp" | None (C++ scorer family)
    cost_tier: str = "cheap"              # "cheap" | "mid" | "heavy" (probe compute)
    # WHEN the verdict is due (see DeadlineClass). Declared by every policy;
    # the default is the common case, not an excuse to leave it unset.
    deadline_class: DeadlineClass = DeadlineClass.REQUEST_BOUNDARY
    # freshness budget in TOKENS — meaningful only for deadline_class=streaming
    # (how many decode steps a per-token score may lag its capture). Ignored by
    # the request_boundary / best_effort classes, whose deadline is an event.
    deadline_tokens: int = 1
    # All current built-in artifacts target this checkpoint. A policy for another
    # checkpoint must explicitly supply its own contract; matching width is not enough.
    model_contract: ModelContract = LLAMA31_8B
    synthetic: bool = False  # Performance-only random head; never quality evidence.
    synthetic_identity: str | None = None
    quality_eligible: bool = False  # Explicit opt-in for a trained or calibrated probe.

    artifact_layers: Callable | None = None  # Checkpoint-selected capture location.

    def resolved(self, *, probe=None, artifact=None):
        """Resolve without mutating the global registration or another load."""
        if probe is not None:
            layers = list(getattr(probe, "layers", [probe.layer_no]))
        elif self.artifact_layers is not None:
            layers = self.artifact_layers(artifact or self.default_artifact)
        else:
            return self
        return replace(self, capture=dict(self.capture, layers=layers), artifact_layers=None)

    def __post_init__(self):
        if self.synthetic:
            self.quality_eligible = False


_REGISTRY: dict[str, PolicySpec] = {}


def register(spec: PolicySpec) -> None:
    _REGISTRY[spec.name] = spec


def get(name: str) -> PolicySpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown policy {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def names() -> list:
    return sorted(_REGISTRY)


def specs() -> list:
    return [_REGISTRY[n] for n in names()]


def load(name: str, artifact: Optional[str] = None,
         expect_convention=None, validate: bool = True,
         capture_layers=None, allow_partial_capture: bool = False, **kw) -> Probe:
    """Convenience: build a ready-to-serve probe for a registered policy.

    expect_convention : conventions.CaptureConvention of the CALLER's
        capture path. When given, loading REFUSES (PositionMismatch) if the
        probe's declared readout convention (artifact metadata / spec.capture)
        is absent or incompatible. When None, declaration
        problems are warnings only (demos, ad-hoc loads).
    validate=False skips the convention check entirely (escape hatch).
    capture_layers : the layer set the CALLER's engine will deliver. When given,
        loading REFUSES (CaptureRefusal) a probe reading layers outside it (the
        layer-axis sibling of the convention check); allow_partial_capture=True downgrades
        that to a warning for diagnostic tools. Serving tools get this for free
        via miso.engine_config.build_capture_config.
    """
    spec = get(name)
    if hasattr(artifact, "seek"):
        artifact.seek(0)
    probe = spec.load(artifact, **kw)
    # the policy's scheduling class travels WITH the probe so the worker can
    # stamp it on every ScoreEvent without knowing the registry.
    probe.deadline_class = str(spec.deadline_class)
    if capture_layers is not None:
        from ..engine_config import validate_capture_layers  # repo-local, no cycle
        validate_capture_layers([spec.resolved(probe=probe)], capture_layers,
                                allow_partial_capture=allow_partial_capture)
    if validate:
        from .conventions import validate_probe
        probe.convention = validate_probe(
            name, probe, spec_capture=spec.capture,
            artifact_path=artifact or spec.default_artifact,
            expect=expect_convention)
    return probe
