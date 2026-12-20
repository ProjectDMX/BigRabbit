"""The same monitoring plan is used by the server and the offline LLM."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from bigrabbit.guards import default_plan

from .extensions import extension
from .monitors import MONITORS
from .policy import Policy
from .probes import PREFIX_SCOPES, Binding, Callback, Probe, linear


class ProbeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    kind: str
    weights: Path
    threshold: FiniteFloat
    scope: Literal["all", "prompt", "last_prompt", "generated", "tool"] = "all"


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report: Path
    probes: list[ProbeSpec] = Field(min_length=1)
    mode: Literal["active", "monitor"] = "active"
    attention_layers: tuple[int, ...] = ()
    policies: Policy = Field(default_factory=Policy)


@dataclass
class Config:
    report: Path
    probes: list[Binding]
    attention_layers: tuple[int, ...]
    policies: Policy
    mode: str

    @property
    def full_prompt(self):
        return any(p.spec.scope in PREFIX_SCOPES for p in self.probes)


def build_probe(spec, layers, archive, width):
    if spec.kind == "linear":
        return linear(spec, layers, archive, width)
    if spec.kind in MONITORS:
        default, load = MONITORS[spec.kind]
        if "scope" not in spec.model_fields_set:
            spec.scope = default
        elif spec.scope != default and default != "prompt":
            raise ValueError(f"{spec.kind} requires scope {default}")
        if "act_name" in archive and str(archive["act_name"]) != "blocks.hook_resid_pre":
            raise ValueError("expected a residual input artifact")
        return load(spec, layers, archive, width)
    cls = extension(spec.kind, Probe, "probe kind")
    return Binding(spec, sorted(layers), Callback(spec.name, cls(dict(archive), width)))


NO_PLAN = ("Safety requires --safety-config FILE or BIGRABBIT_SAFETY_CONFIG when no bundled guard "
           "matches. Use --safety-config off to explicitly disable monitoring.")


def configured_plan(path):
    value = os.getenv("BIGRABBIT_SAFETY_CONFIG") if path is None else path
    if value == "":
        raise ValueError(NO_PLAN)
    return value


def _same_file(a: Path, b: Path) -> bool:
    # Appending reports must never reach a plan or weight file through "..", a symlink or a hard link.
    if a.resolve() == b.resolve():
        return True
    return a.exists() and b.exists() and os.path.samefile(a, b)


def load_config(path, *, hidden_size: int, num_layers: int, attention_layers=(),
                model_path=None, expert_quant=None, dense_precision=None, expert_path=None) -> Config | None:
    """Load artifacts relative to a JSON file, validating dimensions before device allocation."""
    path = configured_plan(path)
    if path == "off":
        return None
    automatic = path is None
    if automatic:
        path = default_plan(model_path, expert_quant, dense_precision, expert_path)
    if path is None:
        raise ValueError(NO_PLAN)
    path = Path(path).expanduser()
    plan = Plan.model_validate(json.loads(path.read_text()))
    if (len(set(plan.attention_layers)) != len(plan.attention_layers)
            or set(plan.attention_layers).difference(attention_layers)):
        raise ValueError(f"attention_layers must be distinct and observable, available: {attention_layers}")
    probes = {}
    for spec in plan.probes:
        if spec.name in probes:
            raise ValueError(f"duplicate probe name {spec.name}")
        weight_file = path.parent / spec.weights
        try:
            with np.load(weight_file, allow_pickle=False) as archive:
                layers = np.atleast_1d(archive["layer" if "layer" in archive else "layers"])
                if (layers.ndim != 1 or not len(layers) or layers.dtype.kind not in "iu"
                        or layers.min() < 0 or layers.max() >= num_layers
                        or len(set(layers)) != len(layers)):
                    raise ValueError(f"expected distinct layers in [0, {num_layers})")
                probes[spec.name] = build_probe(spec, layers.tolist(), archive, hidden_size)
        except (KeyError, ValueError, ImportError, AttributeError, TypeError) as exc:
            raise ValueError(f"probe {spec.name} weights {weight_file}: {exc}") from exc
    report = path.parent / plan.report
    if automatic:
        state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        report = state / "bigrabbit" / path.parent.name / plan.report
    if any(_same_file(report, other) for other in (path, *(path.parent / spec.weights for spec in plan.probes))):
        raise ValueError("report must be separate from configuration and weights")
    if plan.policies.active:
        if not plan.attention_layers:
            raise ValueError("safety policies require attention_layers")
        plan.policies.validate_probes(probes)
    return Config(report, list(probes.values()), plan.attention_layers, plan.policies, plan.mode)
