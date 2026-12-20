"""Bind MISO scorers to committed rows and DMI projections."""
from __future__ import annotations

import numpy as np
import torch

from bigrabbit.third_party.miso.policy_bank.lcf import LCFProbe
from bigrabbit.third_party.miso.probes import artifact_score_space
from bigrabbit.third_party.miso.stop_early import StopEarlyDualHead, StopEarlyProbe

from .probes import Binding, linear


def _array(data, key, shape, *, positive=False):
    value = data[key]
    if value.shape != shape or not np.isfinite(value).all() or (positive and (value <= 0).any()):
        raise ValueError(f"invalid {key}, expected shape {shape}")
    return value


def _direction(spec, layers, data, width):
    binding = linear(spec, layers, {"weights": data["weight"], "bias": data["bias"]}, width)
    units = artifact_score_space(data)
    binding.pooling = "probability" if units == "prob" else "mean"
    return binding


def _guard(spec, layers, data, width):
    if spec.kind == "aci_guard":
        if str(data["pos"]) != "prompt_final":
            raise ValueError("aci_guard requires prompt_final")
    elif str(data["dmx_stream_read"]) != "mixed":
        raise ValueError("bigrabbit_guard requires mixed input rows")
    return linear(spec, layers, {"weights": data["w"], "bias": data["b"]}, width)


def _apollo(spec, layers, data, width):
    binding = linear(spec, layers, dict(weights=data["coef"], bias=data["intercept"],
                                       mean=data["scaler_mean"], std=data["scaler_scale"]), width)
    binding.pooling = "last"
    return binding


def _lcf(spec, layers, data, width):
    n = len(layers) - 1
    if n < 1 or layers != sorted(layers):
        raise ValueError("LCF needs at least two layers in ascending order")
    probe = LCFProbe(
        "blocks.hook_resid_pre", layers,
        mu=_array(data, "mu", (n, width)),
        sigma=_array(data, "sigma", (n, width), positive=True),
        s_mean=_array(data, "s_mean", (n,)),
        s_std=_array(data, "s_std", (n,), positive=True),
        z_mean=_array(data, "z_mean", (n,)),
        precision=_array(data, "precision", (n, n)),
        tau=spec.threshold, name=spec.name,
    )
    return Binding(spec, layers, probe)


def _stop_early(spec, layers, data, width):
    if len(layers) != 1:
        raise ValueError("Stop Early expects one layer")
    head = StopEarlyDualHead(width, len(data["mlp.0.bias"]), alpha=float(data["alpha"]))
    head.load_state_dict({key: torch.as_tensor(_array(data, key, param.shape))
                          for key, param in head.state_dict().items()})
    probe = StopEarlyProbe(head)
    probe.name, probe.layer_no = spec.name, layers[0]
    return Binding(spec, layers, probe, strict=True)


# Each entry defines its input scope and how to read the upstream NPZ.
MONITORS = {
    "aci_guard": ("last_prompt", _guard),
    "lcf": ("last_prompt", _lcf),
    "stop_early": ("generated", _stop_early),
    "refusal": ("generated", _direction),
    "persona_evil": ("generated", _direction),
    "persona_sycophancy": ("generated", _direction),
    "apollo": ("generated", _apollo),
    "bigrabbit_guard": ("prompt", _guard),
    "bigrabbit_guard_span": ("prompt", _guard),
}
