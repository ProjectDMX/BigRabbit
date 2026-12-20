"""Translate the public artifact and callback formats to MISO programs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from bigrabbit.third_party.miso.declarations import MonitorDeclaration, Steps
from bigrabbit.third_party.miso.inline_heads import affine_program
from bigrabbit.third_party.miso.policy_bank.bigrabbit_guard import SpanMeanLinearProbe
from bigrabbit.third_party.miso.probes import LinearProbe, Probe as Program
from bigrabbit.third_party.safeserve import LinearHead
from bigrabbit.third_party.safeserve.probes import pool_scores

if TYPE_CHECKING:
    from .config import ProbeSpec

PREFIX_SCOPES = {"all", "prompt", "tool"}
RESID = "blocks.hook_resid_pre"


def sigmoid(logit):
    return float(np.exp(-np.logaddexp(0, -logit)))


@dataclass(frozen=True)
class Slice:
    req_id: int
    prompt_tokens: int
    start: int
    layer_no: int
    tensor: torch.Tensor

    @property
    def end(self):
        return self.start + 1


class Probe:
    """Implement on_slice on a CPU row. Keep request-local data in state."""
    streaming = True

    def on_slice(self, s: Slice, state: dict) -> float | None:
        raise NotImplementedError

    def finalize(self, req_id: int, state: dict) -> float | None:
        return None


class Callback(Program):
    act_name = RESID

    def __init__(self, name, probe):
        self.name = name
        self.probe = probe
        self.streaming = probe.streaming

    def on_slice(self, s, state):
        row = Slice(int(s.req_id), s.prompt_length, s.start_token, s.layer_no, s.tensor.float())
        score = self.probe.on_slice(row, state)
        if score is not None:
            if not self.streaming:
                raise ValueError(f"unexpected extra score from {self.name}")
            return float(score)

    def finalize(self, req_id, state):
        if not self.streaming:
            score = self.probe.finalize(int(req_id), state)
            if score is not None:
                return float(score)


@dataclass
class Binding:
    spec: ProbeSpec
    layers: list[int]
    program: Program
    heads: dict | None = None
    pooling: str = "max"
    strict: bool = False

    def key(self, layer):
        return ("linear" if self.heads else "hidden", layer)

    def declaration(self, columns):
        mode = {"generated": "per_token", "last_prompt": "prompt_final"}.get(self.spec.scope, "all_tokens")
        # The device has already projected each layer. A multi-layer logit
        # reaches the scalar program at the last contributing layer.
        layers = self.layers[-1:] if self.heads else self.layers
        stateful = not self.program.streaming or isinstance(self.program, Callback)
        options = {}
        if self.heads:
            options = dict(placement="in-graph", head_slot=columns[layers[-1]][self.spec.name])
            if len(self.layers) > 1:
                options["head_inputs"] = tuple((RESID, i) for i in sorted(self.layers))
        return MonitorDeclaration(RESID, tuple(layers), Steps(mode),
                                  "stateful" if stateful else "stateless", **options)


def linear(spec, layers, archive, width):
    shape = (len(layers), width)
    weights = np.atleast_2d(archive["weights"])
    if weights.shape != shape:
        raise ValueError(f"expected weights shape {shape}, got {weights.shape}")
    bias = np.broadcast_to(archive["bias"], len(layers))
    params = {}
    for field in ("std", "mean"):
        if field in archive:
            values = np.atleast_2d(archive[field])
            if values.shape != shape or (field == "std" and not (values > 0).all()):
                raise ValueError(f"invalid {field} for weights {shape}")
            params[field] = values
    heads = {}
    for i, layer in enumerate(layers):
        head = LinearHead(layer, weights[i], bias[i], **{k: v[i] for k, v in params.items()})
        weight, offset = head.folded()
        heads[layer] = weight.astype(np.float32), np.float32(offset)
        if not np.isfinite(heads[layer][0]).all() or not np.isfinite(heads[layer][1]):
            raise ValueError("weights and bias must be finite")
    layers = sorted(layers)
    w, b = heads[layers[-1]]
    if spec.kind == "bigrabbit_guard_span":
        probe = SpanMeanLinearProbe(torch.from_numpy(w), b, layer_no=layers[-1], name=spec.name)
        _, _, program = SpanMeanLinearProbe.inline_affine(probe)
    else:
        probe = LinearProbe(RESID, layers[-1], torch.from_numpy(w), bias=b, pooling="last",
                            name=spec.name, score_space="logit")
        _, _, program = affine_program(probe)
    return Binding(spec, layers, program, heads)


class Report:
    """Retain delivered scores beyond MISO's bounded event history for JSONL."""

    def __init__(self, binding):
        self.binding = binding
        self.scores = []
        self.pooled = None
        self.seen = False
        self.error = None

    def receive(self, event):
        if not event.valid:
            if self.seen:
                self.error = event.absence_reason or f"missing or invalid score from {event.probe}"
        elif not np.isfinite(event.score):
            # A report never carries a value its JSON writer would reject.
            self.error = f"invalid score from {event.probe}"
        elif event.start_token < 0:
            self.pooled = float(event.score)
        else:
            if self.scores and self.scores[-1][0] >= event.start_token:
                self.error = f"unexpected extra score from {event.probe}"
            self.scores.append((event.start_token, float(event.score)))

    def result(self):
        binding = self.binding
        scores = self.scores
        score = self.pooled
        if scores:
            how = "mean" if binding.pooling == "probability" else binding.pooling
            score = pool_scores([value for _, value in scores], how)
            if binding.pooling == "probability":
                score = sigmoid(score)
            if how == "last":
                scores = scores[-1:]
        threshold = binding.spec.threshold
        flagged = score is not None and (score > threshold if binding.strict else score >= threshold)
        return dict(scores=scores, score=score, flagged=flagged)
