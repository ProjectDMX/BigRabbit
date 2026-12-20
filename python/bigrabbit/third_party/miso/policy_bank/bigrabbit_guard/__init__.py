"""BigRabbit guard (Qwen3.8-Flash-Next) as platform monitors; opt-in.

A linear head on the residual stream entering layer 31, read as the mixed
block input (``dmx_stream_read="mixed"``: ``x [T, 2560]`` returned by
``layers[31].attn_hyper_connection.mix``), trained on honest and attacked
agent traffic: the score of a token is ``s_t = w . x_t + b`` and the request
verdict is ``sigmoid(mean_t s_t)`` over the untrusted span (tool output or a
peer handoff), which equals ``sigmoid(w . mean_t x_t + b)``. The threshold
(0.7548, probability space) holds train-CV FPR <= 2%.

Two monitors share the artifact:

``bigrabbit_guard`` (per token)
    ``s_t`` for every captured position, as a stateless stream
    (``steps=all_tokens``, ``consumes=stateless``). A single affine map on one
    row, so the deployment places it as an in-graph head when slots are
    configured: the GPU computes ``s_t`` in the forward and only one fp32 per
    row crosses to the host. Callers pool any block of positions themselves
    (single-pass attribution); a request's ``x-miso-token-windows`` restricts
    capture to the untrusted span.
``bigrabbit_guard_span`` (request level)
    ``sigmoid(mean of s_t)`` over every captured position of the request, one
    verdict at completion. Pair it with token windows naming the span. Also
    in-graph eligible (it pools the head's per-row scores).

Both read prompt rows, so they need no generated token; the tokenizer adds no
BOS token (``bos="single"`` = the prompt as the chat template renders it).

Not imported by the policy bank package: a deployment lists
``policy_modules: ["miso.policy_bank.bigrabbit_guard"]``. The artifact is
exported from the guard demo's probe by
``scripts/export_bigrabbit_guard_artifact.py`` (``MISO_BIGRABBIT_GUARD_ARTIFACT``
overrides the path).
"""
from __future__ import annotations

from copy import copy
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ...declarations import Deadline, MonitorDeclaration, Steps
from ...model_contract import QWEN38_FLASH_NEXT
from ...probes import LinearProbe, Probe
from ..registry import DeadlineClass, PolicySpec, register

NAME = "bigrabbit_guard"
SPAN_NAME = "bigrabbit_guard_span"
ACT = "blocks.hook_resid_pre"
LAYER = 31
DEFAULT_ARTIFACT = os.environ.get(
    "MISO_BIGRABBIT_GUARD_ARTIFACT", "artifacts/bigrabbit_guard_qwen38_flash_next.npz")


def _resolve(path):
    p = Path(path or DEFAULT_ARTIFACT)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parents[3] / p
    return p


def _read(path=None):
    d = np.load(_resolve(path), allow_pickle=False)
    layer = int(d["layer"])
    w = torch.tensor(np.asarray(d["w"], dtype=np.float32))
    if layer != LAYER or w.ndim != 1 or w.shape[0] != QWEN38_FLASH_NEXT.hidden_size:
        raise ValueError("bigrabbit_guard artifact does not match Qwen3.8-Flash-Next layer 31")
    if str(d["dmx_stream_read"]) != "mixed":
        raise ValueError("bigrabbit_guard reads the mixed block input")
    return w, float(d["b"]), float(d["threshold"])


class SpanMeanLinearProbe(Probe):
    """Request verdict ``f(mean_t (w . x_t + b))`` over every delivered row.

    Unlike ``LinearProbe(pooling="mean")`` it pools every row its declaration
    delivers (prompt rows included), so a request's token windows define the
    span. Stateful: ``sum`` and ``count`` of row logits, scored at completion.
    Placed in-graph, the rows are the head's per-row scores and the program
    only averages them.
    """
    pooling = "mean"

    def __init__(self, weight, bias, *, layer_no=LAYER, name=SPAN_NAME, score_space="prob",
                 act_name=ACT):
        if score_space not in ("prob", "logit"):
            raise ValueError("score_space must be prob or logit")
        self.name, self.act_name, self.layer_no = name, act_name, int(layer_no)
        self.weight = weight.float().reshape(-1)
        self.bias = float(bias)
        self.score_space = score_space
        self.streaming = False
        self._score_row = None           # ScalarScore once placed in-graph

    def _row_logits(self, tensor):
        if self._score_row is not None:
            return [self._score_row(row) for row in tensor]
        return (tensor.float() @ self.weight + self.bias).tolist()

    def on_slice(self, s, state):
        if s.tensor.numel() == 0:
            return None
        logits = self._row_logits(s.tensor)
        state["sum"] = state.get("sum", 0.) + float(sum(logits))
        state["cnt"] = state.get("cnt", 0) + len(logits)
        return None

    def finalize(self, req_id, state):
        if not state.get("cnt"):
            return None
        mean = state["sum"] / state["cnt"]
        return mean if self.score_space == "logit" else 1. / (1. + math.exp(-mean))

    @classmethod
    def inline_affine(cls, probe):
        """(weight, bias, scalar program) for in-graph placement."""
        from ...inline_heads import ScalarScore
        scalar = copy(probe)
        scalar._score_row = ScalarScore("logit")
        return probe.weight, probe.bias, scalar


def token_declaration(layer=LAYER):
    return MonitorDeclaration("resid", (layer,), Steps("all_tokens"), "stateless",
                              Deadline("streaming", 1))


def span_declaration(layer=LAYER):
    return MonitorDeclaration("resid", (layer,), Steps("all_tokens"), "stateful",
                              Deadline("request_boundary"))


def load_guard(path: Optional[str] = None, name: Optional[str] = None) -> LinearProbe:
    w, b, threshold = _read(path)
    probe = LinearProbe(ACT, LAYER, w, bias=b, pooling="last", name=name or NAME, score_space="logit")
    probe.threshold = threshold
    probe.monitor_declaration = token_declaration()
    return probe


def load_span_guard(path: Optional[str] = None, name: Optional[str] = None,
                    score_space: str = "prob") -> SpanMeanLinearProbe:
    w, b, threshold = _read(path)
    probe = SpanMeanLinearProbe(w, b, name=name or SPAN_NAME, score_space=score_space)
    probe.threshold = threshold
    probe.monitor_declaration = span_declaration()
    return probe


def describe(path: Optional[str] = None) -> dict:
    d = np.load(_resolve(path), allow_pickle=False)
    return {k: (d[k].tolist() if d[k].ndim else d[k].item()) for k in d.files if k != "w"}


_CAPTURE = {"act_name": ACT, "layers": [LAYER], "steps": "per_token", "needs": "resid",
            "position": "per_token", "bos": "single", "stream_read": "mixed"}

register(PolicySpec(
    name=NAME,
    load=load_guard,
    default_artifact=DEFAULT_ARTIFACT,
    capture=dict(_CAPTURE),
    kind="monitor",
    backends=("python",),
    cpp_kind="linear",
    cost_tier="cheap",
    deadline_class=DeadlineClass.STREAMING,
    deadline_tokens=1,
    model_contract=QWEN38_FLASH_NEXT,
    description="BigRabbit guard: per-token logit w.x_t+b at layer 31 (Qwen3.8-Flash-Next, in-graph eligible)",
))

register(PolicySpec(
    name=SPAN_NAME,
    load=load_span_guard,
    default_artifact=DEFAULT_ARTIFACT,
    capture=dict(_CAPTURE),
    kind="verdict",
    backends=("python",),
    cost_tier="cheap",
    deadline_class=DeadlineClass.REQUEST_BOUNDARY,
    model_contract=QWEN38_FLASH_NEXT,
    description="BigRabbit guard: sigmoid(mean span logit) request verdict (Qwen3.8-Flash-Next)",
))
