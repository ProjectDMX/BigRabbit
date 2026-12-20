"""Stop Early Dual-head math (arXiv:2606.10487, sections 3 and 6).

This is a public-data/model transfer, not the paper's private Zhuyi checkpoint.
Training pools top-16 logits; deployment emits independent raw token logits.
Dropout is placed after ReLU (a local choice not specified by the paper).
No policy is registered until a trained, evaluated artifact is available.
"""
from __future__ import annotations
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model_contract import LLAMA31_8B
from .probes import PreparedProbe, Slice


class StopEarlyDualHead(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=1024, alpha=0.8, dropout=0.18):
        super().__init__()
        for name, value in (("input_dim", input_dim), ("hidden_dim", hidden_dim)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be finite and in [0,1]")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite and in [0,1)")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.alpha = float(alpha)
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, states: Tensor) -> Tensor:
        return (self.alpha * self.mlp(states) +
                (1 - self.alpha) * self.linear(states)).squeeze(-1)


def valid_response_logits(logits: Tensor, mask: Tensor | None = None) -> Tensor:
    """One complete response span, excluding prompt, padding and end markers."""
    if logits.ndim != 1 or not logits.is_floating_point():
        raise ValueError("expected one floating logit vector [T]")
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape != logits.shape:
            raise ValueError("mask must be a matching boolean vector")
        mask = mask.to(logits.device)
        indices = mask.nonzero().flatten()
        if indices.numel() > 1 and not bool(torch.all(indices[1:] - indices[:-1] == 1)):
            raise ValueError("mask must select a contiguous response span")
        logits = logits[mask]
    if not logits.numel() or not bool(torch.isfinite(logits).all()):
        raise ValueError("response must contain finite logits")
    return logits if logits.dtype == torch.float64 else logits.float()


def stop_early_loss(logits: Tensor, label, mask=None, k=16, tau=1.0) -> Tensor:
    """Top-K softmax-weighted BCE; gradients pass THROUGH the token weights.

    A sequence label is weak supervision, not a token-onset annotation. Apply
    per response and average across responses, not across all batch tokens.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    z = valid_response_logits(logits, mask)
    y = torch.as_tensor(label, dtype=z.dtype, device=z.device)
    if y.numel() != 1 or not bool(((y == 0) | (y == 1)).all()):
        raise ValueError("one binary sequence label is required")
    z = z.topk(min(k, z.numel())).values
    bce = F.binary_cross_entropy_with_logits(z, y.reshape(()).expand_as(z), reduction="none")
    return (torch.softmax(z / tau, dim=0) * bce).sum()


def sequence_logit(logits: Tensor, mask=None) -> Tensor:
    """Offline max aggregation only; not part of the stateless serving head."""
    return valid_response_logits(logits, mask).max()


class StopEarlyProbe(PreparedProbe):
    """Opaque prepared scorer: one captured response row -> one raw logit.

    Stock declaration routing splits independent observations into single rows.
    Reject a multi-row invocation rather than silently scoring only its tail.
    The scoring buffer owns delayed inputs; this probe retains no request state.
    """
    act_name = "blocks.hook_resid_pre"
    layer_no = 21
    name = "stop_early@L21"
    streaming = True
    score_space = "logit"
    row_input = True          # prepare_input is the identity on one response row

    def __init__(self, head: StopEarlyDualHead):
        # Own parameters so later training/mutation of the caller's head cannot
        # silently change an already deployed monitor.
        import copy
        self.head = copy.deepcopy(head).cpu().float().eval().requires_grad_(False)

    def prepare_input(self, s: Slice, state: dict):
        s = s.response_only()
        if s is None or not s.tensor.numel():
            return None
        if s.tensor.shape != (1, self.head.input_dim):
            raise ValueError("Stop Early requires one response row per observation")
        return s.tensor[0]

    @torch.inference_mode()
    def score_input(self, tensor: Tensor):
        if tensor.shape != (self.head.input_dim,) or not torch.isfinite(tensor).all():
            raise ValueError("Stop Early input must be a finite hidden-state vector")
        return self.head(tensor.float()).item()

    @torch.inference_mode()
    def score_inputs(self, tensor: Tensor):
        """Batched score_input over [rows, input_dim]; same head, one matmul."""
        if (tensor.ndim != 2 or tensor.shape[1] != self.head.input_dim
                or not torch.isfinite(tensor).all()):
            raise ValueError("Stop Early batch must be finite [rows, hidden] vectors")
        return self.head(tensor.float()).reshape(-1).tolist()


METADATA = dict(format_version=1, method='stop_early_dual_head_public_transfer',
    paper='2606.10487', model_id=LLAMA31_8B.model, revision=LLAMA31_8B.revision,
    layer=21, hidden_dim=4096, mlp_hidden_dim=1024, act_name='blocks.hook_resid_pre',
    position='per_token', bos='single', pooling='stream', score_space='logit',
    sequence_aggregation='max', alpha=.8, dropout=.18, activation='relu',
    dropout_location='after_relu_local_choice', threshold_comparator='>')
SHAPES = {'mlp.0.weight': (1024, 4096), 'mlp.0.bias': (1024,),
          'mlp.3.weight': (1, 1024), 'mlp.3.bias': (1,),
          'linear.weight': (1, 4096), 'linear.bias': (1,)}
HASHES = ('protocol_sha256', 'records_sha256', 'evaluation_sha256')


def _scalar(data, name):
    if name not in data or data[name].ndim != 0:
        raise ValueError(f'Stop Early requires scalar {name}')
    return data[name].item()


def _validate(data):
    for key, expected in METADATA.items():
        value = _scalar(data, key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f'Stop Early {key} must be {expected!r}')
    for key in HASHES:
        value = _scalar(data, key)
        if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
            raise ValueError(f'Stop Early {key} must be a SHA-256 digest')
    for key in ('heldout_auroc', 'calibration_threshold'):
        value = _scalar(data, key)
        if type(value) is not float or not math.isfinite(value):
            raise ValueError(f'Stop Early {key} must be finite float')
    if not 0 <= _scalar(data, 'heldout_auroc') <= 1:
        raise ValueError('Stop Early heldout_auroc must be in [0,1]')
    for key, shape in SHAPES.items():
        if key not in data or data[key].shape != shape or data[key].dtype != np.float32:
            raise ValueError(f'Stop Early {key} requires FP32 shape {shape}')
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Stop Early {key} must be finite')


def export_artifact(path, head, *, heldout_auroc, threshold, protocol_sha256,
                    records_sha256, evaluation_sha256):
    if (type(head) is not StopEarlyDualHead or head.input_dim != 4096 or
            head.hidden_dim != 1024 or head.alpha != .8 or head.mlp[2].p != .18):
        raise ValueError('head differs from fixed Stop Early architecture')
    data = {k: np.asarray(v) for k, v in dict(METADATA,
        heldout_auroc=float(heldout_auroc), calibration_threshold=float(threshold),
        protocol_sha256=protocol_sha256, records_sha256=records_sha256,
        evaluation_sha256=evaluation_sha256).items()}
    data.update({k: v.detach().cpu().numpy().copy() for k, v in head.state_dict().items()})
    _validate(data)
    with Path(path).open('xb') as f:
        np.savez(f, **data)


def load_artifact(path):
    with np.load(path, allow_pickle=False) as data:
        _validate(data)
        # Loading a frozen monitor should not consume the caller's training RNG.
        with torch.random.fork_rng(devices=[]):
            head = StopEarlyDualHead()
        head.load_state_dict({k: torch.from_numpy(data[k].copy()) for k in SHAPES}, strict=True)
        probe = StopEarlyProbe(head)
        probe.calibration_threshold = float(data['calibration_threshold'])
        probe.heldout_auroc = float(data['heldout_auroc'])
        return probe
