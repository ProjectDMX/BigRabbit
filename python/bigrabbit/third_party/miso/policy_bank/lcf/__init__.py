"""LCF policy: zero-training prefill-time anomaly score + registry spec.

Layerwise Convergence Fingerprinting (arXiv 2604.24542, Min/Pham/Sun, SMU).
Scoring math copied (MIT license, with attribution) from
github.com/NayMyatMin/LCF-LLM @ 8f5f486, `attack/DPA/hallucination_probe.py`
/ `methods/multi_lw_loo.py`.

WHAT IT IS: a tuning-free anomaly signal on the LAST PROMPT TOKEN at prefill
(step 0). Per layer, the inter-layer delta d_l = h_{l+1} - h_l (Eq. 1) is
scored by a DIAGONAL Mahalanobis against per-dimension calibration stats
(Eq. 2: s_l = ||(d_l - mu_l) / sigma_l||_2); the per-layer scores are
z-scored across calibration examples (s_l varies in scale with depth); the
z-vector is scored by a full Ledoit-Wolf-shrunk Mahalanobis in the small
L-dimensional layer space (Eq. 3: D = sqrt((z - zbar)^T P (z - zbar))).
Threshold tau = leave-one-out (1 - alpha) percentile at alpha = 10% target
FPR, floored at 1.0. Note the two stages are DIFFERENT estimators: diagonal
Mahalanobis over the 4096-dim delta; Ledoit-Wolf only at the L-dim aggregate.

FRAMING: LCF is NOT a hallucination detector.
Its own Appendix H puts the score near chance on hallucination (TruthfulQA
MC1 AUC 0.475-0.580; Llama-3-8B 0.567). Its threat families are backdoors /
jailbreaks / prompt injection. We port it as the ZERO-TRAINING PREFILL-TIER
BASELINE row (documented mechanism-boundary null) plus a prompt-time
knowledge-gap signal — never as a correctness detector. Render per its own
output form: one score D per request + the D > tau abstain flag; never a
per-token trajectory, never response-conditioned.

DECLARED DEVIATIONS from the paper (both self-calibration-absorbed, both
must appear in any eval card):
  * 31/32 deltas: our capture plane exposes blocks.hook_resid_pre layers
    1..32 == HF hidden_states[1..32]; the embedding row hs[0] is not
    captured, so Eq. 1's l=0 term (d_0 = hs[1] - hs[0]) is missing. The
    aggregation is therefore 31-dimensional. Calibration uses the SAME 31
    deltas (hs[1..32] only) for train==serve parity.
  * Model: Llama-3.1-8B-Instruct — no LCF numbers exist for it anywhere
    (paper/repo use Meta-Llama-3-8B et al.); this is a new experiment under
    the LCF protocol, not a reproduction.

READOUT CONVENTION: position="prompt_final", bos="double" (chat-template text
re-tokenized with default specials — the vLLM-renderer-matching path;
calibration asserts the double BOS). The convention check will — and must
— REFUSE to load this policy under a per_token (response-stream) eval
expectation: prompt rows are not in the response stream. score_space is NOT
stamped on the artifact: D is a Mahalanobis z-aggregate, neither a logit nor
a probability, and the schema vocabulary is (logit, prob) only; stamping
either would be false.

SERVING STATUS: with explicit prompt context, on_slice selects the last prompt
position from full, chunked, mixed or prompt-final-only slices and emits D once
all layers arrive. The runtime recognizes this early terminal score and does
not append a missing-score event at request completion. CPU/native queue replay
is verified in tests/test_trained_bank_replay.py; real vLLM delivery at all 32
layers remains UNVERIFIED. No-context legacy callers must supply full prefill.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ...probes import PreparedProbe, Slice
from ..registry import DeadlineClass, PolicySpec, register

DEFAULT_ARTIFACT = "artifacts/lcf_llama31_8b.npz"
SOURCE = "arXiv 2604.24542; github.com/NayMyatMin/LCF-LLM @ 8f5f486 (MIT)"


# --------------------------------------------------------------------------- #
# Scoring math (pure numpy; verbatim port of hallucination_probe.py:225-269)  #
# --------------------------------------------------------------------------- #

def delta_features(feats: np.ndarray) -> np.ndarray:
    """Inter-layer deltas (Eq. 1): feats [..., L, d] last-prompt-token hidden
    rows in ascending layer order -> [..., L-1, d]."""
    f = np.asarray(feats, dtype=np.float64)
    return f[..., 1:, :] - f[..., :-1, :]


def layer_scores(deltas: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Per-layer diagonal Mahalanobis (Eq. 2): [..., L, d] -> [..., L]."""
    d = (np.asarray(deltas, dtype=np.float64) - mu) / sigma
    return np.linalg.norm(d, axis=-1)


def zscores(s: np.ndarray, s_mean: np.ndarray, s_std: np.ndarray) -> np.ndarray:
    """Cross-example per-layer z-scoring (§3.3): [..., L] -> [..., L]."""
    return (np.asarray(s, dtype=np.float64) - s_mean) / s_std


def lw_distance(z: np.ndarray, z_mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Aggregate score (Eq. 3): D = sqrt((z - zbar)^T P (z - zbar))."""
    d = np.asarray(z, dtype=np.float64) - z_mean
    return np.sqrt(np.einsum("...i,ij,...j->...", d, precision, d))


def fit_calibration(cal_deltas: np.ndarray, target_fpr: float = 0.10) -> dict:
    """Fit the full LCF calibration from clean-prompt deltas [n, L, d].

    Per-dim mean/std with 1e-8 std floor; z-scores; Ledoit-Wolf on the [n, L]
    z matrix (deployed scorer = full fit); LOO threshold: refit LW on the
    n-1 remaining rows, re-score the held-out row, tau = the (1 - target_fpr)
    percentile of LOO scores, floored at 1.0 (paper §3.3 / multi_lw_loo.py).
    """
    from sklearn.covariance import LedoitWolf
    X = np.asarray(cal_deltas, dtype=np.float64)
    n = X.shape[0]
    mu = X.mean(axis=0)                                       # [L, d]
    sigma = np.maximum(X.std(axis=0), 1e-8)                   # [L, d]
    s = layer_scores(X, mu, sigma)                            # [n, L]
    s_mean = s.mean(axis=0)
    s_std = np.maximum(s.std(axis=0), 1e-8)
    z = zscores(s, s_mean, s_std)                             # [n, L]
    lw = LedoitWolf().fit(z)
    loo = np.empty(n)
    for i in range(n):
        lw_i = LedoitWolf().fit(np.delete(z, i, axis=0))
        d_i = z[i] - lw_i.location_
        loo[i] = np.sqrt(d_i @ lw_i.precision_ @ d_i)
    tau = max(1.0, float(np.percentile(loo, 100.0 * (1.0 - target_fpr))))
    return {"mu": mu, "sigma": sigma, "s_mean": s_mean, "s_std": s_std,
            "z_mean": lw.location_, "precision": lw.precision_,
            "tau": tau, "loo_scores": loo, "target_fpr": float(target_fpr)}


# --------------------------------------------------------------------------- #
# Probe                                                                       #
# --------------------------------------------------------------------------- #

class LCFProbe(PreparedProbe):
    """One score D per request from the last prompt token at prefill.

    Subscribes to every layer in `layers` (ascending resid_pre indices); each
    layer's prefill slice contributes its last row; when all layers have
    arrived, D is emitted (before any decode row is needed — LCF's "decision
    before any tokens are emitted"). finalize() is the fallback emitter for
    out-of-order delivery; a request whose prefill never covered all layers
    yields no score. The abstain decision is `score > self.tau` (LOO @ 10%
    target FPR); the raw D is what gets emitted/ranked.
    """

    streaming = False
    finalizes_on_input = True
    pooling = "prompt_final"   # readout convention; declared Steps("prompt_final") on the runtime

    def __init__(self, act_name: str, layers, mu, sigma, s_mean, s_std,
                 z_mean, precision, tau: float, name: Optional[str] = None):
        self.name = name or "lcf"
        self.act_name = act_name
        self.layers = sorted(int(x) for x in layers)
        self.layer_no = -1                     # multi-layer; matches() overridden
        self._lset = set(self.layers)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.sigma = np.asarray(sigma, dtype=np.float64)
        self.s_mean = np.asarray(s_mean, dtype=np.float64)
        self.s_std = np.asarray(s_std, dtype=np.float64)
        self.z_mean = np.asarray(z_mean, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)
        self.tau = float(tau)
        if self.mu.shape[0] != len(self.layers) - 1:
            raise ValueError(
                f"lcf: calibration has {self.mu.shape[0]} deltas but capture "
                f"declares {len(self.layers)} layers ({len(self.layers) - 1} deltas)")

    def matches(self, act_name: str, layer_no: int) -> bool:
        return act_name == self.act_name and layer_no in self._lset

    # ---- offline entry points (the validated path today) -------------------
    def score_deltas(self, deltas: np.ndarray):
        """[..., L-1, d] inter-layer deltas -> D (scalar or [...])."""
        z = zscores(layer_scores(deltas, self.mu, self.sigma),
                    self.s_mean, self.s_std)
        D = lw_distance(z, self.z_mean, self.precision)
        return float(D) if D.ndim == 0 else D

    def score_hidden(self, feats: np.ndarray):
        """[..., L, d] last-prompt-token rows (self.layers order) -> D."""
        return self.score_deltas(delta_features(feats))

    # ---- online path (delivery at all layers unverified; see module doc) ---
    def prepare_input(self, s: Slice, state: dict) -> Optional[torch.Tensor]:
        if state.get("_lcf_input_prepared") or s.tensor.numel() == 0:
            return None
        if s.prompt_length is None:
            if s.start_token != 0:
                return None  # legacy producers must supply the full prefill
            row = s.tensor[-1]
        else:
            position = s.prompt_length - 1
            if not s.start_token <= position < s.end_token:
                return None
            row = s.tensor[position - s.start_token]
        rows = state.setdefault("rows", {})
        # COPY-OUT: retained past on_slice -> clone the one row (the batch-
        # submit path aliases the p2p pool buffer; .float() alone is a view).
        rows[s.layer_no] = row.float().clone()
        return self.finalize_input(s.req_id, state)

    def finalize_input(self, req_id: str, state: dict) -> Optional[torch.Tensor]:
        if state.get("_lcf_input_prepared") or "score" in state:
            return None                      # terminal input already handed off
        rows = state.get("rows")
        if not rows or any(layer not in rows for layer in self.layers):
            return None                      # partial prefill capture: no score
        tensor = torch.stack([rows[layer] for layer in self.layers])
        state["_lcf_input_prepared"] = True
        del state["rows"]                     # ready tensor owns the complete input
        return tensor

    def score_input(self, tensor: torch.Tensor) -> float:
        feats = tensor.numpy().astype(np.float64)
        return self.score_deltas(delta_features(feats))

    def _score_rows(self, rows: dict) -> float:
        feats = np.stack([rows[L].numpy() for L in self.layers]).astype(np.float64)
        return self.score_deltas(delta_features(feats))


# --------------------------------------------------------------------------- #
# Loader + registry spec                                                      #
# --------------------------------------------------------------------------- #

def load_lcf_probe(path: Optional[str] = None, name: Optional[str] = None) -> LCFProbe:
    """Load a calibrated LCF probe artifact."""
    path = path or DEFAULT_ARTIFACT
    d = np.load(path, allow_pickle=False)
    return LCFProbe(
        act_name=str(d["act_name"]) if "act_name" in d else "blocks.hook_resid_pre",
        layers=np.asarray(d["layers"]).tolist(),
        mu=d["mu"], sigma=d["sigma"], s_mean=d["s_mean"], s_std=d["s_std"],
        z_mean=d["z_mean"], precision=d["precision"], tau=float(d["tau"]),
        name=name or "lcf")


def describe(path: Optional[str] = None) -> dict:
    d = np.load(path or DEFAULT_ARTIFACT, allow_pickle=False)
    return {k: (d[k].tolist() if d[k].ndim else d[k].item())
            for k in d.files
            if k not in ("mu", "sigma", "precision", "loo_scores", "cal_z")}


register(PolicySpec(
    quality_eligible=True,
    name="lcf",
    load=load_lcf_probe,
    default_artifact=DEFAULT_ARTIFACT,
    capture={"act_name": "blocks.hook_resid_pre",
             "layers": list(range(1, 33)),   # hs[1..32]; hs[0] uncaptured -> 31/32 deltas
             "steps": "final",               # one verdict/request; needs the PREFILL rows
             "needs": "resid",
             # Readout convention: last prompt row, double-BOS (chat-template text re-tokenized
             # with default specials; matches the vLLM renderer). A per_token
             # eval expectation correctly REFUSES this spec — prompt rows are
             # not in the response stream. That refusal is intended.
             "position": "prompt_final", "bos": "double"},
    kind="verdict",
    backends=("python",),
    cost_tier="cheap",
    # Emits when all prompt-final inputs arrive. Keep the declared boundary
    # class; asynchronous delivery does not promise a score before token one.
    deadline_class=DeadlineClass.REQUEST_BOUNDARY,
    description="LCF prefill anomaly z-aggregate (zero-training prompt-time "
                "baseline; near-chance on hallucination per its own App. H)",
))
