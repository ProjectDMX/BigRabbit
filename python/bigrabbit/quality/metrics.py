"""Quantitative quality-gate metrics for teacher-forced logprob comparisons.

Pure standard-library functions: no torch, no numpy, no engine imports. The
inputs are natural-log probabilities (or arbitrary score vectors that are
renormalized here) over token vocabularies. Keeping the metric core dependency
free lets the mirror test assert exact analytic values with any Python 3.
"""
from __future__ import annotations

import math

__all__ = [
    "logsumexp",
    "renormalized_logprobs",
    "kl_divergence",
    "argmax_first",
    "top1_agreement",
    "evaluate_gate",
    "position_result",
    "summarize_positions",
]


def logsumexp(values: list[float]) -> float:
    """Numerically stable log(sum(exp(values)))."""
    if not values:
        raise ValueError("logsumexp needs at least one value")
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(sum(math.exp(v - top) for v in values))


def renormalized_logprobs(values: list[float]) -> list[float]:
    """Return log-softmax of ``values`` (a distribution over the given subset)."""
    if not values:
        raise ValueError("renormalized_logprobs needs at least one value")
    if any(math.isnan(v) for v in values):
        raise ValueError("logprobs must not be NaN")
    norm = logsumexp(values)
    return [v - norm for v in values]


def kl_divergence(ref_logprobs: list[float], run_logprobs: list[float]) -> float:
    """KL(REF || RUN) over one position, given parallel score vectors.

    Both vectors are renormalized over the entries they share, so the same
    function computes the full-vocabulary KL and the support-restricted KL of
    the reference schema (the support being the list of candidate IDs).
    Terms with zero reference mass are skipped. If the reference assigns
    positive mass to a token the run assigns zero probability to, the KL is
    infinite. The result is in nats.
    """
    if len(ref_logprobs) != len(run_logprobs):
        raise ValueError("ref and run logprob vectors must have the same length")
    if not ref_logprobs:
        raise ValueError("KL needs at least one entry")
    ref = renormalized_logprobs(ref_logprobs)
    run = renormalized_logprobs(run_logprobs)
    total = 0.0
    for ref_lp, run_lp in zip(ref, run, strict=True):
        mass = math.exp(ref_lp)
        if mass == 0.0:
            continue
        if run_lp == -math.inf:
            return math.inf
        total += mass * (ref_lp - run_lp)
    return total


def argmax_first(values: list[float]) -> int:
    """Index of the maximum; ties resolve to the lowest index. Empty raises."""
    if not values:
        raise ValueError("argmax needs at least one value")
    best = 0
    top = values[0]
    for i, value in enumerate(values[1:], start=1):
        if value > top:
            top = value
            best = i
    return best


def top1_agreement(matches: list[bool]) -> float:
    """Fraction of positions whose top-1 token matched. An empty set raises:
    agreement is undefined without positions, and a gate must not silently
    pass on an empty comparison."""
    if not matches:
        raise ValueError("top-1 agreement is undefined for an empty position set")
    return sum(matches) / len(matches)


def evaluate_gate(agreement: float, mean_kl: float, min_top1_agreement: float,
                  max_mean_kl: float) -> tuple[bool, list[str]]:
    """Pass when agreement >= min and mean KL <= max; boundaries pass."""
    reasons = []
    if not agreement >= min_top1_agreement:
        reasons.append(f"top-1 agreement {agreement:.4f} < {min_top1_agreement:.4f}")
    if not mean_kl <= max_mean_kl:
        reasons.append(f"mean KL {mean_kl:.6f} > {max_mean_kl:.6f}")
    return (not reasons), reasons


def position_result(ref_position: dict, run_top1_token_id: int,
                    run_support_logprobs: list[float]) -> dict:
    """Metrics for one teacher-forced position.

    ``ref_position`` is a reference-schema position entry. ``run_support_logprobs``
    holds the run's natural-log scores for ``ref_position["support_token_ids"]``
    in the same order. ``run_top1_token_id`` is the run's top-1 token: a
    full-vocabulary argmax (engine backend) or the best ID inside the support
    (score backend, support-restricted -- the caller documents which). The
    returned dict carries ``top1_match``, ``kl`` (renormalized over the
    support) and the run's logprob of the golden continuation token (capture
    guarantees the target is on the support).
    """
    support = ref_position["support_token_ids"]
    if len(support) != len(run_support_logprobs):
        raise ValueError("support IDs and run logprobs must be parallel")
    kl = kl_divergence(ref_position["ref_support_logprobs"], run_support_logprobs)
    match = run_top1_token_id == ref_position["ref_top1_token_id"]
    result = {"index": ref_position["index"], "kl": kl, "top1_match": bool(match)}
    target = ref_position["target_token_id"]
    if target in support:
        result["target_logprob"] = run_support_logprobs[support.index(target)]
        result["target_logprob_delta"] = (result["target_logprob"]
                                          - ref_position["target_logprob"])
    return result


def summarize_positions(results: list[dict]) -> dict:
    """Aggregate per-position results into the gate inputs. Empty raises."""
    if not results:
        raise ValueError("cannot summarize an empty position set")
    agreement = top1_agreement([bool(r["top1_match"]) for r in results])
    kls = [r["kl"] for r in results]
    # One infinite position KL means the run dropped a token the reference
    # weights positively; the aggregate must stay infinite so the gate fails.
    mean_kl = math.inf if any(math.isinf(k) for k in kls) else sum(kls) / len(kls)
    deltas = [r["target_logprob_delta"] for r in results if "target_logprob_delta" in r]
    summary = {
        "positions": len(results),
        "top1_agreement": agreement,
        "mean_kl": mean_kl,
        "max_kl": max(kls),
    }
    if deltas:
        summary["mean_target_logprob_delta"] = sum(deltas) / len(deltas)
    return summary