"""Quantitative quality gate: teacher-forced top-1 agreement and KL.

The metric core (``metrics``) and the reference schema (``schema``) are pure
standard library. ``capture`` and ``compare`` add the engine/HTTP paths and
import torch lazily, so importing this package never requires a GPU.
"""
from .metrics import (argmax_first, evaluate_gate, kl_divergence, logsumexp,
                      position_result, renormalized_logprobs, summarize_positions,
                      top1_agreement)
from .schema import (DEFAULT_THRESHOLDS, DEFAULT_TOPK, REFERENCE_SCHEMA_VERSION,
                     SUPPORTED_SCHEMA_VERSIONS, ReferenceError, load_reference,
                     save_reference, validate_reference)

__all__ = [
    "argmax_first",
    "evaluate_gate",
    "kl_divergence",
    "logsumexp",
    "position_result",
    "renormalized_logprobs",
    "summarize_positions",
    "top1_agreement",
    "DEFAULT_THRESHOLDS",
    "DEFAULT_TOPK",
    "REFERENCE_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "ReferenceError",
    "load_reference",
    "save_reference",
    "validate_reference",
]