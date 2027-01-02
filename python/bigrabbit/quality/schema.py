"""Versioned schema for quality-gate reference files.

A reference file pins one golden prompt set to one captured build: prompt
texts, the golden continuations as token IDs, and per position the reference
top-1 token, the support candidate IDs (reference top-k plus the continuation
token) and the reference logprob of each. Older or newer files stay
recognizable through ``schema_version``; this tool reads version 1 only and
rejects anything else with an explicit message.
"""
from __future__ import annotations

import json
import math
import pathlib

__all__ = [
    "REFERENCE_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "DEFAULT_TOPK",
    "MAX_SUPPORT",
    "DEFAULT_THRESHOLDS",
    "ReferenceError",
    "validate_reference",
    "load_reference",
    "save_reference",
    "reference_skeleton",
]

REFERENCE_SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)
#: Candidate IDs kept per position in a reference (plus the continuation token).
DEFAULT_TOPK = 32
#: /v1/score accepts at most 256 candidate IDs per prompt.
MAX_SUPPORT = 256
#: Starting thresholds. Calibrate on the first real captures (see docs/quality.md).
DEFAULT_THRESHOLDS = {"min_top1_agreement": 0.95, "max_mean_kl": 0.10}

_LOGPROB_EPS = 1e-6


class ReferenceError(ValueError):
    """Raised when a reference file is missing, malformed or unreadable."""


def _is_logprob(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and (math.isinf(value) or (not math.isnan(value) and value <= _LOGPROB_EPS)))


def validate_reference(data) -> list[str]:
    """Return a list of human-readable errors; empty means the file is valid."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["reference must be a JSON object"]

    version = data.get("schema_version")
    if version is None:
        errors.append("missing schema_version: unrecognized reference file")
    elif not isinstance(version, int) or isinstance(version, bool):
        errors.append(f"schema_version must be an integer, got {version!r}")
    elif version not in SUPPORTED_SCHEMA_VERSIONS:
        errors.append(f"unsupported schema version {version}: this tool reads "
                      f"versions {list(SUPPORTED_SCHEMA_VERSIONS)}; re-capture the reference")

    for key in ("golden_set", "captured_utc"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            errors.append(f"missing or empty '{key}'")

    capture = data.get("capture")
    if not isinstance(capture, dict):
        errors.append("missing 'capture' metadata object")
    else:
        for key in ("build_sha", "model", "precision", "hardware", "backend"):
            if not isinstance(capture.get(key), str) or not capture[key].strip():
                errors.append(f"capture.{key}: missing or empty (name the build, checkpoint, "
                              "precision and hardware per CONTRIBUTING.md)")
        if not isinstance(capture.get("topk"), int) or not 1 <= capture["topk"] <= MAX_SUPPORT:
            errors.append(f"capture.topk must be an integer in [1, {MAX_SUPPORT}]")

    thresholds = data.get("thresholds")
    if not isinstance(thresholds, dict):
        errors.append("missing 'thresholds' object")
    else:
        lo = thresholds.get("min_top1_agreement")
        if not isinstance(lo, (int, float)) or isinstance(lo, bool) or not 0.0 < lo <= 1.0:
            errors.append("thresholds.min_top1_agreement must be a number in (0, 1]")
        hi = thresholds.get("max_mean_kl")
        if not isinstance(hi, (int, float)) or isinstance(hi, bool) or hi < 0:
            errors.append("thresholds.max_mean_kl must be a number >= 0")

    prompts = data.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        errors.append("prompts must be a non-empty list")
        return errors

    seen_ids = set()
    for pi, prompt in enumerate(prompts):
        where = f"prompts[{pi}]"
        if not isinstance(prompt, dict):
            errors.append(f"{where}: must be an object")
            continue
        for key in ("id", "category", "prompt", "continuation_text"):
            if not isinstance(prompt.get(key), str) or not prompt[key].strip():
                errors.append(f"{where}.{key}: missing or empty")
        pid = prompt.get("id")
        if isinstance(pid, str):
            if pid in seen_ids:
                errors.append(f"{where}: duplicate prompt id {pid!r}")
            seen_ids.add(pid)
        positions = prompt.get("positions")
        if not isinstance(positions, list) or not positions:
            errors.append(f"{where}.positions must be a non-empty list")
            continue
        for zi, pos in enumerate(positions):
            pw = f"{where}.positions[{zi}]"
            if not isinstance(pos, dict):
                errors.append(f"{pw}: must be an object")
                continue
            if pos.get("index") != zi:
                errors.append(f"{pw}.index must equal its position number {zi}")
            tid = pos.get("target_token_id")
            if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0:
                errors.append(f"{pw}.target_token_id must be a non-negative integer")
            if not _is_logprob(pos.get("target_logprob")):
                errors.append(f"{pw}.target_logprob must be a log probability (<= 0 or -inf)")
            t1 = pos.get("ref_top1_token_id")
            if not isinstance(t1, int) or isinstance(t1, bool) or t1 < 0:
                errors.append(f"{pw}.ref_top1_token_id must be a non-negative integer")
            support = pos.get("support_token_ids")
            values = pos.get("ref_support_logprobs")
            if not isinstance(support, list) or not 1 <= len(support) <= MAX_SUPPORT:
                errors.append(f"{pw}.support_token_ids must list 1-{MAX_SUPPORT} IDs")
                continue
            if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in support):
                errors.append(f"{pw}.support_token_ids must be non-negative integers")
            if len(support) != len(set(support)):
                errors.append(f"{pw}.support_token_ids must be unique")
            if t1 not in support:
                errors.append(f"{pw}: ref_top1_token_id must be inside support_token_ids")
            if isinstance(tid, int) and not isinstance(tid, bool) and tid not in support:
                errors.append(f"{pw}: target_token_id must be inside support_token_ids "
                              "(capture adds the continuation token to the support)")
            if not isinstance(values, list) or len(values) != len(support):
                errors.append(f"{pw}.ref_support_logprobs must parallel support_token_ids")
                continue
            if any(not _is_logprob(v) for v in values):
                errors.append(f"{pw}.ref_support_logprobs entries must be log probabilities")

    return errors


def load_reference(path) -> dict:
    path = pathlib.Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReferenceError(f"cannot read reference {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReferenceError(f"reference {path} is not valid JSON: {exc}") from exc
    errors = validate_reference(data)
    if errors:
        listed = "\n".join(f"  - {e}" for e in errors)
        raise ReferenceError(f"reference {path} failed validation:\n{listed}")
    return data


def save_reference(data: dict, path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def reference_skeleton(golden_set: str, capture: dict, thresholds: dict | None = None) -> dict:
    """An empty-but-valid-shaped reference for capture to fill in."""
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "golden_set": golden_set,
        "captured_utc": "",
        "capture": dict(capture),
        "thresholds": dict(thresholds or DEFAULT_THRESHOLDS),
        "prompts": [],
    }