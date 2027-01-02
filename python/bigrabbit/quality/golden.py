"""Load and validate the committed golden prompt set.

The golden set is small, synthetic and tokenizer-agnostic: plain prompt texts
with the continuation texts the reference build is expected to continue into.
Token IDs enter only at capture time, through the checkpoint's own tokenizer.
"""
from __future__ import annotations

import json
import pathlib

__all__ = ["GoldenError", "load_golden"]


class GoldenError(ValueError):
    """Raised when the golden prompt set is missing or malformed."""


def load_golden(path) -> dict:
    path = pathlib.Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GoldenError(f"cannot read golden set {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise GoldenError(f"golden set {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise GoldenError("golden set must be a JSON object")
    if not isinstance(data.get("golden_set"), str) or not data["golden_set"].strip():
        raise GoldenError("golden set needs a non-empty 'golden_set' name")
    prompts = data.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise GoldenError("golden set needs a non-empty 'prompts' list")
    seen = set()
    for i, entry in enumerate(prompts):
        where = f"prompts[{i}]"
        if not isinstance(entry, dict):
            raise GoldenError(f"{where}: must be an object")
        for key in ("id", "category", "prompt", "continuation"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise GoldenError(f"{where}.{key}: missing or empty")
        if entry["id"] in seen:
            raise GoldenError(f"{where}: duplicate id {entry['id']!r}")
        seen.add(entry["id"])
    return data