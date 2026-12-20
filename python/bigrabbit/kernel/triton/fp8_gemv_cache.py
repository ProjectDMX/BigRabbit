"""Disk persistence for measured FP8 decode kernel choices; no CUDA imports."""

from __future__ import annotations

import json
import os
from pathlib import Path


def _path() -> Path:
    return (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "bigrabbit" / "fp8-gemv" / "choices.json")


def _read() -> list[dict]:
    try:
        entries = json.loads(_path().read_text())
        return entries if isinstance(entries, list) else []
    except (OSError, ValueError):
        return []


def load_gemv_cache(identity: dict) -> list[dict]:
    """Return measured choices for exactly this identity, or [] on a cache miss."""
    return next((entry["selected"] for entry in _read()
                 if isinstance(entry, dict) and entry.get("identity") == identity
                 and isinstance(entry.get("selected"), list)), [])


def save_gemv_cache(identity: dict, selected: list[dict]) -> bool:
    """Merge measured rows, replacing a row's choice and all its stride timings.

    Shapes are identified by (n, k, act, dtype); omitted dtype means torch.bfloat16.
    Omitted prefill_paths adds no prefill choices. Other rows, shapes and identities survive;
    an unavailable cache never prevents serving.
    """
    entries = _read()
    entry = next((e for e in entries if isinstance(e, dict) and e.get("identity") == identity), None)
    if entry is None:
        entry = {"identity": identity, "selected": []}
        entries.append(entry)
    shapes = {(row["n"], row["k"], row["act"], row.get("dtype", "torch.bfloat16")): row
              for row in entry["selected"]}
    for row in selected:
        key = row["n"], row["k"], row["act"], row.get("dtype", "torch.bfloat16")
        prior = shapes.get(key, {"paths": {}, "calls": []})
        shapes[key] = {
            **row, "paths": {**prior["paths"], **row["paths"]},
            "calls": [call for call in prior["calls"] if str(call["m"]) not in row["paths"]]
                     + row["calls"],
        }
        if "prefill_paths" in prior or "prefill_paths" in row:
            shapes[key]["prefill_paths"] = {
                **{m: path for m, path in prior.get("prefill_paths", {}).items() if m not in row["paths"]},
                **row.get("prefill_paths", {})}
    entry["selected"] = list(shapes.values())
    path = _path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(entries))
        temporary.replace(path)
    except OSError:
        return False
    return True
