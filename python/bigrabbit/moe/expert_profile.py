"""The experts a served model's decode routes to most: saved whenever the server goes idle after
serving, and copied into fresh expert slots (at start, and when runtime memory is lent to the
cache) before any request misses on them. The LRU still decides what stays; this only skips the
warm-up."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def profile_path(config, rank: int) -> Path:
    """``$XDG_CACHE_HOME/bigrabbit/expert-profile/<served model>-tp<size>r<rank>.json``."""
    name = getattr(config, "served_model_name", None) or Path(config.model_path).name
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    file = f"{re.sub(r'[^A-Za-z0-9._-]', '_', name)}-tp{config.tp_info.size}r{rank}.json"
    return cache / "bigrabbit" / "expert-profile" / file


def load(path: Path, num_ids: int) -> list[int]:
    """Flat expert ids (layer * num_experts + expert), hottest first; empty without a profile
    for this geometry."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    return data["experts"] if data.get("ids") == num_ids else []


def save(path: Path, experts: list[int], num_ids: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ids": num_ids, "experts": experts}))
    tmp.replace(path)
