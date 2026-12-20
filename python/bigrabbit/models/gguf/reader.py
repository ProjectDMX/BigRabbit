"""GGUF file access over gguf-py's ``GGUFReader``: metadata as a plain dict keyed by field name
(``general.architecture``, ``qwen4exp.block_count`` ...) and every tensor of every split indexed
as a ``GgufTensorInfo`` (ggml dims, ggml type, and where its packed bytes sit)."""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


def is_gguf_path(model_path: str) -> bool:
    return isinstance(model_path, str) and model_path.endswith(".gguf") and os.path.isfile(model_path)


@functools.cache
def _reader(path: str):
    from bigrabbit.third_party import gguf

    return gguf.GGUFReader(path)


@functools.cache
def load_gguf_metadata(model_path: str) -> dict[str, Any]:
    """All KV metadata as ``{field_name: python_value}`` (arrays -> lists)."""
    return {name: field.contents() for name, field in _reader(model_path).fields.items()}


_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


@functools.cache
def gguf_split_paths(model_path: str) -> tuple[str, ...]:
    """Every file of a split GGUF (``name-00001-of-0000N.gguf``) in order; a single file is its own list."""
    count = int(load_gguf_metadata(model_path).get("split.count") or 1)
    if count == 1:
        return (model_path,)
    match = _SPLIT_RE.search(model_path)
    if match is None or int(match.group(1)) != 1:
        raise ValueError(f"{model_path} is one of {count} GGUF splits; pass the first, named like "
                         f"name-00001-of-{count:05d}.gguf")
    stem = model_path[: match.start()]
    paths = tuple(f"{stem}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1))
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"GGUF split files missing: {missing}")
    return paths


@dataclass(frozen=True)
class GgufTensorInfo:
    """Where one tensor's packed bytes sit: ``ne`` is in ggml order (fastest dim first)."""

    name: str
    path: str
    offset: int
    nbytes: int
    ggml_type: int
    ne: tuple[int, ...]

    def data(self) -> np.ndarray:
        """Zero-copy uint8 view of the bytes (memory-mapped)."""
        return _reader(self.path).data[self.offset: self.offset + self.nbytes]


@functools.cache
def gguf_tensor_index(model_path: str) -> dict[str, GgufTensorInfo]:
    """Every tensor of every split, by name."""
    index: dict[str, GgufTensorInfo] = {}
    for path in gguf_split_paths(model_path):
        for t in _reader(path).tensors:
            index[t.name] = GgufTensorInfo(t.name, path, int(t.data_offset), int(t.n_bytes),
                                           int(t.tensor_type), tuple(int(x) for x in t.shape))
    return index


def gguf_architecture(model_path: str) -> str:
    gguf_split_paths(model_path)  # a later split carries no architecture: ask for the first
    arch = load_gguf_metadata(model_path).get("general.architecture")
    if arch is None:
        raise ValueError(f"GGUF file {model_path} has no general.architecture")
    return str(arch)
