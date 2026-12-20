"""Tensor layout of llama.cpp vision projectors with a temporal Conv3d split in two."""

import re

import torch

from .reader import gguf_tensor_index
from .tensors import dequantized

PATCH_WEIGHTS = ("v.patch_embd.weight", "v.patch_embd.weight.1")


def patch_projector_weights(path, top, blocks):
    index = gguf_tensor_index(path)
    slices = [dequantized(index[k]) for k in PATCH_WEIGHTS if k in index]
    yield "visual.patch_embed.proj.weight", torch.stack(slices, dim=2)
    for key, entry in index.items():
        if key in PATCH_WEIGHTS:
            continue
        if key in top:
            name = top[key]
        else:
            m = re.fullmatch(r"v\.blk\.(\d+)\.(\w+)\.(weight|bias)", key)
            if not m or m[2] not in blocks:
                raise ValueError(f"unexpected projector tensor {key} in {path}")
            name = f"blocks.{m[1]}.{blocks[m[2]]}.{m[3]}"
        yield f"visual.{name}", dequantized(entry)
