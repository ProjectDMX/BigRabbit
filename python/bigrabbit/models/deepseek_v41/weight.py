"""Weight loading for DeepSeek-V4.1-Flash.

- :func:`iter_weights`: the GPU-resident text tensors under their checkpoint names. The
  routed experts (offload cache), the Engram tables (pinned host banks), the DSpark draft
  (``mtp.*``), the vision tower and the image routing bias (``gate.bias_vl``) are not read.
  ``wo_a`` is dequantized to bf16, as the reference converter does for its grouped einsum.
- :func:`setup_offload_expert_banks`: the routed FP4 experts as ``ds_fp4`` banks
  (:mod:`bigrabbit.models.ds_fp4_banks`).
- :func:`load_engram_tables`: each Engram layer's hash table, FP8 rows plus per-32 UE8M0
  scales, read with O_DIRECT straight into pinned host banks.
- :func:`engram_disk_tables`: the same tables left in the checkpoint (``--host-table-backend
  disk``): where their values sit, and their scales read into host memory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch

from bigrabbit.kernel.triton.fp8_block_linear import dequant_block_fp8
from bigrabbit.models.ds_fp4_banks import expert_tensor_filter, setup_offload_expert_banks
from bigrabbit.models.loader import drop_page_cache, safetensors_header
from bigrabbit.moe.host_banks import HostBank, read_range_into
from bigrabbit.runtime.shards import ShardReader
from bigrabbit.utils import cached_load_hf_config, download_hf_weight
from bigrabbit.utils.progress import byte_bar

from .config import DeepseekV41Args, load_args

_FP8_BLOCK = 32


def _fp8(prefix: str) -> list[str]:
    return [f"{prefix}.weight", f"{prefix}.scale"]


def resident_tensor_names(args: DeepseekV41Args) -> list[str]:
    """Checkpoint names of every text tensor the GPU keeps, by layer role."""
    names = ["embed.weight", "norm.weight", "head.weight"]
    for layer in range(args.n_layers):
        p = f"layers.{layer}"
        a = f"{p}.attn"
        names += [f"{p}.attn_norm.weight", f"{p}.ffn_norm.weight"]
        names += [f"{p}.{n}" for n in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale")]
        names += [f"{a}.attn_sink", f"{a}.q_norm.weight", f"{a}.kv_norm.weight"]
        for proj in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            names += _fp8(f"{a}.{proj}")
        if layer in args.kv_source_layers:
            c = f"{a}.compressor"
            names += [f"{c}.wkv.weight", f"{c}.norm.weight"]
            if args.compress_ratios[layer] > 1:
                names.append(f"{c}.wgate.weight")
            names += [f"{a}.indexer.wk.weight", f"{a}.indexer.k_norm.weight"]
        if layer in args.index_source_layers:
            names += _fp8(f"{a}.indexer.wq_b") + [f"{a}.indexer.weights_proj.weight"]
        if layer in args.engram_layer_ids:
            e = f"{p}.engram"
            names += _fp8(f"{e}.wkv") + [f"{e}.q_weight", f"{e}.k_weight"]
        names += [f"{p}.ffn.gate.weight", f"{p}.ffn.gate.bias"]
        for proj in ("w1", "w2", "w3"):
            names += _fp8(f"{p}.ffn.shared_experts.{proj}")
    return names


def _weight_map(model_path: str) -> tuple[str, dict]:
    folder = download_hf_weight(model_path)
    with open(os.path.join(folder, "model.safetensors.index.json")) as f:
        return folder, json.load(f)["weight_map"]


def _require(model_path: str, weight_map: dict, names: list[str]) -> None:
    missing = [name for name in names if name not in weight_map]
    if missing:
        raise ValueError(f"{model_path}: {len(missing)} required tensors are missing, e.g. {missing[:3]}")


def iter_weights(model_path: str, device, *, include_moe_experts: bool = True,
                 include_non_moe: bool = True):
    """``(name, tensor)`` of every resident text tensor, in checkpoint dtype except ``wo_a``."""
    if include_moe_experts:
        raise ValueError(
            "DeepSeek-V4.1 routed experts are served from the offload cache; "
            "run with --moe-backend offload"
        )
    if not include_non_moe:
        return
    names = resident_tensor_names(load_args(cached_load_hf_config(model_path)))
    _require(model_path, _weight_map(model_path)[1], names)
    reader = ShardReader(model_path, device)
    try:
        for name in names:
            if name.endswith(".wo_a.scale"):
                continue  # folded into its bf16 weight below
            tensor = reader.get_tensor(name)
            if name.endswith(".wo_a.weight"):
                scale = reader.get_tensor(name[: -len("weight")] + "scale")
                tensor = dequant_block_fp8(tensor, scale, _FP8_BLOCK)
            yield name, tensor
    finally:
        reader.close()
        for file in reader.files():
            drop_page_cache(file)


@dataclass
class EngramTable:
    """One Engram layer's hash table in pinned host memory: FP8 rows and one UE8M0 scale per
    32 values of a row (there is no tensor-wide scale)."""

    weight: HostBank  # [rows, head_dim] float8_e4m3fn
    scale: HostBank  # [rows, head_dim // 32] float8_e8m0fnu


@dataclass
class EngramDiskTable:
    """One Engram layer's table left in its checkpoint shard: the FP8 values as one extent of
    ``num_rows`` rows of ``head_dim`` bytes at ``offset`` of ``path``, and the scales read into
    host memory (each lookup gathers its rows' scales from there)."""

    path: str
    offset: int
    num_rows: int
    head_dim: int
    scale: HostBank  # [rows, head_dim // 32] float8_e8m0fnu, not pinned


def _engram_extents(model_path: str, args: DeepseekV41Args) -> list[tuple]:
    """``(shape, dtype, path, file offset, bytes)`` of each table's values then scales, in
    ``args.engram_layer_ids`` order, checked against the config before any payload is read."""
    folder, weight_map = _weight_map(model_path)
    plan = []
    for layer, rows in zip(args.engram_layer_ids, args.engram_num_embeddings):
        for kind, cols, dtype, st_dtype in (
            ("weight", args.engram_head_dim, torch.float8_e4m3fn, "F8_E4M3"),
            ("scale", args.engram_head_dim // 32, torch.float8_e8m0fnu, "F8_E8M0"),
        ):
            name = f"layers.{layer}.engram.embed.{kind}"
            _require(model_path, weight_map, [name])
            path = os.path.join(folder, weight_map[name])
            header, base = safetensors_header(path)
            meta = header[name]
            if meta["dtype"] != st_dtype or meta["shape"] != [rows, cols]:
                raise ValueError(
                    f"{name} is {meta['dtype']} {meta['shape']}, expected {st_dtype} {[rows, cols]}"
                )
            begin, end = meta["data_offsets"]
            plan.append(((rows, cols), dtype, path, base + begin, end - begin))
    return plan


def _read_banks(plan: list[tuple], label: str, *, pin: bool, workers: int,
                chunk: int) -> list[HostBank]:
    bar = byte_bar(sum(nbytes for *_, nbytes in plan), label)
    banks = []
    try:
        for shape, dtype, path, offset, nbytes in plan:
            bank = HostBank(shape, dtype)
            read_range_into(bank.memoryview(), path, file_offset=offset, nbytes=nbytes,
                            workers=workers, chunk=chunk)
            if pin and torch.cuda.is_available():
                bank.pin()
            banks.append(bank)
            bar.update(nbytes)
    finally:
        bar.close()
    return banks


def load_engram_tables(model_path: str, args: DeepseekV41Args, *, workers: int = 8,
                       chunk: int = 8 << 20) -> list[EngramTable]:
    """The tables in ``args.engram_layer_ids`` order, pinned."""
    banks = _read_banks(_engram_extents(model_path, args), "Loading Engram tables", pin=True,
                        workers=workers, chunk=chunk)
    return [EngramTable(banks[i], banks[i + 1]) for i in range(0, len(banks), 2)]


def engram_disk_tables(model_path: str, args: DeepseekV41Args, *, workers: int = 8,
                       chunk: int = 8 << 20) -> list[EngramDiskTable]:
    """The tables in ``args.engram_layer_ids`` order with only their scales read."""
    plan = _engram_extents(model_path, args)
    values, scales = plan[0::2], plan[1::2]
    banks = _read_banks(scales, "Loading Engram scales", pin=False, workers=workers, chunk=chunk)
    return [EngramDiskTable(path, offset, shape[0], shape[1], bank)
            for (shape, _, path, offset, _), bank in zip(values, banks)]


__all__ = [
    "EngramDiskTable",
    "EngramTable",
    "engram_disk_tables",
    "expert_tensor_filter",
    "iter_weights",
    "load_engram_tables",
    "resident_tensor_names",
    "setup_offload_expert_banks",
]
