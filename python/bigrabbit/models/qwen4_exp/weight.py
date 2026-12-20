"""Hugging Face text weights for Qwen3.8-Flash-Next and Qwen4 MoE.

``iter_weights`` loads each rank's dense projections and resident BF16 or block-FP8
experts. The offload readers load BF16, block-FP8 or NVFP4 expert banks.
``ple_table_source`` locates the BF16 or scaled FP8 n-gram rows for disk or pinned
lookups. ``iter_mtp_weights`` reads the separate native draft layer.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Iterator

import safetensors
import torch
from bigrabbit.distributed import get_tp_info
from bigrabbit.models.loader import drop_page_cache, safetensors_header
from bigrabbit.models.nvfp4_banks import (
    Nvfp4ExpertSourceSpec,
    load_nvfp4_expert_source_banks,
    load_nvfp4_expert_source_banks_parallel,
)
from bigrabbit.models.qwen_fp8_experts import iter_resident_fp8_experts, read_fp8_draft_experts
from bigrabbit.moe.host_banks import HostBank, read_range_into
from bigrabbit.quant.dense import plan_dense, quant_fp8_per_row
from bigrabbit.utils import cached_load_hf_config, div_ceil, div_even, download_hf_weight
from bigrabbit.utils.progress import byte_bar
from tqdm import tqdm

# Routed NVFP4 experts (modelopt layout): per-expert, un-fused. The ``model.language_model.``
# anchor excludes the MTP head's ``mtp.layers.N.mlp.experts.*`` tensors.
_EXPERT_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|weight_scale|weight_scale_2)$"
)
_EXPERT_RE = re.compile(r"\.mlp\.experts\.\d+\.")
_STACKED_EXPERTS = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
_FP8_SCALE = ".0.gate_proj.weight_scale_inv"
_MTP_EXPERTS = "mtp.layers.0.mlp.experts"
_NVFP4_SOURCE_SPEC = Nvfp4ExpertSourceSpec(
    key_pattern=_EXPERT_KEY_RE,
    proj_to_role={"gate_proj": "gate", "up_proj": "up", "down_proj": "down"},
    layer_to_bank=lambda layer, config: layer,  # every layer is MoE
    desc="Qwen NVFP4 experts",
)
# Per-tensor modelopt scales: consumed with their expert ``.weight`` by the bank reader.
_SCALE_SUFFIXES = (".weight_scale", ".weight_scale_2", ".input_scale")

_PLE_TABLE_INFIX = ".ple.ple_embedding.ngram_embedding."
_PLE_SHARD_RE = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_(?P<shard>\d+)\.weight$")
_PLE_SCALE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight_scale"
_PLE_DTYPES = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16}
_PLE_SIDE_FILE = "ple-table-{:05d}.safetensors"
_PLE_SIDE_FILE_BYTES = 4 << 30

# Checkpoint parts concatenated along dim 0 into one model buffer, in this order.
_FUSIONS: dict[str, tuple[str, ...]] = {
    ".self_attn.qkv_proj.weight": (
        ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
    ),
    ".linear_attn.in_proj.weight": (
        ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
        ".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_a.weight",
    ),
    ".mlp.shared_expert.gate_up_proj.weight": (
        ".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight",
    ),
    # per-layer hyper-connections only: the top-level mixer has no block_inject and stays unfused
    ".input_mix_weight_down_block_inject.weight": (
        ".input_mix_weight_down.weight", ".block_inject_weight.weight",
    ),
}
_HC_WITH_INJECT = (".attn_hyper_connection.", ".mlp_hyper_connection.")
# Operator role of the 2-D weights, for the public dense plan: everything else is a projection.
_ROLES = {"embed_tokens.weight": "embedding", ".mlp.gate.weight": "router",
          ".mlp.shared_expert_gate.weight": "router"}


def _rename(raw_name: str) -> str | None:
    """Checkpoint key -> BigRabbit state-dict key, or None to skip."""
    if raw_name.startswith(("mtp.", "model.visual.", "visual.")):
        return None
    if _PLE_TABLE_INFIX in raw_name or _EXPERT_RE.search(raw_name):
        return None  # n-gram table: load_ple_table; routed experts: the offload banks
    if raw_name.endswith(_SCALE_SUFFIXES):
        return None
    if raw_name.startswith("model.language_model."):
        return "model." + raw_name[len("model.language_model."):]
    return raw_name


def _try_fuse(name: str, tensor: torch.Tensor, buf: dict,
              fusions: dict[str, tuple[str, ...]] = _FUSIONS) -> tuple[str, torch.Tensor] | tuple[()] | None:
    """Buffer a fusion part; the merged ``(name, tensor)`` once every part arrived, ``()``
    while incomplete, ``None`` if ``name`` is not a part. The hyper-connection merge pads to a
    multiple of 16 rows with zeros (vLLM's skinny-GEMM alignment)."""
    for fused_suffix, parts in fusions.items():
        for idx, part in enumerate(parts):
            if not name.endswith(part):
                continue
            if fused_suffix.startswith(".input_mix") and not any(h in name for h in _HC_WITH_INJECT):
                return None
            key = name[: -len(part)] + fused_suffix
            slots = buf.setdefault(key, {})
            slots[idx] = tensor
            if len(slots) < len(parts):
                return ()
            del buf[key]
            rows = [slots[i] for i in range(len(parts))]
            if fused_suffix.startswith(".input_mix"):
                pad = (-sum(t.shape[0] for t in rows)) % 16
                rows.append(torch.zeros(pad, rows[0].shape[1], dtype=rows[0].dtype, device=rows[0].device))
            return key, torch.cat(rows, dim=0)
    return None


# Tensor parallelism: checkpoint tensors a rank holds a slice of, by name suffix. Every other
# tensor (norms, routers, hyper-connections, PLE, the QSA indexer, MTP fc) is whole on each rank.
# Output rows split evenly (column-parallel parts, before any fusion):
_TP_ROWS = (
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
    ".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_b.weight",
    ".linear_attn.in_proj_a.weight", ".linear_attn.A_log", ".linear_attn.dt_bias",
    ".shared_expert.gate_proj.weight", ".shared_expert.up_proj.weight",
)
# q | k | v rows (the GDN conv input): each of the three split evenly.
_TP_QKV_ROWS = (".linear_attn.in_proj_qkv.weight", ".linear_attn.conv1d.weight")
# Input columns split evenly (row-parallel; after FP8 quantization, so every rank keeps the
# full rows' scales):
_TP_COLUMNS = (
    ".self_attn.o_proj.weight", ".linear_attn.out_proj.weight", ".shared_expert.down_proj.weight",
)
_TP_VOCAB = ("model.embed_tokens.weight", "lm_head.weight")


def _part(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """This TP rank's equal part of ``tensor`` along ``dim``."""
    tp = get_tp_info()
    size = div_even(tensor.shape[dim], tp.size)
    return tensor.narrow(dim, tp.rank * size, size)


def _linear_dims(folder: str) -> tuple[int, int] | None:
    """The GDN key and value widths (``[key, key, value]`` rows of the conv input)."""
    path = os.path.join(folder, "config.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    text = config.get("text_config", config)
    return (text["linear_num_key_heads"] * text["linear_key_head_dim"],
            text["linear_num_value_heads"] * text["linear_value_head_dim"])


def _tp_rows(name: str, tensor: torch.Tensor, linear_dims: tuple[int, int] | None) -> torch.Tensor:
    """This rank's rows of a column-parallel or vocabulary-parallel checkpoint tensor."""
    tp = get_tp_info()
    if tp.size == 1:
        return tensor
    if name.endswith(_TP_ROWS):
        return _part(tensor, 0)
    if name.endswith(_TP_QKV_ROWS):
        key, value = linear_dims
        return torch.cat([_part(t, 0) for t in tensor.split([key, key, value], dim=0)])
    if name in _TP_VOCAB:  # VocabParallelEmbedding / the LM heads: ceil(V / tp) rows, zero-padded
        rows = div_ceil(tensor.shape[0], tp.size)
        part = tensor[tp.rank * rows:(tp.rank + 1) * rows]
        return torch.cat([part, part.new_zeros(rows - part.shape[0], *part.shape[1:])])
    return tensor


def _tp_columns(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """This rank's input columns of a row-parallel weight (its scale stays whole)."""
    if get_tp_info().size == 1 or not name.endswith(_TP_COLUMNS):
        return tensor
    return _part(tensor, 1).contiguous()


def _weight_map(model_path: str) -> tuple[str, dict[str, str]]:
    folder = download_hf_weight(model_path)
    with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as fh:
        return folder, json.load(fh)["weight_map"]


def _emit(name: str, tensor: torch.Tensor, dense_precision: str):
    """One model buffer: a projection under the fp8 plan becomes ``.weight`` (fp8) plus its
    per-row ``.weight_scale``. Per-row scales commute with the output-row fusion above, so
    quantizing the fused matrix equals quantizing each part; zero pad rows quantize to zero."""
    role = next((r for suffix, r in _ROLES.items() if name.endswith(suffix)), "projection")
    if tensor.dim() == 2 and tensor.is_floating_point() and plan_dense(dense_precision, role) == "fp8":
        q, scale = quant_fp8_per_row(tensor)
        yield name, q
        yield name[: -len(".weight")] + ".weight_scale", scale
    else:
        yield name, tensor


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
    dense_precision: str = "source",
) -> Iterator[tuple[str, torch.Tensor]]:
    """Dense weights follow the dense plan. Stacked BF16 experts serve both the resident
    and offload paths. Quantized experts use their format's bank reader."""
    folder, weight_map = _weight_map(model_path)
    linear_dims = _linear_dims(folder) if get_tp_info().size > 1 else None
    files: dict[str, list[tuple[str, str]]] = {}
    for raw_name, shard in weight_map.items():
        name = _rename(raw_name)
        if name is None:
            continue
        selected = include_moe_experts if name.endswith(_STACKED_EXPERTS) else include_non_moe
        if selected:
            files.setdefault(shard, []).append((raw_name, name))
    fuse_buf: dict = {}
    for file in tqdm(sorted(files), desc="Loading weights", disable=not get_tp_info().is_primary()):
        with safetensors.safe_open(os.path.join(folder, file), framework="pt", device=str(device)) as f:
            for raw_name, name in files[file]:
                if name.endswith(_STACKED_EXPERTS):
                    yield name, _tp_experts(name, f.get_tensor(raw_name))
                    continue
                if name == "model.embed_tokens.weight":
                    # The input table can stay on the host; avoid staging a full GPU copy
                    # before the engine chooses its final placement.
                    with safetensors.safe_open(os.path.join(folder, file), framework="pt",
                                               device="cpu") as host:
                        tensor = host.get_tensor(raw_name)
                else:
                    tensor = f.get_tensor(raw_name)
                tensor = _tp_rows(name, tensor, linear_dims)
                fused = _try_fuse(name, tensor, fuse_buf)
                if fused is None:
                    emitted = _emit(name, tensor, dense_precision)
                elif fused != ():
                    emitted = _emit(*fused, dense_precision)
                else:
                    continue
                for out_name, out in emitted:
                    yield out_name, _tp_columns(out_name, out)
    assert not fuse_buf, f"Incomplete projection fusions: {sorted(fuse_buf)}"
    if include_moe_experts and "model.language_model.layers.0.mlp.experts" + _FP8_SCALE in weight_map:
        from .config import parse_config

        yield from iter_resident_fp8_experts(model_path, parse_config(cached_load_hf_config(model_path)))


# The MTP layer keeps q, k and v as separate projections (its history update runs k and v alone).
_MTP_FUSIONS = {k: v for k, v in _FUSIONS.items() if k != ".self_attn.qkv_proj.weight"}


def _tp_experts(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """This rank's even share of stacked experts: ``gate_up`` ``[E, 2I, H]`` keeps
    its gate and up halves' rows, ``down`` ``[E, H, I]`` its columns."""
    if get_tp_info().size == 1:
        return tensor
    if name.endswith(".mlp.experts.gate_up_proj"):
        return torch.cat([_part(t, 1) for t in tensor.chunk(2, dim=1)], dim=1)
    if name.endswith(".mlp.experts.down_proj"):
        return _part(tensor, 2).contiguous()
    return tensor


def iter_weights_parallel(model_path: str, device: torch.device, *, include_moe_experts: bool,
                          include_non_moe: bool, workers: int = 8, chunk: int = 8 << 20):
    from bigrabbit.models.weight import iter_expert_tensors_parallel

    assert include_moe_experts and not include_non_moe

    def selected(name: str) -> bool:
        return name.startswith("model.language_model.") and name.endswith(_STACKED_EXPERTS)

    for name, tensor in iter_expert_tensors_parallel(model_path, selected, workers=workers, chunk=chunk):
        yield _rename(name), _tp_experts(name, tensor)


def has_mtp_weights(model_path: str) -> bool:
    """Whether the checkpoint ships the ``mtp.*`` draft layer."""
    return any(name.startswith("mtp.") for name in _weight_map(model_path)[1])


def iter_mtp_weights(model_path: str, config, device: torch.device,
                     experts_format: str = "source") -> Iterator[tuple[str, torch.Tensor]]:
    """The ``mtp.*`` tensors as ``Qwen4ExpMTP`` buffers: ``layers.0`` is the module's ``layer``,
    the indexer's merged ``index_qk_proj`` splits into its q and k projections, and the
    projections take the target's dense precision. Block-FP8 experts keep their scales for
    source precision or decode for BF16 and NVFP4. Under TP each tensor is this rank's slice."""
    args = config.qwen4_args
    folder, weight_map = _weight_map(model_path)
    files = sorted({shard for name, shard in weight_map.items() if name.startswith("mtp.")})
    if not files:
        raise ValueError(f"{model_path} has no mtp.* tensors for native MTP drafting")
    index_split = [args.index_n_heads * args.index_head_dim, args.index_head_dim]
    fuse_buf: dict = {}
    for file in files:
        with safetensors.safe_open(os.path.join(folder, file), framework="pt", device=str(device)) as f:
            for raw_name in f.keys():
                if not raw_name.startswith("mtp.") or _EXPERT_RE.search(raw_name):
                    continue
                name = raw_name[len("mtp."):].replace("layers.0.", "layer.", 1)
                tensor = _tp_experts(name, _tp_rows(name, f.get_tensor(raw_name), None))
                if name.endswith(".indexer.index_qk_proj.weight"):
                    parts = [(name.replace("index_qk_proj", part), t) for part, t in
                             zip(("index_q_proj", "index_k_proj"), tensor.split(index_split, dim=0))]
                else:
                    fused = _try_fuse(name, tensor, fuse_buf, _MTP_FUSIONS)
                    if fused == ():
                        continue
                    parts = [(name, tensor) if fused is None else fused]
                for part_name, part in parts:
                    for out_name, out in _emit(part_name, part, config.dense_precision):
                        yield out_name, _tp_columns(out_name, out)
    assert not fuse_buf, f"Incomplete MTP fusions: {sorted(fuse_buf)}"
    if _MTP_EXPERTS + _FP8_SCALE in weight_map:
        experts = read_fp8_draft_experts(model_path, _MTP_EXPERTS, config, device,
                                         dequant=experts_format != "source")
        for name, tensor in experts.items():
            yield f"layer.mlp.experts.{name}", tensor


# ======================================================================================
# PLE n-gram table
# ======================================================================================


@dataclass(frozen=True)
class PleTable:
    """The pinned n-gram rows and their scale (one for BF16)."""

    bank: HostBank
    weight_scale: torch.Tensor


@dataclass(frozen=True)
class PleSource:
    """Where the table's rows sit in the checkpoint files: shard ``i`` is ``rows_per_shard``
    rows of ``row_bytes`` at byte ``offsets[i]`` of ``paths[files[i]]``."""

    paths: list[str]
    files: list[int]
    offsets: list[int]
    rows_per_shard: int
    row_bytes: int
    weight_scale: torch.Tensor
    row_dtype: torch.dtype = torch.float8_e4m3fn


def _ple_table_files(model_path: str) -> list[str]:
    """Shards holding a piece of the n-gram table: from the index of an HF checkpoint, or the
    ``ple-table-*.safetensors`` side files of a BRW directory."""
    folder = download_hf_weight(model_path)
    if os.path.exists(os.path.join(folder, "model.safetensors.index.json")):
        _, weight_map = _weight_map(folder)
        return sorted({os.path.join(folder, s) for n, s in weight_map.items() if _PLE_TABLE_INFIX in n})
    return sorted(glob.glob(os.path.join(folder, _PLE_SIDE_FILE.format(0)[:-len("00000.safetensors")] + "*.safetensors")))


def brw_side_files(model_path: str, out_dir: str) -> list[str]:
    """Write the n-gram table tensors (and their scale), and only those, into ``ple-table-*``
    safetensors files next to a BRW checkpoint; returns the file names written."""
    from safetensors.torch import save_file

    written: list[str] = []
    batch: dict[str, torch.Tensor] = {}
    size = 0

    def flush() -> None:
        nonlocal batch, size
        if batch:
            name = _PLE_SIDE_FILE.format(len(written))
            save_file(batch, os.path.join(out_dir, name))
            written.append(name)
            batch, size = {}, 0

    for path in _ple_table_files(model_path):
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if _PLE_TABLE_INFIX not in key:
                    continue
                t = f.get_tensor(key)
                batch[key] = t
                size += t.numel() * t.element_size()
                if size >= _PLE_SIDE_FILE_BYTES:
                    flush()
    flush()
    return written


def ple_table_source(model_path: str, qwen4_args) -> PleSource:
    """Locate the checkpoint's ``ngram_embedding.shard_<i>`` tensors from the safetensors
    headers alone. The table is split into ``split_ngram_parts`` equal row blocks named by
    shard index, listed here in shard order regardless of file order."""
    parts: dict[int, tuple[str, int]] = {}  # shard index -> (path, file offset)
    scale: torch.Tensor | None = None
    dtype = None
    rows = cols = 0
    for path in _ple_table_files(model_path):
        header, base = safetensors_header(path)
        for key, meta in header.items():
            if key.endswith(_PLE_SCALE_SUFFIX):
                with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                    scale = f.get_tensor(key).reshape(())
                continue
            match = _PLE_SHARD_RE.search(key)
            if match is None:
                continue
            shard_dtype = _PLE_DTYPES.get(meta["dtype"])
            if shard_dtype is None or (dtype is not None and dtype != shard_dtype):
                raise ValueError(f"PLE table shard {key} has unexpected dtype {meta['dtype']}")
            dtype = shard_dtype
            if rows and tuple(meta["shape"]) != (rows, cols):
                raise ValueError(f"PLE table shard {key} is {meta['shape']}, expected {[rows, cols]}")
            rows, cols = meta["shape"]
            begin, end = meta["data_offsets"]
            shard_bytes = rows * cols * dtype.itemsize
            if end - begin != shard_bytes:
                raise ValueError(f"PLE table shard {key} is {end - begin} B, expected {shard_bytes}")
            parts[int(match.group("shard"))] = (path, base + begin)

    expected = int(qwen4_args.split_ngram_parts)
    if sorted(parts) != list(range(expected)):
        raise ValueError(f"PLE table needs shards 0..{expected - 1}, found {len(parts)}: {sorted(parts)[:8]}")
    if cols != qwen4_args.ngram_head_dim:
        raise ValueError(f"PLE table row is {cols} wide, config says {qwen4_args.ngram_head_dim}")
    if scale is None:
        if dtype != torch.bfloat16:
            raise ValueError("FP8 PLE table has no weight_scale")
        scale = torch.tensor(1.0)
    paths = sorted({path for path, _ in parts.values()})
    return PleSource(paths=paths, files=[paths.index(parts[i][0]) for i in range(expected)],
                     offsets=[parts[i][1] for i in range(expected)], rows_per_shard=rows,
                     row_bytes=cols * dtype.itemsize, row_dtype=dtype, weight_scale=scale)


def load_ple_table(model_path: str, qwen4_args, *, workers: int = 8, chunk: int = 8 << 20) -> PleTable:
    """Read the shards straight into the final host bank and pin it after filling."""
    source = ple_table_source(model_path, qwen4_args)
    shards, shard_bytes = len(source.files), source.rows_per_shard * source.row_bytes
    bank = HostBank((shards * source.rows_per_shard, qwen4_args.ngram_head_dim), source.row_dtype)
    bar = byte_bar(shards * shard_bytes, "Loading PLE table")
    try:
        buf = bank.memoryview()
        for shard in range(shards):
            read_range_into(buf, source.paths[source.files[shard]], file_offset=source.offsets[shard],
                            nbytes=shard_bytes, dest_offset=shard * shard_bytes, workers=workers,
                            chunk=chunk)
            bar.update(shard_bytes)
    finally:
        bar.close()
    if torch.cuda.is_available():
        bank.pin()
    return PleTable(bank=bank, weight_scale=source.weight_scale)


# ======================================================================================
# Routed NVFP4 experts
# ======================================================================================


def load_nvfp4_expert_sources(model_path: str, config, *, layer_sink=None) -> dict[str, torch.Tensor]:
    return load_nvfp4_expert_source_banks(
        model_path, config, _NVFP4_SOURCE_SPEC,
        drop_page_cache=drop_page_cache, primary=get_tp_info().is_primary(), layer_sink=layer_sink,
    )


def load_nvfp4_expert_sources_parallel(
    model_path: str, config, *, workers: int = 8, chunk: int = 8 << 20, layer_sink=None
):
    return load_nvfp4_expert_source_banks_parallel(
        model_path, config, _NVFP4_SOURCE_SPEC,
        drop_page_cache=drop_page_cache, primary=get_tp_info().is_primary(),
        workers=workers, chunk=chunk, layer_sink=layer_sink,
    )


__all__ = [
    "PleSource",
    "PleTable",
    "brw_side_files",
    "iter_weights",
    "iter_weights_parallel",
    "load_nvfp4_expert_sources",
    "load_nvfp4_expert_sources_parallel",
    "load_ple_table",
    "ple_table_source",
]
