from __future__ import annotations

import collections
import itertools
import json
import os
import re
from dataclasses import dataclass
from typing import Callable

import safetensors
import torch
from bigrabbit.distributed import get_tp_info
from bigrabbit.models.loader import expert_intermediate_range
from bigrabbit.utils import download_hf_weight
from tqdm import tqdm

LayerToBank = Callable[[int, object], int | None]
DropPageCache = Callable[[str], None]


@dataclass(frozen=True)
class Nvfp4ExpertSourceSpec:
    key_pattern: re.Pattern[str]
    proj_to_role: dict[str, str]
    layer_to_bank: LayerToBank
    desc: str


def _num_moe_layers(config) -> int:
    value = getattr(config, "num_moe_layers", None)
    if value is not None:
        return int(value)
    return int(config.num_layers) - int(getattr(config, "first_k_dense_replace", 0))


def _bank_layer(spec: Nvfp4ExpertSourceSpec, layer: int, config) -> int | None:
    bank_layer = spec.layer_to_bank(layer, config)
    if bank_layer is None:
        return None
    num_layers = _num_moe_layers(config)
    if bank_layer < 0 or bank_layer >= num_layers:
        raise ValueError(
            f"{spec.desc}: bank layer {bank_layer} for checkpoint layer {layer} "
            f"is outside [0, {num_layers})"
        )
    return bank_layer


def local_intermediate_range(config) -> tuple[int, int]:
    """This TP rank's lanes ``[start, end)`` of the checkpoint's expert intermediate axis
    (``config.moe_intermediate_size``); the rank's banks hold only these lanes."""
    tp = get_tp_info()
    start, end = expert_intermediate_range(config, tp.rank, tp.size, alignment=16)
    # Each down block scale covers 16 intermediate lanes, so a rank takes whole blocks.
    if start % 16 or (end - start) % 16:
        raise ValueError(
            f"NVFP4 experts: TP rank {tp.rank} of {tp.size} would hold intermediate lanes "
            f"[{start}, {end}) of moe_intermediate_size={config.moe_intermediate_size}, "
            "which splits 16-lane scale blocks"
        )
    return start, end


def _expert_name(like: re.Match[str], layer: int, expert: int, proj: str, kind: str) -> str:
    """The checkpoint name of one expert tensor: ``like``'s name with its four groups replaced."""
    name, pos, out = like.string, 0, ""
    for group, value in (("layer", layer), ("expert", expert), ("proj", proj), ("kind", kind)):
        out += name[pos:like.start(group)] + str(value)
        pos = like.end(group)
    return out + name[pos:]


def _expert_entries(
    weight_map: dict[str, str], spec: Nvfp4ExpertSourceSpec, config
) -> list[tuple[str, str, re.Match[str], int]]:
    """``(name, shard, match, bank_layer)`` of every checkpoint expert tensor the banks take.

    Every banked checkpoint layer needs each expert's weight, block scale and global of every
    projection; an index that lacks any of them fails here, naming them, before a tensor is
    read."""
    entries = []
    for name, shard in weight_map.items():
        match = spec.key_pattern.match(name)
        if match is None:
            continue
        bank_layer = _bank_layer(spec, int(match.group("layer")), config)
        if bank_layer is not None:
            entries.append((name, shard, match, bank_layer))
    if not entries:
        raise ValueError(f"{spec.desc}: the checkpoint index has no expert tensors")
    layers = [
        layer for layer in range(config.num_layers) if spec.layer_to_bank(layer, config) is not None
    ]
    expected = itertools.product(
        layers, range(config.num_experts), spec.proj_to_role,
        ("weight", "weight_scale", "weight_scale_2"),
    )
    like = entries[0][2]
    missing = [name for key in expected if (name := _expert_name(like, *key)) not in weight_map]
    if missing:
        raise ValueError(
            f"{spec.desc}: the checkpoint index lacks {len(missing)} expert tensors; first: "
            f"{missing[:4]}"
        )
    return entries


# Between the e2m1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6: nearest-value rounding of |x| / scale.
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def quantize_nvfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``w`` ``[..., OUT, IN]`` as the native banks: packed e2m1 codes ``[..., OUT, IN//2]`` (low
    nibble first), e4m3 per-16 block scales ``[..., OUT, IN//16]`` and fp16 per-row globals
    ``[..., OUT]``, so that ``w ~ e2m1 * block_scale * global``."""
    x = w.float().unflatten(-1, (-1, 16))
    # The row's largest block scale lands on e4m3's max (448); the global stays fp16-normal.
    glob = (x.abs().amax((-2, -1)) / (6 * 448)).clamp_min(2 ** -14).half()
    block = (x.abs().amax(-1) / (6 * glob.float()[..., None])).to(torch.float8_e4m3fn)
    q = x / (block.float() * glob.float()[..., None]).clamp_min(1e-30)[..., None]
    mid = torch.tensor(_E2M1_MIDPOINTS, device=w.device)
    code = (torch.bucketize(q.abs(), mid) | (q < 0).long() << 3).to(torch.uint8).flatten(-2)
    return code[..., 0::2] | code[..., 1::2] << 4, block, glob


def _alloc_nvfp4_host_banks(num_layers: int, E: int, H: int, I: int):
    """6 NVFP4 source banks, one ``[E, ...]`` tensor per layer (independent allocations),
    unpinned (pin-after-fill): register only after fill to skip cudaHostAlloc's slow
    commit. Caller fills each layer's ``.tensor`` then pins it (per-layer, via
    ``PinPipeline``, as its writes complete)."""
    from bigrabbit.moe.host_banks import alloc_layer_banks

    fp8 = torch.float8_e4m3fn
    return alloc_layer_banks({
        "gate_up_packed": ((E, 2 * I, H // 2), torch.uint8),
        "gate_up_scale": ((E, 2 * I, H // 16), fp8),
        "gate_up_global": ((E, 2 * I), torch.float16),
        "down_packed": ((E, H, I // 2), torch.uint8),
        "down_scale": ((E, H, I // 16), fp8),
        "down_global": ((E, H), torch.float16),
    }, num_layers)


def _place(
    banks: dict[str, list[torch.Tensor]],
    spec: Nvfp4ExpertSourceSpec,
    globals_map: dict[tuple[int, int, str], torch.Tensor],
    start: int,
    end: int,
    match: re.Match[str],
    bank_layer: int,
    tensor: torch.Tensor,
) -> None:
    """Copy intermediate lanes ``[start, end)`` of one checkpoint expert tensor into the banks.

    Gate fills rows ``[0, n)`` and up rows ``[n, 2n)`` (``n = end - start``); down keeps its
    H rows and takes those input columns (2 lanes per packed byte, 16 per block scale). The
    fp16 per-tensor global covers every row the tensor fills."""
    layer, expert = int(match.group("layer")), int(match.group("expert"))
    proj, kind = match.group("proj"), match.group("kind")
    role = spec.proj_to_role[proj]
    if role == "down":
        if kind == "weight":
            banks["down_packed"][bank_layer][expert] = tensor[:, start // 2:end // 2]
        else:
            banks["down_scale"][bank_layer][expert] = tensor[:, start // 16:end // 16]
            banks["down_global"][bank_layer][expert] = globals_map[(layer, expert, proj)]
        return
    n = end - start
    rows = slice(0, n) if role == "gate" else slice(n, 2 * n)
    if kind == "weight":
        banks["gate_up_packed"][bank_layer][expert, rows] = tensor[start:end]
    else:
        banks["gate_up_scale"][bank_layer][expert, rows] = tensor[start:end]
        banks["gate_up_global"][bank_layer][expert, rows] = globals_map[(layer, expert, proj)]


def load_nvfp4_expert_source_banks(
    model_path: str,
    config,
    spec: Nvfp4ExpertSourceSpec,
    *,
    drop_page_cache: DropPageCache,
    primary: bool,
    layer_sink=None,
) -> dict[str, list[torch.Tensor]]:
    """Build the 6 native NVFP4 source banks by streaming checkpoint shards (serial per-shard read).

    ModelOpt row layout: gate/up fused on the output-row axis, down separate; the per-tensor
    global scale (weight_scale_2) is kept as a separate per-output-row FP16 bank (``*_global``),
    so dequant is ``fp4 * block_scale * global``. Each bank is one ``[E, ...]`` tensor per
    layer, indexed by ``[bank_layer][expert]``. (The marlin/b12x backends repack these and
    fold the global into per-expert alphas; see moe/nvfp4_backends.py.) A TP rank's banks hold
    only its :func:`local_intermediate_range` lanes, sliced as each tensor is placed.

    ``layer_sink=None`` (serving): pin each bank layer as its writes complete, via an
    internally-owned :class:`PinPipeline`. ``layer_sink`` given (converter; for
    marlin/b12x the provider wraps it in a per-layer repacking sink first): the
    completion tracker fires into it instead -- nothing here is pinned, and the sink
    may release banks it has written out, so the returned tensors are only valid
    until then (the caller owns that tradeoff).
    """
    folder = download_hf_weight(model_path)
    index_path = os.path.join(folder, "model.safetensors.index.json")
    with open(index_path, encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    E = config.num_experts
    H = config.hidden_size
    start, end = local_intermediate_range(config)
    num_layers = _num_moe_layers(config)

    for shard in sorted(set(weight_map.values())):
        drop_page_cache(os.path.join(folder, shard))

    weight_shards: dict[str, list[tuple[str, re.Match[str], int]]] = collections.defaultdict(list)
    global_shards: dict[str, list[tuple[str, re.Match[str], int]]] = collections.defaultdict(list)
    for name, shard, match, bank_layer in _expert_entries(weight_map, spec, config):
        if match.group("kind") == "weight_scale_2":
            global_shards[shard].append((name, match, bank_layer))
        else:
            weight_shards[shard].append((name, match, bank_layer))

    globals_map: dict[tuple[int, int, str], torch.Tensor] = {}
    for shard in sorted(global_shards):
        path = os.path.join(folder, shard)
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            for name, match, _bank_layer_id in global_shards[shard]:
                key = (
                    int(match.group("layer")),
                    int(match.group("expert")),
                    match.group("proj"),
                )
                globals_map[key] = f.get_tensor(name).to(torch.float16)
        drop_page_cache(path)

    _hb = _alloc_nvfp4_host_banks(num_layers, E, H, end - start)  # unpinned; pinned after fill
    banks = {name: [b.tensor for b in layer_banks] for name, layer_banks in _hb.items()}

    from bigrabbit.moe.host_banks import LayerCompletionTracker, PinPipeline

    def _load(sink) -> None:
        tracker = LayerCompletionTracker(E * 6, _hb, sink)
        for shard in tqdm(sorted(weight_shards), desc=f"Loading {spec.desc}", disable=not primary):
            path = os.path.join(folder, shard)
            with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                for name, match, bank_layer_id in weight_shards[shard]:
                    tensor = f.get_tensor(name)
                    _place(banks, spec, globals_map, start, end, match, bank_layer_id, tensor)
                    tracker.note(bank_layer_id)
            drop_page_cache(path)

    if layer_sink is not None:
        _load(layer_sink)
    else:
        with PinPipeline() as pins:
            _load(pins)
    return banks


def load_nvfp4_expert_source_banks_parallel(
    model_path: str,
    config,
    spec: Nvfp4ExpertSourceSpec,
    *,
    drop_page_cache: DropPageCache,
    primary: bool,
    workers: int = 8,
    chunk: int = 8 << 20,
    layer_sink=None,
) -> dict[str, list[torch.Tensor]]:
    """parallel counterpart of :func:`load_nvfp4_expert_source_banks`, byte-for-byte same
    placement. bulk weight/weight_scale read via chunked multi-threaded O_DIRECT reader
    (iter_expert_tensors_parallel); tiny globals (``weight_scale_2``) stay serial (negligible
    bytes). ``layer_sink``: see :func:`load_nvfp4_expert_source_banks`."""
    from bigrabbit.models.weight import iter_expert_tensors_parallel

    folder = download_hf_weight(model_path)
    with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    E = config.num_experts
    H = config.hidden_size
    start, end = local_intermediate_range(config)
    num_layers = _num_moe_layers(config)

    weight_info: dict[str, tuple[re.Match[str], int]] = {}  # name -> (match, bank_layer)
    global_names_by_shard: dict[str, list[str]] = collections.defaultdict(list)
    for name, shard, match, bank_layer in _expert_entries(weight_map, spec, config):
        if match.group("kind") == "weight_scale_2":
            global_names_by_shard[shard].append(name)
        else:
            weight_info[name] = (match, bank_layer)

    # Pass 1: tiny per-tensor global scales (serial; data is scalar-per-expert).
    globals_map: dict[tuple[int, int, str], torch.Tensor] = {}
    for shard in sorted(global_names_by_shard):
        path = os.path.join(folder, shard)
        drop_page_cache(path)
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            for name in global_names_by_shard[shard]:
                m = spec.key_pattern.match(name)
                globals_map[(int(m.group("layer")), int(m.group("expert")), m.group("proj"))] = (
                    f.get_tensor(name).to(torch.float16)
                )
        drop_page_cache(path)

    _hb = _alloc_nvfp4_host_banks(num_layers, E, H, end - start)  # unpinned; pinned after fill
    banks = {name: [b.tensor for b in layer_banks] for name, layer_banks in _hb.items()}

    from bigrabbit.moe.host_banks import LayerCompletionTracker, PinPipeline

    # Pass 2: bulk weight/weight_scale via the common parallel reader; place by name.
    def _load(sink) -> None:
        tracker = LayerCompletionTracker(E * 6, _hb, sink)
        for name, tensor in iter_expert_tensors_parallel(
            folder, lambda n: n in weight_info, workers=workers, chunk=chunk
        ):
            match, bank_layer_id = weight_info[name]
            _place(banks, spec, globals_map, start, end, match, bank_layer_id, tensor)
            tracker.note(bank_layer_id)

    if layer_sink is not None:
        _load(layer_sink)
    else:
        with PinPipeline() as pins:
            _load(pins)
    return banks


__all__ = [
    "Nvfp4ExpertSourceSpec",
    "load_nvfp4_expert_source_banks",
    "load_nvfp4_expert_source_banks_parallel",
]
