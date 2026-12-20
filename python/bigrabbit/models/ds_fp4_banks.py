"""DeepSeek FP4 routed-expert banks (the ``ds_fp4`` schema): packed e2m1 codes with one e8m0
scale per 32 inputs and no global scale.

DeepSeek-V4 and V4.1 store each expert projection as
``layers.<l>.ffn.experts.<e>.<w1|w2|w3>.<weight|scale>``; w1 and w3 stack into ``gate_up``.
Both model modules serve :func:`setup_offload_expert_banks` and :func:`expert_tensor_filter`
from here, shaped by their model config; the banks are one ``[E, ...]`` tensor per layer
(independent allocations).
"""

from __future__ import annotations

import collections
import json
import os
import re

import safetensors
import torch
from tqdm import tqdm

from bigrabbit.models.loader import drop_page_cache

_EXPERT_RE = re.compile(
    r"^layers\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\."
    r"(?P<proj>w1|w2|w3)\.(?P<kind>weight|scale)$"
)


def expert_tensor_filter(model_config):
    """Checkpoint-name predicate for the banked tensors: routed experts of the first
    ``num_layers`` layers (V4 stores its MTP layer's experts as layer ``num_layers``)."""
    num_layers = model_config.num_layers

    def is_expert(name: str) -> bool:
        m = _EXPERT_RE.match(name)
        return m is not None and int(m.group("layer")) < num_layers

    return is_expert


def _bank_specs(E: int, H: int, I: int) -> dict:
    e8m0 = torch.float8_e8m0fnu
    return {
        "gate_up_packed": ((E, 2 * I, H // 2), torch.uint8),
        "gate_up_scale": ((E, 2 * I, H // 32), e8m0),
        "down_packed": ((E, H, I // 2), torch.uint8),
        "down_scale": ((E, H, I // 32), e8m0),
    }


def _place(banks: dict, name: str, t: torch.Tensor, I: int) -> int:
    """Copy one expert tensor into its layer/expert slot: w1->gate_up[:I], w3->gate_up[I:],
    w2->down. Returns the layer index."""
    m = _EXPERT_RE.match(name)
    layer, expert = int(m.group("layer")), int(m.group("expert"))
    proj, kind = m.group("proj"), m.group("kind")
    gate_up, down = ("gate_up_packed", "down_packed") if kind == "weight" else ("gate_up_scale", "down_scale")
    if kind == "weight":
        t = t.view(torch.uint8)  # I8 in the checkpoint: a container for e2m1 pairs, bits kept
    if proj == "w1":
        banks[gate_up][layer][expert, :I] = t
    elif proj == "w3":
        banks[gate_up][layer][expert, I:] = t
    else:
        banks[down][layer][expert] = t
    return layer


def setup_offload_expert_banks(
    model_path: str,
    model_config,
    *,
    device: torch.device,
    dtype: torch.dtype,
    dummy: bool = False,
    parallel: bool = False,
    workers: int = 8,
    chunk: int = 8 << 20,
    layer_sink=None,
):
    """The routed experts of the model's ``num_layers`` decoder layers as
    ``ExpertBanks("ds_fp4", ...)``.

    ``layer_sink=None`` (serving): pin each layer as its writes complete. ``layer_sink`` given
    (converter): completed layers go to the sink instead and may be released by it, so the
    returned tensors are only valid until then. ``dummy`` fabricates random codes with zero
    (valid e8m0) scales.
    """
    from bigrabbit.moe.expert_banks import ExpertBanks
    from bigrabbit.moe.host_banks import (
        LayerCompletionTracker,
        PinPipeline,
        alloc_layer_banks,
        pin_banks,
    )

    L, E, I = model_config.num_layers, model_config.num_experts, model_config.moe_intermediate_size
    hb = alloc_layer_banks(_bank_specs(E, model_config.hidden_size, I), L)  # unpinned; pin after fill
    banks = {name: [b.tensor for b in layers] for name, layers in hb.items()}
    if dummy:
        for name in ("gate_up_packed", "down_packed"):
            for t in banks[name]:
                t.random_(0, 256)
        pin_banks(hb)
        return ExpertBanks("ds_fp4", banks)

    with open(os.path.join(model_path, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    missing = [
        name
        for layer in range(L) for expert in range(E)
        for proj in ("w1", "w2", "w3") for kind in ("weight", "scale")
        if (name := f"layers.{layer}.ffn.experts.{expert}.{proj}.{kind}") not in weight_map
    ]
    if missing:
        raise ValueError(
            f"{model_path}: {len(missing)} routed-expert tensors are missing, e.g. {missing[:3]}"
        )
    is_expert = expert_tensor_filter(model_config)

    def serial():
        shards: dict[str, list[str]] = collections.defaultdict(list)
        for name, shard in weight_map.items():
            if is_expert(name):
                shards[shard].append(name)
        for shard in sorted(set(weight_map.values())):
            drop_page_cache(os.path.join(model_path, shard))
        for shard in tqdm(sorted(shards), desc="Loading DS-FP4 experts"):
            path = os.path.join(model_path, shard)
            with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                for name in shards[shard]:
                    yield name, f.get_tensor(name)
            drop_page_cache(path)

    if parallel:
        from bigrabbit.models.weight import iter_expert_tensors_parallel

        tensors = iter_expert_tensors_parallel(model_path, is_expert, workers=workers, chunk=chunk)
    else:
        tensors = serial()

    def load(sink) -> None:
        tracker = LayerCompletionTracker(E * 6, hb, sink)  # {w1,w2,w3} x {weight,scale} x experts
        for name, t in tensors:
            tracker.note(_place(banks, name, t, I))

    if layer_sink is not None:
        load(layer_sink)
    else:
        with PinPipeline() as pins:
            load(pins)
    return ExpertBanks("ds_fp4", banks, streamed=layer_sink is not None)


__all__ = ["expert_tensor_filter", "setup_offload_expert_banks"]
