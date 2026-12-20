"""Qwen's per-expert 128×128 block-FP8 checkpoints, in resident or offload banks."""

from __future__ import annotations

import os
import re
from contextlib import nullcontext

import torch
from bigrabbit.distributed import get_tp_info
from bigrabbit.runtime.shards import ShardReader
from bigrabbit.utils import div_even
from tqdm import tqdm

_TARGET = "model.language_model.layers"
_TARGET_EXPERT = re.compile(
    rf"^{re.escape(_TARGET)}\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(weight|weight_scale_inv)$"
)
_STATE_FIELDS = {"gate_up": "gate_up_proj", "down": "down_proj",
                 "gate_up_scale": "gate_up_scale_inv", "down_scale": "down_scale_inv"}


def expert_bank_format(model_config) -> str:
    quant = model_config.expert_quant
    if quant != "fp8_block":
        return "bf16" if quant == "none" else quant
    mode = os.environ.get("BIGRABBIT_FP8_EXPERTS", "fp8").strip().lower()
    if mode not in ("fp8", "bf16"):
        raise ValueError(f"BIGRABBIT_FP8_EXPERTS must be 'fp8' or 'bf16', got {mode!r}")
    return "bf16" if mode == "bf16" else "fp8_block"


def _bank_specs(config, dequant: bool):
    e, h = config.num_experts, config.hidden_size
    i = div_even(config.moe_intermediate_size, get_tp_info().size)
    ib, hb = div_even(i, 128), div_even(h, 128)
    dtype = torch.bfloat16 if dequant else torch.float8_e4m3fn
    specs = {"gate_up": ((e, 2 * i, h), dtype), "down": ((e, h, i), dtype)}
    if not dequant:
        specs.update(gate_up_scale=((e, 2 * ib, hb), torch.bfloat16),
                     down_scale=((e, hb, ib), torch.bfloat16))
    return specs


def _tp_part(proj: str, tensor: torch.Tensor) -> torch.Tensor:
    tp = get_tp_info()
    dim = 1 if proj == "down" else 0
    width = div_even(tensor.size(dim), tp.size)
    return tensor.narrow(dim, tp.rank * width, width)


def _store(banks, expert: int, proj: str, tensor: torch.Tensor, *, scale: bool = False) -> None:
    name = "down" if proj == "down" else "gate_up"
    dest = banks[name + ("_scale" if scale else "")][expert]
    if proj != "down":
        dest = dest.chunk(2, dim=0)[int(proj == "up")]
    dest.copy_(tensor)


def _read_layer(reader, prefix: str, banks) -> None:
    from bigrabbit.kernel.triton.fp8_block_linear import dequant_block_fp8

    for expert in range(banks["down"].size(0)):
        for proj in ("gate", "up", "down"):
            key = f"{prefix}.{expert}.{proj}_proj"
            weight = _tp_part(proj, reader.get_tensor(key + ".weight"))
            scale = _tp_part(proj, reader.get_tensor(key + ".weight_scale_inv"))
            if "down_scale" in banks:
                _store(banks, expert, proj, scale, scale=True)
            else:
                weight = dequant_block_fp8(weight, scale)
            _store(banks, expert, proj, weight)


def read_fp8_draft_experts(model_path, prefix, config, device, *, dequant: bool):
    """One MTP layer, read separately from the offloaded target."""
    specs = _bank_specs(config, dequant)
    banks = {k: torch.empty(shape, dtype=dt, device=device) for k, (shape, dt) in specs.items()}
    reader = ShardReader(model_path, device)
    try:
        _read_layer(reader, prefix, banks)
    finally:
        reader.close()
    return {_STATE_FIELDS[k]: t for k, t in banks.items()}


def _build_banks(model_path, config, device, *, dequant=False, dummy=False, parallel=False,
                 workers=8, chunk=8 << 20, pin=True, layer_sink=None):
    from bigrabbit.models.weight import iter_expert_tensors_parallel
    from bigrabbit.moe.host_banks import LayerCompletionTracker, PinPipeline, alloc_layer_banks, pin_banks

    specs = _bank_specs(config, dequant)
    count = config.num_moe_layers
    first = config.num_layers - count
    host = alloc_layer_banks(specs, count) if pin else None
    if host is not None:
        banks = {name: [bank.tensor for bank in layers] for name, layers in host.items()}
    else:
        banks = {k: [torch.empty(shape, dtype=dt) for _ in range(count)] for k, (shape, dt) in specs.items()}
    layers = [{name: values[i] for name, values in banks.items()} for i in range(count)]
    if dummy:
        for layer in layers:
            for name, tensor in layer.items():
                if name.endswith("_scale"):
                    tensor.fill_(1.0)
                else:
                    tensor.view(torch.uint8).random_(0, 16)
        if pin and torch.cuda.is_available():
            pin_banks(host)
        return banks

    # The converter consumes complete layers immediately. Serving pins each completed host
    # layer in the background; the resident reader needs neither a sink nor pinned pages.
    pipeline = (PinPipeline() if pin and layer_sink is None and torch.cuda.is_available()
                else nullcontext(layer_sink))
    with pipeline as sink:
        if parallel and not dequant:
            tracker = LayerCompletionTracker(config.num_experts * 6, host, sink) if sink else None
            for name, tensor in iter_expert_tensors_parallel(
                model_path, _TARGET_EXPERT.match, workers=workers, chunk=chunk,
            ):
                layer, expert, proj, kind = _TARGET_EXPERT.fullmatch(name).groups()
                i = int(layer) - first
                _store(layers[i], int(expert), proj, _tp_part(proj, tensor), scale=kind != "weight")
                if tracker:
                    tracker.note(i)
        else:
            # Dequantize on the requested device and transfer two whole matrices per layer.
            reader = ShardReader(model_path, device if dequant else torch.device("cpu"))
            try:
                staging = ({k: torch.empty(shape, dtype=dt, device=device) for k, (shape, dt) in specs.items()}
                           if dequant and device.type != "cpu" else None)
                for i, layer in enumerate(tqdm(layers, desc="Loading fp8 experts",
                                              disable=not get_tp_info().is_primary())):
                    _read_layer(reader, f"{_TARGET}.{first + i}.mlp.experts", staging or layer)
                    if staging is not None:
                        for k, tensor in staging.items():
                            layer[k].copy_(tensor)
                    if sink:
                        sink(i, {name: values[i] for name, values in host.items()})
            finally:
                reader.close()
    return banks


def iter_resident_fp8_experts(model_path, config):
    from bigrabbit.models.weight import experts_scattered

    banks = _build_banks(model_path, config, torch.device("cpu"), pin=False,
                         parallel=experts_scattered(model_path))
    for i, layer in enumerate(config.moe_layer_ids):
        for name, values in banks.items():
            yield f"model.layers.{layer}.mlp.experts.{_STATE_FIELDS[name]}", values[i]


def setup_offload_expert_banks(model_path, model_config, *, device, dtype, dummy=False, parallel=False,
                               workers=8, chunk=8 << 20, decode_target="gpu", layer_sink=None):
    from bigrabbit.moe.expert_banks import ExpertBanks, load_standard_expert_banks

    if model_config.expert_quant != "fp8_block":
        return load_standard_expert_banks(
            model_path, model_config, device, dtype, dummy, parallel=parallel, workers=workers,
            chunk=chunk, decode_target=decode_target, layer_sink=layer_sink,
        )
    fmt = expert_bank_format(model_config)
    if dummy and fmt == "bf16":
        from bigrabbit.models.weight import dummy_moe_expert_sources

        gate_up, down = dummy_moe_expert_sources(model_config, dtype=torch.bfloat16)
        return ExpertBanks(fmt, {"gate_up": gate_up, "down": down})
    sink = None if dummy else layer_sink
    banks = _build_banks(model_path, model_config, device, dequant=fmt == "bf16",
                         dummy=dummy, parallel=parallel, workers=workers, chunk=chunk, layer_sink=sink)
    return ExpertBanks(fmt, banks, streamed=sink is not None)
