"""GGUF routed experts as offload banks: per layer ``gate_up [E, slot]`` (an expert's gate rows,
then its up rows, packed back to back) and ``down [E, slot]``. Layers whose expert types differ are
planned into expert pools first; an expert's bytes are zero-padded to its pool's slot size, which
also holds the zeros ggml's matrix kernels read past an expert's last row. Under TP a rank's banks
hold its share of the intermediate lanes: those gate and up rows, and those down columns."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from bigrabbit.distributed import get_tp_info
from bigrabbit.moe.expert_banks import ExpertBanks
from bigrabbit.moe.expert_format import GgufExpertState
from bigrabbit.moe.host_banks import HostBank, PinPipeline, read_range_into
from bigrabbit.moe.pool_policy import plan_pools
from bigrabbit.utils import div_even, init_logger
from bigrabbit.utils.progress import byte_bar

from .reader import GgufTensorInfo, gguf_tensor_index
from .types import block_size, is_quantized, mmq_tail_bytes, row_bytes, type_name, type_size

logger = init_logger(__name__)


_Experts = tuple[GgufTensorInfo, GgufTensorInfo, GgufTensorInfo]


def _layer_tensors(index: dict[str, GgufTensorInfo], blk: str) -> _Experts:
    gate, up, down = (index[f"{blk}.ffn_{p}_exps.weight"] for p in ("gate", "up", "down"))
    if gate.ggml_type != up.ggml_type:
        raise NotImplementedError(f"{blk}: gate experts are {type_name(gate.ggml_type)} but up "
                                  f"experts are {type_name(up.ggml_type)}")
    if not (is_quantized(gate.ggml_type) and is_quantized(down.ggml_type)):
        raise NotImplementedError(f"{blk}: float ({type_name(gate.ggml_type)}/"
                                  f"{type_name(down.ggml_type)}) routed experts are not supported")
    return gate, up, down


def _rank_lanes(inter: int, down_types: set[int]) -> tuple[int, int]:
    """This TP rank's intermediate lanes ``(count, first)``; a rank's down columns are whole blocks."""
    tp = get_tp_info()
    local = div_even(inter, tp.size)
    for t in down_types:
        if local % block_size(t):
            raise NotImplementedError(f"ffn_down_exps: TP{tp.size} splits K={inter} into {local}, "
                                      f"not a multiple of the {type_name(t)} block {block_size(t)}")
    return local, tp.rank * local


def _packed(layout: tuple[int, int], hidden: int, inter: int) -> tuple[int, int]:
    """Bytes the kernels read per expert (gate_up, down): its packed rows, then MMQ's reads past the
    last row (K not a multiple of 512), which must stay inside the slot (the next may not be mapped)."""
    gu, dn = layout
    return (2 * inter * row_bytes(gu, hidden) + mmq_tail_bytes(gu, hidden),
            hidden * row_bytes(dn, inter) + mmq_tail_bytes(dn, inter))


def _slot(members: list[tuple[int, int]]) -> int:
    """Bytes of one expert slot for ``(ggml type, bytes read)`` members: ggml addresses an expert in
    whole blocks of its type, and the copy kernels move 16-byte multiples."""
    unit = math.lcm(16, *(type_size(t) for t, _ in members))
    return -(-max(n for _, n in members) // unit) * unit


def _fill(dst: torch.Tensor, info: GgufTensorInfo, scratch: HostBank, rows=slice(None), cols=slice(None)) -> None:
    """Read one expert tensor (O_DIRECT, no page cache) and copy its ``[E, rows, row bytes]``
    part ``[:, rows, cols]`` into ``dst [E, bytes]``."""
    read_range_into(scratch.memoryview(), info.path, file_offset=info.offset, nbytes=info.nbytes)
    src = scratch.tensor[: info.nbytes].view(info.ne[2], info.ne[1], -1)[:, rows, cols]
    dst.view(src.shape).copy_(src)


def _fill_layer(gate_up: torch.Tensor, down_bank: torch.Tensor, tensors: _Experts, scratch: HostBank,
                hidden: int, inter: int, lo: int) -> None:
    """One layer's banks: lanes ``[lo, lo + inter)`` of every expert's gate, up and down."""
    gate, up, down = tensors
    rows = slice(lo, lo + inter)
    n = inter * row_bytes(gate.ggml_type, hidden)
    _fill(gate_up[:, :n], gate, scratch, rows=rows)
    _fill(gate_up[:, n: 2 * n], up, scratch, rows=rows)
    block, size = block_size(down.ggml_type), type_size(down.ggml_type)
    cols = slice(lo // block * size, (lo + inter) // block * size)
    _fill(down_bank[:, : hidden * row_bytes(down.ggml_type, inter)], down, scratch, cols=cols)


def load_gguf_expert_banks(model_path: str, config, *, expert_budget, min_pool_slots: int,
                           dummy: bool = False) -> ExpertBanks:
    hidden, experts = config.hidden_size, config.num_experts
    index = gguf_tensor_index(model_path)
    tensors = [_layer_tensors(index, f"blk.{layer}") for layer in config.moe_layer_ids]
    layouts = [(gate.ggml_type, down.ggml_type) for gate, _, down in tensors]
    inter, lo = _rank_lanes(config.moe_intermediate_size, {d for _, d in layouts})
    packed = {g: _packed(g, hidden, inter) for g in set(layouts)}
    mean = sum(sum(packed[g]) for g in layouts) // len(layouts)
    pool_of_layer = plan_pools(layouts, {g: sum(n) for g, n in packed.items()}, min_pool_slots, expert_budget(mean))
    members: dict[int, set] = defaultdict(set)
    for g, p in zip(layouts, pool_of_layer):
        members[p].add(g)
    slots = {p: (_slot([(g[0], packed[g][0]) for g in gs]), _slot([(g[1], packed[g][1]) for g in gs]))
             for p, gs in members.items()}

    sources: dict[str, list[torch.Tensor]] = {"gate_up": [], "down": []}
    scratch = None if dummy else HostBank((max(t.nbytes for ts in tensors for t in ts),), torch.uint8)
    bar = byte_bar(0 if dummy else sum(t.nbytes for ts in tensors for t in ts), "Loading GGUF experts")
    try:
        with PinPipeline() as pin:
            for (gate, up, down), p in zip(tensors, pool_of_layer):
                gate_up = HostBank((experts, slots[p][0]), torch.uint8)
                down_bank = HostBank((experts, slots[p][1]), torch.uint8)
                if not dummy:  # fresh host banks read zero, so the slot padding stays zero
                    _fill_layer(gate_up.tensor, down_bank.tensor, (gate, up, down), scratch, hidden, inter, lo)
                    bar.update(gate.nbytes + up.nbytes + down.nbytes)
                for bank in (gate_up, down_bank):
                    pin.submit(bank)
                sources["gate_up"].append(gate_up.tensor)
                sources["down"].append(down_bank.tensor)
    finally:
        bar.close()
    for p in sorted(members):
        names = sorted(f"{type_name(gu)}/{type_name(dn)}" for gu, dn in members[p])
        logger.info_rank0(f"GGUF expert pool {p}: {pool_of_layer.count(p)} layers ({', '.join(names)}), "
                          f"slots of {slots[p][0]} + {slots[p][1]} B")
    return ExpertBanks(
        "gguf", sources,
        format_state=GgufExpertState(tuple(layouts), hidden, inter),
        pool_of_layer=tuple(pool_of_layer),
    )


def load_gguf_resident_experts(model_path: str, blk: str, hidden: int, inter: int,
                               device: torch.device) -> tuple[dict[str, torch.Tensor], GgufExpertState]:
    """One layer's routed experts (an MTP layer's) as resident ``[E, slot]`` banks on ``device``."""
    tensors = _layer_tensors(gguf_tensor_index(model_path), blk)
    layout = (tensors[0].ggml_type, tensors[2].ggml_type)
    local, lo = _rank_lanes(inter, {layout[1]})
    gu_bytes, dn_bytes = _packed(layout, hidden, local)
    experts = tensors[0].ne[2]
    gate_up = torch.zeros(experts, _slot([(layout[0], gu_bytes)]), dtype=torch.uint8)
    down = torch.zeros(experts, _slot([(layout[1], dn_bytes)]), dtype=torch.uint8)
    _fill_layer(gate_up, down, tensors, HostBank((max(t.nbytes for t in tensors),), torch.uint8), hidden, local, lo)
    return {"gate_up": gate_up.to(device), "down": down.to(device)}, GgufExpertState((layout,), hidden, local)


def expert_bank_format(model_path: str, config) -> str:
    """The ``br bench bw`` key of a model's GGUF experts: gguf and the (gate_up, down) types most
    MoE layers use."""
    index = gguf_tensor_index(model_path)
    layouts = [(g.ggml_type, d.ggml_type) for g, _, d in (
        _layer_tensors(index, f"blk.{layer}") for layer in config.moe_layer_ids)]
    gate_up, down = max(set(layouts), key=layouts.count)
    return f"gguf:{type_name(gate_up)}:{type_name(down)}"


__all__ = ["expert_bank_format", "load_gguf_expert_banks", "load_gguf_resident_experts"]
