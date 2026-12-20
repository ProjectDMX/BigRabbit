"""Public-API cache churn measurement; emits one JSON object per round.

Use the same command/environment against control, change, then control. This
small bank isolates cache movement; it does not claim model token throughput.
"""

import argparse
import inspect
import json
import os
import time

import torch


def emit(**record):
    print(json.dumps(record), flush=True)


def routes(family, layer, round_id, experts, batch, topk, device):
    base = layer if family == "stable" else layer + round_id * topk
    ids = (torch.arange(topk, device=device) + base) % experts
    ids = ids.to(torch.int32).expand(batch, -1).contiguous()
    weights = torch.full(ids.shape, 1 / topk, device=device)
    return ids, weights


def check_residents(cache, experts):
    owners = cache.id_of_slot.cpu().tolist()
    offset = 0
    offsets = []
    for pool in cache.pool_caches:
        banks = cache.pool_caches[pool] if isinstance(cache.pool_caches, dict) else pool
        size = banks["gate_up"].shape[0]
        offsets.append(offset)
        for bank, tensor in banks.items():
            if bank not in ("gate_up", "down"):
                continue
            values = tensor.reshape(size, -1)[:, 0].float().cpu().tolist()
            for slot, owner in enumerate(owners[offset : offset + size]):
                if owner >= 0 and values[slot] != owner + 1:
                    raise AssertionError((bank, offset + slot, owner, values[slot]))
        offset += size
    assert offset == len(owners), (offset, len(owners))
    mapping = cache.slot_for_id.cpu()
    for layer, expert in mapping.ge(0).nonzero().tolist():
        slot = offsets[cache.pool_of_layer[layer]] + int(mapping[layer, expert])
        assert owners[slot] == layer * experts + expert, (layer, expert, slot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--policy", choices=("lru", "lrfu"))
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--fetch-cap", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--recovery-rounds", type=int, default=16)
    parser.add_argument("--family", choices=("stable", "changing"), default="stable")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--prefill-overlap", action="store_true")
    parser.add_argument("--prefill-group-size", type=int, default=0)
    parser.add_argument("--pool-of-layer", nargs="+", type=int)
    args = parser.parse_args()
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    kwargs = dict(
        num_layers=args.layers,
        num_experts=args.experts,
        cache_size=args.capacity,
        device=device,
        decode_target="hybrid",
        quant_format="bf16",
        hybrid_max_fetch=args.fetch_cap,
        hybrid_costs=None,
        prefill_overlap=args.prefill_overlap,
        prefill_group_size=args.prefill_group_size,
        pool_of_layer=None if args.pool_of_layer is None else tuple(args.pool_of_layer),
    )
    if args.policy is not None:
        kwargs["cache_policy"] = args.policy
    cache = OffloadMoeCache(**kwargs)
    sources = {"gate_up": [], "down": []}
    for layer in range(args.layers):
        values = torch.arange(args.experts, dtype=torch.float32) + layer * args.experts + 1
        for name, shape in (("gate_up", (64, 64)), ("down", (64, 32))):
            bank = torch.empty((args.experts, *shape), dtype=torch.bfloat16, pin_memory=True)
            bank.copy_(values[:, None, None])
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    emit(kind="environment", args=vars(args), pid=os.getpid(), load=os.getloadavg(),
         device=torch.cuda.get_device_name(device),
         api=str(inspect.signature(OffloadMoeCache)), wall_time=time.time())

    sequence = 0

    def decode(stage, cycle, recovery):
        nonlocal sequence
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        misses, fetched, admitted = [], [], []
        start.record()
        for layer in range(args.layers):
            ids, weights = routes(args.family, layer, sequence, args.experts,
                                  args.batch, args.topk, device)
            cache.ensure_experts_hybrid(layer, ids, weights)
            misses.append(cache.num_missing_full[:1].clone())
            fetched.append(cache.num_indices[:1].clone())
            cache.copy_missing()
            cache.copy_admitted(layer)
            admitted.append(cache.admit_num[layer : layer + 1].clone())
        cache.join_admissions()
        end.record()
        end.synchronize()
        if args.verify:
            check_residents(cache, args.experts)
        emit(kind="decode", stage=stage, cycle=cycle, recovery_round=recovery,
             sequence=sequence, family=args.family, gpu_ms=start.elapsed_time(end),
             misses=sum(int(x.item()) for x in misses),
             fetched=sum(int(x.item()) for x in fetched),
             admitted=sum(int(x.item()) for x in admitted), load=os.getloadavg(),
             wall_time=time.time())
        sequence += 1

    for round_id in range(args.warmup):
        decode("warmup", -1, round_id)
    for cycle in range(args.cycles):
        start = time.perf_counter()
        cache.begin_prefill()
        for layer in range(args.layers):
            cache.prefetch_prefill_layer(layer)
            banks = dict(zip(cache.bank_schema, cache.wait_prefill_layer(layer)))
            if args.verify:
                for name in ("gate_up", "down"):
                    torch.testing.assert_close(banks[name], sources[name][layer].to(device),
                                               rtol=0, atol=0)
            cache.release_prefill_layer(layer)
        torch.cuda.synchronize(device)
        emit(kind="prefill", cycle=cycle, elapsed_ms=1000 * (time.perf_counter() - start),
             family=args.family, load=os.getloadavg(), wall_time=time.time())
        for recovery in range(args.recovery_rounds):
            decode("recovery", cycle, recovery)


if __name__ == "__main__":
    main()
