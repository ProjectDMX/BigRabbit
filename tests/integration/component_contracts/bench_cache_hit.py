"""Optional CUDA Graph cache-hit admission timing; no performance assertions.

This measures metadata admission plus route-buffer restoration, excluding
expert transfer, model execution, and server scheduling.
"""
import argparse
import json
import statistics

import torch

from bigrabbit.moe.offload_cache import OffloadMoeCache


def measure(batch, pool_layout, iterations, groups, device):
    pools = (0,) * 48 if pool_layout == "single" else (0,) * 5 + (1,) * 43
    layer = 0 if pool_layout == "single" else 5
    cache = OffloadMoeCache(48, 512, 2400, device, pool_of_layer=pools,
                           decode_target="gpu", quant_format="bf16",
                           moe_layer_ids=tuple(range(48)), model_layers=48)
    original = torch.arange(batch * 10, dtype=torch.int32, device=device).reshape(batch, 10)
    cache.ensure_experts(layer, original.reshape(-1).clone())
    buffer = original.clone()
    cache.ensure_decode_experts(layer, buffer)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            buffer.copy_(original)
            cache.ensure_decode_experts(layer, buffer)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(groups):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    return {
        "batch": batch,
        "topk": 10,
        "layers": 48,
        "experts_per_layer": 512,
        "capacity": 2400,
        "pool_layout": pool_layout,
        "iterations_per_group": iterations,
        "us_per_call": samples,
        "median_us": statistics.median(samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Version label recorded with every result")
    parser.add_argument("--pools", choices=("single", "split"), default="split")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--groups", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.iterations < 1 or arguments.groups < 3:
        parser.error("iterations must be positive and groups must be at least 3")
    device = torch.device("cuda", torch.cuda.current_device())
    for batch in (1, 4):
        result = measure(batch, arguments.pools, arguments.iterations, arguments.groups, device)
        result.update(label=arguments.label, gpu=torch.cuda.get_device_name(device))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
