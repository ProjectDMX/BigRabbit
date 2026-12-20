"""Report CUDA-graph RMS normalization latency without a performance assertion."""

import json
import statistics

import torch

from bigrabbit.kernel.triton.norm import rmsnorm


def latency_us(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(32):
            call()
    for _ in range(3):
        graph.replay()
    samples = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        start.record()
        for _ in range(32):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (32 * 32))
    return statistics.median(samples)


def main():
    print(json.dumps({"torch": torch.__version__, "device": torch.cuda.get_device_name(),
                      "calls_per_graph": 32, "replays_per_sample": 32, "samples": 3}), flush=True)
    with torch.inference_mode():
        for tokens in [1, 8, 40, 80]:
            for name, shape in [("hidden", (tokens, 2560)), ("q", (tokens, 20, 128)),
                                ("k", (tokens, 8, 128))]:
                x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
                weight = torch.linspace(-1.75, 1.5, shape[-1], device="cuda").bfloat16()

                def torch_formula():
                    value = x.float()
                    normalized = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
                    return (normalized.bfloat16().float() * weight.float()).bfloat16()

                old = latency_us(torch_formula)
                fused = latency_us(lambda: rmsnorm(x, weight, round_before_scale=True))
                print(json.dumps({"case": name, "shape": shape, "torch_formula_us": old,
                                  "fused_us": fused, "speedup": old / fused}), flush=True)


if __name__ == "__main__":
    main()
