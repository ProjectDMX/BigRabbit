"""Public nine-bank mapped-host copy diagnostic, separate from service timing."""

import argparse
import json
import os
import statistics
import time

import torch


BANKS = (("gate_assignments", torch.int32, (640, 161)),
         ("gate_input_norm", torch.bfloat16, (2560,)),
         ("gate_output_norm", torch.bfloat16, (640,)),
         ("up_assignments", torch.int32, (640, 161)),
         ("up_input_norm", torch.bfloat16, (2560,)),
         ("up_output_norm", torch.bfloat16, (640,)),
         ("down_assignments", torch.int32, (2560, 41)),
         ("down_input_norm", torch.bfloat16, (640,)),
         ("down_output_norm", torch.bfloat16, (2560,)))


def payload(rows, width, bank, dtype):
    lanes = torch.arange(width, dtype=torch.int32, device=rows.device)
    return ((rows.to(torch.int32)[:, None] * 131 + lanes) % 251 + bank * 17 + 1).to(dtype)


def validate(destinations, owners):
    owners = owners.to("cuda:0")
    for bank, destination in enumerate(destinations):
        flat = destination.reshape(9000, -1)
        for start in range(0, 9000, 128):
            selected = owners[start:start + 128]
            expected = payload(selected, flat.shape[1], bank, destination.dtype)
            expected[selected < 0] = -1
            assert torch.equal(flat[start:start + 128].view(torch.uint8), expected.view(torch.uint8)), \
                ("copied or untouched bytes differ", BANKS[bank][0], start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--counts", nargs="+", type=int, choices=[16, 80, 128, 512], default=[16, 80, 128, 512])
    parser.add_argument("--threads", nargs="+", type=int, choices=[256, 512, 1024], default=[256, 512, 1024])
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--index-dtype", choices=["int32", "int64"], default="int32")
    parser.add_argument("--count-mode", choices=["tensor", "all"], default="tensor")
    args = parser.parse_args()
    assert args.samples > 0 and args.warmup > 0
    torch.set_num_threads(4)
    from bigrabbit.kernel.fast_index_copy import fast_index_copy_multi_jit

    sources, destinations, row_bytes = [], [], []
    for bank, (_, dtype, shape) in enumerate(BANKS):
        source = torch.empty((512, *shape), dtype=dtype, pin_memory=True)
        source.reshape(512, -1).copy_(payload(torch.arange(512), source[0].numel(), bank, dtype))
        sources.append(source)
        destinations.append(torch.empty((9000, *shape), dtype=dtype, device="cuda:0"))
        row_bytes.append(source[0].numel() * source.element_size())
    assert sum(row_bytes) == 1263360 and all(size % 16 == 0 for size in row_bytes)
    metadata = [torch.tensor(values, dtype=torch.int64, device="cuda:0") for values in
                ([bank.data_ptr() for bank in destinations], [bank.data_ptr() for bank in sources], row_bytes)]
    index_dtype = getattr(torch, args.index_dtype)
    records = []
    for count in args.counts:
        plans = []
        for sample in range(args.warmup + args.samples):
            position = torch.arange(count, dtype=torch.int64) + sample * count
            src, dst = position * 73 % 512, position * 17 % 9000
            plans.append((src, dst, src.to("cuda:0", dtype=index_dtype), dst.to("cuda:0", dtype=index_dtype)))
        num_indices = torch.tensor([count], dtype=torch.int64, device="cuda:0") if args.count_mode == "tensor" else None
        for threads in args.threads:
            for destination in destinations:
                destination.fill_(-1)
            owners = torch.full((9000,), -1, dtype=torch.int64)
            torch.cuda.synchronize()
            samples, loads = [], []
            for sample, (src, dst, src_gpu, dst_gpu) in enumerate(plans):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                fast_index_copy_multi_jit(*metadata, dst_gpu, src_gpu, num_indices,
                                         num_threads=threads, blocks_per_bank=8)
                end.record()
                end.synchronize()
                owners[dst] = src
                if sample >= args.warmup:
                    samples.append(start.elapsed_time(end))
                    loads.append({"wall_time": time.time(), "load": os.getloadavg()})
            validate(destinations, owners)
            transferred = count * sum(row_bytes)
            record = {"rows": count, "threads": threads, "blocks_per_bank": 8, "bytes_per_call": transferred,
                      "samples_ms": samples, "total_ms": sum(samples),
                      "median_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples),
                      "aggregate_GBps": transferred * len(samples) / (sum(samples) * 1e6),
                      "sample_GBps": [transferred / (value * 1e6) for value in samples],
                      "copied_destination_rows": int((owners >= 0).sum()),
                      "untouched_destination_rows": int((owners < 0).sum()), "all_destination_bytes_correct": True,
                      "host_load": loads}
            records.append(record)
            print(json.dumps(record), flush=True)
    with open(args.output, "w") as output:
        json.dump({"scope": "operator bandwidth diagnostic only; never waives whole-service gate",
                   "timing": "CUDA events around one public call on the same current stream; warmed JIT; validation excluded",
                   "source_plan": "(73*(lane+sample*count))%512; same rotating plans for every thread count",
                   "destination_plan": "(17*(lane+sample*count))%9000; same plans for every thread count",
                   "cache_limit": "16-row plans rotate disjoint source rows; larger tested calls exceed GPU L2; no cache-residency assumption is measured",
                   "distribution": "synthetic supported counts16/80/128/512, not an observed restoration-frequency distribution",
                   "gpu": torch.cuda.get_device_name(0), "settings": vars(args),
                   "source_bytes": sum(row_bytes) * 512, "destination_bytes": sum(row_bytes) * 9000,
                   "banks": [{"name": name, "dtype": str(dtype), "shape_per_row": shape, "bytes_per_row": size}
                             for (name, dtype, shape), size in zip(BANKS, row_bytes)], "cases": records}, output, indent=2)


if __name__ == "__main__":
    main()
