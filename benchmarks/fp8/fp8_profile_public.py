"""Diagnostic CUDA trace of five public FP8 calls; timings are not acceptance results."""

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch

from fp8_numeric import operands


def aggregate(events, time_field):
    groups = {}
    for event in events:
        row = groups.setdefault((event.device_index, event.name),
                                {"device": event.device_index, "name": event.name,
                                 "count": 0, "total_us": 0.0, "max_us": 0.0})
        duration = getattr(event, time_field)
        row.update(count=row["count"] + 1, total_us=row["total_us"] + duration,
                   max_us=max(row["max_us"], duration))
    return sorted(groups.values(), key=lambda row: row["total_us"], reverse=True)


def gpu_state(device):
    fields = ("index,uuid,name,driver_version,pstate,temperature.gpu,clocks.current.sm,"
              "clocks.current.memory,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used")
    command = ["nvidia-smi", "--id=" + device, "--query-gpu=" + fields, "--format=csv"]
    begin = time.time()
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    return {"wall_time_begin": begin, "wall_time_end": time.time(), "command": command,
            "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=48)
    parser.add_argument("--n", type=int, default=2560)
    parser.add_argument("--k", type=int, default=6144)
    parser.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--select", action="store_true", required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sustain-seconds", type=float, default=0.0)
    parser.add_argument("--smi-device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from bigrabbit.kernel.triton.fp8_pertensor_linear import (
        fp8_pertensor_linear, gemv_report, recording, select_gemv_paths)

    device = torch.device(args.device)
    x, weight, scale, _, _ = operands(args.rows, args.n, args.k,
        113 + args.rows + args.n + args.k, device, False, False, "w8a16", compute_reference=False)
    torch.save({"x": x.cpu(), "weight": weight.cpu(), "weight_scale": scale.cpu(),
                "bias": None, "input_scale": None, "x_stride": x.stride()}, args.snapshot)
    kwargs = {"input_scale": None}
    if "decode" in inspect.signature(fp8_pertensor_linear).parameters:
        kwargs["decode"] = args.phase == "decode"
    with recording():
        fp8_pertensor_linear(x, weight, scale, **kwargs)
    select_gemv_paths(math.inf, lambda tensor: None, rows=[args.rows], per_call=0.0)
    for _ in range(5):
        fp8_pertensor_linear(x, weight, scale, **kwargs)
    torch.cuda.synchronize(device)
    sustain_calls, sustain_begin = 0, time.perf_counter()
    while time.perf_counter() - sustain_begin < args.sustain_seconds:
        for _ in range(32):
            fp8_pertensor_linear(x, weight, scale, **kwargs)
        sustain_calls += 32
        torch.cuda.synchronize(device)
    sustain_elapsed = time.perf_counter() - sustain_begin
    state_before = gpu_state(args.smi_device)
    memory_before = {"allocated": torch.cuda.memory_allocated(device),
                     "reserved": torch.cuda.memory_reserved(device)}
    torch.cuda.reset_peak_memory_stats(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA], profile_memory=True) as profile:
        for _ in range(5):
            fp8_pertensor_linear(x, weight, scale, **kwargs)
        torch.cuda.synchronize(device)
    state_after = gpu_state(args.smi_device)
    events = profile.events()
    selected = next(row for row in gemv_report()["selected"] if row["n"] == args.n and row["k"] == args.k)
    paths = selected.get("prefill_paths", selected["paths"]) if args.phase == "prefill" else selected["paths"]
    result = {"diagnostic_only": True, "rows": args.rows, "n": args.n, "k": args.k,
              "phase": args.phase, "dtype": str(x.dtype), "stride": x.stride(), "bias": False,
              "inputs_snapshot": str(args.snapshot), "cuda_device": str(device),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "sustain_seconds_requested": args.sustain_seconds, "sustain_seconds_elapsed": sustain_elapsed,
              "sustain_calls": sustain_calls, "gpu_state_before": state_before, "gpu_state_after": state_after,
              "warm_calls": 5, "profiled_calls": 5, "selected_path": next(path for row, path in paths.items() if int(row) == args.rows),
              "selection": selected, "cuda_operations": aggregate(
                  [event for event in events if event.device_type.name == "CUDA"], "device_time_total"),
              "cuda_runtime_apis_cpu_time": aggregate([event for event in events if
                  event.device_type.name == "CPU" and event.name.startswith(("cuda", "cu"))], "cpu_time_total"),
              "memory_before": memory_before, "memory_after": {"allocated": torch.cuda.memory_allocated(device),
                  "reserved": torch.cuda.memory_reserved(device), "peak_allocated": torch.cuda.max_memory_allocated(device)},
              "memory_events": [{"name": event.name, "self_device_bytes": event.self_device_memory_usage}
                                for event in events if event.self_device_memory_usage]}
    assert result["cuda_operations"], "profiler returned no CUDA events; diagnostic unavailable"
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
