#!/usr/bin/env python3
"""Source-blind old Triton candidate: bounded cold calls, FP64 error and graph replay."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fixture(m, n=2560, k=2560, dtype="bfloat16", act=None, gap=0):
    return {"m": m, "n": n, "k": k, "dtype": dtype, "act": act, "gap": gap,
            "act_scale": 0.25 if act else 1.0}


def name(case):
    return "-".join(str(case[k]) for k in ("m", "n", "k", "dtype", "act", "gap", "act_scale"))


def family(case):
    return tuple((k, v) for k, v in case.items() if k != "m")


def matrix():
    cases = [fixture(m) for m in (*range(1, 10), 16, 32, 64, 65, 128, 288, 1152)]
    for dtype in ("float16", "float32"):
        cases += [fixture(m, dtype=dtype, gap=16 if m == 65 else 0) for m in (1, 8, 65)]
    for dtype in ("float16", "bfloat16", "float32"):
        cases += [fixture(65, 10240, 320, dtype, "silu", 16),
                  fixture(65, 2560, 640, dtype, "silu_mul", 16)]
    return cases + [fixture(65, 336, 10240, gap=16), fixture(288, 248320, 2560)]


def error_metrics(torch, output, a, weight, scale, case):
    x = a.double()
    if case["act"] == "silu":
        x = torch.nn.functional.silu(x * case["act_scale"])
    elif case["act"] == "silu_mul":
        x = torch.nn.functional.silu(x[:, :case["k"]]) * x[:, case["k"]:]
    squared_error = squared_reference = max_abs = max_relative = zero_max_abs = 0.0
    worst_reference = 0.0
    worst_index = [0, 0]
    for start in range(0, case["n"], 1024):
        stop = min(case["n"], start + 1024)
        decoded = weight[start:stop].double() * scale[start:stop, None].double()
        reference = x @ decoded.T
        delta = output[:, start:stop].double() - reference
        absolute = delta.abs()
        value = float(absolute.max().item())
        if value > max_abs:
            offset = int(absolute.argmax().item())
            row, column = divmod(offset, stop - start)
            worst_reference = float(reference[row, column].item())
            worst_index = [row, start + column]
            max_abs = value
        squared_error += float(delta.square().sum().item())
        squared_reference += float(reference.square().sum().item())
        nonzero = reference != 0
        if bool(nonzero.any().item()):
            max_relative = max(max_relative, float((absolute[nonzero] / reference[nonzero].abs()).max().item()))
        if bool((~nonzero).any().item()):
            zero_max_abs = max(zero_max_abs, float(absolute[~nonzero].max().item()))
    rounded = torch.tensor(abs(worst_reference), dtype=output.dtype)
    ulp = float((torch.nextafter(rounded, torch.tensor(float("inf"), dtype=output.dtype)).double() - rounded.double()).item())
    return {"max_abs": max_abs, "rms": math.sqrt(squared_error / output.numel()),
            "relative_l2": math.sqrt(squared_error / squared_reference) if squared_reference else None,
            "max_relative_nonzero": max_relative, "zero_reference_max_abs": zero_max_abs,
            "worst_index": worst_index, "worst_reference": worst_reference,
            "rounded_worst_reference_magnitude": float(rounded.item()), "one_output_ulp_at_worst": ulp}


def worker(config_path):
    config = json.loads(config_path.read_text())
    directory = config_path.parent
    case = config["fixture"]
    progress = directory / "progress.json"
    result = {"status": "ERROR", "fixture": case, "mode": config["mode"], "seed": config["seed"]}
    result["output_source"] = "chunked8" if config["mode"] == "chunked8" else "full"

    def phase(label):
        write(progress, {"phase": label, "started_monotonic": time.monotonic()})

    try:
        phase("import")
        started = time.perf_counter()
        sys.path.insert(0, str(Path(config["source"]) / "python"))
        import torch
        from bigrabbit.kernel.triton.fp8_pertensor_linear import _gemv
        from bigrabbit.kernel.triton.e4m3_compat import e4m3_kernel_view
        result["import_seconds"] = time.perf_counter() - started
        phase("input_preparation")
        started = time.perf_counter()
        dtype = getattr(torch, case["dtype"])
        width = case["k"] * (2 if case["act"] == "silu_mul" else 1)
        generator = torch.Generator(device="cpu").manual_seed(config["seed"])
        storage = torch.randn((case["m"], width + case["gap"]), generator=generator, dtype=torch.float32).to(dtype).cuda()
        a = storage[:, :width]
        generator.manual_seed(config["seed"] + 1)
        weight = (torch.randn((case["n"], case["k"]), generator=generator, dtype=torch.float32) * 0.125).to(torch.float8_e4m3fn).cuda()
        kernel_weight = e4m3_kernel_view(weight)
        scale = (torch.linspace(0.5, 1.5, case["n"], dtype=torch.float32) / math.sqrt(case["k"])).cuda()
        original_a, original_weight, original_scale = storage.clone(), weight.view(torch.uint8).clone(), scale.clone()
        torch.cuda.synchronize()
        result["input_preparation_seconds"] = time.perf_counter() - started
        result["runtime"] = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                             "affinity": sorted(os.sched_getaffinity(0)), "input_stride": list(a.stride()),
                             "kernel_weight_dtype": str(kernel_weight.dtype),
                             "triton_cache": os.environ["TRITON_CACHE_DIR"], "cuda_cache": os.environ["CUDA_CACHE_PATH"]}
        write(directory / "preparation.json", result)

        def full(value):
            return _gemv(value, kernel_weight, scale, dtype, act=case["act"], act_scale=case["act_scale"], path="triton", decode=True)

        def chunks():
            return torch.cat([full(a[start:start + 8]) for start in range(0, case["m"], 8)])

        with torch.inference_mode():
            phase("first_call")
            started = time.perf_counter()
            output = chunks() if config["mode"] == "chunked8" else full(a)
            torch.cuda.synchronize()
            result["first_synchronized_call_seconds"] = time.perf_counter() - started
            phase("post_call_checks")
            write(directory / "call-complete.json", result)
            assert output.shape == (case["m"], case["n"]) and output.dtype == dtype
            assert bool(torch.isfinite(output).all().item()), "Nonfinite output"
            assert torch.equal(storage, original_a), "Input or row gap was modified"
            assert torch.equal(weight.view(torch.uint8), original_weight), "Weight was modified"
            assert torch.equal(scale, original_scale), "Weight scale was modified"
            if config["mode"] == "witness":
                phase("chunk_witness")
                chunked = chunks()
                torch.cuda.synchronize()
                result["chunked_equals_full_bits"] = torch.equal(output.contiguous().view(torch.uint8), chunked.contiguous().view(torch.uint8))
                assert result["chunked_equals_full_bits"], "Chunked old output differs from full old output"
                del chunked
            if config["mode"] != "chunked8":
                phase("warm_timing")
                second = full(a)
                assert second.data_ptr() != output.data_ptr() and output.data_ptr() != a.data_ptr(), "Output is not fresh"
                if case["m"] <= 9:
                    for _ in range(5):
                        second = full(a)
                    torch.cuda.synchronize()
                    rounds = []
                    for _ in range(5):
                        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        started = time.perf_counter()
                        begin.record()
                        for _ in range(100):
                            second = full(a)
                        end.record()
                        end.synchronize()
                        rounds.append({"gpu_us": begin.elapsed_time(end) * 10,
                                       "wall_us": (time.perf_counter() - started) * 10000})
                    result["small_m_timing_report_only"] = rounds
                del second
                phase("graph")
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = full(a)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(output, captured), "Graph differs from eager"
                assert torch.equal(storage, original_a), "Graph modified its input"
                a.mul_(0.5)
                changed_storage = storage.clone()
                changed = full(a)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(changed, captured), "Graph did not reproduce changed-input eager output"
                assert torch.equal(storage, changed_storage), "Changed-input graph modified its input"
                storage.copy_(original_a)
                torch.cuda.synchronize()
                result["graph_original_and_changed_input"] = True
            phase("fp64_reference")
            result["error"] = error_metrics(torch, output, a, weight, scale, case)
            assert torch.equal(storage, original_a) and torch.equal(weight.view(torch.uint8), original_weight) and torch.equal(scale, original_scale)
        result["status"] = "PASS"
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
    write(directory / "result.json", result)


def run_worker(args, source, role, case, mode, cold=False):
    directory = args.output / "runs" / role / (name(case) + "-" + mode + ("-cold" if cold else ""))
    directory.mkdir(parents=True)
    cache = directory / "cache" if cold else args.output / "numeric-cache" / role
    for component in ("triton", "cuda"):
        (cache / component).mkdir(parents=True, exist_ok=not cold)
    config = {"source": str(source.resolve()), "fixture": case, "mode": mode, "seed": args.seed}
    write(directory / "config.json", config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu_spec,
               TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"))
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "config.json")],
                                   stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        deadline = time.monotonic() + 120
        phase_seen = None
        while process.poll() is None:
            progress = directory / "progress.json"
            if progress.exists():
                state = json.loads(progress.read_text())
                if state["phase"] != phase_seen:
                    phase_seen = state["phase"]
                    deadline = state["started_monotonic"] + 120
            if time.monotonic() >= deadline:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                preparation = directory / "preparation.json"
                result = json.loads(preparation.read_text()) if preparation.exists() else {}
                result.update(status="TIMEOUT", fixture=case, mode=mode, phase=phase_seen,
                              right_censored_seconds=120, artifacts_preserved=str(directory))
                write(directory / "timeout.json", result)
                return result
            time.sleep(0.1)
    result_file = directory / "result.json"
    result = (json.loads(result_file.read_text()) if result_file.exists() else
              {"status": "ERROR", "fixture": case, "mode": mode, "exit_code": process.returncode})
    result["artifacts"] = str(directory)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--gpu-spec")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.baseline, args.candidate, args.gpu_spec, args.output)):
        parser.error("Need --baseline, --candidate, --gpu-spec and --output")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Output directory must be empty; existing artifacts are retained")
    report = {"complete": False, "seed": args.seed, "forced_path": "triton", "decode": True,
              "source_revisions": {role: subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
                                   for role, source in (("baseline", args.baseline), ("candidate", args.candidate))},
              "cold": [], "chunk_witnesses": [], "cells": []}
    old, new, chunk_families = {}, {}, {}
    try:
        for case in (fixture(1152), fixture(288, 248320, 2560)):
            before = run_worker(args, args.baseline, "baseline", case, "full", cold=True)
            after = run_worker(args, args.candidate, "candidate", case, "full", cold=True)
            cold = {"fixture": case, "baseline": before, "candidate": after}
            if after["status"] == "PASS":
                if before["status"] == "PASS":
                    cold["candidate_over_baseline"] = after["first_synchronized_call_seconds"] / before["first_synchronized_call_seconds"]
                elif before["status"] == "TIMEOUT" and before["phase"] == "first_call":
                    cold["candidate_over_baseline_upper_bound"] = after["first_synchronized_call_seconds"] / 120
                    cold["speedup_lower_bound"] = 120 / after["first_synchronized_call_seconds"]
            report["cold"].append(cold)
            old[name(case)], new[name(case)] = before, after
            if after["status"] != "PASS":
                report["cold_candidate_completed"] = False
                raise SystemExit("Candidate cold case failed; artifacts retained, later cases not launched")
            if before["status"] == "TIMEOUT" and before["phase"] == "first_call":
                witnesses = []
                for m in (9, 16, 65):
                    witness = dict(case, m=m)
                    result = run_worker(args, args.baseline, "baseline", witness, "witness")
                    witnesses.append(result)
                    old[name(witness)] = result
                report["chunk_witnesses"].append({"family": dict(family(case)), "results": witnesses})
                chunk_families[family(case)] = all(r.get("chunked_equals_full_bits") and r["status"] == "PASS" for r in witnesses)
            write(args.output / "summary.json", report)
        for case in matrix():
            key, group = name(case), family(case)
            if group in chunk_families and case["m"] > 65:
                before = (run_worker(args, args.baseline, "baseline", case, "chunked8") if chunk_families[group] else
                          {"status": "UNPROVEN", "reason": "Old full/chunked witnesses did not establish bit identity"})
            else:
                before = old.get(key) or run_worker(args, args.baseline, "baseline", case, "full")
            after = new.get(key) or run_worker(args, args.candidate, "candidate", case, "full")
            cell = {"fixture": case, "baseline": before, "candidate": after, "passed": False}
            if before["status"] == after["status"] == "PASS":
                limit = before["error"]["max_abs"] + after["error"]["one_output_ulp_at_worst"]
                cell.update(max_abs_limit=limit, passed=after["error"]["max_abs"] <= limit,
                            baseline_output_source=before["output_source"])
                if "small_m_timing_report_only" in before and "small_m_timing_report_only" in after:
                    cell["small_m_gpu_ratio_report_only"] = statistics.median(r["gpu_us"] for r in after["small_m_timing_report_only"]) / statistics.median(r["gpu_us"] for r in before["small_m_timing_report_only"])
            report["cells"].append(cell)
            write(args.output / "summary.json", report)
            print(json.dumps({"fixture": key, "baseline": before["status"], "candidate": after["status"], "numerical_pass": cell["passed"]}), flush=True)
        report["complete"] = True
        report["numerical_pass"] = all(c["passed"] for c in report["cells"])
        report["cold_candidate_completed"] = all(c["candidate"]["status"] == "PASS" for c in report["cold"])
        report["service_gate"] = "unchanged; cold absolute times and small-M timings are reported without a new percentage gate"
    finally:
        write(args.output / "summary.json", report)
    raise SystemExit(0 if report["numerical_pass"] and report["cold_candidate_completed"] else 1)


if __name__ == "__main__":
    main()
