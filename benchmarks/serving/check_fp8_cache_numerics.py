"""Compare selected/restored FP8 outputs with fixed bytes in fresh processes.

Run after serving exits, with one GPU visible. --outputdir must be new.
Only the supplied public FP8 APIs are used. Cold outputs are taken after kernel
selection, never from the earlier recording forwards. Both eager outputs and
CUDA Graph replay outputs are compared bit for bit; failures are retained.

From an installed checkout, after making exactly one GPU visible:
    python benchmarks/serving/check_fp8_cache_numerics.py --outputdir /tmp/fp8-numerics-new
CPU-only comparison of existing reports/tensors, preserving the original files:
    python benchmarks/serving/check_fp8_cache_numerics.py --outputdir /tmp/fp8-numerics-new --compare-only
The 15 fixed cases use 6.25 MiB of FP8 weights per process; the limit is 100 MiB.
This isolates linear-kernel/Graph behavior and does not establish full-model
generation equivalence or TP2 correctness.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


SPECS = [
    (128, 2560, None, 2560),
    (512, 2560, None, 2560),
    (10240, 320, "silu", 320),
    (10240, 320, "silu", 336),
    (2560, 640, "silu_mul", 1280),
]
ROWS = [1, 8, 64]
WEIGHT_LIMIT = 100 * 1024 * 1024


def write_inputs(directory):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(20261103)
    weights, scales, cases = [], [], []
    indices = {}
    for n, k, act, lda in SPECS:
        key = (n, k, act)
        if key not in indices:
            indices[key] = len(weights)
            weights.append(torch.randn(n, k, generator=generator).clamp(-2, 2).to(torch.float8_e4m3fn))
            scales.append(torch.linspace(0.02, 0.2, n, dtype=torch.float32))
        for m in ROWS:
            cases.append({
                "id": f"n{n}_k{k}_{act}_m{m}_lda{lda}",
                "n": n, "k": k, "act": act, "m": m, "lda": lda,
                "weight_index": indices[key],
                "storage": torch.randn(m, lda, generator=generator).to(torch.bfloat16),
            })
    weight_bytes = sum(weight.numel() * weight.element_size() for weight in weights)
    assert weight_bytes <= WEIGHT_LIMIT, "Weight allocation exceeds 100 MiB per process"
    torch.save({"weights": weights, "scales": scales, "cases": cases}, directory / "inputs.pt")
    return weight_bytes


def worker(directory, label, selection_seconds):
    import torch
    import torch.distributed as dist
    from bigrabbit.kernel.triton.fp8_pertensor_linear import (
        fp8_pertensor_linear,
        gemv_report,
        prepare_gemv_cache,
        recording,
        select_gemv_paths,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one GPU must be visible")
    torch.cuda.set_device(0)
    dist.init_process_group(
        "gloo", init_method=(directory / f"{label}.rendezvous").as_uri(), rank=0, world_size=1
    )
    prepare_gemv_cache(dist.group.WORLD)
    fixture = torch.load(directory / "inputs.pt", map_location="cpu", weights_only=True)
    weight_bytes = sum(t.numel() * t.element_size() for t in fixture["weights"])
    assert weight_bytes <= WEIGHT_LIMIT, "Weight allocation exceeds 100 MiB per process"
    weights = [tensor.cuda() for tensor in fixture["weights"]]
    scales = [tensor.cuda() for tensor in fixture["scales"]]
    calls = []
    for case in fixture["cases"]:
        storage = case["storage"].cuda()
        width = 2 * case["k"] if case["act"] == "silu_mul" else case["k"]
        x = storage[:, :width]
        assert x.stride() == (case["lda"], 1)
        index = case["weight_index"]
        calls.append((case, x, weights[index], scales[index]))

    def forward(call):
        case, x, weight, scale = call
        return fp8_pertensor_linear(x, weight, scale, input_act=case["act"])

    with recording():
        for call in calls:
            forward(call)
    torch.cuda.synchronize()
    changed = select_gemv_paths(
        time.monotonic() + selection_seconds, lambda tensor: None, rows=ROWS, per_call=0.0
    )
    assert changed is not None, "No calls were registered for selection"
    outputs = {}
    information = {
        "label": label,
        "weight_bytes": weight_bytes,
        "selection_changed": changed,
        "report": gemv_report(),
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    (directory / f"{label}.json").write_text(json.dumps(information, indent=2) + "\n")
    for call in calls:
        case = call[0]
        print(f"Comparing selected output: {case['id']}", flush=True)
        eager = forward(call).detach().cpu()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward(call)
            forward(call)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward(call)
        graph.replay()
        torch.cuda.synchronize()
        replay = captured.detach().cpu()
        assert eager.shape == replay.shape == (case["m"], case["n"])
        assert eager.dtype == replay.dtype == torch.bfloat16
        outputs[case["id"]] = {"eager": eager, "graph": replay}
    torch.save(outputs, directory / f"{label}-outputs.pt")
    information["report"] = gemv_report()
    information["cases"] = list(outputs)
    (directory / f"{label}.json").write_text(json.dumps(information, indent=2) + "\n")
    dist.destroy_process_group()


def run_worker(directory, label, arguments):
    environment = dict(os.environ, XDG_CACHE_HOME=str(directory / "cache"))
    command = [sys.executable, str(Path(__file__).resolve()), "--outputdir", str(directory),
               "--worker", label, "--selection-seconds", str(arguments.selection_seconds)]
    with (directory / f"{label}.log").open("w") as log:
        process = subprocess.Popen(command, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=arguments.process_timeout)
            if returncode != 0:
                raise RuntimeError(f"{label} process exited with {returncode}; inspect {label}.log")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def path_map(records):
    return {(entry["n"], entry["k"], entry["act"], int(row)): path
            for entry in records for row, path in entry["paths"].items()}


def compare(directory):
    import torch

    cold = json.loads((directory / "cold.json").read_text())
    warm = json.loads((directory / "warm.json").read_text())
    cold_report, warm_report = cold["report"], warm["report"]
    report_errors = []

    def check_report(condition, message):
        if not condition:
            report_errors.append(message)

    check_report(cold_report["restored"] == [] and cold_report["selected"], "Cold selection was not cold")
    check_report(cold_report["seconds"] > 0, "Cold selection reports no measurement time")
    check_report(cold_report["uncovered"] == [], "Cold selection left uncovered calls")
    check_report(warm_report["selected"] == [] and warm_report["seconds"] == 0, "Warm run measured choices")
    check_report(warm_report["uncovered"] == [], "Warm cache left uncovered calls")
    expected = {(n, k, act, m) for n, k, act, lda in SPECS for m in ROWS}
    selected, restored = path_map(cold_report["selected"]), path_map(warm_report["restored"])
    check_report(expected <= selected.keys() and expected <= restored.keys(), "A fixture choice is missing")
    check_report(all(selected.get(key) == value for key, value in restored.items()), "Restored paths changed")
    cold_outputs = torch.load(directory / "cold-outputs.pt", map_location="cpu", weights_only=True)
    warm_outputs = torch.load(directory / "warm-outputs.pt", map_location="cpu", weights_only=True)
    assert cold_outputs.keys() == warm_outputs.keys(), "Output fixtures differ"
    comparisons = []
    for case, values in cold_outputs.items():
        repeated = warm_outputs[case]
        pairs = [
            ("cold_vs_warm_eager", values["eager"], repeated["eager"]),
            ("cold_vs_warm_graph", values["graph"], repeated["graph"]),
            ("cold_eager_vs_graph", values["eager"], values["graph"]),
            ("warm_eager_vs_graph", repeated["eager"], repeated["graph"]),
        ]
        for label, left, right in pairs:
            finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
            differences = left.view(torch.int16) != right.view(torch.int16)
            comparisons.append({
                "case": case, "comparison": label,
                "bitwise_equal": not bool(differences.any()), "finite": finite,
                "different_elements": int(differences.sum()),
                "max_absolute_difference": float((left.float() - right.float()).abs().max()),
            })
    numerical_passed = all(item["bitwise_equal"] and item["finite"] for item in comparisons)
    result = {
        "passed": not report_errors and numerical_passed,
        "report_errors": report_errors,
        "numerical_passed": numerical_passed,
        "weight_bytes_per_process": cold["weight_bytes"],
        "cases": len(cold_outputs), "cold_tuning_seconds": cold_report["seconds"],
        "warm_tuning_seconds": warm_report["seconds"], "comparisons": comparisons,
    }
    (directory / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    failures = report_errors + ([] if numerical_passed else ["Numerical difference; retained outputs"])
    assert result["passed"], "; ".join(failures) + "; inspect comparison.json"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputdir", type=Path, required=True)
    parser.add_argument("--selection-seconds", type=float, default=300)
    parser.add_argument("--process-timeout", type=float, default=900)
    parser.add_argument("--worker", choices=("cold", "warm"))
    parser.add_argument("--compare-only", action="store_true")
    arguments = parser.parse_args()
    directory = arguments.outputdir.resolve()
    if arguments.compare_only:
        result = compare(directory)
        print(json.dumps({key: value for key, value in result.items() if key != "comparisons"}, indent=2))
    elif arguments.worker:
        worker(directory, arguments.worker, arguments.selection_seconds)
    else:
        directory.mkdir(parents=True, exist_ok=False)
        try:
            write_inputs(directory)
            for label in ("cold", "warm"):
                run_worker(directory, label, arguments)
            result = compare(directory)
            print(json.dumps({key: value for key, value in result.items() if key != "comparisons"}, indent=2))
        except BaseException as error:
            (directory / "failure.json").write_text(json.dumps({
                "type": type(error).__name__, "message": str(error)
            }, indent=2) + "\n")
            raise
