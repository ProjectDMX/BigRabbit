"""Run the offline CLI in fresh processes. Never mix model sizes or graph fallback samples."""

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

MODES = ("resident-eager", "resident-graph", "streamed-sync", "streamed-eager",
         "streamed-cyclic", "streamed-graph")


def summarize(samples):
    result = {}
    for mode in MODES:
        rows = [s for s in samples if s["requested_execution"] == mode]
        if not rows:
            continue
        good = [r for r in rows if r["ok"]]
        warm = [r for r in good if r["trial"] > 0]
        result[mode] = {
            "cold_process_s": rows[0]["process_s"] if rows[0]["ok"] else None,
            "successful_repeats": len(warm),
            "failed_trials": len(rows) - len(good),
        }
        if not warm:
            continue
        median = statistics.median
        result[mode].update(
            repeat_process_s=median(r["process_s"] for r in warm),
            forward_ms=median(median(r["forward_ms"][1:]) for r in warm if len(r["forward_ms"]) > 1)
            if all(len(r["forward_ms"]) > 1 for r in warm) else None,
            graph_setup_ms=median(round(1e9 * (r.get("warmup_s", 0) + r.get("capture_s", 0))) for r in warm) / 1e6,
            forwards=warm[0]["forwards"],
        )
    graph = result.get("streamed-graph", {})
    resident = result.get("resident-graph", {})
    eager = result.get("streamed-cyclic", {})
    if graph.get("forward_ms") and resident.get("forward_ms"):
        graph["overhead_fraction"] = graph["forward_ms"] / resident["forward_ms"] - 1
    if graph.get("forward_ms") and eager.get("forward_ms"):
        saved = eager["forward_ms"] - graph["forward_ms"]
        graph["break_even_forwards"] = math.ceil(graph["graph_setup_ms"] / saved) if saved > 0 else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-format", choices=("mp4", "webm"), default="mp4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("request", nargs=argparse.REMAINDER, help="-- followed by br video flags, including --vae-dtype, "
                        "--disable-tf32, --noise-file and --validate-schedule")
    args = parser.parse_args()
    if not args.request or args.request[0] != "--" or args.repeats < 0:
        parser.error("use -- before the video options and a nonnegative repeat count")
    args.results.mkdir(parents=True, exist_ok=False)
    samples = []
    for trial in range(args.repeats + 1):
        for mode in args.modes:
            stem = args.results / f"{mode}-{trial}"
            metrics = stem.with_suffix(".json")
            output = stem.with_suffix("." + args.output_format)
            cmd = [sys.executable, "-m", "bigrabbit.cli", "video", *args.request[1:],
                   "--output", str(output), "--execution", mode, "--metrics", str(metrics)]
            with stem.with_suffix(".log").open("w") as log:
                start = time.perf_counter()
                run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                duration = time.perf_counter() - start
            row = json.loads(metrics.read_text()) if metrics.exists() else {}
            ok = (run.returncode == 0 and output.is_file() and output.stat().st_size > 0
                  and row.get("execution") == mode and "fallback" not in row and row.get("forwards", 0) > 0)
            row.update(trial=trial, requested_execution=mode, process_s=duration, ok=ok,
                       exit_code=run.returncode, command=cmd)
            samples.append(row)
            with (args.results / "samples.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            (args.results / "summary.json").write_text(json.dumps(summarize(samples), indent=2) + "\n")
            print(stem, "OK" if ok else "FAILED", round(duration, 2), flush=True)
    return int(any(not s["ok"] for s in samples))


if __name__ == "__main__":
    sys.exit(main())
