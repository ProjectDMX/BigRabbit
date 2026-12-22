"""CPU safety gate, optional isolated GPU suite, and per-run reports."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import distribution
from pathlib import Path
from xml.etree import ElementTree

from scripts.safety_live import run_live
from scripts.safety_server import server

ROOT = Path(__file__).resolve().parents[1]


def cpu_gate(folder, metrics):
    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if not k.startswith("BIGRABBIT_TEST_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    metrics.update(
        passed=False,
        fuzz_seeds=int(env.get("SAFESERVE_FUZZ_SEEDS", "200")),
        fuzz_start=int(env.get("SAFESERVE_FUZZ_START", "0")),
    )
    xml = folder / "pytest.xml"
    with (folder / "cpu.log").open("w") as log:
        for cmd in (
            ["ruff", "check", "--select", "E9,F63,F7,F82", "."],
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-m",
                "not slow and not needs_weights",
                "tests/third_party/test_safeserve_package.py",
                "tests/server/test_tool_decisions.py",
                "tests/integration/safety",
                "-o",
                "junit_family=legacy",
                f"--junitxml={xml}",
            ],
        ):
            subprocess.run(
                cmd, cwd=ROOT, check=True, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180
            )
    suite = ElementTree.parse(xml).find("testsuite")
    skipped = int(suite.get("skipped"))
    metrics.update(
        tests=int(suite.get("tests")) - skipped, skipped=skipped, seconds=round(time.monotonic() - start, 3)
    )
    properties = suite.findall(".//property")
    for key in ("fuzz_seeds", "fuzz_start", "blas_threads"):
        (value,) = [int(p.get("value")) for p in properties if p.get("name") == key]
        if value != metrics.get(key, 1):
            raise ValueError(f"Unexpected {key}: {value}")
        metrics[key] = value
    timings = [float(p.get("value")) for p in properties if p.get("name") == "a60_ms"]
    if len(timings) != 2 or not all(0 < t < 1500 for t in timings):
        raise ValueError(f"Invalid A60 evaluation times: {timings}")
    metrics.update(a60_ms=round(max(timings), 3), passed=True)


def summary(report):
    cpu, gpu = report["cpu"], report.get("live", {})
    lines = [
        f"# Continuous safety {'PASS' if report['passed'] else 'FAIL'}",
        f"Big-Rabbit `{report['bigrabbit']}` · SafeServe `{report['safeserve']}`",
        (
            f"CPU {'PASS' if cpu.get('passed') else 'FAIL'} · {cpu.get('tests', '?')} passed · "
            f"{cpu.get('fuzz_seeds', '?')} seeds from {cpu.get('fuzz_start', '?')} · "
            f"A60 {cpu.get('a60_ms', 'n/a')} ms · BLAS {cpu.get('blas_threads', '?')} thread(s)"
        ),
    ]
    if "safeserve_commit" in report:
        lines.insert(2, f"SafeServe commit `{report['safeserve_commit']}`")
    if gpu:
        lines.append(
            f"GPU {gpu.get('gpu')} · {gpu.get('model')} · guard {gpu.get('guard')} · "
            f"post-run {gpu.get('after_mib', '?')} MiB"
        )
        if "fpr" in gpu:
            lines.append(
                f"FPR {gpu['fpr']:.1%} · attention TPR {gpu['tpr']:.1%} · p95 {gpu['p95_latency_s']:.3f} s · "
                f"max chunk gap {gpu['max_chunk_gap_s']:.4f} s · max commit gap "
                f"{gpu['max_commit_gap_s']:.4f} s · max policy time {gpu['max_policy_eval_ms']:.2f} ms"
            )
    if "error" in report:
        lines.append(report["error"])
    return "\n\n".join(lines) + "\n"


def interrupted(signum, frame):
    raise InterruptedError(f"Received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-only", action="store_true")
    mode.add_argument("--gpu", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--report-dir", type=Path, default=Path("/tmp/bigrabbit-continuous-reports"))
    args = parser.parse_args()
    if (args.gpu is not None) != (args.model is not None):
        parser.error("--gpu and --model must be specified together")
    signal.signal(signal.SIGTERM, interrupted)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = args.report_dir.resolve() / stamp
    folder.mkdir(parents=True, mode=0o700)
    safeserve = distribution("safeserve")
    report = {
        "timestamp": stamp,
        "passed": False,
        "cpu": {},
        "bigrabbit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "safeserve": safeserve.version,
    }
    origin = json.loads(safeserve.read_text("direct_url.json") or "{}")
    if "vcs_info" in origin:
        report["safeserve_commit"] = origin["vcs_info"]["commit_id"]
    try:
        cpu_gate(folder, report["cpu"])
        if args.gpu is not None:
            live = report["live"] = {}
            with server(args.gpu, args.model.resolve(), args.port, folder, live) as (client, name, path):
                run_live(client, name, path, live)
        report["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - report failures at the CLI boundary
        report["error"] = f"{type(exc).__name__} {exc}"
        traceback.print_exc()
    finally:
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        markdown = summary(report)
        (folder / "report.md").write_text(markdown)
        print(markdown, folder)
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(main())
