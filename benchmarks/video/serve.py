"""Measure first use, repeat requests and shape changes on a fresh br serve --video."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def cases(args):
    yield "first", args.width, args.steps, args.seed
    for _ in range(args.repeat):
        yield "repeat", args.width, args.steps, args.seed
    if args.alternate_width:
        steps = args.switch_steps or args.steps
        yield "switch", args.alternate_width, steps, args.seed
        yield "return", args.width, steps, args.seed
        yield "new-seed", args.width, steps, args.seed + 1


def expected_settings(args):
    expected = {}
    if args.vae_dtype:
        expected["vae_dtype"] = {"bf16": "bfloat16", "fp32": "float32"}[args.vae_dtype]
    if args.disable_tf32:
        expected.update(matmul_tf32=False, cudnn_tf32=False)
    for key, path in (("noise_sha256", args.noise_file), ("schedule_sha256", args.validate_schedule)):
        expected[key] = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
    return expected


def verify_settings(metrics, expected):
    for key, value in expected.items():
        if metrics.get(key) != value:
            raise ValueError(f"server {key} differs from the requested benchmark settings")
    if expected["schedule_sha256"] and not metrics.get("validated_schedules"):
        raise ValueError("server did not validate the schedule")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prompt", default="A red car follows a winding road along a lake.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=1)
    for name in ("width", "height", "frames"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--alternate-width", type=int)
    parser.add_argument("--switch-steps", type=int)
    parser.add_argument("--output-format", choices=("mp4", "webm"), default="mp4")
    checks = parser.add_argument_group("verify settings configured on the video server")
    checks.add_argument("--vae-dtype", choices=("bf16", "fp32"))
    checks.add_argument("--disable-tf32", action="store_true")
    checks.add_argument("--noise-file", type=Path, help="local copy for digest comparison")
    checks.add_argument("--validate-schedule", type=Path, help="local copy for digest comparison")
    args = parser.parse_args()
    if args.noise_file and args.alternate_width:
        parser.error("fixed noise requires a single shape")
    if args.validate_schedule and args.switch_steps and args.switch_steps != args.steps:
        parser.error("a fixed schedule requires a single step count")
    expected = expected_settings(args)
    if args.repeat < 1 or args.alternate_width == args.width:
        parser.error("use at least one repeat and a distinct alternate width")
    hashes = {}
    with args.results.open("x", encoding="utf-8") as out:
        for case, width, steps, seed in cases(args):
            params = dict(width=width, height=args.height, frames=args.frames, seed=seed, steps=steps)
            if args.output_format != "mp4":
                params["output_format"] = args.output_format
            data = json.dumps(dict(params, prompt=args.prompt)).encode()
            req = Request(args.url.rstrip("/") + "/v1/videos", data, {"Content-Type": "application/json"})
            start = time.perf_counter()
            with urlopen(req, timeout=7200) as response:
                clip = response.read()
                elapsed = time.perf_counter() - start
                metrics = json.loads(response.headers["X-BigRabbit-Metrics"])
                verify_settings(metrics, expected)
                if not clip or response.headers.get_content_type() != f"video/{args.output_format}":
                    raise ValueError("missing video response")
            digest = hashlib.sha256(clip).hexdigest()
            row = dict(case=case, params=params, elapsed_s=elapsed, sha256=digest, metrics=metrics)
            print(json.dumps(row), file=out, flush=True)
            print(case, metrics["execution"], round(elapsed, 3), digest, flush=True)
            if hashes.setdefault(data, digest) != digest:
                raise ValueError("repeated input produced different video bytes")


if __name__ == "__main__":
    main()
