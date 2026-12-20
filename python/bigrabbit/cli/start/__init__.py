"""Choose a model once, then reconnect through the local BigRabbit daemon."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from httpx import HTTPError

from bigrabbit.cli import launch
from bigrabbit.daemon.client import ClientError
from bigrabbit.guards import offers_guard
from bigrabbit.quant import KV_OPTIONS

from . import service
from .models import Settings, check_download, show_plan


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="br start", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", help="Hugging Face ID, local checkpoint directory or GGUF file")
    mode.add_argument("--choose", action="store_true", help="Open the model picker again")
    parser.add_argument("--plan", action="store_true", help="Show settings and remaining download without starting")
    parser.add_argument("-y", "--yes", action="store_true", help="Accept downloads and run without prompts")
    parser.add_argument("--no-open", action="store_true", help="Print the DSH link without opening a browser")
    advanced = parser.add_argument_group("advanced")
    advanced.add_argument("--model-dir", help="Hugging Face cache directory")
    advanced.add_argument("--gpu", help="GPU index or UUID, comma-separated for tensor parallelism")
    advanced.add_argument("--context", type=int, help="Context length in tokens (default: auto)")
    advanced.add_argument("--kv-dtype", choices=KV_OPTIONS)
    advanced.add_argument("--port", type=int, help="Local API port (default: 1919)")
    advanced.add_argument("--safety-config", help="Plan file or off (default: match installed plans)")
    advanced.add_argument("--no-dsh", action="store_true", default=None, help="Serve the API only")
    return parser.parse_args(argv)


def run(args) -> int:
    profile = Path(os.getenv("BIGRABBIT_HOME", Path.home() / ".bigrabbit")) / "start.json"
    resume = not args.model and not args.choose and profile.is_file()
    saved = json.loads(profile.read_text()) if profile.is_file() else {}
    previous = saved.get("model", "")
    if previous and Path(previous).is_absolute() and previous not in saved.get("local_models", []):
        saved.setdefault("local_models", []).append(previous)
    settings = Settings(**saved) if resume else Settings(local_models=saved.get("local_models", []))
    if args.choose:
        settings.model_dir = saved.get("model_dir", "")
    for key, value in vars(args).items():
        if key in vars(settings) and value is not None:
            setattr(settings, key, value)
    if args.safety_config is None and "BIGRABBIT_SAFETY_CONFIG" in os.environ:
        settings.safety_config = os.environ["BIGRABBIT_SAFETY_CONFIG"]

    picking = args.choose or not (resume or args.model or args.plan or args.yes)
    if picking:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ValueError("Use an interactive terminal to choose a model, or pass --plan or --yes.")
        from .picker import Picker

        picked = Picker(settings, preview=args.plan).run()
        if picked is None:
            return 0
        settings = picked
    else:
        settings.validate()
    if not args.plan and not settings.safety_config and not settings.has_plan():
        raise ValueError("No bundled Safety plan matches. Pass --safety-config FILE or --safety-config off.")
    if args.plan:
        check_download(settings, show_plan(settings), preview=True)
        return 0
    path, inspected = service.inspect_service(settings)
    if not path:
        service.check_port(settings.port)
    size = show_plan(settings, reuse=bool(path))
    if not path:
        check_download(settings, size)
    if not (picking or args.yes or resume):
        if not sys.stdin.isatty():
            raise ValueError("Use --yes for non-interactive startup.")
        if input("Start with these settings? [Y/n] ").strip().lower() not in ("", "y", "yes"):
            return 0

    if size:
        print("Downloading model…", flush=True)
    path = path or settings.model_path(local_only=False)
    if settings.gguf_file and not settings.local and not settings.safety_config and not offers_guard(path):
        raise ValueError("Downloaded GGUF does not match the bundled Safety plan. Choose a plan or turn Safety off.")
    if not settings.no_dsh:
        launch.install_dsh_runtime()
    origin = service.serve(settings, path, inspected=inspected)
    if Path(settings.model).is_absolute() and settings.model not in settings.local_models:
        settings.local_models.append(settings.model)
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text(json.dumps(asdict(settings), indent=2) + "\n")
    if settings.no_dsh:
        return 0
    options = ["--", "--no-open"] if args.no_open else []
    return launch.main(["dsh", "--server", origin, "-y", *options], prog="br launch")


def main(argv: list[str]) -> int:
    try:
        return run(parse_args(argv))
    except KeyboardInterrupt:
        print("\nCancelled. Check br daemon status for any background service.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ClientError, HTTPError) as exc:
        print(f"br start: {exc}", file=sys.stderr)
        return 1
