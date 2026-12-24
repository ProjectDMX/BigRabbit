"""Generate a Wan2.1 video or MiniMax-H3 video with stereo sound from a text prompt, offline, on one GPU."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from bigrabbit.gpu_select import assign_gpu, single_gpu_arg


def main(argv: list[str] | None = None, prog: str = "br video") -> int:
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="local Wan2.1 or MiniMax-H3 snapshot directory")
    p.add_argument("--prompt", required=True, help="text describing the video and its sound")
    p.add_argument("--output", required=True, type=Path, help="MP4 file to write")
    p.add_argument("--gpu", type=single_gpu_arg, default=None,
                   help="a GPU UUID (GPU-xxxx..., as nvidia-smi -L prints) or an nvidia-smi index "
                        "(default: the first visible GPU)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50,
                   help="steps (H3 includes the end point), at least 2 (default: 50)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--frames", type=int)
    p.add_argument("--dtype", choices=["bf16"], default="bf16")
    p.add_argument("--metrics", type=Path, help="write a JSON timing report")
    p.add_argument("--execution", choices=["resident-eager", "resident-graph", "streamed-eager",
                                            "streamed-sync", "streamed-cyclic", "streamed-graph"],
                   default="streamed-eager")
    ns = p.parse_args(argv)
    if (ns.width is None) != (ns.height is None):
        p.error("specify --width and --height together")
    for name in ("width", "height", "frames"):
        value = getattr(ns, name)
        if value is not None and value < 1:
            p.error(f"--{name} must be positive")
    if not -2**63 <= ns.seed < 2**64:
        p.error("--seed must be in [-2**63, 2**64)")
    if ns.steps < 2:
        p.error("--steps needs at least 2 sampling points (the end point included)")
    if not ns.prompt.strip():
        p.error("--prompt must not be empty")
    output = ns.output.absolute()
    if output.suffix != ".mp4":
        p.error("--output must end in .mp4")
    if not output.parent.is_dir():
        p.error(f"--output directory {output.parent} does not exist")
    if ns.metrics and (not ns.metrics.parent.is_dir() or ns.metrics.resolve() == output.resolve()
                       or ns.metrics.is_dir()):
        p.error("--metrics needs a separate file in an existing directory")
    if not video_available(prog):
        return 1
    try:
        assign_gpu(ns.gpu)
    except ValueError as exc:
        p.error(str(exc))

    from bigrabbit.scheduler.video import generate
    from bigrabbit.video import VideoRequest

    print(generate(VideoRequest(ns.model.absolute(), ns.prompt, output, ns.seed, ns.steps,
                                ns.width, ns.height, ns.frames, ns.execution, ns.metrics)))
    return 0


def video_available(prog: str) -> bool:
    missing = [name for name in ("diffusers", "accelerate", "av") if importlib.util.find_spec(name) is None]
    if missing:
        print(f"{prog} needs {', '.join(missing)}; install them with: pip install 'bigrabbit[video]'",
              file=sys.stderr)
        return False
    return True
