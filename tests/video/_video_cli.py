"""Running `br video` as a user would, with the network blocked and caches empty.

  BR_VIDEO_PYTHON  interpreter with bigrabbit[video] installed (default: this one, if it has the extra)
  BR_PLAIN_PYTHON  interpreter with bigrabbit but without the extra (default: this one, if it lacks it)
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REQUIRED = [
    "modular_model_index.json",
    "tokenizer",
    "text_encoder",
    "transformer",
    "scheduler",
    "audio_scheduler",
    "vae",
    "audio_vae",
]
PROMPT = "Rain falls on a tin roof beside a quiet lake."


def _has_extra(python):
    code = "import importlib.util as u; print(all(u.find_spec(m) for m in ('diffusers', 'accelerate', 'av')))"
    out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
    return out.stdout.strip() == "True"


def _python(var, want_extra):
    if os.environ.get(var):
        return os.environ[var]
    return sys.executable if _has_extra(sys.executable) == want_extra else None


VIDEO_PYTHON = _python("BR_VIDEO_PYTHON", True)
PLAIN_PYTHON = _python("BR_PLAIN_PYTHON", False)
needs_video_python = pytest.mark.skipif(VIDEO_PYTHON is None, reason="no interpreter with bigrabbit[video]; set BR_VIDEO_PYTHON")
needs_plain_python = pytest.mark.skipif(PLAIN_PYTHON is None, reason="no interpreter without bigrabbit[video]; set BR_PLAIN_PYTHON")


def br(python):
    """The documented `br` entry next to the interpreter, else what that console script does."""
    script = Path(python).parent / "br"
    if script.exists():
        return [str(script)]
    return [python, "-c", "import sys; sys.argv[0] = 'br'; from bigrabbit.cli import main; sys.exit(main())"]


def env(home, gpu=None):
    """Network blocked (a download attempt fails instead of succeeding), fresh caches, GPU hidden unless given."""
    e = dict(os.environ)
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES", "NO_PROXY", "no_proxy"):
        e.pop(k, None)
    dead = "http://127.0.0.1:9"
    e.update(HTTP_PROXY=dead, HTTPS_PROXY=dead, ALL_PROXY=dead, http_proxy=dead, https_proxy=dead,
             HF_ENDPOINT=dead, HF_HOME=str(home / "hf"), MODELSCOPE_CACHE=str(home / "ms"), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if gpu is None:
        e["CUDA_VISIBLE_DEVICES"] = ""
    return e


def video_args(model, output, *extra, prompt=PROMPT):
    return ["video", "--model", str(model), "--prompt", prompt, "--output", str(output), *extra]


def run_cli(python, args, home, timeout=300):
    return subprocess.run([*br(python), *args], capture_output=True, text=True, env=env(home), timeout=timeout)


def skeleton(root):
    """Directory with every required entry present but empty: enough for checks made before binding a GPU."""
    root.mkdir(parents=True)
    for name in REQUIRED:
        if name.endswith(".json"):
            (root / name).write_text("{}")
        else:
            (root / name).mkdir()
    return root
