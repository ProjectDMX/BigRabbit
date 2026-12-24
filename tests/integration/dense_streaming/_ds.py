"""Shared helpers for the dense layer streaming black-box suite.

Every real-model check runs in a fresh process: CUDA must not be initialized before the engine
binds its device, and one process builds one engine. GPU checks run only on the card named by
BIGRABBIT_TEST_GPU (an nvidia-smi index); without it they skip.

Expected streamed sizes come from the checkpoint's own safetensors headers: every decoder-layer
tensor stored as BF16 (2 bytes per element), which reproduces the contract's 0.8B/4B/27B sizes.
"""

import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import pytest

HERE = Path(__file__).resolve().parent
TREE_PYTHON = HERE.parents[2] / "python"
GiB = 1 << 30
MiB = 1 << 20


# Checkpoint locations; a case whose checkpoint is not set skips. See README.md.
MODEL_08B = os.getenv("BIGRABBIT_TEST_QWEN35_MODEL")  # Qwen3.5-0.8B, as in tests/weight_streaming
MODEL_4B = os.getenv("BIGRABBIT_DS_4B")
BRW_08B = os.getenv("BIGRABBIT_DS_BRW")
MOE_MODEL = os.getenv("BIGRABBIT_DS_MOE_MODEL")
MODEL_27B = os.getenv("BIGRABBIT_DS_27B")
GPU = os.getenv("BIGRABBIT_TEST_GPU")

needs_gpu = pytest.mark.skipif(not GPU, reason="set BIGRABBIT_TEST_GPU to the card this suite may use")


def needs(path, what):
    return pytest.mark.skipif(not (GPU and path and os.path.exists(path)),
                              reason=f"needs BIGRABBIT_TEST_GPU and {what}")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def child_env(pythonpath=None):
    """Children import the code under test: ``pythonpath``, else the caller's PYTHONPATH, else this
    checkout's python/."""
    paths = [str(pythonpath or os.getenv("PYTHONPATH") or TREE_PYTHON), str(HERE)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    env["CUDA_VISIBLE_DEVICES"] = GPU or ""
    return env


def run_child(script, spec, tmp_path, pythonpath=None, timeout=3600):
    """Run ``script spec.json`` in a fresh process and return the dict on its RESULT line."""
    spec_path = tmp_path / f"spec-{time.monotonic_ns()}.json"
    spec_path.write_text(json.dumps(spec))
    result = subprocess.run([sys.executable, str(HERE / script), str(spec_path)], capture_output=True,
                            text=True, env=child_env(pythonpath), timeout=timeout)
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"exit {result.returncode}\n{result.stdout[-3000:]}\n{result.stderr[-6000:]}"
    return json.loads(lines[-1][len("RESULT "):])


def run_llm(tmp_path, model, kwargs, jobs=(), pythonpath=None, dtype="bfloat16"):
    """Build LLM(model, **kwargs) in a fresh process and run greedy ``jobs`` on it."""
    spec = dict(model=model, kwargs=kwargs, jobs=list(jobs), dtype=dtype, port=free_port())
    return run_child("_ds_llm_child.py", spec, tmp_path, pythonpath)


# ---------------------------------------------------------------- checkpoint reference


def _headers(model):
    for shard in sorted(Path(model).glob("*.safetensors")):
        with open(shard, "rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            yield json.loads(handle.read(size))


def layer_bytes(model):
    """BF16 bytes of each decoder layer, from the checkpoint's own tensor shapes."""
    sizes = {}
    for header in _headers(model):
        for name, info in header.items():
            match = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
            if match:
                count = 1
                for dim in info["shape"]:
                    count *= dim
                layer = int(match.group(1))
                sizes[layer] = sizes.get(layer, 0) + 2 * count
    return [sizes[i] for i in range(len(sizes))]


def expected_stream(model, n):
    """(host bytes, device bytes) without alignment for the last ``n`` layers: two slots
    alternate between even and odd positions of the streamed range; one layer uses one slot."""
    streamed = layer_bytes(model)[-n:]
    device = max(streamed[0::2]) + (max(streamed[1::2]) if n > 1 else 0)
    return sum(streamed), device


def num_layers(model):
    config = json.loads((Path(model) / "config.json").read_text())
    return config.get("text_config", config)["num_hidden_layers"]


def checkpoint_bytes(model):
    """Weight files of a checkpoint directory, or of every shard beside a GGUF first shard."""
    directory = Path(model).parent if Path(model).is_file() else Path(model)
    return sum(path.stat().st_size for path in directory.iterdir()
               if path.suffix in (".safetensors", ".brw", ".gguf"))


def assert_bytes_close(actual, expected, what, rel=0.02):
    """Alignment may only add bytes, and only a little."""
    assert expected <= actual <= expected * (1 + rel), (
        f"{what}: {actual} bytes ({actual / GiB:.4f} GiB), expected {expected / GiB:.4f} GiB "
        f"plus at most {rel:.0%} alignment")


# ---------------------------------------------------------------- prompts


def tokenizer(model):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model) / "tokenizer.json"))


def text_ids(model, text):
    return tokenizer(model).encode(text, add_special_tokens=False).ids


def repeated(ids, length):
    return (ids * (length // len(ids) + 1))[:length]


def image_prompt(model, question):
    """Token ids of one image placeholder followed by a question, as the offline API takes them."""
    config = json.loads((Path(model) / "config.json").read_text())
    marks = [config[key] for key in ("vision_start_token_id", "image_token_id", "vision_end_token_id")]
    return marks + text_ids(model, question)


SENTENCE = (" The library opened at nine, the river froze in winter, and the old clock in the"
            " square struck twelve while the baker counted loaves for the market.")


# ---------------------------------------------------------------- server


def serve(log_dir, model, *flags, gpu=None, timeout=1200):
    """Start ``br serve`` on a free port; return (process, base url, log path) once /health is ok,
    or (process, None, log path) if it exited first."""
    port = free_port()
    log = Path(log_dir) / f"serve-{port}.log"
    args = [sys.executable, "-m", "bigrabbit.cli", "serve", "--model", model, "--gpu", gpu or GPU,
            "--host", "127.0.0.1", "--port", str(port), *flags]
    env = child_env()
    del env["CUDA_VISIBLE_DEVICES"]  # --gpu selects the card
    handle = open(log, "w")
    proc = subprocess.Popen(args, env=env, stdout=handle, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with urlopen(base + "/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return proc, base, log
        except (URLError, OSError, ValueError):
            pass
        time.sleep(1)
    if proc.poll() is None:
        stop(proc)
        raise AssertionError(f"br serve not ready in {timeout}s:\n{log.read_text()[-4000:]}")
    return proc, None, log


def stop(proc):
    proc.terminate()
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def get(base, path):
    with urlopen(base + path, timeout=30) as response:
        return json.load(response)


def post(base, path, body, timeout=600):
    request = Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def complete(base, model_id, prompt, max_tokens):
    body = dict(model=model_id, prompt=prompt, max_tokens=max_tokens, temperature=0, ignore_eos=True)
    return post(base, "/v1/completions", body)["choices"][0]["text"]
