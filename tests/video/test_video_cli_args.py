"""`br video` argument and early model errors, on CPU (CUDA hidden, network blocked).

Argument errors exit 2 with `br video: error:` before the model directory is checked or the video
packages are looked up, so they run against a model path that does not exist, with or without the extra.
"""

import json

import pytest
from _video_cli import PLAIN_PYTHON, REQUIRED, VIDEO_PYTHON, needs_video_python, run_cli, skeleton, video_args

PYTHONS = [pytest.param(p, id=name) for name, p in (("video", VIDEO_PYTHON), ("plain", PLAIN_PYTHON)) if p]


def assert_usage_error(result, *words):
    assert result.returncode == 2, result.stdout[-2000:] + result.stderr[-2000:]
    assert "br video: error:" in result.stderr, result.stderr[-2000:]
    for w in words:
        assert w.lower() in result.stderr.lower(), result.stderr[-2000:]


def _bad_args(python, tmp_path, *extra, prompt=None, output="rain.mp4"):
    out = tmp_path / output
    kwargs = {} if prompt is None else {"prompt": prompt}
    result = run_cli(python, video_args(tmp_path / "no-model", out, *extra, **kwargs), tmp_path)
    assert not out.exists()
    return result


@pytest.fixture(params=PYTHONS or [pytest.param(None, marks=pytest.mark.skip(reason="no bigrabbit interpreter"))])
def python(request):
    return request.param


@pytest.mark.parametrize("name", ["rain.avi", "rain", "rain.mp4.txt", "rain.MP4"])
def test_output_must_be_mp4_or_webm(python, tmp_path, name):
    assert_usage_error(_bad_args(python, tmp_path, output=name), ".mp4")


def test_output_parent_must_exist(python, tmp_path):
    assert_usage_error(_bad_args(python, tmp_path, output="missing-dir/rain.mp4"), "missing-dir")


@pytest.mark.parametrize("steps", ["1", "0", "-3", "abc"])
def test_steps_below_two_rejected(python, tmp_path, steps):
    assert_usage_error(_bad_args(python, tmp_path, "--steps", steps), "steps")


@pytest.mark.parametrize("seed", ["x", str(-2**63 - 1), str(2**64)])
def test_seed_must_be_integer_in_range(python, tmp_path, seed):
    assert_usage_error(_bad_args(python, tmp_path, f"--seed={seed}"), "seed")


@pytest.mark.parametrize("seed", [str(-2**63), str(2**64 - 1)])
def test_seed_range_ends_accepted(python, tmp_path, seed):
    # Past argument checking, the missing model (or the missing extra) is the next error: exit 1, not 2.
    result = _bad_args(python, tmp_path, f"--seed={seed}")
    assert result.returncode == 1, result.stderr[-2000:]
    assert "br video: error:" not in result.stderr, result.stderr[-2000:]


@pytest.mark.parametrize("prompt", ["", "   "])
def test_empty_prompt_rejected(python, tmp_path, prompt):
    assert_usage_error(_bad_args(python, tmp_path, prompt=prompt), "prompt")


@pytest.mark.parametrize("missing", ["--model", "--prompt", "--output"])
def test_required_option_missing(python, tmp_path, missing):
    args = video_args(tmp_path / "no-model", tmp_path / "rain.mp4")
    i = args.index(missing)
    del args[i:i + 2]
    assert_usage_error(run_cli(python, args, tmp_path), missing)


# Fixed in this version; silently accepting them would let a user believe they took effect.
@pytest.mark.parametrize("extra", [["--negative-prompt", "blurry"], ["--width", "1280"],
                                   ["--guidance-scale", "5"], ["--tp", "2"]])
def test_unsupported_options_rejected(python, tmp_path, extra):
    assert_usage_error(_bad_args(python, tmp_path, *extra), extra[0])


@needs_video_python
@pytest.mark.parametrize("gpu", ["99", "GPU-ffffffff-not-a-gpu"])
def test_invalid_gpu_rejected(tmp_path, gpu):
    assert_usage_error(_bad_args(VIDEO_PYTHON, tmp_path, "--gpu", gpu), "gpu")


# --- model checks made before binding a GPU: exit 1 --------------------------------------------

def assert_model_error(result, *words):
    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    for w in words:
        assert w in result.stderr, result.stderr[-3000:]


def _run_model(tmp_path, model):
    out = tmp_path / "rain.mp4"
    result = run_cli(VIDEO_PYTHON, video_args(model, out), tmp_path)
    assert not out.exists()
    return result


@needs_video_python
@pytest.mark.parametrize("name", ["does-not-exist", "MiniMaxAI/MiniMax-H3"])
def test_missing_model_is_local_error(tmp_path, name):
    # Network is blocked and caches are empty: a repo id must not turn into a download.
    model = tmp_path / name if name == "does-not-exist" else name
    assert_model_error(_run_model(tmp_path, model), "not found", str(model))


@needs_video_python
def test_missing_model_index(tmp_path):
    model = skeleton(tmp_path / "h3")
    (model / REQUIRED[0]).unlink()
    assert_model_error(_run_model(tmp_path, model), "is not a supported video model")


@needs_video_python
def test_other_model_class_rejected(tmp_path):
    model = skeleton(tmp_path / "h3")
    (model / REQUIRED[0]).write_text(json.dumps({"_class_name": "WanPipeline"}))
    assert_model_error(_run_model(tmp_path, model), "is not a supported video model")


@pytest.mark.parametrize("extra,flag", [
    (["--height", "480"], "--width"),
    (["--width", "0", "--height", "480"], "--width"),
    (["--frames", "-5"], "--frames"),
    (["--execution", "unknown"], "--execution"),
    (["--dtype", "fp16"], "--dtype"),
])
def test_invalid_generation_options(python, tmp_path, extra, flag):
    assert_usage_error(_bad_args(python, tmp_path, *extra), flag)


def test_metrics_cannot_overwrite_output(python, tmp_path):
    out = tmp_path / "rain.mp4"
    out.write_bytes(b"old file")
    args = video_args(tmp_path / "no-model", out, "--metrics", str(out))
    assert_usage_error(run_cli(python, args, tmp_path), "--metrics")
    assert out.read_bytes() == b"old file"


@needs_video_python
@pytest.mark.parametrize("mode", [
    "resident-eager", "resident-graph", "streamed-sync", "streamed-eager", "streamed-cyclic", "streamed-graph",
])
def test_generate_alias_accepts_execution_modes(tmp_path, mode):
    model = tmp_path / "no-model"
    args = video_args(model, tmp_path / "test.mp4", "--execution", mode,
                      "--width", "832", "--height", "480", "--frames", "81", "--dtype", "bf16")
    args[0] = "generate"
    assert_model_error(run_cli(VIDEO_PYTHON, args, tmp_path), "not found", str(model))


@pytest.mark.parametrize("flag", ["--noise-file", "--validate-schedule"])
def test_reference_input_must_exist(python, tmp_path, flag):
    assert_usage_error(_bad_args(python, tmp_path, flag, str(tmp_path / "missing.npz")), flag)


def test_reference_input_must_not_be_overwritten(python, tmp_path):
    path = tmp_path / "noise.npz"
    path.write_bytes(b"input")
    assert_usage_error(_bad_args(python, tmp_path, "--noise-file", str(path), "--metrics", str(path)), "--noise-file")
    assert path.read_bytes() == b"input"
