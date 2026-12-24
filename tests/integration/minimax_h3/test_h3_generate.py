"""Real generation on one GPU, offline, from a snapshot view without processor/FL2VA/Ref2VA/transformer_ref.

Writes <name>.mp4 and <name>.json (whole-machine GPU memory, host memory peak, own process-tree usage,
total time) to BR_VIDEO_RESULTS_DIR. The 2-step run comes first and also covers a relative --output and
overwriting an existing file; the 50-step run is the documented command.
"""

import json
import os

from _h3 import GPU, REAL, VIDEO_PYTHON, assert_contract_mp4, br, env, fresh, mirror, probe, results_dir, \
    run_measured, video_args

pytestmark = REAL
TIMEOUT = int(os.environ.get("BR_VIDEO_TIMEOUT", 10800))


def _generate(tmp_path, name, steps, relative=False):
    results = results_dir(tmp_path)
    out = results / f"{name}.mp4"
    out.write_bytes(b"stale")
    logs = fresh(results / f"{name}.logs")
    logs.mkdir()
    model = mirror(tmp_path / "h3")
    arg = out.name if relative else out
    cmd = [*br(VIDEO_PYTHON), *video_args(model, arg, "--gpu", GPU, "--seed", "42", "--steps", steps)]
    m, stdout, stderr = run_measured(cmd, env(tmp_path, gpu=GPU), logs, TIMEOUT, cwd=results)
    (results / f"{name}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    assert not m["timed_out"], m
    assert m["returncode"] == 0, stderr[-4000:]
    # The path is the last stdout line; an existing worker INFO line may come before it.
    assert stdout.splitlines()[-1:] == [str(out.absolute())], stdout[-2000:]
    assert_contract_mp4(probe(out))
    # Single GPU: everything the process tree allocated is on the requested one.
    if m["own_gpu_peak_mib"]:
        assert set(m["own_gpu_peak_mib"]) == {int(GPU)}, m["own_gpu_peak_mib"]


def test_two_steps(tmp_path):
    _generate(tmp_path, "h3_steps2", "2", relative=True)


def test_default_fifty_steps(tmp_path):
    _generate(tmp_path, "h3_steps50", "50")
