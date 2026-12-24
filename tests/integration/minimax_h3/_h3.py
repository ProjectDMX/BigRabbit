"""Helpers for the MiniMax-H3 `br video` integration suite (real snapshot, one GPU).

  BR_VIDEO_PYTHON       interpreter with bigrabbit[video] installed (default: this one, if it has the extra)
  BR_VIDEO_MODEL        local MiniMax-H3-Base snapshot root
  BR_VIDEO_GPU          GPU passed as --gpu (nvidia-smi numbering)
  BR_VIDEO_RESULTS_DIR  where generated MP4s and measurement JSON go (default: pytest tmp_path)
  BR_VIDEO_TIMEOUT      seconds allowed for one generation (default 10800)
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

# The CLI runner is shared with the CPU regression in tests/video.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "video"))
from _video_cli import REQUIRED, VIDEO_PYTHON, br, env, needs_video_python, video_args  # noqa: E402

NOT_NEEDED = ["processor", "FL2VA", "Ref2VA", "transformer_ref"]
MODEL = os.environ.get("BR_VIDEO_MODEL")
GPU = os.environ.get("BR_VIDEO_GPU")
needs_model_gpu = pytest.mark.skipif(not (MODEL and GPU), reason="set BR_VIDEO_MODEL and BR_VIDEO_GPU")
REAL = [needs_video_python, needs_model_gpu, pytest.mark.needs_weights, pytest.mark.slow]


def mirror(dst, drop=(), drop_files=()):
    """Symlink view of the real snapshot without `drop` entries (and the not-needed ones).
    A directory holding one of `drop_files` (relative paths) is mirrored file by file without them."""
    src = Path(MODEL)
    dst.mkdir(parents=True)
    drop_files = {Path(f) for f in drop_files}
    split = {f.parts[0] for f in drop_files}
    for entry in src.iterdir():
        if entry.name in drop or entry.name in NOT_NEEDED:
            continue
        if entry.name in split:
            (dst / entry.name).mkdir()
            for f in entry.iterdir():
                if Path(entry.name, f.name) not in drop_files:
                    (dst / entry.name / f.name).symlink_to(f.resolve())
        else:
            (dst / entry.name).symlink_to(entry.resolve())
    return dst


def some_shard(component):
    """One weight shard of a sharded component."""
    for index in sorted((Path(MODEL) / component).glob("*.index.json")):
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return f"{component}/{shards[0]}"
    pytest.skip(f"{component} is not sharded in the snapshot")


def run_h3(tmp_path, model, *extra, timeout=3600):
    """One `br video` run on the test GPU; returns (measurements, stdout, stderr)."""
    out = tmp_path / "rain.mp4"
    cmd = [*br(VIDEO_PYTHON), *video_args(model, out, "--gpu", GPU, *extra)]
    m, stdout, stderr = run_measured(cmd, env(tmp_path, gpu=GPU), tmp_path, timeout)
    assert not m["timed_out"], m
    return m, stdout, stderr


# --- measurement -------------------------------------------------------------------------------

def _smi(query, kind="gpu"):
    out = subprocess.run(["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def _host_used_mib():
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    kib = lambda k: int(info[k].split()[0])
    return (kib("MemTotal") - kib("MemAvailable")) // 1024


def _tree(root):
    children = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        children.setdefault(int(fields[1]), []).append(int(stat.parent.name))
    pids, todo = set(), [root]
    while todo:
        pid = todo.pop()
        pids.add(pid)
        todo += children.get(pid, [])
    return pids


def _rss_mib(pids):
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) // 1024
        except OSError:
            pass
    return total


def run_measured(cmd, environment, log_dir, timeout, cwd=None):
    """Run cmd, polling whole-machine GPU/host memory and the process tree's own usage once a second."""
    uuid_to_index = {u: int(i) for i, u in _smi("index,uuid")}
    gpu_base = {int(i): int(m) for i, m in _smi("index,memory.used")}
    host_base = _host_used_mib()
    m = dict(gpu_total_peak_mib=sum(gpu_base.values()), gpu_total_baseline_mib=sum(gpu_base.values()),
             gpu_peak_mib={i: v for i, v in gpu_base.items()}, own_gpu_peak_mib={},
             host_used_peak_mib=host_base, host_used_baseline_mib=host_base, own_rss_peak_mib=0)
    out, err = open(log_dir / "stdout.log", "w"), open(log_dir / "stderr.log", "w")
    start, timed_out = time.monotonic(), False
    proc = subprocess.Popen(cmd, stdout=out, stderr=err, env=environment, text=True, cwd=cwd)
    try:
        while proc.poll() is None:
            if time.monotonic() - start > timeout:
                proc.kill()
                proc.wait()
                timed_out = True
                break
            gpus = {int(i): int(v) for i, v in _smi("index,memory.used")}
            m["gpu_total_peak_mib"] = max(m["gpu_total_peak_mib"], sum(gpus.values()))
            for i, v in gpus.items():
                m["gpu_peak_mib"][i] = max(m["gpu_peak_mib"][i], v)
            pids = _tree(proc.pid)
            for pid, uuid, used in _smi("pid,gpu_uuid,used_memory", "compute-apps"):
                if int(pid) in pids and used.isdigit():
                    i = uuid_to_index[uuid]
                    m["own_gpu_peak_mib"][i] = max(m["own_gpu_peak_mib"].get(i, 0), int(used))
            m["host_used_peak_mib"] = max(m["host_used_peak_mib"], _host_used_mib())
            m["own_rss_peak_mib"] = max(m["own_rss_peak_mib"], _rss_mib(pids))
            time.sleep(1)
    finally:
        out.close()
        err.close()
    m["wall_s"] = round(time.monotonic() - start, 1)
    m["returncode"] = proc.returncode
    m["timed_out"] = timed_out
    m["cmd"] = cmd
    return m, (log_dir / "stdout.log").read_text(), (log_dir / "stderr.log").read_text()


PROBE = r"""
import json, sys
import av
import numpy as np

path = sys.argv[1]
with av.open(path) as c:
    v = c.streams.video[0]
    rate = v.average_rate or v.guessed_rate
    info = {"width": v.codec_context.width, "height": v.codec_context.height, "fps": float(rate)}
    frames, max_std = 0, 0.0
    for f in c.decode(video=0):
        frames += 1
        max_std = max(max_std, float(f.to_ndarray(format="gray").std()))
    info.update(frames=frames, max_frame_std=max_std)
with av.open(path) as c:
    a = c.streams.audio
    info["audio_streams"] = len(a)
    if a:
        info.update(sample_rate=a[0].codec_context.sample_rate, channels=a[0].codec_context.layout.nb_channels)
        samples, peak = 0, 0.0
        for f in c.decode(audio=0):
            x = f.to_ndarray()
            samples += f.samples
            peak = max(peak, float(np.abs(x).max()))
        info.update(audio_samples=samples, audio_peak=peak)
print(json.dumps(info))
"""


def probe(path):
    """Decode the MP4 with PyAV (from the video interpreter, which has av)."""
    out = subprocess.run([VIDEO_PYTHON, "-c", PROBE, str(path)], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout)


def assert_contract_mp4(info):
    assert (info["width"], info["height"]) == (864, 480), info
    assert info["frames"] == 124, info
    assert abs(info["fps"] - 24) < 1e-3, info
    assert info["audio_streams"] == 1, info
    assert info["sample_rate"] == 32000 and info["channels"] == 2, info
    # 165,600 generated samples (5.175 s), padded by AAC to whole 1024-sample frames.
    assert 165_600 <= info["audio_samples"] < 165_600 + 1024, info
    # A NaN or dead decoder shows up as a flat picture or silence.
    assert info["max_frame_std"] > 1.0, info
    assert info["audio_peak"] > 1e-4, info


def results_dir(tmp_path):
    d = Path(os.environ.get("BR_VIDEO_RESULTS_DIR") or tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    return d


def fresh(path):
    if path.exists():
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    return path
