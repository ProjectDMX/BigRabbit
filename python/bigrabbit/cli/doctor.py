"""``br doctor``: collect the real environment and hand it to bigrabbit.doctor.

This module is the only part of doctor that touches the system, and every
touch is read-only: driver queries (NVML first, nvidia-smi as fallback -- no
CUDA context, no compute resource), importlib metadata, shutil.disk_usage, a
socket bind probe, and stat/open on model files. The cgroup figures come from
the same bigrabbit.utils helpers the engine uses to size its host KV tier
(#32), so the report shows the numbers the engine will honor. Nothing is
installed, downloaded, written or repaired -- see bigrabbit.doctor.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..doctor import (DEFAULT_HOST, DEFAULT_KV_RESERVE, DEFAULT_PORT, DoctorEnv,
                      exit_code, format_report, format_report_json, run_doctor)


def _load_cgroup_helpers():
    """The #32 helpers the engine sizes its host KV tier with. The normal
    import path goes through bigrabbit.utils, whose package init pulls
    torch/zmq/huggingface_hub; doctor must also work in exactly the broken
    environments it reports on, so fall back to loading the same source file
    (python/bigrabbit/utils/misc.py, stdlib-only) directly."""
    try:
        from .. import utils
        return utils.cgroup_mem_limit, utils.cgroup_mem_headroom, utils.mem_total
    except ImportError:
        pass

    path = Path(__file__).resolve().parents[1] / "utils" / "misc.py"
    spec = importlib.util.spec_from_file_location("bigrabbit_doctor_utils_misc", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cgroup_mem_limit, module.cgroup_mem_headroom, module.mem_total

# Distribution name -> importable module, for the core dependency contract.
# Extras (fi/sgl/accel/video) are not required for serving the base runtime.
_CORE_MODULES = {
    "apache-tvm-ffi": "tvm_ffi",
    "einops": "einops",
    "fastapi": "fastapi",
    "flashlib": "flashlib",
    "httpx": "httpx",
    "huggingface_hub": "huggingface_hub",
    "msgpack": "msgpack",
    "nvidia-ml-py": "pynvml",
    "textual": "textual",
    "modelscope": "modelscope",
    "numpy": "numpy",
    "openai": "openai",
    "partial-json-parser": "partial_json_parser",
    "pillow": "PIL",
    "prompt_toolkit": "prompt_toolkit",
    "pydantic": "pydantic",
    "pyzmq": "zmq",
    "safeserve": "safeserve",
    "safetensors": "safetensors",
    "torch": "torch",
    "torchvision": "torchvision",
    "tqdm": "tqdm",
    "transformers": "transformers",
    "triton": "triton",
    "uvicorn": "uvicorn",
}

_WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pth", ".pt", ".ckpt"}

_DEP_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")

# A dependency line is a quoted string literal (possibly followed by a `#`
# comment, a trailing comma and whitespace). Extracting the literal FIRST kills
# the comment, the stray closing quote and the comma in one step -- parsing the
# raw line instead used to leak e.g. `[cpp]==0.1.16", # includes ninja ...`
# into the specifier (probe-verified in G09r2).
_QUOTED_RE = re.compile(r'"([^"]*)"')

_REPO_ROOT = Path(__file__).resolve().parents[3]  # .../python/bigrabbit/cli -> repo root


def _pyproject_dependencies() -> tuple[str, list[tuple[str, str]]]:
    """(requires-python, [(distribution, specifier)]) from pyproject.toml, or
    built-in floors when the file is absent (installed wheel without checkout).
    Environment markers are dropped: doctor checks the core contract only."""
    pyproject = _REPO_ROOT / "pyproject.toml"
    requires = ">=3.10"
    try:
        text = pyproject.read_text()
    except OSError:
        return requires, [(name, "") for name in _CORE_MODULES]
    match = re.search(r'requires-python\s*=\s*"([^"]+)"', text)
    if match:
        requires = match.group(1)
    deps: list[tuple[str, str]] = []
    block = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", text, re.S | re.M)
    if block:
        for line in block.group(1).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue  # blank / standalone comment lines
            # 1) Extract the quoted string literal: this drops any trailing
            #    `# ...` comment, the closing quote and the trailing comma.
            literal = _QUOTED_RE.search(line)
            if literal is None:
                continue
            # 2) Drop the PEP 508 environment marker (`; python_version < ...`):
            #    doctor checks the core contract only.
            body = literal.group(1).split(";")[0].strip()
            # 3) Drop `[extras]` from the requirement (they never carry a version).
            body = re.sub(r"\[[^\]]*\]", "", body).strip()
            # 4) Split name and specifier.
            found = _DEP_RE.match(body)
            if found and found.group(1):
                deps.append((found.group(1), found.group(2).strip()))
    if not deps:
        deps = [(name, "") for name in _CORE_MODULES]
    return requires, deps


def collect_gpus() -> tuple[list[dict] | None, str | None]:
    """(gpus, driver_version); gpus is None when no driver query worked at
    all. Read-only throughout: NVML queries and nvidia-smi CSV, never a CUDA
    context."""
    gpus, driver = _gpus_via_nvml()
    if gpus is None:
        gpus, driver = _gpus_via_smi()
    return gpus, driver


def _gpus_via_nvml() -> tuple[list[dict] | None, str | None]:
    try:
        import pynvml as nv
    except ImportError:
        return None, None
    try:
        nv.nvmlInit()
    except nv.NVMLError:
        return None, None
    try:
        driver = nv.nvmlSystemGetDriverVersion()
        count = nv.nvmlDeviceGetCount()
        gpus = []
        for index in range(count):
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            info = nv.nvmlDeviceGetMemoryInfo(handle)
            capability = nv.nvmlDeviceGetCudaComputeCapability(handle)
            name = nv.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):  # older pynvml returns bytes
                name = name.decode("utf-8", "replace")
            gpus.append({
                "name": name,
                "memory_total": info.total,
                "capability": tuple(capability),
                "driver_version": driver,
            })
        return gpus, driver
    except nv.NVMLError:
        return None, None
    finally:
        try:
            nv.nvmlShutdown()
        except nv.NVMLError:
            pass


def _gpus_via_smi() -> tuple[list[dict] | None, str | None]:
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    gpus = []
    driver = None
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        name, memory_mib, cap, driver = parts[:4]
        major, _, minor = cap.partition(".")
        gpus.append({
            "name": name,
            "memory_total": int(float(memory_mib)) * 1024**2 if memory_mib.isdigit() else None,
            "capability": (int(major), int(minor or 0)) if major.isdigit() else None,
            "driver_version": driver,
        })
    return gpus or None, driver


def collect_deps() -> list[tuple[str, str, str | None]]:
    """(module, specifier, installed version) for each declared dependency.
    Importability via find_spec (no module execution), version via metadata."""
    _, declared = _pyproject_dependencies()
    entries = []
    for dist, specifier in declared:
        module = _CORE_MODULES.get(dist, dist.replace("-", "_"))
        if sys.platform != "linux" and module == "triton":
            continue  # triton is Linux-only in pyproject markers
        try:
            if importlib.util.find_spec(module) is None:
                entries.append((module, specifier, None))
                continue
        except (ImportError, ValueError, ModuleNotFoundError):
            entries.append((module, specifier, None))
            continue
        try:
            version = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            version = None
        entries.append((module, specifier, version))
    return entries


def collect_models(model_dir: Path | None):
    """(weight files, manifest, location, directory_exists). files entries:
    path/size/readable; the manifest is manifest.json in the model directory,
    if any (--skip-checksum is applied in the verdict layer, not here)."""
    if model_dir is None:
        return None, None, None, False
    model_dir = Path(model_dir).expanduser()
    if not model_dir.is_dir():
        return [], None, model_dir, False
    files = []
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _WEIGHT_SUFFIXES:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        files.append({"path": str(path), "size": size,
                      "readable": os.access(path, os.R_OK)})
    manifest = None
    manifest_path = model_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            import json
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError):
            manifest = None
    return files, manifest, model_dir, True


def _hasher(path: str) -> str | None:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def build_env(args: argparse.Namespace) -> DoctorEnv:
    gpus, driver = collect_gpus()
    weights_bytes = None
    model_files, manifest, location, location_exists = collect_models(args.model_dir)
    if model_files:
        weights_bytes = sum(f["size"] for f in model_files)
    probe_dir = Path(args.model_dir).expanduser() if args.model_dir else Path.cwd()
    try:
        free_bytes = shutil.disk_usage(probe_dir if probe_dir.exists() else Path.cwd()).free
    except OSError:
        free_bytes = None
    cgroup_limit_fn, cgroup_headroom_fn, mem_total_fn = _load_cgroup_helpers()
    return DoctorEnv(
        gpus=gpus, driver_version=driver,
        python_version=sys.version.split()[0],
        requires_python=_pyproject_dependencies()[0],
        deps=collect_deps(),
        free_bytes=free_bytes, weights_bytes=weights_bytes,
        kv_reserve=args.kv_reserve * 1024**3,
        port=args.port, host=args.host,
        model_files=model_files, model_location=str(location or "--model-dir"),
        model_location_exists=location_exists,
        manifest=manifest, hasher=_hasher, skip_checksum=args.skip_checksum,
        cgroup_limit=cgroup_limit_fn(), cgroup_headroom=cgroup_headroom_fn(),
        mem_total=mem_total_fn(),
    )


def main(argv: list[str] | None = None, prog: str = "br doctor") -> int:
    parser = argparse.ArgumentParser(
        prog=prog, description="Read-only environment self-check. Reports pass/warn/fail "
        "with fix hints; changes nothing.")
    parser.add_argument("--model-dir", help="model directory to check (default: the HF hub cache)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"serving port to probe (default {DEFAULT_PORT}); the engine "
                        "port is the next one")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"bind address to probe (default {DEFAULT_HOST})")
    parser.add_argument("--kv-reserve", type=float, default=DEFAULT_KV_RESERVE / 1024**3,
                        help="disk reserve for KV/scratch beyond the weights, in GiB (default 4)")
    parser.add_argument("--skip-checksum", action="store_true",
                        help="do not hash files even when a manifest.json exists")
    parser.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    args = parser.parse_args(argv)

    if args.model_dir is None:
        try:
            from huggingface_hub import constants
            cache = Path(constants.HF_HUB_CACHE)
            if cache.is_dir():
                args.model_dir = cache
        except (ImportError, OSError):
            pass

    checks = run_doctor(build_env(args))
    print(format_report_json(checks) if args.json else format_report(checks))
    return exit_code(checks)


if __name__ == "__main__":
    raise SystemExit(main())
