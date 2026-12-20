"""Torch-free reader for the ``br bench bw`` hardware profile (``benchbw/<gpu-uuid>.json``).

The engine consults this at MoE-backend *auto* resolution (``engine.py``) to make the
offload-vs-hybrid choice hardware-adaptive without importing the (torch-heavy) benchmark
itself. ``benchbw.py`` writes the profile; this module only reads it.

The join key is the expert *format*: the CPU MoE and PCIe gather bandwidths the choice
rides on are dominated by ``(format, hardware)``, not by the exact model, so a profile benched
on one workload transfers to any model with the same expert format on the same GPU.
"""

from __future__ import annotations

import json
import os

from bigrabbit.utils import init_logger

logger = init_logger(__name__)

# Engine ``expert_quant`` (models/config.py) -> benchbw format key (offload_cache._BANK_SCHEMAS
# / benchbw._offload_bank_specs). Only the offload-family formats with a CPU MoE weight path can
# ever resolve to hybrid; anything not listed falls through unmapped and finds no profile entry
# (-> None -> offload), which is the safe default.
_QUANT_TO_BENCH_FORMAT = {
    "nvfp4": "nvfp4",
    "ds_fp4": "ds_fp4",
    "bf16": "bf16",
    "fp8_block": "fp8_block",
}


def bench_format(quant_format: str) -> str:
    """The ``br bench bw`` format key for an engine expert format."""
    return _QUANT_TO_BENCH_FORMAT.get(quant_format, quant_format)


def _cache_dir() -> str:
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(cache, "bigrabbit")


def default_profile_path(gpu_uuid: str | None = None, tp: int = 1) -> str:
    """``$XDG_CACHE_HOME/bigrabbit/benchbw/<gpu-uuid>.json``, or the legacy ``benchbw.json`` without a uuid.

    One file per GPU: bandwidth differs between slots. A tensor-parallel bench, every
    rank at once, goes to ``benchbw/tp<N>/<gpu-uuid>.json``.
    """
    if gpu_uuid:
        sub = () if tp == 1 else (f"tp{tp}",)
        return os.path.join(_cache_dir(), "benchbw", *sub, f"{gpu_uuid}.json")
    return os.path.join(_cache_dir(), "benchbw.json")


def latest_profile_path() -> str | None:
    """Newest ``benchbw/*.json``, else the legacy ``benchbw.json``, else None."""
    per_gpu = os.path.join(_cache_dir(), "benchbw")
    newest: tuple[float, str] | None = None
    try:
        for name in os.listdir(per_gpu):
            if not name.endswith(".json"):
                continue
            path = os.path.join(per_gpu, name)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if newest is None or mtime > newest[0]:
                newest = (mtime, path)
    except OSError:
        pass
    if newest is not None:
        return newest[1]
    legacy = default_profile_path()
    return legacy if os.path.isfile(legacy) else None


def _load(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def serving_profile_path(gpu_uuid: str | None, tp: int = 1) -> str:
    """Where ``br serve`` reads and saves its profile: at TP 1 ``BIGRABBIT_BENCHBW_PATH``
    when set, one file that cannot hold every rank's profile at TP > 1."""
    env = os.environ.get("BIGRABBIT_BENCHBW_PATH") if tp == 1 else None
    return env or default_profile_path(gpu_uuid, tp)


def profile_tp(prof: dict) -> tuple[int, list[str] | None]:
    """(TP size, GPU UUIDs in rank order) a profile was benched at; (1, None) for one GPU."""
    tp = prof.get("tp") or {}
    return tp.get("size", 1), tp.get("gpus")


def _usable_profile(
    gpu_name: str | None, path: str | None, gpu_uuid: str | None = None,
    peers: list[str] | None = None, cpu_pool: dict | None = None,
) -> dict | None:
    """The cached profile, or ``None`` when there is no file / it was benched on another GPU
    (bandwidths are hardware-specific, so a mismatch is ignored rather than trusted), on
    another TP GPU set than ``peers`` (UUIDs in rank order; ``None`` at TP 1): the ranks
    contend for the host's cores, DRAM and PCIe at once, or with another CPU pool than
    ``cpu_pool`` (``{"cpus": [...], "workers": --moe-cpu-threads}``).

    Lookup: explicit ``path``, else ``serving_profile_path``.
    """
    tp = len(peers) if peers else 1
    src = path or serving_profile_path(gpu_uuid, tp)
    prof = _load(src)
    if not isinstance(prof, dict) or profile_tp(prof) != (tp, peers):
        return None
    prof_gpu = (prof.get("gpu") or {}).get("name")
    if gpu_name and prof_gpu and prof_gpu != gpu_name:
        logger.warning(
            f"benchbw profile {src} was measured on {prof_gpu!r}, not this GPU "
            f"({gpu_name!r}); ignoring it"
        )
        return None
    if cpu_pool is not None and prof.get("cpu_pool") != cpu_pool:
        logger.warning(
            f"benchbw profile {src} was measured with the CPU pool {prof.get('cpu_pool')}, not "
            f"this server's {cpu_pool}; ignoring it"
        )
        return None
    return prof


# Hybrid must predict at least this speedup of the expert-miss path before auto picks it: the
# prediction leaves out what hybrid adds per decode step (the CPU pool's start and join, and
# a fetch split rounded to whole experts), which a smaller predicted gain would not cover.
MIN_HYBRID_GAIN = 1.1


def hybrid_gain(entry: dict) -> float | None:
    """Predicted expert-miss throughput of hybrid over offload, or ``None`` if unmeasured.

    Offload moves every missed expert over PCIe alone; hybrid, at the bandwidth-matched
    fetch split, moves them over PCIe and through the CPU MoE kernel at once.
    """
    alone = entry.get("pcie_gather_gbs")
    cpu_ov, pcie_ov = entry.get("cpu_moe_overlap_gbs"), entry.get("pcie_gather_overlap_gbs")
    return (pcie_ov + cpu_ov) / alone if alone and cpu_ov and pcie_ov else None


def recommend(entry: dict, min_gain: float = MIN_HYBRID_GAIN) -> str | None:
    """``hybrid`` when ``hybrid_gain`` exceeds ``min_gain``, ``offload`` otherwise, or when
    the startup measurement failed (``error``), so it is not retried on every start."""
    gain = hybrid_gain(entry)
    if gain is None:
        return "offload" if entry.get("error") else None
    return "hybrid" if gain > min_gain else "offload"


def _entries(prof: dict, fmt: str) -> list[dict]:
    """This format's bench entries: the per-dtype one first, then any per-model ones."""
    entries = [(prof.get("dtype_kernels") or {}).get(fmt)] + [
        (wl.get("kernels") or {}).get(fmt)
        for wl in (prof.get("workloads") or {}).values()
        if isinstance(wl, dict)
    ]
    return [e for e in entries if isinstance(e, dict)]


def load_backend_recommendation(
    quant_format: str,
    gpu_name: str | None = None,
    path: str | None = None,
    gpu_uuid: str | None = None,
    peers: list[str] | None = None,
    cpu_pool: dict | None = None,
) -> str | None:
    """``recommend`` on the first measured entry for ``quant_format``, or ``None`` when
    there is no usable profile (see ``_usable_profile``) or no measured entry.

    At TP > 1 this reads the bench of all ranks together, as the fetch split does.
    """
    prof = _usable_profile(gpu_name, path, gpu_uuid, peers, cpu_pool)
    picks = [recommend(e) for e in _entries(prof or {}, bench_format(quant_format))]
    return next((p for p in picks if p), None)


def load_bandwidths(
    quant_format: str,
    gpu_name: str | None = None,
    path: str | None = None,
    gpu_uuid: str | None = None,
    peers: list[str] | None = None,
    cpu_pool: dict | None = None,
) -> dict | None:
    """The first measured entry for ``quant_format`` with the profile's ``gpu_copy_gbs``
    (None until measured), or ``None`` without a usable profile or entry."""
    prof = _usable_profile(gpu_name, path, gpu_uuid, peers, cpu_pool)
    entry = next(iter(_entries(prof or {}, bench_format(quant_format))), None)
    return None if entry is None else {**entry, "gpu_copy_gbs": prof.get("gpu_copy_gbs")}


def _hybrid_entry(quant_format, gpu_name, path, gpu_uuid, peers, cpu_pool):
    prof = _usable_profile(gpu_name, path, gpu_uuid, peers, cpu_pool)
    for entry in _entries(prof or {}, bench_format(quant_format)):
        cpu, pcie = entry.get("cpu_moe_overlap_gbs"), entry.get("pcie_gather_overlap_gbs")
        contention = pcie / entry["pcie_gather_gbs"] if cpu and pcie else 1.0
        if not (cpu and pcie):
            cpu, pcie = entry.get("cpu_moe_gbs"), entry.get("pcie_gather_gbs")
            cpu = cpu - pcie if cpu and pcie else None
        if cpu and cpu > 0 and pcie:
            return entry, cpu, pcie, contention
    return None


def load_hybrid_contention(quant_format, *, gpu_name, gpu_uuid, peers, cpu_pool):
    """PCIe and CPU shares of their standalone bandwidth while running together."""
    result = _hybrid_entry(quant_format, gpu_name, None, gpu_uuid, peers, cpu_pool)
    if result is None:
        return None
    entry, _, _, contention = result
    return contention, entry.get("cpu_contention", 1.0)


def load_hybrid_costs(
    quant_format: str,
    gpu_name: str | None = None,
    path: str | None = None,
    gpu_uuid: str | None = None,
    peers: list[str] | None = None,
    cpu_pool: dict | None = None,
) -> tuple[float, ...] | None:
    """Benched hybrid costs for ``quant_format``, or ``None``: (c_pcie µs, pcie GB/s, c_cpu
    µs, cpu GB/s, contention), the fixed time and the bandwidth of a decode step's PCIe fetch
    and of its misses computed on the CPU (see ``_ensure_experts_hybrid_kernel``), the share
    of its standalone bandwidth the gather keeps beside the CPU's expert work, then the CPU
    cost of an expert picked by 1..8 rows relative to one row, when the profile has it.

    Bandwidths come from the *overlapped* pair (CPU MoE and PCIe gather measured while
    running concurrently -- the real contention regime). Older profiles without it fall back
    to the standalone bandwidths under a full-DRAM-contention assumption (the CPU keeps
    cpu - pcie under DMA); profiles without the fixed costs use 0. With zero fixed costs the
    split is the bandwidth-matched fraction pcie / (pcie + cpu) of the misses. Serving
    measures the actual model's demand copies separately. Per-dtype entry first, then
    any per-model entry with this format.
    """
    result = _hybrid_entry(quant_format, gpu_name, path, gpu_uuid, peers, cpu_pool)
    if result is None:
        return None
    entry, cpu, pcie, contention = result
    fixed = entry.get("fixed_cost_bench") in ("serial", "gemv")
    if not fixed and (entry.get("pcie_fetch_fixed_us") or entry.get("cpu_moe_fixed_us")):
        src = path or serving_profile_path(gpu_uuid, len(peers) if peers else 1)
        logger.warning(f"benchbw profile {src}: its fixed fetch costs come from an older "
                       "`br bench bw`; ignoring them (rerun `br bench bw` to measure them)")
    return ((entry.get("pcie_fetch_fixed_us") or 0.0) if fixed else 0.0, pcie,
            (entry.get("cpu_moe_fixed_us") or 0.0) if fixed else 0.0, cpu, contention,
            *(entry.get("cpu_moe_row_cost") or ()))
