"""``br bench bw``: measure host RAM vs PCIe bandwidth and pick the offload-family
MoE backend for a given model on this machine.

Two layers of measurement:

  * Ceilings (hardware-only, model-agnostic): a STREAM-style CPU DRAM read and a
    linear pinned<->device copy. Quick upper bounds.
  * Real kernels per selected workload + expert dtype: the actual CPU MoE GEMV
    (``CpuMoeExecutor``, what hybrid computes on the CPU) and the actual PCIe gather
    (``OffloadMoeCache.copy_missing`` / ``fast_index_copy``, what offload streams over
    PCIe on a decode miss). These are what the hybrid-vs-offload choice rides on.
    When both work, the same pair is also measured *overlapped* (running concurrently,
    contending for host DRAM) -- those two achieved bandwidths set the hybrid backend's
    per-step fetch split (``load_hybrid_contention``).

The rule, per (workload, format): recommend ``hybrid`` when its predicted expert-miss
throughput, PCIe gather and CPU MoE at once, beats offload's PCIe gather alone by
``bench_profile.MIN_HYBRID_GAIN``, otherwise ``offload``. Formats with no CPU MoE weight
path (e.g. block-fp8) can't be computed on the CPU, so they always resolve to ``offload``.

The hybrid-vs-offload choice is dtype-dominated, so the default is a **per-dtype tuning bench**
(``--dtype``): one bench per expert format against a canonical geometry -- the minimal set the
runtime backend pick matches on. ``--model`` additionally benches specific model geometries for
per-model detail. Results are written to a JSON file per GPU (default ``$XDG_CACHE_HOME/
bigrabbit/benchbw/<gpu-uuid>.json``) so the choice is reproducible and a multi-GPU box keeps
one profile per card.

    br bench bw                              # per-dtype tuning bench (default: all formats)
    br bench bw --dtype nvfp4,bf16           # only these formats
    br bench bw --model qwen3.6-moe          # per-model detail instead
    br bench bw --dtype all --model all      # both
    br bench bw --gpu GPU-2f3a...            # bench a specific GPU (UUID or nvidia-smi index)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import socket
import statistics
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from types import SimpleNamespace

import torch

from bigrabbit.gpu_select import (
    visible_gpu_index,
    assign_gpu,
    bind_assigned_gpu,
    gpu_arg,
    gpu_identity,
    is_gpu_uuid,
    resolve_gpu_uuids,
)
from bigrabbit.kernel.pinned import alloc_pinned_tensor
from bigrabbit.moe.cpu_executor import (
    bind_cpus,
    gpu_numa_node,
    physical_core_cpus,
    pool_cpus,
    resolve_threads_and_affinity,
)
from bigrabbit.moe.bench_profile import MIN_HYBRID_GAIN, hybrid_gain, recommend
from bigrabbit.moe.expert_format import E4M3_GROUP128_UE8M0
from bigrabbit.utils import init_logger

logger = init_logger(__name__)

# Formats the CPU MoE C++ kernel can compute AND this bench can build banks for; anything
# else is offload-only here. A GGUF key also names its ggml types: gguf:<gate_up>:<down>.
_CPU_MOE_FORMATS = frozenset({"bf16", "nvfp4", "ds_fp4", "nowag", "gguf"})
# Formats this bench can build synthetic (correctly-sized) banks for.
_BUILDABLE_FORMATS = frozenset(
    {"bf16", "nvfp4", "fp8_block", "ds_fp4", "nowag", "gguf"}
)
# Friendlier CLI/display aliases for the internal quant_format strings.
# --dtype gguf benches one representative layout (Qwen3.8 UD-Q4_K_XL's main one)
_FORMAT_ALIASES = {"fp8": "fp8_block", "gguf": "gguf:Q4_K:Q5_1"}
_FORMAT_DISPLAY = {"fp8_block": "fp8"}
# Cap synthetic bank memory per (format) so big models stay feasible; bandwidth is
# per-byte so a smaller expert count doesn't change the measured GB/s (as long as the
# working set still exceeds the LLC, which this budget guarantees).
_SYNTH_BANK_BUDGET = 2 << 30

# CPU MoE ISA tiers, forced via BIGRABBIT_CPU_MOE_ISA (the kernel caps down to hw/build
# support, so requesting a higher tier than the CPU has is safe -- it clamps).
_ISA_TIERS = ("scalar", "avx2", "avx512", "avx512bf16")


@contextlib.contextmanager
def _forced_isa(isa: str | None):
    """Force the CPU MoE ISA tier for executors constructed in this block (None = auto)."""
    key = "BIGRABBIT_CPU_MOE_ISA"
    if isa is None:
        yield
        return
    prev = os.environ.get(key)
    os.environ[key] = isa
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


@dataclass(frozen=True)
class Workload:
    name: str
    hidden: int  # H
    inter: int  # moe_intermediate I
    experts: int  # E
    top_k: int
    formats: tuple[str, ...]  # native expert quant_format(s) to bench
    activation: str = "silu"
    swiglu_alpha: float = 1.702
    swiglu_limit: float | None = None
    gate_up_input_rounding: str | None = None
    down_input_rounding: str | None = None
    router_weight_on_down_input: bool = False


@dataclass(frozen=True)
class _CpuMoeBanks:
    sources: dict[str, torch.Tensor]
    shared: dict[str, torch.Tensor] = field(default_factory=dict)


# Preset workloads. Dims from the model configs.
# E/top_k/H/I are what drive the per-expert byte size and thus the bandwidths.
WORKLOADS: dict[str, Workload] = {
    "qwen3.6-moe": Workload(
        "qwen3.6-moe", 2048, 512, 256, 8,
        ("bf16", "nvfp4", "fp8_block", "nowag"),
    ),
    "qwen3-30b": Workload("qwen3-30b", 2048, 768, 128, 8, ("bf16",)),
    "dsv4": Workload(
        "dsv4", 4096, 2048, 256, 6, ("ds_fp4", "nowag"),
        swiglu_limit=7.0, gate_up_input_rounding=E4M3_GROUP128_UE8M0,
        down_input_rounding=E4M3_GROUP128_UE8M0, router_weight_on_down_input=True,
    ),
}

# Per-dtype canonical geometries for the TUNING bench (`--dtype`). The hybrid-vs-offload choice is
# dtype-dominated -- the CPU MoE and PCIe gather bandwidths ride on the expert *format* and
# the hardware, not the exact model -- so measuring one representative geometry per format is
# enough for the runtime backend pick (the engine also matches by dtype). This is the minimal set
# the Desktop "detect" flow runs; `--model` still benches specific model geometries for per-model
# detail. Geometries mirror the model families that ship each format.
DTYPE_WORKLOADS: dict[str, Workload] = {
    "bf16": Workload("dtype:bf16", 2048, 768, 128, 8, ("bf16",)),
    "nvfp4": Workload("dtype:nvfp4", 3072, 1536, 128, 8, ("nvfp4",)),
    "fp8_block": Workload("dtype:fp8", 2048, 512, 128, 8, ("fp8_block",)),
    "ds_fp4": Workload(
        "dtype:ds_fp4", 4096, 2048, 128, 6, ("ds_fp4",),
        swiglu_limit=7.0, gate_up_input_rounding=E4M3_GROUP128_UE8M0,
        down_input_rounding=E4M3_GROUP128_UE8M0, router_weight_on_down_input=True,
    ),
    "nowag": Workload(
        "dtype:nowag", 2048, 512, 128, 8, ("nowag",),
    ),
    "gguf": Workload("dtype:gguf", 2560, 640, 128, 10, ("gguf",)),
}


def format_base(fmt: str) -> str:
    """The expert format of a bench key (``gguf:Q4_K:Q5_1`` -> ``gguf``)."""
    return fmt.partition(":")[0]


def _gguf_types(fmt: str) -> tuple[int, int]:
    from bigrabbit.third_party.gguf import GGMLQuantizationType

    gate_up, down = fmt.split(":")[1:]
    return int(GGMLQuantizationType[gate_up]), int(GGMLQuantizationType[down])


def _workload(fmt: str) -> Workload:
    """A bench key's geometry. A GGUF layout's intermediate width rounds up to whole blocks of its
    down type (a K-quant down needs a multiple of 256)."""
    wl = DTYPE_WORKLOADS[format_base(fmt)]
    if format_base(fmt) != "gguf":
        return wl
    from bigrabbit.models.gguf.types import block_size

    block = block_size(_gguf_types(fmt)[1])
    return replace(wl, inter=-(-wl.inter // block) * block)


def _gguf_slots(fmt: str, H: int, I: int) -> tuple[int, int]:
    from bigrabbit.models.gguf.experts import _slot
    from bigrabbit.models.gguf.types import mmq_tail_bytes, row_bytes

    gu, dn = _gguf_types(fmt)
    return (_slot([(gu, 2 * I * row_bytes(gu, H) + mmq_tail_bytes(gu, H))]),
            _slot([(dn, H * row_bytes(dn, I) + mmq_tail_bytes(dn, I))]))


def default_out_path(gpu_uuid: str | None = None, tp: int = 1) -> str:
    # Single source of truth with the (torch-free) reader the engine consults.
    from bigrabbit.moe.bench_profile import default_profile_path

    return default_profile_path(gpu_uuid, tp)


def _cgroup_mem_headroom() -> int | None:
    """Free bytes under this process's cgroup v2 memory limit, or None if unlimited."""
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            raw = f.read().strip()
        if raw == "max":
            return None
        limit = int(raw)
        with open("/sys/fs/cgroup/memory.current") as f:
            used = int(f.read().strip())
        return max(0, limit - used)
    except (OSError, ValueError):
        return None


def _available_ram_bytes() -> int:
    """Free host RAM, clamped to the cgroup memory limit so a container isn't over-estimated."""
    try:
        host = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        host = 8 << 30
    cg = _cgroup_mem_headroom()
    return min(host, cg) if cg is not None else host


# ============================== ceilings (hardware) ==============================


def measure_cpu_mem_bw(
    num_threads: int = 0,
    iters: int = 8,
    min_total_bytes: int = 2 << 30,
    per_core_bytes: int = 128 << 20,
) -> dict:
    """Aggregate host RAM read bandwidth (GB/s) across the physical cores (STREAM read).

    One worker per physical core (``resolve_threads_and_affinity``), each pinned,
    first-touching then streaming a private slice with a single-threaded reduction,
    all overlapped. The buffer is sized past the last-level cache so every pass reads
    DRAM, capped at half the available RAM (dropping worker count rather than under-
    sizing a slice) so the fill can't OOM the box.
    """
    n_threads, cores = resolve_threads_and_affinity(num_threads)

    total_bytes = max(min_total_bytes, n_threads * per_core_bytes)
    cap = _available_ram_bytes() // 2
    if cap > 0 and total_bytes > cap:
        max_fit = max(1, cap // per_core_bytes)
        if max_fit < n_threads:
            n_threads = max_fit
            cores = cores[:n_threads]
        total_bytes = min(max(min_total_bytes, n_threads * per_core_bytes), cap)

    n_elems = (total_bytes // 4) // n_threads * n_threads  # float32, evenly split
    per = n_elems // n_threads
    total_bytes = n_elems * 4

    buf = torch.empty(n_elems, dtype=torch.float32)  # workers first-touch their own slice
    results: list[float] = []  # keeps the reductions reachable (no dead-code elimination)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # each Python worker runs a single-threaded reduction
    release = threading.Barrier(n_threads + 1)
    done = threading.Barrier(n_threads + 1)

    def worker(idx: int, core: int) -> None:
        try:
            os.sched_setaffinity(0, {core})
        except (AttributeError, OSError):
            pass
        s = buf.narrow(0, idx * per, per)
        s.fill_(1.0)  # first-touch on this core's NUMA node + fault every page
        acc = float(s.sum())  # warmup
        release.wait()
        for _ in range(iters):
            acc += float(s.sum())
        done.wait()
        results.append(acc)

    threads = [threading.Thread(target=worker, args=(i, c)) for i, c in enumerate(cores)]
    for t in threads:
        t.start()
    try:
        release.wait()
        t0 = time.perf_counter()
        done.wait()
        wall = time.perf_counter() - t0
    finally:
        for t in threads:
            t.join()
        torch.set_num_threads(prev_threads)

    return {
        "bw_gbs": (total_bytes * iters) / wall / 1e9,
        "threads": n_threads,
        "buffer_bytes": total_bytes,
        "iters": iters,
    }


def measure_pcie_bw(device: torch.device, nbytes: int = 256 << 20, iters: int = 30) -> dict:
    """Linear pinned<->device copy bandwidth (GB/s) for H2D and D2H, via CUDA events."""
    n = max(1, nbytes // 2)  # bf16 elements
    moved = n * 2
    with torch.cuda.device(device):
        src = alloc_pinned_tensor(n, dtype=torch.bfloat16)
        dst = torch.empty(n, dtype=torch.bfloat16, device=device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        def _timed(copy) -> float:
            for _ in range(3):
                copy()
            torch.cuda.synchronize(device)
            start.record()
            for _ in range(iters):
                copy()
            end.record()
            end.synchronize()
            return (moved * iters) / (start.elapsed_time(end) / 1e3) / 1e9

        h2d = _timed(lambda: dst.copy_(src, non_blocking=True))
        d2h = _timed(lambda: src.copy_(dst, non_blocking=True))
    return {"h2d_gbs": h2d, "d2h_gbs": d2h, "bytes": moved, "iters": iters}


def measure_gpu_copy_bw(device: torch.device, nbytes: int = 256 << 20, iters: int = 20) -> float:
    """Device memory bandwidth (GB/s) of a large on-device copy, bytes read plus written."""
    with torch.cuda.device(device):
        src = torch.empty(nbytes, dtype=torch.uint8, device=device)
        dst = torch.empty_like(src)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(3):
            dst.copy_(src)
        start.record()
        for _ in range(iters):
            dst.copy_(src)
        end.record()
        end.synchronize()
        return 2 * nbytes * iters / (start.elapsed_time(end) / 1e3) / 1e9


def save_gpu_copy_bw(path: str, gbs: float) -> None:
    """Add a GPU copy bandwidth (GB/s) to the profile at ``path``."""
    from bigrabbit.moe.bench_profile import _load

    profile = _load(path)
    profile["gpu_copy_gbs"] = gbs
    _atomic_write_json(path, profile)


# ============================== bank geometry ==============================


def _nowag_assignment_words(width: int) -> int:
    return ((width + 5) // 6 * 12 + 31) // 32


def _offload_bank_specs(fmt: str, H: int, I: int) -> dict[str, tuple[int, torch.dtype]]:
    """Per-bank (elems_per_expert, dtype) for the flat offload host banks (the gather)."""
    u8, bf16, f16, f8 = torch.uint8, torch.bfloat16, torch.float16, torch.float8_e4m3fn
    if format_base(fmt) == "gguf":
        gate_up, down = _gguf_slots(fmt, H, I)
        return {"gate_up": (gate_up, u8), "down": (down, u8)}
    if fmt == "bf16":
        return {"gate_up": (2 * I * H, bf16), "down": (H * I, bf16)}
    if fmt == "fp8_block":
        return {
            "gate_up": (2 * I * H, f8), "gate_up_scale": ((2 * I // 128) * (H // 128), bf16),
            "down": (H * I, f8), "down_scale": ((H // 128) * (I // 128), bf16),
        }
    if fmt == "nvfp4":
        return {
            "gate_up_packed": (2 * I * (H // 2), u8), "gate_up_scale": (2 * I * (H // 16), u8),
            "gate_up_global": (2 * I, f16), "down_packed": (H * (I // 2), u8),
            "down_scale": (H * (I // 16), u8), "down_global": (H, f16),
        }
    if fmt == "ds_fp4":
        return {
            "gate_up_packed": (2 * I * (H // 2), u8), "gate_up_scale": (2 * I * (H // 32), u8),
            "down_packed": (H * (I // 2), u8), "down_scale": (H * (I // 32), u8),
        }
    if fmt == "nowag":
        return {
            "gate_assignments": (_nowag_assignment_words(H) * I, torch.int32),
            "gate_input_norm": (H, bf16),
            "gate_output_norm": (I, bf16),
            "up_assignments": (_nowag_assignment_words(H) * I, torch.int32),
            "up_input_norm": (H, bf16),
            "up_output_norm": (I, bf16),
            "down_assignments": (_nowag_assignment_words(I) * H, torch.int32),
            "down_input_norm": (I, bf16),
            "down_output_norm": (H, bf16),
        }
    raise NotImplementedError(fmt)


def _expert_bytes(fmt: str, H: int, I: int) -> int:
    return sum(elems * dt.itemsize for elems, dt in _offload_bank_specs(fmt, H, I).values())


def _synth_experts(E: int, expert_bytes: int) -> int:
    """Expert count for the synthetic banks: as many as fit the memory budget (bandwidth is
    per-byte, so fewer experts don't change the GB/s), capped at the model's E. The budget
    (2 GiB) far exceeds any LLC, so the working set stays DRAM-sized whenever E is large; for
    huge-expert models each expert already exceeds the LLC, so a handful still defeats it."""
    return min(E, max(1, _SYNTH_BANK_BUDGET // max(1, expert_bytes)))


def _cpu_moe_bank_sources(fmt: str, H: int, I: int, E: int) -> _CpuMoeBanks:
    """3D pinned banks in the exact layout ``CpuMoeExecutor`` expects for ``fmt``.

    Scale banks that decode through an e8m0 exponent (ds_fp4) are set to a unit
    exponent so no weight lands in the float32 denormal range (which would slow the CPU
    GEMV and skew the timing); packed e2m1 codes are finite for any byte, so they're left
    as-is. Values otherwise don't affect the kernel's work.
    """
    def pin(*shape, dtype):
        return alloc_pinned_tensor(*shape, dtype=dtype)

    if format_base(fmt) == "gguf":  # zero blocks decode to finite zeros
        gate_up, down = _gguf_slots(fmt, H, I)
        b = {"gate_up": pin(E, gate_up, dtype=torch.uint8), "down": pin(E, down, dtype=torch.uint8)}
        for t in b.values():
            t.zero_()
        return _CpuMoeBanks(b)

    if fmt == "bf16":
        gate_up, down = pin(E, 2 * I, H, dtype=torch.bfloat16), pin(E, H, I, dtype=torch.bfloat16)
        gate_up.fill_(0.02)  # uninitialized bf16 can be denormal -> x86 FP slowdown
        down.fill_(0.02)
        return _CpuMoeBanks({"gate_up": gate_up, "down": down})
    if fmt == "nvfp4":
        b = {
            "gate_up_packed": pin(E, 2 * I, H // 2, dtype=torch.uint8),
            "gate_up_scale": pin(E, 2 * I, H // 16, dtype=torch.uint8),
            "gate_up_global": pin(E, 2 * I, dtype=torch.float16),
            "down_packed": pin(E, H, I // 2, dtype=torch.uint8),
            "down_scale": pin(E, H, I // 16, dtype=torch.uint8),
            "down_global": pin(E, H, dtype=torch.float16),
        }
        b["gate_up_global"].fill_(1.0)
        b["down_global"].fill_(1.0)  # e4m3 scales decode to normal float32; globals are fp16
        return _CpuMoeBanks(b)
    if fmt == "ds_fp4":
        b = {
            "gate_up_packed": pin(E, 2 * I, H // 2, dtype=torch.uint8),
            "gate_up_scale": pin(E, 2 * I, H // 32, dtype=torch.uint8),
            "down_packed": pin(E, H, I // 2, dtype=torch.uint8),
            "down_scale": pin(E, H, I // 32, dtype=torch.uint8),
        }
        b["gate_up_scale"].fill_(127)  # e8m0 unit exponent
        b["down_scale"].fill_(127)
        return _CpuMoeBanks(b)
    if fmt == "nowag":
        b = {
            "gate_assignments": pin(
                E, _nowag_assignment_words(H), I, dtype=torch.int32
            ),
            "gate_input_norm": pin(E, H, dtype=torch.bfloat16),
            "gate_output_norm": pin(E, I, dtype=torch.bfloat16),
            "up_assignments": pin(
                E, _nowag_assignment_words(H), I, dtype=torch.int32
            ),
            "up_input_norm": pin(E, H, dtype=torch.bfloat16),
            "up_output_norm": pin(E, I, dtype=torch.bfloat16),
            "down_assignments": pin(
                E, _nowag_assignment_words(I), H, dtype=torch.int32
            ),
            "down_input_norm": pin(E, I, dtype=torch.bfloat16),
            "down_output_norm": pin(E, H, dtype=torch.bfloat16),
        }
        assignment_rng = torch.Generator(device="cpu")
        assignment_rng.manual_seed(0x4E6F574147)
        for name, tensor in b.items():
            if name.endswith("assignments"):
                # Deterministic full-width word bits spread decoded ids over the
                # whole 4096-entry codebook. All-zero ids turn the benchmark into
                # a single-cache-line lookup and materially overstate throughput.
                tensor.random_(
                    -(1 << 31), 1 << 31, generator=assignment_rng
                )
            else:
                tensor.fill_(1.0)
        codebook = alloc_pinned_tensor(4096, 6, dtype=torch.bfloat16)
        codebook.fill_(0.02)
        return _CpuMoeBanks(b, {"codebook": codebook})
    raise NotImplementedError(fmt)


# ========================= real kernels (per workload) =========================


def _build_gather_rig(fmt: str, wl: Workload, device: torch.device):
    """Production ``copy_missing`` rig: an ``OffloadMoeCache`` over synthetic pinned banks,
    staged so every ``copy_missing()`` refills a full layer (all synth experts, scattered
    sources). Returns ``(cache, bytes_per_copy)``; shared by the standalone PCIe gather
    bench and the overlapped CPU+PCIe bench."""
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    H, I = wl.hidden, wl.inter
    E = _synth_experts(wl.experts, _expert_bytes(fmt, H, I))
    specs = _offload_bank_specs(fmt, H, I)
    cache = OffloadMoeCache(num_layers=1, num_experts=E, cache_size=E, device=device,
                            moe_layer_ids=(0,), model_layers=1, quant_format=format_base(fmt))
    # cudaHostAlloc (mapped) like the loaders; the cache builds the fused copy plan when aligned.
    cache.set_bank_sources({name: [alloc_pinned_tensor(E, elems, dtype=dtype)]
                            for name, (elems, dtype) in specs.items()})
    total_bytes = sum(E * elems * dtype.itemsize for elems, dtype in specs.values())

    cache.evict_slots[:E].copy_(torch.arange(E, dtype=torch.int32, device=device))
    cache.src_indices[:E].copy_(torch.randperm(E, device=device).to(torch.int32))
    cache.num_indices.fill_(E)  # int64, allocated by the cache -> matches the kernel contract
    # copy_missing resolves the per-layer source through this (normally set by
    # ensure_experts/materialize_layer, bypassed here since this bench pokes the
    # evict/src/num_indices state directly).
    cache._pending_src_layer = 0
    return cache, total_bytes


def _gather_ms(cache, device: torch.device, iters: int, start=None) -> float:
    """Mean ms of one ``copy_missing`` of the rig's staged plan; ``start()`` runs just before
    the timed copies."""
    for _ in range(3):
        cache.copy_missing()
    torch.cuda.synchronize(device)
    if start is not None:
        start()
    t0 = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    if hasattr(torch.cuda, "_sleep"):
        torch.cuda._sleep(10**7)  # keep the CPU from running the launches ahead of the timer
    t0.record()
    for _ in range(iters):
        cache.copy_missing()
    end.record()
    end.synchronize()
    return t0.elapsed_time(end) / iters


def measure_pcie_gather_bw(fmt: str, wl: Workload, device: torch.device, iters: int = 20,
                           start: threading.Barrier | None = None) -> dict:
    """Real PCIe gather bandwidth (GB/s): pinned host banks -> GPU slot cache.

    Drives the production ``OffloadMoeCache.copy_missing`` (fused multi-bank
    ``fast_index_copy`` when 16-byte aligned, else per-bank), refilling a full layer
    (all synth experts, scattered sources). Reusing the cache gives the kernel-correct
    int64 ``num_indices``. Timed with CUDA events.
    """
    eb = _expert_bytes(fmt, wl.hidden, wl.inter)
    cache, total_bytes = _build_gather_rig(fmt, wl, device)
    E = cache.num_experts

    # TP ranks gather at once, as they do when serving
    ms = _gather_ms(cache, device, iters, start.wait if start is not None else None)
    return {
        "bw_gbs": total_bytes / (ms / 1e3) / 1e9,
        "expert_bytes": eb,
        "synth_experts": E,
        "fused": bool(cache._copy_fused_ok),
    }


def _build_cpu_moe_executor(
    fmt: str,
    wl: Workload,
    banks: _CpuMoeBanks,
    num_threads: int,
    E: int,
    max_tokens: int = 1,
):
    """A production ``CpuMoeExecutor`` over synthetic banks (via a minimal cache stand-in)."""
    from bigrabbit.moe.cpu_executor import CpuMoeExecutor

    cache = SimpleNamespace(
        quant_format=format_base(fmt),
        bank_sources={name: [tensor] for name, tensor in banks.sources.items()},
        num_layers=1, num_experts=E,
        decode_target="cpu", cpu_executor=None,
        host_shared=banks.shared,
    )
    from bigrabbit.moe.expert_format import ExpertLayout, ExpertMath, bind_expert_method

    math = ExpertMath(activation=wl.activation, activation_alpha=wl.swiglu_alpha,
                      activation_limit=wl.swiglu_limit,
                      gate_up_input_rounding=wl.gate_up_input_rounding,
                      down_input_rounding=wl.down_input_rounding,
                      router_weight_on_down_input=wl.router_weight_on_down_input)
    method = None
    if fmt == "nowag":
        from bigrabbit.moe.nowag.weights import NowagState

        method = bind_expert_method(
            math, ExpertLayout(fmt, wl.hidden, wl.inter, E), NowagState(6, 12, wl.inter),
            device=torch.device("cpu"), backend="cpu",
        )
    if format_base(fmt) == "gguf":
        from bigrabbit.moe.expert_format import GgufExpertState

        method = bind_expert_method(
            math, ExpertLayout("gguf", wl.hidden, wl.inter, E),
            GgufExpertState((_gguf_types(fmt),), wl.hidden, wl.inter),
            device=torch.device("cpu"), backend="cpu",
        )
    return CpuMoeExecutor(
        cache, top_k=wl.top_k, math=math, num_threads=num_threads, max_tokens=max_tokens,
        device=torch.device("cuda"), expert_method=method,
    )


def _cpu_samples_us(probes, iters: int):
    """Interleave shapes so one scheduler interruption cannot price a whole row count."""
    samples = [[] for _ in probes]
    for i in range(-8, iters):
        for j, (set_ids, run) in enumerate(probes):
            set_ids((i + 8) * len(probes) + j)
            start = time.perf_counter_ns()
            run()
            if i >= 0:
                samples[j].append((time.perf_counter_ns() - start) / 1000)
    return samples


def measure_cpu_moe_bw(fmt: str, wl: Workload, iters: int = 64, num_threads: int = 0,
                       isas: list[str] | None = None) -> dict:
    """Real CPU MoE GEMV bandwidth (GB/s) at bs=1, reading experts from pinned host banks.

    ``bw_gbs``/``isa`` are ALWAYS the kernel's auto-picked (best supported) tier -- what
    production actually runs -- so the recommendation never depends on a restricted ``--isa``
    subset. ``isas`` (a list) additionally forces each ``BIGRABBIT_CPU_MOE_ISA`` tier over
    the SAME banks (built once) to populate the diagnostic ``isa_sweep`` breakdown; tiers
    above the CPU's support clamp down and dedupe by the resulting isa name.
    """
    H, I = wl.hidden, wl.inter
    eb = _expert_bytes(fmt, H, I)
    E = _synth_experts(wl.experts, eb)
    banks = _cpu_moe_bank_sources(fmt, H, I, E)

    def run(isa: str | None) -> tuple[str, float]:
        with _forced_isa(isa):
            ex = _build_cpu_moe_executor(fmt, wl, banks, num_threads, E)
        times, = _cpu_samples_us([ex.benchmark_step()], iters)
        bw = round(wl.top_k * eb / statistics.median(times) / 1e3, 2)
        label = ex.isa
        del ex
        return label, bw

    auto_isa, auto_bw = run(None)  # recommendation basis: the tier production would pick
    sweep = {auto_isa: auto_bw}
    for isa in isas or []:
        label, bw = run(isa)
        sweep[label] = max(sweep.get(label, 0.0), bw)  # dedupe clamped tiers, keep best
    return {"bw_gbs": auto_bw, "isa": auto_isa, "isa_sweep": sweep,
            "expert_bytes": eb, "synth_experts": E}


# Rows per expert the CPU cost table covers; the hybrid split prices more rows linearly.
CPU_COST_ROWS = 8


def _cpu_row_probes(ex, layer: int):
    return [ex.benchmark_step(bs=r, layer=layer) for r in range(1, CPU_COST_ROWS + 1)]


def measure_cpu_us(ex, layer: int) -> list[float]:
    """Fixed and per-expert µs on one layer of the serving pool, before graph capture."""
    probes = [ex.benchmark_step(routes=1, layer=layer), *_cpu_row_probes(ex, layer)]
    # Estimate the kernel cost without transient scheduling stalls. Replay tracks live waits.
    one, *times = (sorted(t)[2] for t in _cpu_samples_us(probes, 9))
    # If contention swamps the difference, use the measured full-task average.
    k = ex.top_k
    fixed = max(0.0, (k * one - times[0]) / (k - 1)) if k > 1 and one < times[0] else 0.0
    return [fixed] + [(max(t, times[0]) - fixed) / k for t in times]


def measure_overlap_bw(fmt: str, wl: Workload, device: torch.device,
                       num_threads: int = 0, seconds: float = 2.0,
                       start: threading.Barrier | None = None) -> dict:
    """Concurrent achieved bandwidths (GB/s): the CPU MoE GEMV and the PCIe gather running
    at the same time -- the contention regime hybrid decode's overlap actually lives in.

    The standalone numbers cannot predict this split. Assuming full DRAM contention (CPU
    keeps ``cpu_bw - pcie_bw`` under DMA) over-penalizes a CPU kernel that never saturated
    DRAM to begin with -- the DMA then mostly rides the leftover bandwidth; assuming no
    contention ignores it entirely. Measure the slowdown of each side while both run.

    Both sides hammer their own pinned banks flat out for ``seconds`` from a shared
    barrier: a worker thread loops bs=1 CPU decode steps (``run_task`` releases the GIL)
    while the main thread loops full-layer ``copy_missing`` gathers (synchronized per copy
    so the DMA is really in flight, not just enqueued). Each side reports bytes / its own
    elapsed; the two windows differ by at most one CPU step + one gather. A shared
    ``start`` barrier (2 parties per concurrent call) lines up several such calls.
    """
    H, I = wl.hidden, wl.inter
    eb = _expert_bytes(fmt, H, I)
    E = _synth_experts(wl.experts, eb)
    ex = _build_cpu_moe_executor(fmt, wl, _cpu_moe_bank_sources(fmt, H, I, E), num_threads, E,
                                 max_tokens=CPU_COST_ROWS)
    set_ids, run_step = ex.benchmark_step()
    cache, gather_bytes = _build_gather_rig(fmt, wl, device)

    for i in range(8):  # warm both sides (JIT, page faults, clocks)
        set_ids(i)
        run_step()
        cache.copy_missing()
    torch.cuda.synchronize(device)
    fixed = _fixed_costs_us(ex, wl, E, cache, device)
    times = [statistics.median(t) for t in _cpu_samples_us(_cpu_row_probes(ex, 0), 24)]
    fixed["cpu_moe_row_cost"] = [round(t / times[0], 3) for t in times]
    fixed["cpu_moe_gbs"] = round(wl.top_k * eb / times[0] / 1e3, 2)

    start = start or threading.Barrier(2)
    stop = threading.Event()
    cpu_out: dict = {}

    def cpu_side() -> None:
        samples = []
        start.wait()
        t0 = time.perf_counter()
        while not stop.is_set():
            set_ids(8 + len(samples))
            begin = time.perf_counter_ns()
            run_step()
            samples.append((time.perf_counter_ns() - begin) / 1000)
        cpu_out["gbs"] = len(samples) * wl.top_k * eb / (time.perf_counter() - t0) / 1e9
        # Compare CPU work alone on both sides. Python prepares IDs only in this benchmark.
        cpu_out["share"] = min(1.0, times[0] / statistics.median(samples))

    worker = threading.Thread(target=cpu_side)
    worker.start()
    start.wait()
    t0 = time.perf_counter()
    copies = 0
    while time.perf_counter() - t0 < seconds:
        cache.copy_missing()
        torch.cuda.synchronize(device)
        copies += 1
    pcie_gbs = copies * gather_bytes / (time.perf_counter() - t0) / 1e9
    stop.set()
    worker.join()
    del ex
    return {"cpu_gbs": cpu_out["gbs"], "pcie_gbs": pcie_gbs,
            "cpu_contention": cpu_out["share"], **fixed}


def _fixed_costs_us(ex, wl: Workload, E: int, cache, device: torch.device) -> dict:
    """What the first expert of a PCIe fetch and of the CPU's misses costs beyond its
    per-expert share (µs), fitted through 1 and many experts. A pass with none is left
    out: hybrid runs it every step either way. Demand copies run before the GPU
    expert GEMM in the same stream."""
    def fit(t0: float, t1: float, tn: float, n: int) -> float:
        return round(max(0.0, t1 - t0 - (tn - t1) / (n - 1)), 1)

    def gather_us(n: int) -> float:
        cache.num_indices.fill_(n)
        return _gather_ms(cache, device, 20) * 1e3

    pcie = fit(*(gather_us(n) for n in (0, 1, E)), E)
    cache.num_indices.fill_(E)
    probes = [ex.benchmark_step(n) for n in (0, 1, wl.top_k)]
    cpu = fit(*(statistics.median(t) for t in _cpu_samples_us(probes, 64)), wl.top_k)
    return {"pcie_fetch_fixed_us": pcie, "cpu_moe_fixed_us": cpu, "fixed_cost_bench": "serial"}


# ================================ orchestration ================================


def _note(entry: dict, msg: str) -> None:
    entry["note"] = f"{entry['note']} | {msg}" if entry.get("note") else msg


def _bench_format(fmt: str, wl: Workload, device: torch.device, threshold: float,
                  cpu_threads: int, cpu_iters: int, pcie_iters: int,
                  isas: list[str] | None = None) -> dict:
    """Per (workload, format): real PCIe gather + real CPU MoE GEMV + hybrid/offload verdict.

    Expected degradations (extension not built, OOM, JIT failure) are caught per bench so
    one format can't kill the run; an unexpected exception is left to propagate.
    """
    entry: dict = {
        "expert_bytes": None, "synth_experts": None, "cpu_moe_gbs": None, "cpu_moe_isa": None,
        "isa_sweep": None, "pcie_gather_gbs": None,
        "cpu_moe_overlap_gbs": None, "pcie_gather_overlap_gbs": None,
        "pcie_fetch_fixed_us": None, "cpu_moe_fixed_us": None, "fixed_cost_bench": None,
        "cpu_moe_row_cost": None, "ratio": None, "recommended": None,
        "note": None,
    }
    try:
        g = measure_pcie_gather_bw(fmt, wl, device, pcie_iters)
        entry["pcie_gather_gbs"] = round(g["bw_gbs"], 2)
        entry["expert_bytes"] = g["expert_bytes"]
        entry["synth_experts"] = g["synth_experts"]
    except (ImportError, RuntimeError) as e:
        logger.warning(f"benchbw: PCIe gather bench failed for {wl.name}/{fmt}: {e}")
        _note(entry, f"pcie gather unavailable ({e})")
    finally:
        torch.cuda.empty_cache()

    if format_base(fmt) not in _CPU_MOE_FORMATS:
        _note(entry, f"CPU MoE has no {fmt} weight path; hybrid unavailable")
    else:
        try:
            c = measure_cpu_moe_bw(fmt, wl, cpu_iters, cpu_threads, isas=isas)
            entry["cpu_moe_gbs"] = c["bw_gbs"]  # auto/best tier (what production runs)
            entry["cpu_moe_isa"] = c["isa"]
            if isas:  # a sweep was requested -> keep the per-tier breakdown
                entry["isa_sweep"] = c["isa_sweep"]
                # The tier label comes from the bf16 dot chooser, so it can over-report tiers
                # the actual per-format kernel doesn't distinguish. Disclose the real story.
                if fmt == "nvfp4":  # WF_NVFP4 is the only use_vnni format
                    _note(entry, "isa tier labels are nominal: this W4A8 kernel rides AVX-VNNI "
                                 "regardless of the forced tier")
                elif fmt == "ds_fp4":
                    _note(entry, "isa tier labels are nominal: avx512bf16 == avx512f here "
                                 "(3 real kernels: scalar/avx2/avx512, no bf16/VNNI variant)")
            entry["expert_bytes"] = entry["expert_bytes"] or c["expert_bytes"]
            entry["synth_experts"] = entry["synth_experts"] or c["synth_experts"]
        except (ImportError, RuntimeError) as e:
            logger.warning(f"benchbw: CPU MoE bench failed for {wl.name}/{fmt}: {e}")
            _note(entry, f"cpu moe unavailable ({e})")

    cpu_g, pcie_g = entry["cpu_moe_gbs"], entry["pcie_gather_gbs"]
    if cpu_g is not None and pcie_g:  # pcie_g truthy also rules out a div-by-zero
        entry["ratio"] = round(cpu_g / pcie_g, 3)
        # Both sides work standalone -> also measure them contended (concurrently). This
        # pair sets the hybrid backend's fetch split (load_hybrid_contention) and,
        # against the PCIe gather alone, the verdict.
        try:
            o = measure_overlap_bw(fmt, wl, device, cpu_threads)
            entry["cpu_contention"] = o["cpu_contention"]
            entry["cpu_moe_overlap_gbs"] = round(o["cpu_gbs"], 2)
            entry["pcie_gather_overlap_gbs"] = round(o["pcie_gbs"], 2)
            entry["pcie_fetch_fixed_us"] = o["pcie_fetch_fixed_us"]
            entry["cpu_moe_fixed_us"] = o["cpu_moe_fixed_us"]
            entry["fixed_cost_bench"] = o["fixed_cost_bench"]
            entry["cpu_moe_row_cost"] = o["cpu_moe_row_cost"]
        except (ImportError, RuntimeError) as e:
            logger.warning(f"benchbw: overlap bench failed for {wl.name}/{fmt}: {e}")
            _note(entry, f"overlap bench unavailable ({e})")
        finally:
            torch.cuda.empty_cache()
    # Without the measured bandwidths (no CPU path, or a bench failed) offload, the backend
    # that always works, is the safe call absent evidence for hybrid.
    entry["recommended"] = recommend(entry, threshold) or "offload"
    return entry


def _atomic_write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _save_profile(path: str, result: dict) -> dict:
    """Write ``result`` over what an earlier bench of this GPU, at the same TP GPU set,
    measured and it did not (formats, model workloads, ceilings), on the same CPU pool."""
    from bigrabbit.moe.bench_profile import _load, profile_tp

    old = _load(path)
    if (isinstance(old, dict) and profile_tp(old) == profile_tp(result)
            and old.get("cpu_pool") == result["cpu_pool"]
            and (old.get("gpu") or {}).get("uuid") == result["gpu"]["uuid"]):
        merged = {**old, **result}
        for key in ("dtypes", "dtype_kernels", "workloads"):
            merged[key] = {**(old.get(key) or {}), **(result.get(key) or {})}
        result.clear()
        result.update(merged)
    _atomic_write_json(path, result)
    result["out_path"] = path
    return result


def run_benchbw(
    out_path: str | None = None,
    threshold: float = MIN_HYBRID_GAIN,
    device_index: int = 0,
    models: tuple[str, ...] = (),
    dtypes: tuple[str, ...] | None = None,
    formats: tuple[str, ...] | None = None,
    isas: list[str] | None = None,
    cpu_threads: int = 0,
    cpu_iters: int = 8,
    pcie_bytes: int = 256 << 20,
    pcie_iters: int = 30,
    kernel_cpu_iters: int = 64,
    kernel_pcie_iters: int = 20,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "benchbw needs a CUDA device to measure PCIe bandwidth (both offload and "
            "hybrid serve experts to the GPU)."
        )
    if torch.cuda.device_count() == 0:
        raise RuntimeError(
            f"no CUDA device visible (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})."
        )
    if not 0 <= device_index < torch.cuda.device_count():
        raise RuntimeError(
            f"device_index {device_index} out of range (found {torch.cuda.device_count()} CUDA devices)."
        )
    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    gpu = gpu_identity(device_index)
    # As br serve does for hybrid: the banks and the CPU expert pool on the GPU's NUMA node, so a
    # two-socket host measures what the server gets (remote banks stream at a fraction).
    cpus = pool_cpus(0, [gpu_numa_node(device_index)])
    bind_cpus(cpus)

    # Machine-parseable progress on stdout (opt-in), so the daemon/Desktop can stream feedback
    # while the bench runs -- mirrors br checkpoint's BRCONVERT lines. `done`/`total` count the
    # measured units (ceilings + one per benched format); `label` is what's measuring now.
    prog_on = os.environ.get("BIGRABBIT_BENCH_PROGRESS") == "1"
    n_model_units = sum(len(formats or WORKLOADS[m].formats) for m in models)
    total = 1 + len(dtypes or ()) + n_model_units
    done = 0

    def _prog(label: str) -> None:
        if prog_on:
            print(f"BRBENCH {done} {total} {label}", flush=True)

    _prog("ceilings")
    logger.info(f"benchbw: measuring hardware ceilings on cuda:{device_index} ...")
    cpu = measure_cpu_mem_bw(num_threads=cpu_threads, iters=cpu_iters)
    pcie = measure_pcie_bw(device, nbytes=pcie_bytes, iters=pcie_iters)
    done = 1

    # CpuMoeExecutor logs an INFO line per construction; with --isa that's several per
    # format and buries the report. Silence just that logger for the measurement loop.
    exec_log = logging.getLogger("bigrabbit.moe.cpu_executor")
    prev_level = exec_log.level
    exec_log.setLevel(logging.WARNING)
    dtypes_out: dict = {}
    workloads_out: dict = {}
    try:
        # dtype tuning: one bench per expert format (canonical geometry). This is what the
        # runtime backend pick keys off -- matched by dtype in bench_profile.py.
        for fmt in dtypes or ():
            wl = _workload(fmt)
            _prog(f"dtype:{_FORMAT_DISPLAY.get(fmt, fmt)}")
            logger.info(f"benchbw: dtype {_FORMAT_DISPLAY.get(fmt, fmt)} real kernels ...")
            dtypes_out[fmt] = _bench_format(
                fmt, wl, device, threshold, cpu_threads, kernel_cpu_iters, kernel_pcie_iters, isas
            )
            done += 1
        # optional per-model detail (--model): specific geometries, unchanged.
        for mname in models:
            wl = WORKLOADS[mname]
            fmts = formats or wl.formats
            kernels = {}
            for fmt in fmts:
                _prog(f"{mname}:{_FORMAT_DISPLAY.get(fmt, fmt)}")
                logger.info(f"benchbw: {mname}/{fmt} real kernels ...")
                kernels[fmt] = _bench_format(
                    fmt, wl, device, threshold, cpu_threads, kernel_cpu_iters, kernel_pcie_iters, isas
                )
                done += 1
            workloads_out[mname] = {
                "model": {"name": wl.name, "hidden": wl.hidden, "inter": wl.inter,
                          "experts": wl.experts, "top_k": wl.top_k},
                "kernels": kernels,
                "recommended_moe_backend": {f: kernels[f]["recommended"] for f in fmts},
            }
    finally:
        exec_log.setLevel(prev_level)
    _prog("done")

    result = {
        "version": 4,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "epoch": int(time.time()),
        "host": socket.gethostname(),
        # index is the CUDA ordinal the bench ran on; uuid keys the profile file
        "gpu": {"index": device_index, "name": gpu["name"], "uuid": gpu["uuid"]},
        "cpu": {"physical_cores": len(physical_core_cpus()), "threads_used": cpu["threads"]},
        "cpu_pool": {"cpus": cpus, "workers": cpu_threads},
        "threshold": threshold,
        "ceilings": {
            "cpu_stream_read_gbs": round(cpu["bw_gbs"], 2),
            "pcie_linear_h2d_gbs": round(pcie["h2d_gbs"], 2),
            "pcie_linear_d2h_gbs": round(pcie["d2h_gbs"], 2),
        },
        # Per-dtype verdicts (the tuning axis) + optional per-model detail.
        "dtypes": {f: e["recommended"] for f, e in dtypes_out.items()},
        "dtype_kernels": dtypes_out,
        "workloads": workloads_out,
    }

    _save_profile(os.path.expanduser(out_path or default_out_path(gpu["uuid"])), result)
    if prog_on:
        print(f"BRBENCH_OUT {result['out_path']}", flush=True)
    return result


def _bench_tp_rank(fmt: str, index: int, cpus: list[int], cpu_threads: int,
                   alone: threading.Barrier, overlap: threading.Barrier) -> dict:
    """One TP rank's PCIe gather alone and its overlapped pair, on the CPU share ``br serve``
    gives it; ``alone`` and ``overlap`` line the ranks up for each measurement.

    The affinity is the calling thread's own, and the executor's pool inherits it.
    """
    os.sched_setaffinity(0, cpus)
    torch.cuda.set_device(index)
    device = torch.device("cuda", index)
    wl = _workload(fmt)
    g = measure_pcie_gather_bw(fmt, wl, device, start=alone)
    torch.cuda.empty_cache()
    o = measure_overlap_bw(fmt, wl, device, cpu_threads, start=overlap)
    return {"pcie_gather_gbs": round(g["bw_gbs"], 2), "expert_bytes": g["expert_bytes"],
            "cpu_moe_gbs": o["cpu_moe_gbs"],
            "cpu_contention": o["cpu_contention"],
            "cpu_moe_overlap_gbs": round(o["cpu_gbs"], 2),
            "pcie_gather_overlap_gbs": round(o["pcie_gbs"], 2),
            "pcie_fetch_fixed_us": o["pcie_fetch_fixed_us"],
            "cpu_moe_fixed_us": o["cpu_moe_fixed_us"],
            "fixed_cost_bench": o["fixed_cost_bench"],
            "cpu_moe_row_cost": o["cpu_moe_row_cost"]}


def _save_tp_profile(path: str, index: int, gpus: list[str], rank: int, cpus: list[int],
                     cpu_threads: int, kernels: dict, threshold: float = MIN_HYBRID_GAIN) -> dict:
    """Save one rank's bench of the TP GPU set ``gpus`` (UUIDs in rank order)."""
    gpu = gpu_identity(index)
    tp = {"size": len(gpus), "rank": rank}
    if len(gpus) > 1:  # a TP profile holds for this GPU set only
        tp["gpus"] = gpus
    return _save_profile(path, {
        "version": 4,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "gpu": {"index": index, "name": gpu["name"], "uuid": gpu["uuid"]},
        "tp": tp,
        "cpu_pool": {"cpus": cpus, "workers": cpu_threads},
        "threshold": threshold,
        "dtypes": {f: recommend(k, threshold) for f, k in kernels.items()},
        "dtype_kernels": kernels,
    })


def run_benchbw_tp(device_indices: list[int], dtypes: tuple[str, ...],
                   cpu_threads: int = 0, threshold: float = MIN_HYBRID_GAIN) -> list[dict]:
    """Hybrid fetch split and backend verdict for tensor-parallel serving on these GPUs,
    in TP rank order.

    Every rank's PCIe gather runs at once, then every rank's CPU MoE pool, on the CPU
    share ``br serve`` gives that rank (``pool_cpus``), with its PCIe gather, so each
    rank's numbers carry the other ranks' contention for cores, DRAM and a shared PCIe
    switch. ``cpu_threads`` counts per rank, like ``--moe-cpu-threads`` at TP > 1. Writes
    one ``benchbw/tp<N>/<gpu-uuid>.json`` per GPU, the profile ``br serve`` reads at TP N.
    """
    tp = len(device_indices)
    nodes = [gpu_numa_node(i) for i in device_indices]
    shares = [pool_cpus(r, nodes) for r in range(tp)]
    kernels: list[dict] = [{} for _ in range(tp)]
    for fmt in dtypes:
        if format_base(fmt) not in _CPU_MOE_FORMATS:
            continue
        alone, overlap = threading.Barrier(tp), threading.Barrier(2 * tp)
        out: list[dict | None] = [None] * tp

        def rank(r: int) -> None:
            try:
                out[r] = _bench_tp_rank(fmt, device_indices[r], shares[r], cpu_threads,
                                        alone, overlap)
            except BaseException:
                alone.abort()  # release the other ranks instead of hanging them
                overlap.abort()
                raise

        threads = [threading.Thread(target=rank, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if None in out:
            raise RuntimeError(f"the TP bench failed for {fmt}; see the error above")
        for r, o in enumerate(out):
            kernels[r][fmt] = o
    gpus = [gpu_identity(index)["uuid"] for index in device_indices]
    return [_save_tp_profile(default_out_path(gpus[r], tp), index, gpus, r, shares[r], cpu_threads,
                             kernels[r], threshold)
            for r, index in enumerate(device_indices)]


def calibrate(quant_format: str, index: int, rank: int, gpus: list[str], group,
              cpus: list[int], cpu_threads: int = 0) -> dict:
    """``br bench bw`` for one serving process: the one expert format, on the TP GPU set
    ``gpus`` (UUIDs in rank order) and the rank's CPU pool ``cpus`` (``pool_cpus``), only
    the PCIe gather alone and the overlapped pair.

    Every rank process calls this at once and they measure together over ``group``, as
    ``run_benchbw_tp``'s threads do in one process. Saves the profile ``--moe-backend
    auto`` and ``--moe-hybrid-max-fetch -1`` read, a failure too, and returns the
    bandwidths the verdict compared.
    """
    from bigrabbit.moe.bench_profile import bench_format, serving_profile_path

    dist = torch.distributed
    fmt, tp = bench_format(quant_format), len(gpus)
    met = []  # the cross-rank meetings this rank attended

    def meet() -> None:
        dist.barrier(group=group)
        met.append(1)

    out: dict = {}

    def run() -> None:  # a thread of its own keeps this process's affinity unchanged
        try:
            out["entry"] = _bench_tp_rank(fmt, index, cpus, cpu_threads,
                                          threading.Barrier(1, action=meet),
                                          threading.Barrier(2, action=meet))
        except Exception as e:  # the message only: the traceback would keep the banks alive
            out["error"] = f"{type(e).__name__}: {e}"

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    for _ in range(2 - len(met)):  # a failed rank still meets the others, then all agree
        dist.barrier(group=group)
    ok = torch.tensor([int("error" not in out)])
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    entry = out["entry"] if ok.item() else {
        "error": out.get("error", "another TP rank's measurement failed")}
    path = serving_profile_path(gpus[rank], tp)
    _save_tp_profile(path, index, gpus, rank, cpus, cpu_threads, {fmt: entry})
    if "error" in entry:
        raise RuntimeError(f"{entry['error']}; offload cached in {path}")
    return {"pcie_alone_gbs": entry["pcie_gather_gbs"],
            "pcie_overlap_gbs": entry["pcie_gather_overlap_gbs"],
            "cpu_overlap_gbs": entry["cpu_moe_overlap_gbs"],
            "gain": hybrid_gain(entry), "recommended": recommend(entry), "out_path": path}


# ================================== reporting ==================================


def _gbs(x) -> str:
    return f"{x:>8.1f} GB/s" if isinstance(x, (int, float)) else f"{'n/a':>13}"


def _print_kernels(kernels: dict, iw: int) -> None:
    print(f"    {'format':<8} {'expert':>9} {'CPU-MoE':>13} {'PCIe-gather':>13} "
          f"{'CPU/PCIe':>9}  backend")
    for fmt, e in kernels.items():
        # Startup calibration saves only what the call needs (or its error); show what is there.
        disp = _FORMAT_DISPLAY.get(fmt, fmt)
        eb = f"{e['expert_bytes'] / 2**20:.2f} MB" if e.get("expert_bytes") else "n/a"
        ratio = f"{e['ratio']:.2f}x" if e.get("ratio") is not None else "—"
        print(f"    {disp:<8} {eb:>9} {_gbs(e.get('cpu_moe_gbs'))} {_gbs(e.get('pcie_gather_gbs'))} "
              f"{ratio:>9}  {e.get('recommended') or recommend(e) or 'n/a'}")
        c_ov, p_ov = e.get("cpu_moe_overlap_gbs"), e.get("pcie_gather_overlap_gbs")
        if c_ov and p_ov:
            gain = hybrid_gain(e)
            print(f"       overlapped: CPU-MoE {c_ov:.1f} + PCIe {p_ov:.1f} GB/s "
                  f"(PCIe share {p_ov / (p_ov + c_ov):.1%})"
                  + (f", {gain:.2f}x predicted miss throughput vs offload" if gain else ""))
        if e.get("isa_sweep"):
            tiers = sorted(e["isa_sweep"].items(), key=lambda kv: -kv[1])
            for i, (k, v) in enumerate(tiers):
                label = "isa:" if i == 0 else "    "
                print(f"       {label} {k.split('(')[0]:<{iw}}  {v:>7.1f} GB/s")
        if e.get("note") or e.get("error"):
            print(f"           └─ {e.get('note') or e['error']}")


def _print_report(r: dict) -> None:
    c = r["ceilings"]
    print()
    print(f"  host {r['host']}   gpu cuda:{r['gpu']['index']} ({r['gpu']['name']})   "
          f"cpu {r['cpu']['physical_cores']}c/{r['cpu']['threads_used']}t")
    print(f"  ceilings: CPU STREAM read {c['cpu_stream_read_gbs']:.1f}  |  "
          f"PCIe linear H2D {c['pcie_linear_h2d_gbs']:.1f}  D2H {c['pcie_linear_d2h_gbs']:.1f}  GB/s"
          f"   (hybrid above {r['threshold']}x predicted gain)")
    # one global ISA-name width so every sweep's GB/s lands in the same column; the
    # redundant "(<fmt>)" tag is dropped -- the format is already in the row header.
    all_kernels = list((r.get("dtype_kernels") or {}).values()) + [
        e for wl in r["workloads"].values() for e in wl["kernels"].values()
    ]
    iw = max((len(k.split("(")[0]) for e in all_kernels for k in (e.get("isa_sweep") or {})), default=0)
    if r.get("dtype_kernels"):
        print("\n  per-dtype (tuning — what the runtime backend pick matches on)")
        _print_kernels(r["dtype_kernels"], iw)
    for name, w in r["workloads"].items():
        m = w["model"]
        print(f"\n  {name}  H={m['hidden']} I={m['inter']} E={m['experts']} top_k={m['top_k']}")
        _print_kernels(w["kernels"], iw)
    print(f"\n  saved: {r['out_path']}\n")


# ================================ CLI plumbing ================================


def _positive_int(s: str) -> int:
    v = int(s)
    if v <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return v


def _nonneg_int(s: str) -> int:
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _model_list(s: str) -> tuple[str, ...]:
    if s.strip() == "all":
        return tuple(WORKLOADS)
    items = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in items if x not in WORKLOADS]
    if bad or not items:
        raise argparse.ArgumentTypeError(
            f"'all' or a comma-separated subset of {sorted(WORKLOADS)}, got {s!r}"
        )
    return tuple(dict.fromkeys(items))


def _dtype_list(s: str) -> tuple[str, ...]:
    if s.strip() == "all":
        return tuple(_FORMAT_ALIASES.get(x, x) for x in DTYPE_WORKLOADS)
    items = [_FORMAT_ALIASES.get(x.strip(), x.strip()) for x in s.split(",") if x.strip()]
    bad = [x for x in items if format_base(x) not in DTYPE_WORKLOADS]
    if bad or not items:
        raise argparse.ArgumentTypeError(
            f"'all' or a comma-separated subset of {sorted(DTYPE_WORKLOADS)} "
            f"(aliases {sorted(_FORMAT_ALIASES)}), got {s!r}"
        )
    return tuple(dict.fromkeys(items))


def _format_list(s: str) -> tuple[str, ...]:
    items = [_FORMAT_ALIASES.get(x.strip(), x.strip()) for x in s.split(",") if x.strip()]
    bad = [x for x in items if x not in _BUILDABLE_FORMATS]
    if bad or not items:
        raise argparse.ArgumentTypeError(
            f"comma-separated subset of {sorted(_BUILDABLE_FORMATS)} (aliases "
            f"{sorted(_FORMAT_ALIASES)}), got {s!r}"
        )
    return tuple(dict.fromkeys(items))


def _isa_list(s: str) -> list[str] | None:
    if s.strip() == "auto":
        return None
    if s.strip() == "all":
        return list(_ISA_TIERS)
    items = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in items if x not in _ISA_TIERS]
    if bad or not items:
        raise argparse.ArgumentTypeError(f"'auto', 'all', or a subset of {list(_ISA_TIERS)}, got {s!r}")
    return list(dict.fromkeys(items))


def main(argv: list[str] | None = None, prog: str = "br bench bw") -> int:
    p = argparse.ArgumentParser(prog=prog, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dtype", type=_dtype_list, default=None,
                   help=f"tuning bench: 'all' (default when no --model), or comma-separated from "
                        f"{sorted(DTYPE_WORKLOADS)} -- one bench per expert format (what the runtime "
                        f"backend pick matches on)")
    p.add_argument("--model", type=_model_list, default=None,
                   help=f"per-model detail instead of/in addition to --dtype: 'all', or comma-"
                        f"separated from {sorted(WORKLOADS)}")
    p.add_argument("--formats", type=_format_list, default=None,
                   help="override a --model's native expert formats (comma-separated)")
    p.add_argument("--isa", type=_isa_list, default=None, dest="isas",
                   help=f"CPU MoE ISA: 'auto' (default, best), 'all', or a subset of "
                        f"{list(_ISA_TIERS)} to sweep (kernel caps down to hw support)")
    p.add_argument("-o", "--out", default=None,
                   help=f"JSON output path (default {default_out_path('<gpu-uuid>')})")
    p.add_argument("--threshold", type=float, default=MIN_HYBRID_GAIN,
                   help=f"recommend hybrid when its predicted expert-miss throughput (PCIe "
                        f"gather + CPU MoE at once) exceeds this multiple of offload's (PCIe "
                        f"gather alone); default {MIN_HYBRID_GAIN}, what br serve uses")
    p.add_argument("--gpu", type=gpu_arg, default=None,
                   help="GPU to bench: a GPU UUID (GPU-xxxx..., as nvidia-smi -L prints) or an "
                        "nvidia-smi index (default: the first visible GPU). A comma-separated "
                        "list in TP rank order benches the tensor-parallel hybrid fetch split")
    p.add_argument("--cpu-threads", type=_nonneg_int, default=0,
                   help="CPU worker threads, per rank with several GPUs (0 = one per physical "
                        "core)")
    p.add_argument("--cpu-iters", type=_positive_int, default=8, help="STREAM read passes to time")
    p.add_argument("--pcie-mib", type=_positive_int, default=256, help="linear PCIe copy size in MiB")
    p.add_argument("--pcie-iters", type=_positive_int, default=30, help="linear PCIe copies to time")
    p.add_argument("--kernel-cpu-iters", type=_positive_int, default=64,
                   help="CPU MoE decode steps to time")
    p.add_argument("--kernel-pcie-iters", type=_positive_int, default=20,
                   help="fast_index_copy gather passes to time")
    ns = p.parse_args(argv)

    if ns.gpu is not None and len(ns.gpu) > 1:
        if ns.model or ns.out:
            p.error("several --gpu bench --dtype formats into benchbw/tp<N>/<gpu-uuid>.json")
        try:
            uuids = resolve_gpu_uuids(ns.gpu) or ns.gpu
            indices = [visible_gpu_index(u) if is_gpu_uuid(u) else int(u) for u in uuids]
        except (ValueError, RuntimeError) as e:
            p.error(str(e))
        try:
            results = run_benchbw_tp(indices, ns.dtype or tuple(DTYPE_WORKLOADS), ns.cpu_threads,
                                     ns.threshold)
        except (RuntimeError, OSError) as e:
            print(f"error: {e}")
            return 1
        for r in results:
            print(f"TP rank {r['tp']['rank']} {r['gpu']['uuid']} on CPUs {r['cpu_pool']['cpus']}: "
                  f"{r['out_path']}")
            for fmt, k in r["dtype_kernels"].items():
                if hybrid_gain(k) is None:  # a failed startup measurement kept from before
                    continue
                fraction = k["pcie_gather_overlap_gbs"] / (
                    k["pcie_gather_overlap_gbs"] + k["cpu_moe_overlap_gbs"])
                print(f"  {_FORMAT_DISPLAY.get(fmt, fmt)}: PCIe gather {k['pcie_gather_gbs']} GB/s "
                      f"alone; CPU MoE {k['cpu_moe_overlap_gbs']} GB/s, PCIe gather "
                      f"{k['pcie_gather_overlap_gbs']} GB/s at once -> hybrid fetches "
                      f"{fraction:.1%} of misses, {hybrid_gain(k):.2f}x offload's miss "
                      f"throughput: {r['dtypes'][fmt]}")
        return 0

    # same as br serve --gpu: resolve, then bind by UUID at CUDA init
    try:
        assign_gpu(ns.gpu and ns.gpu[0])
        device_index = bind_assigned_gpu().index
    except (ValueError, RuntimeError) as e:
        p.error(str(e))

    models = ns.model or ()
    dtypes = ns.dtype
    # Default (no selection): the full per-dtype tuning bench -- the minimal set the runtime
    # backend pick needs. --model alone skips it; --dtype + --model runs both.
    if not models and not dtypes:
        dtypes = tuple(DTYPE_WORKLOADS)

    try:
        result = run_benchbw(
            out_path=ns.out, threshold=ns.threshold, device_index=device_index, models=models,
            dtypes=dtypes, formats=ns.formats, isas=ns.isas, cpu_threads=ns.cpu_threads,
            cpu_iters=ns.cpu_iters, pcie_bytes=ns.pcie_mib << 20, pcie_iters=ns.pcie_iters,
            kernel_cpu_iters=ns.kernel_cpu_iters, kernel_pcie_iters=ns.kernel_pcie_iters,
        )
    except (RuntimeError, OSError) as e:
        print(f"error: {e}")
        return 1

    _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
