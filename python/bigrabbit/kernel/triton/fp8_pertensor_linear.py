"""Per-tensor (per-output-row) FP8 W8A16 dense linear, shared across models.

The nvidia/modelopt ``MIXED_PRECISION`` checkpoints (Qwen3.5/3.6, ...) quantize the attention
and GatedDeltaNet projections to **per-tensor FP8** (``weight`` fp8-e4m3 + a single scalar
``weight_scale``; ``weight_bf16 = weight_fp8 * weight_scale``) while the routed experts are
NVFP4. BigRabbit used to *dequantize these dense weights to bf16 at load* and run them through
cuBLAS bf16 GEMV -- which is the dominant decode cost (~54% of the step) because it reads
2x the bytes of the resident FP8 weight. This module keeps the weight FP8 and reads it
directly in a W8A16 kernel (bf16 activation, fp8 weight), halving that traffic.

Fused projections (q/k/v -> ``qkv_proj``; GDN qkv|z -> ``in_proj_qkvz``) concatenate parts
that each carry their *own* per-tensor scalar, so the scalar is broadcast to a per-output-row
vector ``weight_scale`` ``[N]`` (piecewise-constant after fusion) and applied per output row.
This is exactly equal to applying each part's scalar to its own rows.

Numerics: FP8 decoding is lossless. The split decode candidate accumulates the original
products and reduces its partial sums and row scale in FP32.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
import re
import statistics
import time
import weakref
from concurrent.futures import ThreadPoolExecutor, wait

import torch
import triton
import triton.language as tl
from cuda.bindings import driver
from bigrabbit.distributed import DistributedCommunicator, DistributedInfo, try_get_tp_info
from bigrabbit.layers import BaseOP
from bigrabbit.layers.activation import apply_activation
from bigrabbit.layers.base import _concat_prefix
from bigrabbit.utils import div_ceil, div_even, init_logger
from bigrabbit.utils.progress import emit_warmup

from bigrabbit.kernel.triton.e4m3_compat import (
    e4m3_kernel_view,
    e4m3_native,
    e4m3_native_cx,
    e4m3_rn,
    e4m3_u8_to_f32,
)

logger = init_logger(__name__)

FP8 = torch.float8_e4m3fn
_TL_DTYPE = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
_TORCH_DTYPE = {str(dtype): dtype for dtype in _TL_DTYPE}

# Escape hatch: BIGRABBIT_DEBUG_FP8_REF=1 swaps the triton kernels for a pure-torch dequant matmul
# (numeric reference / A-B debugging). Evaluated once; the kernels are the default.
_USE_REF = os.environ.get("BIGRABBIT_DEBUG_FP8_REF") == "1"


# Row-wise _scaled_mm on sm_89 with torch < 2.12 launches its CUTLASS stream-K kernel off the
# current stream (pytorch/pytorch#177651, fixed by pytorch/pytorch@252bb4a), and
# some builds (Windows) have no row-wise kernel. Fallback: one tensor-wise GEMM per part.
def _torch_version() -> tuple[int, int]:
    m = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


@functools.cache
def rowwise_scaled_mm_ok() -> bool:
    """Whether row-wise ``torch._scaled_mm`` may be issued from a side stream on this GPU.
    Decided once per process, at load (never under graph capture). ``BIGRABBIT_FP8_ROWWISE_MM=0/1``
    forces the answer."""
    forced = os.environ.get("BIGRABBIT_FP8_ROWWISE_MM")
    if forced in ("0", "1"):
        return forced == "1"
    if not torch.cuda.is_available():
        return True
    from bigrabbit.gpu_select import assigned_visible_gpu

    idx = assigned_visible_gpu()
    dev = torch.device("cuda", torch.cuda.current_device() if idx is None else idx)
    if torch.cuda.get_device_capability(dev) == (8, 9) and _torch_version() < (2, 12):
        return False
    # Probe on the default stream (safe even where the launch ignores the current stream); a
    # build without the row-wise kernel raises here instead of at the first forward.
    try:
        with torch.cuda.device(dev), torch.cuda.stream(torch.cuda.default_stream(dev)):
            a = torch.zeros(16, 32, dtype=FP8, device=dev)
            b = torch.zeros(32, 32, dtype=FP8, device=dev)
            torch._scaled_mm(
                a, b.t(), scale_a=torch.ones(16, 1, device=dev),
                scale_b=torch.ones(1, 32, device=dev), out_dtype=torch.bfloat16,
            )
            torch.cuda.synchronize(dev)
    except RuntimeError:
        return False
    return True


def weight_scale_segments(weight_scale: torch.Tensor) -> list[tuple[int, int]]:
    """``[start, end)`` row ranges over which ``weight_scale`` is constant (the fused parts).
    Syncs; call at load."""
    s = weight_scale.detach().reshape(-1).float().cpu()
    change = (torch.nonzero(s[1:] != s[:-1]).flatten() + 1).tolist()
    bounds = [0, *change, s.numel()]
    return list(zip(bounds[:-1], bounds[1:]))


_MAX_SEGMENTS = 8  # q/k/v = 3, GDN qkv|z = 2; a genuine per-row scale stays W8A16 instead


def _segments_w8a8_ok(segments: list[tuple[int, int]]) -> bool:
    """cuBLASLt needs 16-row aligned fp8 operands; more parts than a fused projection has
    means a genuine per-row scale."""
    return 0 < len(segments) <= _MAX_SEGMENTS and all((e - s) % 16 == 0 for s, e in segments)


# ======================================================================================
# Split-K GEMV: raw fp8 x bf16 reduction in fp32, per-row scale at reduce.
# ======================================================================================
_GEMV_ROWS = 8  # native CUDA limit; larger graph rows prepare only Triton/GEMM


@triton.jit(do_not_specialize=["M", "stride_pk"])
def _gemv_splitk_kernel(
    a_ptr, w_ptr, part_ptr, N, K, n_kb, kb_per,
    stride_am, stride_ak, stride_wn, stride_wk, stride_pk, stride_pm, stride_pn,
    M, ROWS: tl.constexpr, M_PAD: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Each (pid_n, pid_k, pid_m) computes a bounded row tile's partial sum over ``kb_per``
    BLOCK_K chunks for a BLOCK_N slice of outputs, reading the weight tile once per row tile.
    ``kb_per`` ceil-tiles K so K only needs to be a multiple of BLOCK_K is *not* required (loads
    are k-masked). Per-row scale is applied in the reduce. Each row is reduced exactly as a lone
    row is, so a row's result does not depend on the other rows of the call."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    row_start = tl.program_id(2) * M_PAD
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    rows = row_start + tl.arange(0, M_PAD)
    kb_start = pid_k * kb_per
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for i in range(kb_per):
        kb = kb_start + i
        if kb < n_kb:
            offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            if e4m3_native_cx():
                w = tl.load(
                    w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0,
                ).to(tl.float32)
            else:
                w = e4m3_u8_to_f32(tl.load(
                    w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=n_mask[:, None] & k_mask[None, :], other=0,
                ))
            for local_m in tl.static_range(ROWS):
                m = row_start + local_m
                a = tl.load(a_ptr + m * stride_am + offs_k * stride_ak, mask=(m < M) & k_mask,
                            other=0.0).to(tl.float32)
                acc += tl.where(rows[:, None] == m, tl.sum(w * a[None, :], axis=1)[None, :], 0.0)
    tl.store(part_ptr + pid_k * stride_pk + rows[:, None] * stride_pm + offs_n[None, :] * stride_pn,
             acc, mask=(rows[:, None] < M) & n_mask[None, :])


@triton.jit
def _splitk_reduce_kernel(
    part_ptr, scale_ptr, out_ptr, N, MN, SPLIT_K: tl.constexpr,
    stride_pk, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    """``part`` [SPLIT_K, M, N] contiguous within a split; output element ``offs`` of ``M*N``."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + k * stride_pk + offs, mask=mask, other=0.0)
    scale = tl.load(scale_ptr + offs % N, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (acc * scale).to(OUT), mask=mask)


# The picked kernel per (N, K, act, dtype) and row count.
_GEMV_PATH: dict[tuple, dict[int, str]] = {}
_GEMV_PREFILL_PATH: dict[tuple, dict[int, str]] = {}
_GEMV_COVERAGE: dict[tuple, dict[int, set[int]]] = {}
_GEMV_CACHED: list[dict] = []
_GEMV_REUSED: set[tuple] = set()
_GEMV_INVALIDATED = False
_GEMV_CACHE_IDENTITY: dict | None = None
_GEMV_CACHE_WRITER = False
_GEMV_CANDIDATES = ("cuda", "triton", "gemm", "gemm_splitk")
# Unpicked shapes: input strides, distinct weights, the row counts graphs captured (or
# eager calls ran inside recording()), and those whose prefill keeps its original choice:
# captured or prefill rows, as main picked; an eager decode run only adds decode coverage.
_GEMV_SEEN: dict[tuple, tuple[set[int], dict[int, tuple[torch.Tensor, torch.Tensor]], set[int],
                              set[int]]] = {}
_RECORDING = False
_GEMV_REPORT: dict = {"selected": [], "uncovered": [], "seconds": 0.0}
_PREFILL_TIE = 0.03  # preserve the original prefill winner within the timing allowance
_GEMV_REPLAYS = 6
_COMPILE_THREADS = 16
_COMPILE_LOG_SECONDS = 30.0


def _gemv_cache_identity() -> dict | None:
    from bigrabbit.kernel.backend import is_flashinfer_installed
    from bigrabbit.kernel.utils import _kernel_cache_dir

    kernel = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), kernel / "fp8_gemv.py", kernel / "utils.py",
               kernel / "backend.py", kernel / "csrc/jit/fp8_gemv.cuh",
               kernel / "triton/e4m3_compat.py", kernel / "triton/activation.py",
               kernel.parent / "layers/activation.py"]
    sources.extend(kernel / "csrc/include/bigrabbit" / name
                   for name in ("tensor.h", "utils.cuh", "utils.h"))
    digest = hashlib.sha256()
    try:
        for path in sources:
            if path.is_file():
                digest.update(path.read_bytes())
        cache = _kernel_cache_dir()
        binary = cache / "bigrabbit__fp8_gemv/bigrabbit__fp8_gemv.so" if cache else None
        built = binary.stat() if binary is not None and binary.exists() else None
    except OSError:
        return None
    packages = {}
    for name in ("apache-tvm-ffi", "flashinfer-python", "bigrabbit-kernel-cache"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "source": digest.hexdigest(), "torch": str(torch.__version__),
        "triton": triton.__version__, "cuda": torch.version.cuda,
        "driver": driver.cuDriverGetVersion()[1], "packages": packages,
        "binary": [built.st_size, built.st_mtime_ns] if built else None,
        "gpu": {"name": props.name, "capability": [props.major, props.minor],
                "sms": props.multi_processor_count, "memory": props.total_memory,
                "l2": props.L2_cache_size},
        "target": str(triton.runtime.driver.active.get_current_target()),
        "precision": ["bfloat16", "float16", "float32", "float8_e4m3fn"],
        "native_e4m3": e4m3_native(), "flashinfer": is_flashinfer_installed(),
        "reference": _USE_REF,
    }


def prepare_gemv_cache(group) -> None:
    """Restore one cache agreed by every TP rank before any serving graph is captured."""
    from bigrabbit.kernel.triton.fp8_gemv_cache import load_gemv_cache

    global _GEMV_CACHE_IDENTITY, _GEMV_CACHE_WRITER, _GEMV_CACHED
    ranks = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(ranks, _gemv_cache_identity(), group=group)
    _GEMV_CACHE_IDENTITY = {"tp_size": len(ranks), "ranks": ranks} if all(ranks) else None
    _GEMV_CACHE_WRITER = torch.distributed.get_rank(group) == 0
    saved = [load_gemv_cache(_GEMV_CACHE_IDENTITY)
             if _GEMV_CACHE_WRITER and _GEMV_CACHE_IDENTITY is not None else []]
    # Reading on one rank also handles different mounts or a cold cache on a worker.
    torch.distributed.broadcast_object_list(saved, src=0, group=group)
    _GEMV_CACHED = saved[0]
    for row in _GEMV_CACHED:
        shape = row["n"], row["k"], row["act"], row.get("dtype", str(torch.bfloat16))
        _GEMV_PATH[shape] = {int(m): path for m, path in row["paths"].items()}
        _GEMV_PREFILL_PATH[shape] = {int(m): path for m, path in row.get("prefill_paths", {}).items()}
        _GEMV_COVERAGE[shape] = {
            int(m): {call["lda"] for call in row["calls"] if call["m"] == int(m)}
            for m in row["paths"]}
    if _GEMV_CACHED:
        count = sum(len(row["paths"]) for row in _GEMV_CACHED)
        logger.info_rank0(f"FP8 decode GEMV: restored {count} saved row choices before graph capture")


@contextlib.contextmanager
def recording():
    """Record eager decode GEMV calls like captured ones: their shapes and row counts, so a
    component can show the pick what it runs eagerly by running it once."""
    global _RECORDING
    _RECORDING = True
    try:
        yield
    finally:
        _RECORDING = False


def _default_path(rows: int, dtype: str) -> str:
    if rows > _GEMV_ROWS:
        return "gemm"
    return "cuda" if dtype == str(torch.bfloat16) else "triton"


def _gemv(a: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
          out_dtype: torch.dtype, act: str | None = None, act_scale: float = 1.0,
          *, path: str | None = None, decode: bool = True) -> torch.Tensor:
    """GEMV of ``act(a)``. ``a`` [M, K] (``[M, 2K]`` for silu_mul); ``weight`` [N, K]
    fp8; ``weight_scale`` [N] fp32. ``path`` forces a candidate (CUDA requires BF16, M<=8);
    None follows the selected path."""
    global _GEMV_INVALIDATED
    M = a.shape[0]
    N, K = weight.shape
    dtype = str(a.dtype)
    if a.is_cuda and a.dtype == out_dtype and a.dtype in _TL_DTYPE and K % 16 == 0 and path is None:
        shape = N, K, act, dtype
        lda = a.stride(0) if M > 1 else a.shape[1]
        path = _GEMV_PATH.get(shape, {}).get(M)
        coverage = _GEMV_COVERAGE.get(shape, {}).get(M)
        if path is not None and coverage is not None:
            if lda in coverage:
                _GEMV_REUSED.add((shape, M))
            else:
                _GEMV_INVALIDATED |= path != _default_path(M, dtype)
                del _GEMV_PATH[shape][M]
                _GEMV_REUSED.discard((shape, M))
                path = None
        record = ((path is None or coverage is not None)
                  and (_RECORDING or torch.cuda.is_current_stream_capturing()))
        if path is None or (coverage is not None and record):
            strides, weights, captured, prefill = _GEMV_SEEN.setdefault(shape, (set(), {}, set(), set()))
            strides.update(coverage or ())
            strides.add(lda)
            weights[weight.data_ptr()] = (weight, weight_scale)
            if record:
                captured.add(M)
                if not decode or torch.cuda.is_current_stream_capturing():
                    prefill.add(M)
        if path is None:
            path = _default_path(M, dtype)
        if not decode:  # rows never selected for prefill keep the default, as before this PR
            path = _GEMV_PREFILL_PATH.get(shape, {}).get(M, _default_path(M, dtype))
    if path in ("gemm", "gemm_splitk"):
        return _gemm(apply_activation(a, act, act_scale), weight, weight_scale, out_dtype,
                     decode=path == "gemm_splitk", ieee=decode and a.dtype == torch.float32)
    if path == "cuda":
        from bigrabbit.kernel.fp8_gemv import fp8_gemv_jit

        out = torch.empty((M, N), dtype=out_dtype, device=a.device)
        fp8_gemv_jit(a.contiguous(), weight, weight_scale, out, act, act_scale)
        return out
    a = apply_activation(a, act, act_scale)
    BLOCK_K = 128
    n_kb = triton.cdiv(K, BLOCK_K)
    BLOCK_N = 16
    n_tiles = triton.cdiv(N, BLOCK_N)
    split_k = max(1, min(1536 // n_tiles, n_kb))
    split_k = 1 << (split_k.bit_length() - 1)  # pow2 -> stable reduction order
    kb_per = triton.cdiv(n_kb, split_k)
    part = torch.empty((split_k, M, N), dtype=torch.float32, device=a.device)
    # ROWS is fully unrolled. Reuse the same kernel for larger batches, but
    # keep short prefill projections (notably the 12-row head) in one tile.
    tile_rows = min(M, _GEMV_ROWS if decode else 32)
    tile_size = triton.next_power_of_2(tile_rows)
    _gemv_splitk_kernel[(n_tiles, split_k, triton.cdiv(M, tile_size))](
        a, weight, part, N, K, n_kb, kb_per,
        a.stride(0), a.stride(1), weight.stride(0), weight.stride(1),
        part.stride(0), part.stride(1), part.stride(2),
        M=M, ROWS=tile_rows, M_PAD=tile_size, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=1,
    )
    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    _splitk_reduce_kernel[(triton.cdiv(M * N, 256),)](
        part, weight_scale, out, N, M * N, split_k, part.stride(0),
        BLOCK=256, OUT=_TL_DTYPE[out_dtype if out_dtype in _TL_DTYPE else torch.bfloat16],
        num_warps=2,
    )
    return out


def _first_candidate(m: int, dtype: str) -> int:
    return int(m > _GEMV_ROWS or dtype != str(torch.bfloat16))


def _gemv_input(key: tuple, device: torch.device) -> torch.Tensor:
    _, K, act, dtype, lda, M = key
    return torch.randn(M, lda, dtype=_TORCH_DTYPE[dtype], device=device)[:, :2 * K if act == "silu_mul" else K]


def _compile_gemv(calls: list[tuple], deadline: float, agree, prefill_calls: set) -> None:
    """Compile, until ``deadline``, the Triton kernels that timing ``calls`` launches: record
    them with every launch skipped, then compile them in threads (Triton releases the GIL
    while compiling), so a cold kernel cache does not compile one kernel at a time. Returns
    when no rank is still compiling (``agree`` as in :func:`select_gemv_paths`)."""
    pending = {}

    def record(*, key, fn, compile, **_):
        pending[(fn.jit_function, key)] = compile["specialization_data"]
        return True  # skips compile and launch, so no autotuned kernel may sit on these paths

    previous, triton.knobs.runtime.jit_cache_hook = triton.knobs.runtime.jit_cache_hook, record
    try:
        for shape, lda, m in calls:
            weight, scale = next(iter(_GEMV_SEEN[shape][1].values()))
            a = _gemv_input((*shape, lda, m), weight.device)
            for path in _GEMV_CANDIDATES[_first_candidate(m, shape[3]):]:
                _gemv(a, weight, scale, a.dtype, shape[2], 1.0, path=path)
            if (shape, m) in prefill_calls:
                _gemv(a, weight, scale, a.dtype, shape[2], 1.0, path="triton", decode=False)
    except torch.OutOfMemoryError:
        pass  # the timing stops at the same call
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
    started = time.monotonic()
    threads = min(len(os.sched_getaffinity(0)), len(pending), _COMPILE_THREADS) or 1
    pool = ThreadPoolExecutor(threads, initializer=torch.cuda.set_device,
                              initargs=(torch.cuda.current_device(),))
    # A failed compile is not raised here: the timing launch compiles it again and raises.
    futures = [pool.submit(fn.preload, data) for (fn, _), data in pending.items()]
    remaining, logged = set(futures), not futures
    if futures:
        emit_warmup("Compiling FP8 kernels", 0, len(futures))
    # Ranks wait for each other in slices shorter than the TP group's timeout: a warm rank
    # would otherwise wait for a cold one's compile at the first timing agreement, in one piece.
    while True:
        remaining = wait(remaining, timeout=max(0.0, min(_COMPILE_LOG_SECONDS, deadline - time.monotonic()))).not_done
        if not logged:
            emit_warmup("Compiling FP8 kernels", len(futures) - len(remaining), len(futures))
            logger.info_rank0(f"FP8 decode GEMV: {len(futures) - len(remaining)}/{len(futures)} kernels "
                              f"compiled in {time.monotonic() - started:.0f} s, {threads} threads")
            logged = not remaining
        busy = torch.tensor([float(bool(remaining) and time.monotonic() < deadline)], dtype=torch.float64)
        agree(busy)
        if not busy.item():
            break
    pool.shutdown(wait=False, cancel_futures=True)


def _time_gemv(key: tuple, weights: list[tuple[torch.Tensor, torch.Tensor]],
               candidates: list[tuple[str, bool]]) -> list[float]:
    """Seconds per complete operation for each (path, decode), replayed with cold weights."""
    N, K, act = key[:3]
    device = weights[0][0].device
    a = _gemv_input(key, device)
    # Decode reads every weight once per step: rotate past twice the L2 so no read hits it.
    l2 = torch.cuda.get_device_properties(device).L2_cache_size
    pairs = list(weights)
    while len(pairs) * N * K < 2 * l2:
        w, s = weights[len(pairs) % len(weights)]
        pairs.append((w.clone(), s))
    graphs = []
    for path, decode in candidates:
        _gemv(a, *pairs[0], a.dtype, act, 1.0, path=path, decode=decode)  # compile before capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for w, s in pairs:
                _gemv(a, w, s, a.dtype, act, 1.0, path=path, decode=decode)
        graph.replay()
        graphs.append(graph)
    samples = [[] for _ in graphs]
    for r in range(_GEMV_REPLAYS):  # alternate order against clock and thermal drift
        for p in range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs))):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[p].replay()
            end.record()
            end.synchronize()
            samples[p].append(start.elapsed_time(end) / 1e3 / len(pairs))
    return [statistics.median(s) for s in samples]


def select_gemv_paths(deadline: float, agree, rows: list[int] | None = None,
                      per_call: float = 0.0, *, prefill_rows: list[int] | None = None) -> bool | None:
    """Pick the kernel of every decode GEMV shape and row count seen since the last call by
    its total time over each input stride seen: each shape at the row counts captured and at
    each count in ``rows`` (default 1..8), those not picked yet; ``deadline`` is pushed out to
    leave ``per_call`` seconds for each call.
    CUDA is a candidate for BF16 up to 8 rows; ``agree`` (an elementwise max over the TP ranks)
    receives, while the kernels compile, whether this rank still compiles, before each call
    whether to stop, and at the end [calls, candidates] seconds with the
    unavailable CUDA column set to infinity. Counts left unmeasured, or past the deadline,
    keep the default (CUDA for small BF16, Triton for small FP16/FP32, GEMM above).
    True when a pick differs from that
    default, None if nothing was seen. ``prefill_rows`` preserves the original prefill
    choices at captured or prefill rows and these additional counts; other counts keep their
    prefill default even when newly measured for decode."""
    global _GEMV_INVALIDATED
    shapes = sorted(_GEMV_SEEN, key=repr)  # the same order on every rank
    if not shapes:
        return None
    started = time.monotonic()
    stack = driver.cuCtxGetLimit(driver.CUlimit.CU_LIMIT_STACK_SIZE)[1]
    requested = range(1, _GEMV_ROWS + 1) if rows is None else rows
    prefill_requested = requested if prefill_rows is None else prefill_rows
    prefill_coverage = {s: _GEMV_SEEN[s][3].union(prefill_requested) for s in shapes}
    # Restored prefill choices must equal an empty-cache start of this configuration: drop
    # those outside its prefill rows, and measure its prefill rows that were never measured.
    for s in shapes:
        prefill = _GEMV_PREFILL_PATH.setdefault(s, {})
        for m in _GEMV_COVERAGE.get(s, {}).keys() - prefill_coverage[s]:
            prefill.pop(m, None)
    shape_rows = {s: [m for m in sorted(_GEMV_SEEN[s][2].union(requested))
                      if m not in _GEMV_PATH.get(s, ())
                      or (m in prefill_coverage[s] and m not in _GEMV_PREFILL_PATH[s])]
                  for s in shapes}
    calls = [(shape, lda, m) for shape in shapes for lda in sorted(_GEMV_SEEN[shape][0])
             for m in shape_rows[shape]]
    if not calls:
        _GEMV_SEEN.clear()
        return False
    # Above 8 rows prefill's Triton kernel is not the decode one; its pick needs its own time.
    prefill_calls = {(s, m) for s, _, m in calls
                     if m > _GEMV_ROWS and s[3] == str(torch.bfloat16) and m in prefill_coverage[s]}
    times = torch.full((len(calls), len(_GEMV_CANDIDATES) + 1), math.inf, dtype=torch.float64)
    deadline = max(deadline, started + per_call * len(calls))
    _compile_gemv(calls, deadline, agree, prefill_calls)
    out_of_memory = False
    for i, (shape, lda, m) in enumerate(calls):
        if i % max(1, len(calls) // 100) == 0:
            emit_warmup("Selecting FP8 kernels", i, len(calls))
        # Every rank stops at the same call: one waiting for another's whole budget at the
        # final agree would outlast the TP group's timeout.
        stop = torch.tensor([float(out_of_memory or time.monotonic() > deadline)], dtype=torch.float64)
        agree(stop)
        if stop.item():
            break
        try:
            first = _first_candidate(m, shape[3])
            paths = [(p, True) for p in _GEMV_CANDIDATES[first:]]
            paths += [("triton", False)] if (shape, m) in prefill_calls else []
            times[i, first:first + len(paths)] = torch.tensor(_time_gemv(
                (*shape, lda, m), list(_GEMV_SEEN[shape][1].values()), paths))
        except torch.OutOfMemoryError:
            out_of_memory = True  # optional: never take serving memory for it
    torch.cuda.empty_cache()
    # A spilling candidate grows every resident thread's stack and the context keeps it
    # (0.5 GiB on an RTX 4090); the picks grow it again only as far as they need.
    driver.cuCtxSetLimit(driver.CUlimit.CU_LIMIT_STACK_SIZE, stack)
    agree(times)
    emit_warmup("Finalizing kernel selection")
    changed, _GEMV_INVALIDATED = _GEMV_INVALIDATED, False
    selected_start = len(_GEMV_REPORT["selected"])
    for shape in shapes:
        picks = _GEMV_PATH.setdefault(shape, {})
        prefill = _GEMV_PREFILL_PATH.setdefault(shape, {})
        row = dict(zip(("n", "k", "act", "dtype"), shape))
        report = {**row, "paths": {}, "prefill_paths": {}, "calls": []}
        for m in shape_rows[shape]:
            mine = [(lda, t) for (s, lda, mm), t in zip(calls, times.tolist()) if s == shape and mm == m]
            totals = [sum(t[p] for _, t in mine) for p in range(len(_GEMV_CANDIDATES) + 1)]
            default = _GEMV_CANDIDATES.index(_default_path(m, shape[3]))
            best = min(range(len(_GEMV_CANDIDATES)), key=totals.__getitem__)
            # Retuned or out of budget: keep this startup's decision, including its default.
            _GEMV_COVERAGE.get(shape, {}).pop(m, None)
            _GEMV_REUSED.discard((shape, m))
            if math.isinf(totals[best]):
                picks[m] = _default_path(m, shape[3])  # out of budget: not measured again this startup
                _GEMV_REPORT["uncovered"].append({**row, "m": m})
                continue
            picks[m] = report["paths"][str(m)] = _GEMV_CANDIDATES[best]  # str: the report is msgpacked
            # Prefill retains the winner among the original candidates, even when its row
            # count also occurs in decode; only decode can select the new summation order.
            if m in prefill_coverage[shape]:
                old = default
                if shape[3] == str(torch.bfloat16):
                    original = [totals[0], totals[-1] if m > _GEMV_ROWS else totals[1], totals[2]]
                    old = min(range(3), key=original.__getitem__)
                    if not original[old] < original[default] * (1 - _PREFILL_TIE):
                        old = default
                prefill[m] = report["prefill_paths"][str(m)] = _GEMV_CANDIDATES[old]
            changed |= best != default
            report["calls"] += [
                {"lda": lda, "m": m, **{f"{p}_us": None if math.isinf(v) else round(v * 1e6, 2)
                                       for p, v in zip(_GEMV_CANDIDATES, t)}}
                for lda, t in mine]
        del _GEMV_SEEN[shape]
        if report["paths"]:
            _GEMV_REPORT["selected"].append(report)
    _GEMV_REPORT["seconds"] += time.monotonic() - started
    if (_GEMV_CACHE_WRITER and _GEMV_CACHE_IDENTITY is not None
            and len(_GEMV_REPORT["selected"]) > selected_start):
        from bigrabbit.kernel.triton.fp8_gemv_cache import save_gemv_cache

        save_gemv_cache(_GEMV_CACHE_IDENTITY, _GEMV_REPORT["selected"][selected_start:])
    return changed


def gemv_report() -> dict:
    """Each measured decode GEMV shape's kernel per row count and per-call timings, the shapes
    and row counts left on the default kernel (not measured, or first seen after the last
    measurement), and the measurement time."""
    seen = []
    for shape, (_, _, ms, _) in _GEMV_SEEN.items():
        missing = ms.difference(_GEMV_PATH.get(shape, ()))
        if missing or not ms:
            seen.append(dict(zip(("n", "k", "act", "dtype"), shape), m=sorted(missing) or None))
    restored = []
    for row in _GEMV_CACHED:
        shape = row["n"], row["k"], row["act"], row.get("dtype", str(torch.bfloat16))
        paths = {m: path for m, path in row["paths"].items() if (shape, int(m)) in _GEMV_REUSED}
        if paths:
            restored.append({**row, "paths": paths,
                             "prefill_paths": {m: p for m, p in row.get("prefill_paths", {}).items() if m in paths},
                             "calls": [call for call in row["calls"] if str(call["m"]) in paths]})
    selected = _GEMV_REPORT["selected"] + restored
    counts = ", ".join(f"{sum(path == p for row in selected for path in row['paths'].values())} {p}"
                       for p in _GEMV_CANDIDATES)
    uncovered = _GEMV_REPORT["uncovered"] + seen
    return {**_GEMV_REPORT, "restored": restored, "uncovered": uncovered,
            "summary": (f"FP8 decode GEMV: {counts}, "
                        f"{sum(len(row['paths']) for row in restored)} restored, "
                        f"{len(uncovered)} uncovered, {_GEMV_REPORT['seconds']:.1f} s")}


# ======================================================================================
# W8A16 GEMM: lossless weight decoding, per-row scale applied after accumulation.
# BF16/FP16 use tensor cores; FP32 decode uses IEEE products without TF32 truncation.
# ======================================================================================
@triton.jit
def _gemm_kernel(
    a_ptr, w_ptr, scale_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_wn, stride_wk, stride_cm, stride_cn, k_len, stride_cs,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr, IEEE: tl.constexpr, compute_type: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2) if SPLIT else 0
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    k_start = pid_k * k_len if SPLIT else 0
    k_end = tl.minimum(K, k_start + k_len) if SPLIT else K
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_start + offs_k[None, :]) * stride_ak
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_start + offs_k[None, :]) * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Preserve the incumbent's compiled loop when splitting is disabled.
    k_stop = k_end if SPLIT else tl.cdiv(K, BLOCK_K)
    for k in range(k_start, k_stop, BLOCK_K if SPLIT else 1):
        k_rem = k_end - k if SPLIT else K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
        w_mask = n_mask[:, None] & (offs_k[None, :] < k_rem)
        if e4m3_native_cx():
            w = tl.load(w_ptrs, mask=w_mask, other=0.0).to(a.dtype)
        else:
            w = e4m3_u8_to_f32(tl.load(w_ptrs, mask=w_mask, other=0)).to(a.dtype)
        acc += tl.dot(a, tl.trans(w), out_dtype=tl.float32,
                      input_precision="ieee" if IEEE else None)
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if SPLIT:
        c_ptrs += pid_k * stride_cs
        tl.store(c_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])
    else:
        scale = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc * scale[None, :]
        tl.store(c_ptrs, acc.to(compute_type), mask=m_mask[:, None] & n_mask[None, :])


@functools.cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _gemm(a: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
          out_dtype: torch.dtype, *, decode: bool = False, ieee: bool = False) -> torch.Tensor:
    """W8A16 GEMM; the decode candidate splits K toward two programs per SM.
    Prefill and the original startup candidate keep their tiling and accumulation order."""
    M, K = a.shape
    N = weight.shape[0]
    compute = out_dtype if out_dtype in _TL_DTYPE else torch.bfloat16
    if decode and M <= 128:
        BLOCK_M, BLOCK_N = (16 if M <= 16 else 32), (32 if M <= 24 else 64)
        BLOCK_K, warps = (64 if K <= 640 else 128), 4
    else:
        BLOCK_M, BLOCK_N, BLOCK_K = (64 if M >= 64 else 32), 128, 64
        warps = 8 if M >= 64 else 4
    split = 1
    if decode:
        tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
        split = triton.cdiv(2 * _sm_count(a.device.index), tiles)
        split = min(1 << (split.bit_length() - 1), triton.cdiv(K, BLOCK_K))
    k_len = triton.cdiv(triton.cdiv(K, BLOCK_K), split) * BLOCK_K
    split = triton.cdiv(K, k_len)
    out = torch.empty((M, N), dtype=compute, device=a.device)
    c = out if split == 1 else torch.empty((split, M, N), dtype=torch.float32, device=a.device)
    _gemm_kernel[(triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), split)](
        a, weight, weight_scale, c, M, N, K,
        a.stride(0), a.stride(1), weight.stride(0), weight.stride(1),
        c.stride(-2), c.stride(-1), k_len, c.stride(0) if split > 1 else 0,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, SPLIT=split > 1,
        IEEE=ieee,
        compute_type=_TL_DTYPE[compute], num_warps=warps, num_stages=3,
    )
    if split > 1:
        _splitk_reduce_kernel[(triton.cdiv(M * N, 256),)](
            c, weight_scale, out, N, M * N, split, c.stride(0),
            BLOCK=256, OUT=_TL_DTYPE[compute], num_warps=2,
        )
    return out


# ======================================================================================
# Batched decode (M > 1) W8A8: quantize the activation with the checkpoint's static
# per-tensor ``input_scale`` and hand both fp8 operands to cuBLASLt via torch._scaled_mm.
#
# ``_gemm`` above is a *prefill* kernel: grid is (cdiv(M, BLOCK_M), cdiv(N, 128)) with no
# split-K, so at decode batch sizes the M axis contributes a single block row and the whole
# GEMM runs on cdiv(N, 128) CTAs -- 8 of them for N=1024, on a 188-SM part. Its runtime then
# tracks K and ignores both N and M: latency-bound, not bandwidth-bound. Measured on
# Qwen3.5-27B's projections (RTX PRO 6000, 1461 GB/s copy roof): 594 GB/s flat across
# M=2..16, against 1334 GB/s for the M=1 GEMV over the same weights. Routing M>=2 to
# cuBLASLt restores ~1300 GB/s -- 10.15 ms -> 5.56 ms of per-decode-step GEMM.
#
# Requires sm_89+ (torch._scaled_mm's floor; Ampere has no FP8 tensor cores) *and* a
# checkpoint carrying ``input_scale``. Without either, ``_gemm`` still runs: a model that
# quantizes to fp8 at load has genuine per-row scales and no activation scale at all.
# ======================================================================================
_E4M3_MAX = 448.0  # largest finite e4m3 magnitude


@triton.jit
def _static_quant_kernel(x_ptr, out_ptr, scale_ptr, n_elements, BLOCK: tl.constexpr):
    """bf16 activation -> fp8-e4m3 under one broadcast per-tensor scale."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    inv = 1.0 / tl.load(scale_ptr).to(tl.float32)
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv
    v = tl.minimum(tl.maximum(v, -448.0), 448.0)
    tl.store(out_ptr + offs, e4m3_rn(v), mask=mask)


def _static_quant(a: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    """One launch, no host sync: the scale is read from device memory inside the kernel, so
    this stays CUDA-graph safe (fixed shapes, no dependence on tensor *values* on the host)."""
    n = a.numel()
    out = torch.empty_like(a, dtype=FP8)
    BLOCK = 1024
    _static_quant_kernel[(triton.cdiv(n, BLOCK),)](
        a, out, input_scale, n, BLOCK=BLOCK, num_warps=4,
    )
    return out


def _scaled_mm(
    a: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    input_scale: torch.Tensor, uniform_scale: bool, out_dtype: torch.dtype,
    scale_segments: list[tuple[int, int]] | None = None,
) -> torch.Tensor:
    """``a @ (weight_fp8 * weight_scale)^T`` as a W8A8 cuBLASLt GEMM.

    ``weight`` stays in the checkpoint-native row-major ``[N, K]``: ``.t()`` is exactly the
    column-major ``[K, N]`` operand cuBLASLt wants, so the transpose is a stride change and
    never a copy (unlike Marlin, or our own NVFP4 path's K-major repack).

    A genuine per-tensor weight (one scalar repeated down ``weight_scale``) takes the
    tensor-wise path. A fused projection, whose ``weight_scale`` is piecewise-constant
    because each part carries its own scalar, takes the row-wise path -- that keeps every
    part's scale exact, where vLLM/SGLang instead requantize the parts onto a shared maximum
    and eat the precision loss. Row-wise costs ~4% here (5.56 ms vs 5.39 ms per step).

    Where row-wise is unsafe (:func:`rowwise_scaled_mm_ok`) ``scale_segments`` is passed and
    each part runs its own tensor-wise GEMM over ``weight[s:e]`` (still stride-only), outputs
    concatenated: the same W8A8 scheme, not bit-identical (accumulation order differs)."""
    qa = _static_quant(a, input_scale)
    wt = weight.t()  # [N, K] row-major -> [K, N] column-major, stride-only
    sa = input_scale.reshape(())
    if uniform_scale:
        return torch._scaled_mm(
            qa, wt, scale_a=sa, scale_b=weight_scale[0].reshape(()), out_dtype=out_dtype,
        )
    if scale_segments is not None:
        return torch.cat([
            torch._scaled_mm(
                qa, weight[s:e].t(), scale_a=sa, scale_b=weight_scale[s].reshape(()),
                out_dtype=out_dtype,
            )
            for s, e in scale_segments
        ], dim=1)
    return torch._scaled_mm(
        qa, wt,
        scale_a=input_scale.reshape(1, 1).expand(a.shape[0], 1).contiguous(),
        scale_b=weight_scale.reshape(1, -1),
        out_dtype=out_dtype,
    )


def fp8_pertensor_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    uniform_scale: bool = False,
    scale_segments: list[tuple[int, int]] | None = None,
    input_act: str | None = None,
    input_act_scale: float = 1.0,
    *, decode: bool | None = None,
) -> torch.Tensor:
    """``y = act(x) @ (weight_fp8 * weight_scale)^T``. ``weight`` [N, K] fp8-e4m3, ``weight_scale``
    [N] fp32 (per output row). ``scale_segments``: the fused parts' row ranges, precomputed at
    load by the layer; derived here (with a sync) when omitted and needed. ``input_act`` (see
    ``apply_activation``) is folded into the decode GEMV's weight read and applied up front
    on the other paths.

    Whether the activation is quantized is a property of the *deployment*, never of the batch:
    with ``input_scale`` on sm_89+ every M runs W8A8, otherwise every M runs W8A16 (GEMV up to
    ``_GEMV_ROWS`` rows and picked graph rows, GEMM otherwise). Picking the scheme per-M
    would make a request's numerics depend on how many unrelated requests happened to be in
    flight -- and W8A16 at M=1 is worth only ~0.5% (5.53 ms vs 5.56 ms of per-step GEMM)
    anyway. vLLM and SGLang likewise run one
    scheme across all M on any GPU with FP8 tensor cores. The W8A16 kernel itself is picked
    per shape and row count (``select_gemv_paths``): its candidates accumulate the same
    products with FP32 or higher precision. ``decode`` follows the current
    serving batch when omitted; False keeps the winner among the original candidates
    so decode optimization cannot change a prefill's outputs."""
    if decode is None:
        decode = _serving_decode()
    N, K = weight.shape
    lead = x.shape[:-1]
    w8a8 = input_scale is not None and e4m3_native()
    segments = None
    if w8a8 and not uniform_scale and not rowwise_scaled_mm_ok():
        segments = scale_segments if scale_segments is not None else weight_scale_segments(weight_scale)
        if not _segments_w8a8_ok(segments):
            w8a8 = False  # W8A16 below is exact for any per-row scale and never calls _scaled_mm
    rows = x.reshape(-1, x.shape[-1])
    picked = rows.shape[0] in _GEMV_PATH.get((N, K, input_act, str(x.dtype)), ())
    capturing = (x.is_cuda and x.dtype in _TL_DTYPE and K % 16 == 0
                 and (_RECORDING or torch.cuda.is_current_stream_capturing()))
    if (rows.shape[0] <= _GEMV_ROWS or picked or capturing) and not w8a8 and not _USE_REF:
        out = _gemv(rows, e4m3_kernel_view(weight), weight_scale, x.dtype, input_act,
                    input_act_scale, decode=decode).reshape(*lead, N)
    else:
        rows = apply_activation(rows, input_act, input_act_scale)
        if _USE_REF:  # numeric-reference fallback (debug / A-B)
            w = weight.to(x.dtype) * weight_scale.to(x.dtype)[:, None]
            out = (rows @ w.t()).reshape(*lead, N)
        elif w8a8:
            out = _scaled_mm(
                rows, weight, weight_scale, input_scale, uniform_scale, x.dtype,
                scale_segments=segments,
            ).reshape(*lead, N)
        else:
            out = _gemm(rows, e4m3_kernel_view(weight), weight_scale, x.dtype,
                        ieee=decode and x.dtype == torch.float32).reshape(*lead, N)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out


def _serving_decode() -> bool:
    from bigrabbit.core import try_get_current_batch

    batch = try_get_current_batch()
    return batch is None or not batch.uses_extend_path or batch.is_speculative_verify


# One engine per process: every live component belongs to it.
_COMPONENTS: weakref.WeakSet = weakref.WeakSet()


def fp8_components() -> list[Fp8KernelUser]:
    """The live FP8 dense components, for ``Engine.prepare_dense_kernels``."""
    return list(_COMPONENTS)


class Fp8KernelUser:
    """An FP8 dense component: it records the input layouts it runs, so that
    ``prepare_kernels`` can compile their kernels before serving."""

    def _register(self) -> None:
        self._layouts: dict[tuple, tuple[dict, int]] = {}
        _COMPONENTS.add(self)

    def _linear(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                bias: torch.Tensor | None = None, input_scale: torch.Tensor | None = None,
                uniform_scale: bool = False, scale_segments: list[tuple[int, int]] | None = None,
                input_act: str | None = None, input_act_scale: float = 1.0) -> torch.Tensor:
        decode = _serving_decode()
        try:
            rows = x.view(-1, x.shape[-1])
            strides, offset = rows.stride(), (rows.data_ptr() % 16) // rows.element_size()
        except RuntimeError:
            strides, offset = (x.shape[-1], 1), 0  # the reshape below materializes it contiguously
        args = dict(weight=weight, weight_scale=weight_scale, bias=bias, input_scale=input_scale,
                    uniform_scale=uniform_scale, scale_segments=scale_segments,
                    input_act=input_act, input_act_scale=input_act_scale)
        key = x.dtype, x.shape[-1], strides, offset, decode, weight.shape[0], input_act, input_act_scale
        count = x.numel() // x.shape[-1]
        self._layouts[key] = args, max(count, self._layouts.get(key, (None, 0))[1])
        return fp8_pertensor_linear(x, **args, decode=decode)

    def prepare_kernels(self, decode_rows: int, prefill_rows: int) -> None:
        """Run every kernel serving uses for the recorded layouts: decode at its selected row
        counts up to ``decode_rows``, prefill at its selected GEMV rows and GEMM's
        representative rows up to ``prefill_rows``."""
        for key, (args, seen) in list(self._layouts.items()):
            dtype, width, strides, offset, decode, _, act, act_scale = key
            weight, scale = args["weight"], args["weight_scale"]
            shape = *weight.shape, act, str(dtype)
            decode_at = sorted(m for m in _GEMV_PATH.get(shape, {})
                               if m <= max(decode_rows, seen)) if decode else []
            # GEMM rows/strides are runtime values: 1, aligned and unaligned rows within
            # each tile family suffice.
            prefill = not decode or (*key[:4], False, *key[5:]) not in self._layouts
            representatives = {m for m in (1, 2, 16, 64, 65) if m <= prefill_rows} if prefill else set()
            prefill_at = representatives | ({
                m for m, path in _GEMV_PREFILL_PATH.get(shape, {}).items()
                if m <= max(prefill_rows, seen) and path in ("cuda", "triton")} if prefill else set())

            def input_for(rows):
                size = offset + (rows - 1) * strides[0] + (width - 1) * strides[1] + 1
                storage = torch.zeros(size, device=weight.device, dtype=dtype)
                return storage.as_strided((rows, width), strides, offset)

            for rows in sorted(set(decode_at) | prefill_at):
                x = input_for(rows)
                if rows in decode_at:
                    fp8_pertensor_linear(x, **args, decode=True)
                if rows in prefill_at:
                    fp8_pertensor_linear(x, **args, decode=False)
                if rows in representatives:
                    native = args["input_scale"] is not None and e4m3_native()
                    if native and not args["uniform_scale"] and not rowwise_scaled_mm_ok():
                        native = _segments_w8a8_ok(args["scale_segments"] or weight_scale_segments(scale))
                    if not native:
                        _gemm(apply_activation(x, act, act_scale), e4m3_kernel_view(weight), scale, dtype)
            if prefill and act == "silu_mul" and prefill_rows >= 4096:
                # The Triton activation changes its block/stages at this row count.
                apply_activation(input_for(4096), act, act_scale)


# ======================================================================================
# BaseOP linear layers (TP=1, replicated). Buffers: fp8 ``weight`` + fp32 ``weight_scale``.
# ======================================================================================
class Fp8PerTensorLinear(BaseOP, Fp8KernelUser):
    """Replicated per-tensor-FP8 linear: fp8-e4m3 ``weight`` ``[out, in]`` + per-row fp32
    ``weight_scale`` ``[out]`` (a genuine per-tensor weight stores the same scalar in every
    row; a fused projection stores each part's scalar across its own rows).

    ``input_scale`` (modelopt's calibrated per-tensor activation scale) is optional: when the
    checkpoint ships it, batched decode runs W8A8 through cuBLASLt; when it does not (models
    that quantize to fp8 at load), every batch size stays W8A16."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.empty(out_features, in_features, dtype=FP8)
        self.weight_scale = torch.empty(out_features, dtype=torch.float32)
        self.bias = torch.empty(out_features) if has_bias else None
        # Set from the state dict when present. Left as None (not a tensor) so BaseOP's
        # reflective state_dict/load_state_dict skip it entirely on checkpoints without one.
        self.input_scale: torch.Tensor | None = None
        self._uniform_scale = False
        self._scale_segments: list[tuple[int, int]] | None = None
        self._register()

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        # Taken out before BaseOP's reflective pass (so it is not an "unexpected key") and
        # put back after (so that pass does not try to pop it a second time on a reload).
        input_scale = state_dict.pop(_concat_prefix(prefix, "input_scale"), None)
        self.input_scale = None
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        self.input_scale = input_scale
        # Tensor-wise scaling needs one scalar for the whole weight; a fused projection is
        # only piecewise-constant, so decide once here rather than syncing on every forward.
        scale = self.weight_scale
        self._uniform_scale = bool((scale == scale[0]).all().item())
        # Segments for the per-part path; decide row-wise safety now, not under graph capture.
        self._scale_segments = None if self._uniform_scale else weight_scale_segments(scale)
        if self.input_scale is not None and not self._uniform_scale:
            rowwise_scaled_mm_ok()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._linear(
            x, self.weight, self.weight_scale, self.bias,
            self.input_scale, self._uniform_scale, scale_segments=self._scale_segments,
        )

    def forward_activated(self, x: torch.Tensor, act: str, scale: float = 1.0) -> torch.Tensor:
        """``forward(apply_activation(x, act, scale))`` with the activation folded into the
        decode GEMV."""
        return self._linear(
            x, self.weight, self.weight_scale, self.bias,
            self.input_scale, self._uniform_scale, scale_segments=self._scale_segments,
            input_act=act, input_act_scale=scale,
        )


def _tp_info() -> DistributedInfo:
    # Built outside an engine (tests, offline tools) nothing has called set_tp_info: TP1.
    return try_get_tp_info() or DistributedInfo(rank=0, size=1)


class Fp8PerTensorColMerged(Fp8PerTensorLinear):
    """Column-merged per-tensor-FP8 linear (drop-in for ``LinearColParallelMerged``): one fp8
    weight concatenating several projections along the output dim, each split evenly across TP
    ranks; the caller splits the bf16 output by the local ``output_sizes`` as before."""

    def __init__(self, in_features: int, output_sizes: list[int], has_bias: bool = False):
        tp_size = _tp_info().size
        self.output_sizes = [div_even(size, tp_size) for size in output_sizes]
        super().__init__(in_features, sum(self.output_sizes), has_bias)


class Fp8PerTensorRowParallel(Fp8PerTensorLinear):
    """Row-parallel per-row-FP8 linear, the ``LinearRowParallel`` counterpart: a rank holds
    ``in_features / tp`` input channels of every output row with the whole per-row scale, and
    the partial outputs are summed across ranks (``reduce=False``: by the caller)."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False,
                 reduce: bool = True):
        tp_info = _tp_info()
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        self._reduce = reduce
        super().__init__(div_even(in_features, tp_info.size), out_features, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_activated(x, None)

    def forward_activated(self, x: torch.Tensor, act: str | None, scale: float = 1.0) -> torch.Tensor:
        reduce = self._tp_size > 1 and self._reduce
        y = self._linear(
            x, self.weight, self.weight_scale, None if reduce else self.bias,
            self.input_scale, self._uniform_scale, scale_segments=self._scale_segments,
            input_act=act, input_act_scale=scale,
        )
        if reduce:
            y = self._comm.all_reduce(y)
            if self.bias is not None:
                y = y + self.bias.to(y.dtype)
        return y


class Fp8LMHead(Fp8PerTensorLinear):
    """Per-row-FP8 LM head (untied), the W8A16 counterpart of ``ParallelLMHead``: slice to the
    last token per sequence at prefill, then the fp8 GEMV/GEMM instead of a bf16 ``F.linear``
    over the vocabulary matrix. Under TP a rank holds ``ceil(vocab / tp)`` rows and the logits
    are gathered as ``ParallelLMHead`` gathers them."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        tp_info = _tp_info()
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(embedding_dim, div_ceil(num_embeddings, tp_info.size))
        self.num_embeddings = num_embeddings
        self._prefix_segments: dict[int, list | None] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from bigrabbit.core import get_global_ctx

        batch = get_global_ctx().batch
        if batch.uses_extend_path and not batch.is_speculative_verify:
            x = x[batch.attn_metadata.get_last_indices(batch.size)].contiguous()
        return self.forward_selected(x)

    def forward_selected(self, x: torch.Tensor, rows: int | None = None) -> torch.Tensor:
        """Project rows already selected as one output position per request; ``rows``: only the
        first that many vocabulary rows (a draft head; single rank only)."""
        if self._tp_size > 1:
            assert rows is None, "a draft-vocabulary head is TP=1 only"
            from bigrabbit.layers.embedding import gather_vocab_logits

            return gather_vocab_logits(self._comm, super().forward(x), self._tp_size,
                                       self.num_embeddings)
        if rows is None or rows >= self.weight.shape[0]:
            return super().forward(x)
        if rows not in self._prefix_segments:  # decided eagerly, never under graph capture
            self._prefix_segments[rows] = (
                None if self._uniform_scale else weight_scale_segments(self.weight_scale[:rows]))
        return self._linear(
            x, self.weight[:rows], self.weight_scale[:rows],
            None if self.bias is None else self.bias[:rows], self.input_scale,
            self._uniform_scale, scale_segments=self._prefix_segments[rows])


__all__ = [
    "FP8",
    "Fp8KernelUser",
    "Fp8LMHead",
    "Fp8PerTensorLinear",
    "Fp8PerTensorColMerged",
    "Fp8PerTensorRowParallel",
    "fp8_components",
    "fp8_pertensor_linear",
    "rowwise_scaled_mm_ok",
    "weight_scale_segments",
]
