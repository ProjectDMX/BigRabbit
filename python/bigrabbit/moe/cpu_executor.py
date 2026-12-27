"""Python wrapper around the ``_cpu_moe`` C++ executor (--moe-backend cpu).

Owns the persistent CPU worker pool, the per-batch-size pinned IO buffers, and
the per-(layer, batch-size) host-func task descriptors. ``decode`` issues the
whole CUDA-graph-capturable sequence on the current stream:

    D2H (hidden, topk_ids, topk_weights -> pinned)
      -> submit host node (cudaLaunchHostFunc: enqueue MoE task to the pool)
      -> sync host node   (cudaLaunchHostFunc: wait until the pool drains)
      -> H2D (pinned expert output -> GPU)

Buffers and tasks are allocated lazily per batch size. GraphRunner runs an eager
``model.forward()`` at each batch size immediately before capturing it, so the
first (eager) call materializes the stable pinned buffers + task pointers that
the subsequent capture embeds in its host/memcpy nodes.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import os
import threading
import time
import weakref

import torch

from bigrabbit.kernel.pinned import alloc_pinned_tensor
from bigrabbit.utils import init_logger

logger = init_logger(__name__)


_blas_lock = threading.Lock()


def clamp_blas_threads(limit: int) -> list[tuple[str, int, int]]:
    """Reduce process-wide BLAS pools at executor startup, including NumPy's OpenBLAS.

    torch.set_num_threads does not control NumPy's bundled BLAS. Short scoring
    operations can otherwise wake dozens of workers on cores reserved for MoE.
    Concurrent executor initializations must never undo a tighter limit.
    """
    limit = max(1, int(limit))
    with _blas_lock:
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            try:
                current = int(os.environ.get(name, "0"))
            except ValueError:
                current = 0
            if not 0 < current <= limit:
                os.environ[name] = str(limit)

        # Only adjust libraries already loaded in this process. On platforms
        # without /proc or RTLD_NOLOAD, the environment covers future loads.
        if not hasattr(os, "RTLD_NOLOAD"):
            return []
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="ignore") as maps:
                paths = {parts[5] for line in maps if len(parts := line.rstrip().split(None, 5)) == 6}
        except OSError:
            return []

        changed = []
        for path in sorted(paths):
            name = os.path.basename(path)
            if not name.startswith(("libopenblas", "libscipy_openblas", "libmkl_rt", "libblis")):
                continue
            try:
                lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
            except OSError:
                continue
            for getter, setter in (
                ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
                ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
                ("openblas_get_num_threads", "openblas_set_num_threads"),
                ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
                ("bli_thread_get_num_threads", "bli_thread_set_num_threads"),
            ):
                get = getattr(lib, getter, None)
                set_limit = getattr(lib, setter, None)
                if get is None or set_limit is None:
                    continue
                get.argtypes = []
                get.restype = ctypes.c_int
                set_limit.argtypes = [ctypes.c_int]
                set_limit.restype = None
                previous = get()
                if previous > limit:
                    set_limit(limit)
                    actual = get()
                    changed.append((name, previous, actual))
                    logger.info(
                        f"BLAS threads ({name}): {previous} -> {actual} "
                        f"(torch intra-op threads: {torch.get_num_threads()})"
                    )
                break
        return changed


# Flag-based GPU<->CPU handshake for hybrid/cpu decode. The default host-func path
# (cudaLaunchHostFunc submit+sync per layer) pays ~30-50us of callback dispatch latency
# per call with the GPU stream idle -- 2 calls per MoE layer per decode step (~6 ms/step
# on a 75-layer model). Instead the GPU raises a mapped-pinned "ready" flag at submit; a
# persistent CPU coordinator (in _cpu_moe) polls it, runs the layer, and sets a "done"
# flag the GPU waits on at sync -- no host-func round-trip. Both GPU-side operations are
# STREAM MEMORY OPERATIONS (cuStreamWriteValue64 / cuStreamWaitValue64, resolved from the
# driver at runtime): they execute on the GPU front end with no SM-resident kernel, so
# GPU utilization stays truthful during the CPU compute window. (The first cut used a
# spin-wait kernel; that pinned reported utilization at 99% and laptop CPU/GPU dynamic
# power schedulers responded by clamping the CPU frequency -- a net decode regression on
# power-coupled edge devices.) Each (layer, decode batch size) pair gets its own flag
# slot, so every captured decode graph rides the handshake. Where memops are unavailable
# (Windows WDDM, vGPU, old drivers -- functionally probed at startup) or the slot
# capacity is exceeded, decode keeps the host-func path (functional, slower). A Python
# watchdog thread turns a wedged coordinator into a loud RuntimeError (via err[] +
# raise_if_unhealthy) instead of an indefinite stream stall.
# Caveat: the coordinator busy-polls one core while decode traffic flows (idle backoff
# otherwise); BIGRABBIT_CPU_MOE_FLAG_SYNC=0 opts out entirely.
_FLAG_SYNC = os.getenv("BIGRABBIT_CPU_MOE_FLAG_SYNC", "1") != "0"
# Flag slots per MoE layer: covers this many distinct decode batch sizes (captured graph
# sizes plus any eager padded sizes); more than that is unheard of, and the overflow
# just keeps the host-func path for the extra combos.
_FLAG_SLOTS_PER_LAYER = 16
# Pool threads spin up to 50 ms before they park. BIGRABBIT_CPU_MOE_SPIN=0 opts out.
_SPIN_WAIT = os.getenv("BIGRABBIT_CPU_MOE_SPIN", "1") != "0"

# Activation ids must match ActKind in csrc/cpu_moe/cpu_moe_ext.cpp. Id 3 is the
# clamped (up + 1) swiglu "swigluoai", run in the generic GEMV epilogue.
_ACT_IDS = {
    "silu": 0,
    "swish": 0,
    "gelu": 1,
    "gelu_tanh": 2,
    "gelu_pytorch_tanh": 2,
    "swigluoai": 3,
}

# Weight-format ids must match WFmt in csrc/cpu_moe/cpu_moe_ext.cpp.
_WFMT_IDS = {
    "bf16": 0,
    "nvfp4": 1,
    "mxfp4_triton": 2,
    "ds_fp4": 3,
    "gguf": 4,
    "nowag": 5,
}

def compiled_extension_supports(
    activation: str,
    quant_format: str | None = None,
    activation_limit: float | None = None,
) -> bool:
    """Whether ``_cpu_moe`` supports the requested activation, format and clip.

    The engine consults this before an automatic offload-to-hybrid upgrade so a
    stale prebuilt extension stays on offload instead of failing after bank load.
    """
    if activation not in _ACT_IDS:
        return False
    try:
        from bigrabbit.kernel import _cpu_moe
    except ImportError:
        return False
    if getattr(_cpu_moe, "executor_interface_version", 0) != 6:
        return False
    if quant_format is not None:
        format_id = _WFMT_IDS.get(quant_format.partition(":")[0])  # gguf:<types> -> gguf
        if format_id is None:
            return False
        if format_id > getattr(_cpu_moe, "max_weight_format_id", lambda: 4)():
            return False
    # A build without the marker takes the limit but applies it in the generic GEMV
    # epilogue only to the clamped swiglu, silently skipping a clipped SiLU; ds_fp4
    # and NoWAG clip in their own epilogues.
    if (
        activation_limit is not None
        and _ACT_IDS[activation] != _ACT_IDS["swigluoai"]
        and quant_format not in ("ds_fp4", "nowag")
        and not getattr(_cpu_moe, "generic_act_limit", False)
    ):
        return False
    return _ACT_IDS[activation] <= getattr(_cpu_moe, "max_generic_act_id", lambda: 2)()


def require_compiled_support(
    activation: str, quant_format: str, activation_limit: float | None = None
) -> None:
    if quant_format.partition(":")[0] not in _WFMT_IDS:
        raise NotImplementedError(f"CPU MoE has no compute method for {quant_format!r} expert banks")
    if not compiled_extension_supports(activation, quant_format, activation_limit):
        clip = "" if activation_limit is None else f" clipped at {activation_limit:g}"
        raise RuntimeError(
            f"the compiled _cpu_moe extension cannot execute {quant_format!r} experts "
            f"with activation {activation!r}{clip} through the current expert interface; "
            "rebuild it with `python setup.py build_ext --inplace` (or reinstall the wheel)"
        )


def _allowed_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return list(range(os.cpu_count() or 1))


def _core_groups() -> list[list[int]]:
    """The allowed logical CPUs grouped by physical core (SMT siblings together).

    A CPU without sysfs topology counts as its own core.
    """
    groups: dict[str, list[int]] = {}
    for cpu in _allowed_cpus():
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                key = f.read().strip()
        except OSError:
            key = f"cpu{cpu}"
        groups.setdefault(key, []).append(cpu)
    return list(groups.values())


def physical_core_cpus() -> list[int]:
    """One logical CPU per physical core, restricted to this process's affinity.

    MoE decode is memory-bandwidth-bound, so SMT siblings only contend for the
    same core's load ports without adding bandwidth. Picking one logical CPU per
    physical core (and pinning to it) gives the best, most stable bandwidth.
    """
    return [group[0] for group in _core_groups()] or [0]


def gpu_numa_node(device_index: int) -> int:
    """NUMA node of a visible GPU's PCIe slot, -1 when the platform does not say."""
    p = torch.cuda.get_device_properties(device_index)
    bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    try:
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
            return int(f.read())
    except OSError:
        return -1


def _cpu_node(cpu: int) -> int:
    nodes = glob.glob(f"/sys/devices/system/cpu/cpu{cpu}/node[0-9]*")
    return int(nodes[0].rsplit("node", 1)[1]) if nodes else -1


def rank_cpu_share(rank: int, gpu_nodes: list[int]) -> list[int]:
    """Logical CPUs of tensor-parallel ``rank``'s share of the allowed physical cores.

    All ranks run their CPU expert pools at once, and two pools on one core or on SMT
    siblings leave each pool's spin barrier waiting on a descheduled worker. So the cores
    are split disjointly and in contiguous runs (neighbouring cores share an L3). A rank's
    bank pages are first touched, then read by its pool and PCIe copies, from the CPUs it is
    bound to, so a rank draws its cores from its GPU's NUMA node (``gpu_nodes[r]``) alone,
    split evenly with the ranks whose GPUs sit on that node. Only a rank whose node has no
    core left for it joins the node with the most cores per rank.
    """
    groups = _core_groups()
    cores: dict[int, list[int]] = {}  # NUMA node -> its core groups
    for i, group in enumerate(groups):
        cores.setdefault(_cpu_node(group[0]), []).append(i)
    tenants: dict[int, list[int]] = {node: [] for node in sorted(cores)}  # node -> ranks on it
    home = [None] * len(gpu_nodes)
    for r, node in enumerate(gpu_nodes):
        if node in cores and len(tenants[node]) < len(cores[node]):
            home[r] = node
            tenants[node].append(r)
    for r in range(len(gpu_nodes)):
        if home[r] is None:
            home[r] = max(tenants, key=lambda n: len(cores[n]) / (len(tenants[n]) + 1))
            tenants[home[r]].append(r)
    ranks, pool = sorted(tenants[home[rank]]), cores[home[rank]]
    quota = [len(pool) // len(ranks) + (i < len(pool) % len(ranks)) for i in range(len(ranks))]
    i = ranks.index(rank)
    start = sum(quota[:i])
    return sorted(cpu for g in pool[start:start + quota[i]] for cpu in groups[g])


def pool_cpus(rank: int, gpu_nodes: list[int]) -> list[int]:
    """Logical CPUs of TP ``rank``'s CPU expert pool: at TP 1 the allowed CPUs on the GPU's
    NUMA node (all allowed CPUs when none is there), at TP > 1 ``rank_cpu_share``. ``br bench
    bw`` and ``br serve`` both bind to these, so a saved profile holds for what serving gets."""
    if len(gpu_nodes) > 1:
        return rank_cpu_share(rank, gpu_nodes)
    allowed = _allowed_cpus()
    return [cpu for cpu in allowed if gpu_nodes[0] >= 0 and _cpu_node(cpu) == gpu_nodes[0]] or allowed


def bind_cpus(cpus: list[int]) -> None:
    """Move every thread of this process onto ``cpus``."""
    # Threads spawned later (the expert pool and its coordinator) inherit these CPUs, and the
    # default worker count follows them.
    for tid in os.listdir("/proc/self/task"):
        with contextlib.suppress(ProcessLookupError):  # a loader thread may exit meanwhile
            os.sched_setaffinity(int(tid), cpus)


def _spin_wait_ok(core_ids: list[int], coord_core: int) -> bool:
    """Spin only if each pool thread owns a distinct CPU and two CPUs stay free for the main
    and CUDA callback threads."""
    if not _SPIN_WAIT or not hasattr(os, "sched_getaffinity"):
        return False
    pool = list(core_ids) + ([coord_core] if coord_core >= 0 else [])
    if len(set(pool)) != len(pool):
        return False
    return len(set(_allowed_cpus()) - set(pool)) >= 2


def resolve_threads_and_affinity(requested: int) -> tuple[int, list[int]]:
    """Return (num_threads, core_ids) for the worker pool.

    ``requested == 0`` -> one thread per physical core, pinned to it (best for the
    bandwidth-bound GEMV: SMT siblings only contend for a core's load ports and the
    spin-barrier degrades badly when oversubscribed). An explicit count is honored,
    spreading first across physical cores, then across the remaining logical CPUs
    (so distinct hardware threads are used before any core is doubled up).
    """
    reps = physical_core_cpus()
    if requested and requested > 0:
        n = int(requested)
        allowed = _allowed_cpus()
        # physical-core reps first, then the rest of the logical CPUs.
        order = reps + [c for c in allowed if c not in set(reps)]
        if not order:
            order = [0]
        core_ids = [order[i % len(order)] for i in range(n)]
        return n, core_ids
    return len(reps), list(reps)


class CpuMoeExecutor:
    """Decode-time CPU expert compute over an ``OffloadMoeCache``'s host banks
    (bf16, nvfp4, ds_fp4, GGUF or NoWAG — see
    ``_WFMT_IDS`` / ``_resolve_banks``)."""

    def __init__(
        self,
        cache,
        *,
        top_k: int,
        math,
        num_threads: int,
        max_tokens: int,
        device: torch.device,
        expert_method=None,
    ) -> None:
        """``math`` is the layer's :class:`~bigrabbit.moe.expert_format.ExpertMath`; NoWAG
        brings its own through ``expert_method``, every other format's kernels are checked
        against it here."""
        from bigrabbit.kernel import _cpu_moe
        from bigrabbit.moe.expert_format import E4M3_GROUPS, check_expert_math

        fmt = cache.quant_format
        activation = math.activation
        if fmt not in _WFMT_IDS:
            raise NotImplementedError(
                f"--moe-backend cpu/hybrid computes experts on the CPU and supports "
                f"{sorted(_WFMT_IDS)} formats, but this checkpoint's experts are "
                f"{fmt!r}; use --moe-backend offload (GPU-side dequant) instead."
            )
        if activation not in _ACT_IDS:
            raise NotImplementedError(f"CPU MoE backend: unsupported activation {activation!r}")
        require_compiled_support(activation, fmt, math.activation_limit)
        if fmt != "nowag":
            check_expert_math(fmt, math)

        self.num_layers = int(cache.num_layers)
        self.num_experts = int(cache.num_experts)
        self.top_k = int(top_k)
        self.quant_format = fmt
        self.device = device
        self.max_tokens = int(max_tokens)
        router_weight_on_input = bool(math.router_weight_on_input)
        self.apply_router_weight_on_input = router_weight_on_input
        # ds_fp4 returns the fp32 route sum, as its GPU kernels do; the rest return bf16.
        self.output_dtype = torch.float32 if fmt == "ds_fp4" else torch.bfloat16
        # The per-layer tensors and their pointer tables must outlive the executor
        # (C++ holds raw addresses into both).
        self._banks: list[torch.Tensor] = []
        if expert_method is not None and expert_method.prepare_cpu is not None:
            ptrs, (self.H, self.I), self._banks = expert_method.prepare_cpu(
                cache.bank_sources, cache.host_shared)
        else:
            ptrs, (self.H, self.I) = self._resolve_banks(cache, fmt)
        self.layer_layout = (expert_method and expert_method.cpu_layouts) or (fmt,) * self.num_layers

        # Decide the flag handshake up front (env + device + a functional stream-memop
        # probe): its coordinator needs a core of its own, which the auto thread sizing
        # below reserves (a coordinator time-slicing against the GEMV workers measurably
        # destabilizes throughput on fully-subscribed boxes).
        self._flag_sync = _FLAG_SYNC and device.type == "cuda"
        self._cpu_moe = _cpu_moe  # module ref for the decode-path memop calls
        if self._flag_sync:
            probe_scratch = alloc_pinned_tensor(1, dtype=torch.int64)
            probe_scratch.zero_()
            if not _cpu_moe.memops_probe(
                torch.cuda.current_stream().cuda_stream, probe_scratch.data_ptr()
            ):
                logger.info_rank0(
                    "cpu-moe flag handshake unavailable: CUDA stream memory operations "
                    "are not supported here (Windows WDDM / vGPU / old driver); using "
                    "the cudaLaunchHostFunc sync"
                )
                self._flag_sync = False

        nthreads, core_ids = resolve_threads_and_affinity(num_threads)
        coord_core = -1
        if self._flag_sync and num_threads == 0 and nthreads > 2:
            # Auto sizing: give the coordinator the last physical core instead of
            # oversubscribing (workers drop from N to N-1).
            coord_core = core_ids[-1]
            nthreads -= 1
            core_ids = core_ids[:-1]
        self._coord_core = coord_core
        ds_math = {}
        if fmt == "ds_fp4":
            ds_math = {
                "ds_input_group": E4M3_GROUPS[math.gate_up_input_rounding],
                "ds_middle_group": E4M3_GROUPS[math.down_input_rounding],
                "ds_weight_middle": math.router_weight_on_down_input,
            }
        swiglu_limit = math.activation_limit
        self._ext = _cpu_moe.CpuMoeExecutor(
            num_threads=nthreads,
            num_layers=self.num_layers,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.H,
            inter_size=self.I,
            max_tokens=self.max_tokens,
            activation_id=_ACT_IDS[activation],
            apply_router_weight_on_input=1 if router_weight_on_input else 0,
            weight_format=_WFMT_IDS[fmt],
            swiglu_alpha=float(math.activation_alpha),
            swiglu_limit=float(swiglu_limit) if swiglu_limit is not None else float("inf"),
            core_ids=core_ids,
            **ptrs,
            **ds_math,
        )
        self.num_threads = nthreads
        self.core_ids = core_ids
        self.isa = self._ext.isa_name()
        self.host_shared_bytes = self._ext.host_shared_bytes()
        self.spin_wait = _spin_wait_ok(core_ids, coord_core)
        self._ext.set_spin_wait(self.spin_wait)

        spare = len(physical_core_cpus()) - nthreads - (1 if coord_core >= 0 else 0) - 1
        clamp = max(1, min(torch.get_num_threads(), spare))
        if clamp < torch.get_num_threads():
            logger.info_rank0(
                f"torch intra-op threads: {torch.get_num_threads()} -> {clamp} "
                "(cores reserved for the pinned CPU MoE pool)"
            )
            torch.set_num_threads(clamp)
        clamp_blas_threads(clamp)

        self._io: dict[int, dict[str, torch.Tensor]] = {}
        self._tasks: dict[tuple[int, int], int] = {}
        self._pending: tuple[int, int | None] | None = None

        # Flag-based handshake: mapped-pinned ready/done/err int64 arrays (one slot per
        # (MoE layer, decode batch size) pair, allocated as tasks are created) + a
        # persistent CPU coordinator that polls ready[], runs the slot's task on the
        # pool, and sets done[]. Binary per-step protocol (GPU memops: done=0, ready=1;
        # coordinator: consume ready, run, done=1; GPU waits done>=1 -- the WAIT
        # immediate is constant, so CUDA-graph replays are safe). err[] is raised by the
        # WATCHDOG thread when a ready flag stays unanswered (dead coordinator): it
        # poisons done to unblock the stream and raise_if_unhealthy() turns the step
        # into a loud error instead of silent stale output. Buffers are kept alive on
        # self so the coordinator's pinned pointers stay valid for the executor's
        # lifetime (flag_sync itself was decided above, before thread sizing).
        self._ready = self._done = self._err = None
        self._flag_slots: dict[tuple[int, int], int] = {}  # (layer_id, bs) -> slot
        # SD verification adds one decode shape per query-row count.
        self._flag_capacity = self.num_layers * max(_FLAG_SLOTS_PER_LAYER, self.max_tokens)
        if self._flag_sync:
            self._ready = alloc_pinned_tensor(self._flag_capacity, dtype=torch.int64)
            self._done = alloc_pinned_tensor(self._flag_capacity, dtype=torch.int64)
            self._err = alloc_pinned_tensor(self._flag_capacity, dtype=torch.int64)
            self._ready.zero_()
            self._done.fill_(1)
            self._err.zero_()
            self._ext.start_flag_coordinator(
                self._ready.data_ptr(), self._done.data_ptr(), self._flag_capacity,
                self._coord_core,
            )
            self._watchdog_stop = False
            # The thread target holds a WEAKREF and re-derefs it each tick: a bound
            # method would strong-reference the executor forever (the loop never ends
            # on its own), pinning the C++ worker pool and the pinned banks against GC
            # in build-many-engines scenarios. NB: the stop flag / weakref death is
            # observed only between 2 s sleeps, so teardown of the THREAD can lag up to
            # ~2 s -- it is a daemon, so neither GC of the executor (weakref breaks the
            # cycle) nor process exit waits on it.
            self._watchdog = threading.Thread(
                target=_watchdog_main,
                args=(weakref.ref(self),),
                name="cpu-moe-flag-watchdog",
                daemon=True,
            )
            self._watchdog.start()

        # Move a required input FP8 round-trip to the captured GPU path before D2H;
        # the C++ executor then skips its serial host-side equivalent.
        self._prequant_group = E4M3_GROUPS.get(math.gate_up_input_rounding)
        self._gpu_prequant = self._prequant_group is not None and device.type == "cuda"
        if self._gpu_prequant:
            self._ext.set_input_prequant(True)
            logger.info_rank0(
                f"{fmt}: input FP8 round-trip moved to the GPU "
                "(bit-identical grid; the CPU-side scalar round-trip is skipped)"
            )

        logger.info_rank0(
            f"CPU MoE executor ready: threads={nthreads} (pinned to cores "
            f"{core_ids[0]}..{core_ids[-1]}) isa={self.isa} fmt={fmt} "
            f"H={self.H} I={self.I} experts={self.num_experts} layers={self.num_layers} "
            f"top_k={self.top_k} act={activation} max_tokens={self.max_tokens} "
            f"spin_wait={self.spin_wait}"
        )

    def _make_table(self, layers: list[torch.Tensor]) -> torch.Tensor:
        """Build a CPU int64 tensor of per-layer base addresses for one bank.

        ``layers`` is one ``[num_experts, ...]`` tensor per layer (the per-layer host
        bank contract). The C++ side stores this table's pointer and indexes
        ``tbl[layer_id]`` at call time; both the table and the layer tensors are kept
        on ``self._banks`` (GC guard) so the raw pointers stay valid for the
        executor's lifetime.
        """
        assert len(layers) == self.num_layers, (len(layers), self.num_layers)
        table = torch.tensor([t.data_ptr() for t in layers], dtype=torch.int64)
        self._banks.append(table)
        self._banks.extend(layers)
        return table

    def _resolve_banks(self, cache, fmt: str) -> tuple[dict, tuple[int, int]]:
        """Return (pointer kwargs for the C++ ctor, (H, inter_size)) for the given format.

        ``banks[name]`` is a list of ``num_layers`` ``[num_experts, ...]`` tensors
        (the per-layer host bank contract); shapes are read from the first layer so
        per-partition (TP) sizes are exact. Unused pointers are 0. Every pointer kwarg
        is actually a per-layer table's address (see ``_make_table``), not a single
        bank's -- the C++ ctor resolves ``tbl[layer_id]`` per task.
        """
        banks = cache.bank_sources
        if fmt == "bf16":
            gate_up = banks["gate_up"]
            down = banks["down"]
            if gate_up[0].dtype != torch.bfloat16 or down[0].dtype != torch.bfloat16:
                raise NotImplementedError(
                    f"bf16 CPU MoE requires bf16 banks, got {gate_up[0].dtype}/{down[0].dtype}"
                )
            H = int(gate_up[0].shape[2])
            inter_size = int(gate_up[0].shape[1] // 2)
            assert gate_up[0].shape[1] == 2 * inter_size
            assert tuple(down[0].shape[1:]) == (H, inter_size), (down[0].shape, H, inter_size)
            ptrs = {
                "gate_up_ptr": self._make_table(gate_up).data_ptr(),
                "down_ptr": self._make_table(down).data_ptr(),
                "gate_up_scale_ptr": 0,
                "gate_up_global_ptr": 0,
                "down_scale_ptr": 0,
                "down_global_ptr": 0,
                "gate_up_bias_ptr": 0,
                "down_bias_ptr": 0,
            }
            return ptrs, (H, inter_size)

        if fmt == "ds_fp4":
            return self._resolve_dsfp4_banks(banks)

        # nvfp4: packed e2m1 (2/byte) + fp8-e4m3 per-16 block scales + fp16 row globals.
        gup, gus, gug = banks["gate_up_packed"], banks["gate_up_scale"], banks["gate_up_global"]
        dnp, dns, dng = banks["down_packed"], banks["down_scale"], banks["down_global"]
        assert gup[0].dtype == torch.uint8 and dnp[0].dtype == torch.uint8, (gup[0].dtype, dnp[0].dtype)
        assert gus[0].element_size() == 1 and dns[0].element_size() == 1, "block scales must be 1 byte"
        assert gug[0].dtype == torch.float16 and dng[0].dtype == torch.float16, (gug[0].dtype, dng[0].dtype)
        inter_size = int(gup[0].shape[1] // 2)
        H = int(gup[0].shape[2] * 2)
        assert gup[0].shape[1] == 2 * inter_size
        assert H % 16 == 0 and inter_size % 16 == 0, (H, inter_size)
        assert tuple(dnp[0].shape[1:]) == (H, inter_size // 2), (dnp[0].shape, H, inter_size)
        assert tuple(gus[0].shape[1:]) == (2 * inter_size, H // 16), (gus[0].shape, inter_size, H)
        assert tuple(dns[0].shape[1:]) == (H, inter_size // 16), (dns[0].shape, H, inter_size)
        assert tuple(gug[0].shape[1:]) == (2 * inter_size,) and tuple(dng[0].shape[1:]) == (H,)
        ptrs = {
            "gate_up_ptr": self._make_table(gup).data_ptr(),
            "down_ptr": self._make_table(dnp).data_ptr(),
            "gate_up_scale_ptr": self._make_table(gus).data_ptr(),
            "gate_up_global_ptr": self._make_table(gug).data_ptr(),
            "down_scale_ptr": self._make_table(dns).data_ptr(),
            "down_global_ptr": self._make_table(dng).data_ptr(),
            "gate_up_bias_ptr": 0,
            "down_bias_ptr": 0,
        }
        return ptrs, (H, inter_size)

    def _resolve_dsfp4_banks(self, banks: dict) -> tuple[dict, tuple[int, int]]:
        """DeepSeek-V4 ``ds_fp4`` schema: row-major e2m1 (2/byte) + e8m0 per-32 block
        scales, no global, no bias. Layout matches nvfp4 (K contiguous per output row),
        so the C++ GEMV reads it in place. The kernel additionally FP8-round-trips the
        activations (block 128) to match DSV4's W4A8 reference, hence the %128 dims."""
        gup, gus = banks["gate_up_packed"], banks["gate_up_scale"]
        dnp, dns = banks["down_packed"], banks["down_scale"]
        assert gup[0].dtype == torch.uint8 and dnp[0].dtype == torch.uint8, (gup[0].dtype, dnp[0].dtype)
        assert gus[0].element_size() == 1 and dns[0].element_size() == 1, "block scales must be 1 byte"
        inter_size = int(gup[0].shape[1] // 2)
        H = int(gup[0].shape[2] * 2)
        assert gup[0].shape[1] == 2 * inter_size
        assert H % 128 == 0 and inter_size % 128 == 0, (H, inter_size)  # FP8 activation round-trip block=128
        assert tuple(dnp[0].shape[1:]) == (H, inter_size // 2), (dnp[0].shape, H, inter_size)
        assert tuple(gus[0].shape[1:]) == (2 * inter_size, H // 32), (gus[0].shape, inter_size, H)
        assert tuple(dns[0].shape[1:]) == (H, inter_size // 32), (dns[0].shape, H, inter_size)
        ptrs = {
            "gate_up_ptr": self._make_table(gup).data_ptr(),
            "down_ptr": self._make_table(dnp).data_ptr(),
            "gate_up_scale_ptr": self._make_table(gus).data_ptr(),
            "gate_up_global_ptr": 0,
            "down_scale_ptr": self._make_table(dns).data_ptr(),
            "down_global_ptr": 0,
            "gate_up_bias_ptr": 0,
            "down_bias_ptr": 0,
        }
        return ptrs, (H, inter_size)

    def _io_for(self, bs: int) -> dict[str, torch.Tensor]:
        io = self._io.get(bs)
        if io is None:
            io = {
                "x": alloc_pinned_tensor(bs, self.H, dtype=torch.bfloat16),
                "ids": alloc_pinned_tensor(bs, self.top_k, dtype=torch.int32),
                "w": alloc_pinned_tensor(bs, self.top_k, dtype=torch.float32),
                "y": alloc_pinned_tensor(bs, self.H, dtype=self.output_dtype),
            }
            self._io[bs] = io
        return io

    @property
    def pinned_io_bytes(self) -> int:
        """Pinned host staging held for every decode/verify row count seen so far."""
        return sum(t.numel() * t.element_size() for io in self._io.values() for t in io.values())

    def _task_for(self, layer_id: int, bs: int) -> int:
        key = (layer_id, bs)
        task = self._tasks.get(key)
        if task is None:
            io = self._io_for(bs)
            task = self._ext.create_task(
                layer_id,
                bs,
                io["x"].data_ptr(),
                io["ids"].data_ptr(),
                io["w"].data_ptr(),
                io["y"].data_ptr(),
            )
            self._tasks[key] = task
            # Allocate this (layer, bs) combo a flag slot and register its task with the
            # coordinator. Combos past the slot capacity keep the host-func path.
            if self._flag_sync and key not in self._flag_slots:
                slot = len(self._flag_slots)
                if slot < self._flag_capacity:
                    self._flag_slots[key] = slot
                    self._ext.register_flag_task(slot, task)
        return task

    def benchmark_step(self, routes: int | None = None, bs: int = 1, layer: int = 0):
        """Return set_ids(step) and run() for an idle executor before capture.

        Rotate the experts across steps to measure transfers from main memory.
        """
        top_k = self.top_k
        io = self._io_for(bs)
        rng = torch.Generator()
        io["x"].normal_(std=0.1, generator=rng)
        io["w"].uniform_(generator=rng)
        task = self._task_for(layer, bs)
        base = torch.arange(top_k, dtype=torch.int32)
        skipped = base >= (top_k if routes is None else routes)

        def set_ids(i: int) -> None:
            ids = ((i * top_k + base) % self.num_experts).masked_fill(skipped, -1)
            io["ids"].copy_(ids.expand(bs, top_k))

        def run() -> None:
            self._ext.run_task(task)

        return set_ids, run

    def decode(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """One MoE layer of decode on the CPU. Returns a GPU [bs, H] tensor.

        All ops go on the current CUDA stream so the whole thing is captured into
        the active CUDA graph (the two host nodes carry the data dependency on the
        pinned buffers, which hold this step's real routing on replay)."""
        pending = self.decode_submit(layer_id, hidden_states, topk_weights, topk_ids)
        return self.decode_sync(pending)

    def decode_submit(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple:
        """Issue the D2H copies + the CPU-pool submit host node, then return without
        waiting. Lets a caller (the hybrid backend) enqueue GPU work between this and
        :meth:`decode_sync` so the CPU compute overlaps the GPU GEMM / PCIe fetch.

        ``topk_ids`` may carry ``-1`` entries (the C++ kernel skips them), so the CPU
        computes only the routes assigned to it. Returns an opaque handle to pass to
        :meth:`decode_sync`. The output tensor is allocated here so it stays live (and
        distinct from the interleaved GPU work) across the overlap window."""
        bs = hidden_states.shape[0]
        io = self._io_for(bs)
        # D2H: ship this step's activations + routing to pinned host memory.
        self._ship_activations(io, hidden_states)
        io["ids"].copy_(topk_ids.to(torch.int32), non_blocking=True)
        io["w"].copy_(topk_weights.to(torch.float32), non_blocking=True)

        task = self._task_for(layer_id, bs)
        out = torch.empty_like(hidden_states, dtype=self.output_dtype)
        slot = self._flag_slots.get((layer_id, bs)) if self._flag_sync else None
        if slot is not None:
            # Front-end memops: done[slot]=0 then ready[slot]=1 (the coordinator's
            # doorbell). No kernel launched; no host-func round trip.
            self._cpu_moe.memop_submit(
                torch.cuda.current_stream().cuda_stream,
                self._done.data_ptr(), self._ready.data_ptr(), slot,
            )
        else:
            stream = torch.cuda.current_stream().cuda_stream
            self._ext.submit_with_cuda_stream(stream, task)
        self._pending = task, slot
        return (bs, task, out, slot, None)

    def _ship_activations(self, io: dict, hidden_states: torch.Tensor) -> None:
        if self._gpu_prequant:
            # DSV4: apply the reference FP8 round-trip on the GPU (the same kernel the
            # GPU W4A8 path uses -> bit-identical grid) so the CPU side reads
            # pre-quantized activations and skips its serial scalar pass.
            from bigrabbit.kernel.triton.dsv4.fp8_linear import act_quant_fp8_roundtrip

            hidden_states = act_quant_fp8_roundtrip(hidden_states, block=self._prequant_group)
        io["x"].copy_(hidden_states, non_blocking=True)

    def kernel_submit(self, layer_id: int, hidden_states: torch.Tensor) -> tuple | None:
        """:meth:`decode_submit` for a caller whose next kernel writes this layer's routes,
        weights and doorbell itself (the hybrid ensure kernel). Returns a sync handle
        and the routing and optional activation buffers, or None without a flag slot."""
        bs = hidden_states.shape[0]
        task = self._task_for(layer_id, bs)
        slot = self._flag_slots.get((layer_id, bs)) if self._flag_sync else None
        if slot is None:
            return None
        io = self._io[bs]
        # The single routing block can ship small contiguous inputs on demand.
        # Larger transfers need DMA bandwidth.
        x = hidden_states
        if self._gpu_prequant or not x.is_contiguous() or x.numel() > 16384:
            self._ship_activations(io, x)
            x = None
        cpu_any = torch.empty((), dtype=torch.bool, device=hidden_states.device)
        targets = (io["ids"], io["w"], self._done[slot], self._ready[slot], cpu_any,
                   x, io["x"] if x is not None else None)
        # If the routing kernel never launches, done[slot] is still set.
        self._pending = task, slot
        return (bs, task, None, slot, cpu_any), targets

    def submit_rows(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple:
        """:meth:`decode_submit` for an eager prefill chunk of any row count. The rows are
        padded up to a multiple of 64 with skipped (-1) routes, so a few pinned buffers, tasks
        and flag slots serve every chunk; :meth:`decode_sync` returns the padded rows."""
        pad = -hidden_states.shape[0] % 64
        F = torch.nn.functional
        return self.decode_submit(
            layer_id, F.pad(hidden_states, (0, 0, 0, pad)), F.pad(topk_weights, (0, 0, 0, pad)),
            F.pad(topk_ids, (0, 0, 0, pad), value=-1))

    def _wait_for_cpu(self, task: int, slot: int | None) -> None:
        if slot is not None:
            # Front-end WAIT(done[slot] >= 1): blocks this stream's later nodes without
            # occupying an SM, so GPU utilization stays truthful during the CPU window.
            self._cpu_moe.memop_sync(
                torch.cuda.current_stream().cuda_stream, self._done.data_ptr(), slot,
            )
        else:
            stream = torch.cuda.current_stream().cuda_stream
            self._ext.sync_with_cuda_stream(stream, task)
        self._pending = None

    def drain(self) -> None:
        """An interrupted GPU forward may have submitted CPU work without its wait."""
        if self._pending is not None:
            self._wait_for_cpu(*self._pending)
            torch.cuda.current_stream().synchronize()
        self.raise_if_unhealthy()

    def decode_sync(self, pending: tuple, *, add_to: torch.Tensor | None = None, wait=None) -> torch.Tensor:
        """Wait for a prior :meth:`decode_submit` and return its result on the GPU."""
        bs, task, out, slot, cpu_any = pending
        if wait is not None:
            from bigrabbit.moe.offload_kernels import start_wait

            start_wait[(1,)](wait, num_warps=1)
        self._wait_for_cpu(task, slot)
        io = self._io[bs]
        if cpu_any is not None and add_to is not None:
            from bigrabbit.moe.offload_kernels import merge_cpu

            result = add_to.to(torch.promote_types(add_to.dtype, self.output_dtype)).contiguous()
            merge_cpu(result, io["y"], cpu_any, wait)
            return result
        if out is None:
            out = torch.empty(io["y"].shape, dtype=self.output_dtype, device=cpu_any.device)
        out.copy_(io["y"], non_blocking=True)
        if cpu_any is not None:
            # Without CPU routes the pool did not run and y holds an earlier layer's result.
            out = torch.where(cpu_any, out, 0)
        return out if add_to is None else add_to + out

    def _watchdog_tick(self, suspects: dict) -> None:
        """One watchdog sampling round (called every 2 s by ``_watchdog_main``).

        A slot is only declared dead when THREE things hold across >=10 s: its doorbell
        is still pending (ready==1 && done==0), it was already pending when first
        suspected, and the coordinator has served NOTHING on it since (flag_served_count
        unchanged). The served-count criterion kills the false-positive window: two
        point samples can land on the same slot's (independent, us-scale) pending
        windows under heavy external load, but a coordinator that made progress in
        between is alive by definition. ``suspects`` maps slot -> (first_seen,
        served_at_first_sight) and persists across ticks."""
        stuck = (self._ready == 1) & (self._done == 0)
        if not bool(stuck.any()):
            suspects.clear()
            return
        now = time.monotonic()
        pending = set(stuck.nonzero().flatten().tolist())
        for slot in list(suspects):
            if slot not in pending:
                del suspects[slot]
        dead = []
        for slot in pending:
            served = self._ext.flag_served_count(slot)
            first_seen, served_then = suspects.get(slot, (None, None))
            if first_seen is None or served != served_then:
                suspects[slot] = (now, served)  # new suspect, or alive-but-loaded: rearm
                continue
            if now - first_seen >= 10.0:
                dead.append(slot)
        if not dead:
            return
        logger.error(
            f"cpu-moe flag watchdog: slots {dead} unanswered for >10s with no coordinator "
            "progress (wedged/dead); poisoning done[] and failing the next step"
        )
        for i in dead:
            self._err[i] = 1
        for i in dead:
            self._done[i] = 1  # after err: unblock the stream into a checked failure
            suspects.pop(i, None)

    def raise_if_unhealthy(self) -> None:
        """Raise if the flag watchdog fired (a doorbell stayed unanswered because the
        coordinator never responded). Called by the engine once per forward -- a single
        pinned read -- so a dead coordinator surfaces as a loud error on the next step
        instead of silently shipping stale expert outputs."""
        if self._err is not None and bool((self._err != 0).any()):
            raise RuntimeError(
                "CPU MoE flag-handshake watchdog fired: a decode step's doorbell was "
                "never answered by the coordinator thread (its outputs cannot be "
                "trusted). This indicates a wedged/killed coordinator; restart the "
                "engine, or set BIGRABBIT_CPU_MOE_FLAG_SYNC=0 to use the "
                "cudaLaunchHostFunc sync."
            )


def _watchdog_main(executor_ref) -> None:
    """Watchdog daemon body: weakref-deref per tick so the thread never keeps a dead
    executor alive (see the start site in ``CpuMoeExecutor.__init__``)."""
    suspects: dict = {}
    while True:
        time.sleep(2.0)
        executor = executor_ref()
        if executor is None or executor._watchdog_stop or executor._ready is None:
            return
        try:
            executor._watchdog_tick(suspects)
        finally:
            del executor  # drop the strong ref before the next sleep
