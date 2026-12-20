"""Bounded startup measurement of NoWAG expert candidates, and its local result cache.

Preparation times complete calls of a short candidate list on the loaded experts with
uniform, concentrated and mixed routes, keeps one candidate where it wins everywhere and
a device-selected pair where the winner follows the routes, and checks both on held-out
skewed routes. Measured choices are saved per device, build, computation, bank capacity
and workspace, and reused only on an exact match.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import torch

from .moe_auto import (
    EXACT,
    GROUPED,
    ROUTEWISE,
    TRITON,
    MoeCandidate,
    MoeProblem,
    default_candidate,
    moe_auto_workspace_spec,
    nowag_moe_auto,
    shortfall,
)
from .moe_tuning import MoeCudaLaunchPlan, MoeCudaStageConfig

# Bump when the measurement or the choice rule changes meaning.
STRATEGY_VERSION = 9
PROBLEM_SECONDS = 2.0
MAX_CANDIDATES = 8
ROUNDS = 3
TOLERANCE = 0.05
MAX_NRMSE = 0.01
PRUNE = 1.5
# Prefill: representative lengths (each view's ends are added; denser where the winner
# turns with the routes) and held-out checks near each segment's geometric middle.
PREFILL_LENGTHS = (16, 48, 128, 384, 1024)
PREFILL_HOLDOUTS = (32, 80, 224, 640, 3072)
PREFILL_SECONDS = 5.0
# A challenger needs a prediction this much lower than the main candidate.
MARGIN = 0.10
_FIT = ("uniform", "concentrated", "mixed")
_HELD_OUT = "skewed"
_KINDS = _FIT + (_HELD_OUT,)


def _stage(block_m: int, tasks: int = 2) -> MoeCudaStageConfig:
    return MoeCudaStageConfig(block_m=block_m, block_n=128, num_warps=8, num_stages=2,
                              tasks_per_cta=tasks)


def _adaptive(tasks: int, policy: str = "bm16") -> MoeCudaLaunchPlan:
    return MoeCudaLaunchPlan(_stage(16, tasks), _stage(16, tasks), "manual", None,
                             adaptive_m_tiles=True, adaptive_residual_policy=policy)


# In priority order: the families and launches that won the 4090 curve points most often.
_SHORTLIST = (
    MoeCandidate(TRITON),
    MoeCandidate(GROUPED, num_warps=4, ctas_per_sm=1),
    MoeCandidate(ROUTEWISE, num_warps=14, ctas_per_sm=1),
    MoeCandidate(EXACT, MoeCudaLaunchPlan(_stage(16), _stage(16), "manual", None)),
    MoeCandidate(EXACT, _adaptive(1)),
    MoeCandidate(EXACT, MoeCudaLaunchPlan(_stage(32), _stage(64), "manual", None)),
    MoeCandidate(EXACT, _adaptive(4)),
    MoeCandidate(ROUTEWISE, num_warps=8, ctas_per_sm=1),
    MoeCandidate(EXACT, MoeCudaLaunchPlan(
        replace(_stage(16), shared_codebook_entries=4096, assignment_l2_only=True), _stage(16),
        "manual", None)),
)


def label(candidate: MoeCandidate) -> str:
    if candidate.backend == ROUTEWISE:
        return f"routewise_w{candidate.num_warps}_c{candidate.ctas_per_sm}"
    if candidate.backend == GROUPED:
        return "grouped4_w4"
    if candidate.backend == TRITON:
        return "triton"
    plan = candidate.launch_plan
    if plan.adaptive_m_tiles:
        return f"exact_adaptive_{plan.adaptive_residual_policy}_t{plan.gate_up.tasks_per_cta}"
    cache = (f"_cb{plan.gate_up.shared_codebook_entries}" if plan.gate_up.shared_codebook_entries
             else "") + ("_l2" if plan.gate_up.assignment_l2_only else "")
    return (f"exact_g{plan.gate_up.block_m}n{plan.gate_up.block_n}{cache}"
            f"_d{plan.down.block_m}n{plan.down.block_n}")


def candidate_from_record(record: dict) -> MoeCandidate:
    plan = record["launch_plan"]
    if plan is not None:
        plan = MoeCudaLaunchPlan(**{**plan, "gate_up": MoeCudaStageConfig(**plan["gate_up"]),
                                    "down": MoeCudaStageConfig(**plan["down"])})
    return MoeCandidate(**{**record, "launch_plan": plan})


def _extra(problem: MoeProblem, candidates: tuple[MoeCandidate, ...],
           workspace: dict[str, torch.Tensor] | None, rows: int, top_k: int,
           bank_rows: int) -> int:
    """Bytes a call allocates beyond ``workspace``; without one, beyond the default path's
    own per-call buffers."""
    if workspace is not None:
        return shortfall(candidates, workspace, rows=rows, top_k=top_k, bank_rows=bank_rows,
                         model_num_experts=problem.num_experts)
    return max(0, _call_bytes(_spec(problem, candidates, rows, top_k, bank_rows))
               - _call_bytes(_baseline(problem, rows, top_k, bank_rows)))


def shortlist(problem: MoeProblem, rows: int, top_k: int, bank_rows: int,
              workspace: dict[str, torch.Tensor] | None, extra_bytes: int, *, decode: bool,
              ) -> tuple[list[MoeCandidate], dict[str, str]]:
    """Candidates able to compute this call with at most ``extra_bytes`` beyond
    ``workspace`` (see :func:`_extra`), and why others are out."""
    excluded = {}
    capability = torch.cuda.get_device_capability(problem.device_index)
    shortlist = list(dict.fromkeys(
        (default_candidate(problem, rows, top_k, bank_rows, decode),)
        + _SHORTLIST))
    kept = []
    for candidate in shortlist:
        name = label(candidate)
        if candidate.backend in (ROUTEWISE, GROUPED) and not problem.routewise:
            excluded[name] = "capability"
        elif candidate.backend == EXACT and (
                capability < (8, 0) or problem.hidden_size % 128 or problem.intermediate_size % 128):
            excluded[name] = "capability"
        elif (missing := _extra(problem, (candidate,), workspace, rows, top_k, bank_rows)
              ) > extra_bytes:
            excluded[name] = f"workspace +{missing} bytes"
        elif len(kept) == MAX_CANDIDATES:
            excluded[name] = "candidate limit"
        else:
            kept.append(candidate)
    return kept, excluded


def _routes(kind: str, valid: torch.Tensor, rows: int, top_k: int,
            generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Bank-row ids drawn from the loaded rows ``valid`` and normalized weights."""
    n = valid.numel()
    device = valid.device
    if kind == "concentrated":
        picks = torch.arange(top_k, device=device).expand(rows, top_k)
    else:
        logits = torch.zeros(rows, n, device=device)
        if kind == _HELD_OUT:
            logits -= torch.arange(n, device=device).log1p()
        picks = (logits - torch.empty_like(logits).exponential_(generator=generator).log()
                 ).topk(top_k, dim=1).indices
        if kind == "mixed":
            picks[rows // 2:] = torch.arange(top_k, device=device)
    weights = torch.rand(rows, top_k, device=device, generator=generator) + 0.1
    return valid[picks].to(torch.int32).contiguous(), weights / weights.sum(1, keepdim=True)


def _work(ids: torch.Tensor, block: int) -> int:
    valid = ids[ids >= 0]
    if block == 0:
        return valid.numel()
    return int(((valid.bincount() + block - 1) // block).sum())


def _nrmse(actual: torch.Tensor, reference: torch.Tensor) -> float:
    a, r = actual.float(), reference.float()
    return ((a - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-8)).item()


class _Bench:
    """Static inputs and cold timed calls: graph replays with a workspace (decode), eager
    calls without one (prefill runs eager and holds one call's buffers at a time)."""

    def __init__(self, problem, banks, codebook, valid, rows, top_k, workspace, flush):
        self.problem, self.banks, self.codebook = problem, banks, codebook
        self.rows, self.top_k, self.workspace, self.flush = rows, top_k, workspace, flush
        generator = torch.Generator(device=valid.device).manual_seed(rows * 131 + top_k)
        self.x = (torch.randn(rows, problem.hidden_size, device=valid.device,
                              generator=generator) * 0.5).to(torch.bfloat16)
        self.routes = {kind: _routes(kind, valid, rows, top_k, generator)
                       for kind in _FIT + (_HELD_OUT,)}
        self.ids = torch.empty(rows, top_k, dtype=torch.int32, device=valid.device)
        self.weights = torch.empty(rows, top_k, device=valid.device)
        self.out = torch.empty_like(self.x)
        self.graphs = {}
        self.use(_FIT[0])  # graph warmup runs on valid routes

    def run(self, candidates) -> torch.Tensor:
        return nowag_moe_auto(
            hidden_states=self.x, topk_ids=self.ids, topk_weights=self.weights,
            codebook=self.codebook, banks=self.banks, candidates=candidates,
            workspace=self.workspace, output=self.out, model_num_experts=self.problem.num_experts)

    def use(self, kind: str) -> None:
        ids, weights = self.routes[kind]
        self.ids.copy_(ids)
        self.weights.copy_(weights)

    def eager(self, candidates, kind: str) -> torch.Tensor:
        self.use(kind)
        return self.run(candidates).clone()

    def capture(self, candidates) -> None:
        if self.workspace is None:
            self.graphs[candidates] = None
            self.run(candidates)  # compile before timing
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.run(candidates)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.run(candidates)
        self.graphs[candidates] = graph

    def time(self, candidates, kind: str) -> float:
        """Microseconds of one call after evicting L2."""
        self.use(kind)
        self.flush.add_(1)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if self.workspace is None:
            self.run(candidates)
        else:
            self.graphs[candidates].replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000.0


def _fit_line(points: list[tuple[int, float]]) -> tuple[float, float]:
    """Least-squares ``base + slope * work``; flat when the work does not vary."""
    works = [w for w, _ in points]
    times = [t for _, t in points]
    mean_w, mean_t = statistics.fmean(works), statistics.fmean(times)
    spread = sum((w - mean_w) ** 2 for w in works)
    if spread == 0:
        return mean_t, 0.0
    slope = sum((w - mean_w) * (t - mean_t) for w, t in points) / spread
    return mean_t - slope * mean_w, slope


def _measure_rows(problem, bench, candidates, deadline, *, seconds=PROBLEM_SECONDS,
                  pairs=True) -> dict:
    """Time each candidate on every route kind and choose for this row count (with
    ``pairs``, also try a device-selected pair), timing for at most ``seconds`` after the
    reference and each candidate's first (compiling) call, never past ``deadline``."""
    started = time.monotonic()
    kinds = _KINDS
    result = {"excluded": {}, "times_us": {}}
    triton = MoeCandidate(TRITON)
    references = {kind: bench.eager((triton,), kind) for kind in kinds}
    # The generic path's compilation is mandatory startup work, outside this problem's budget.
    result["reference_seconds"] = round(time.monotonic() - started, 3)
    live = []
    for candidate in candidates:
        if time.monotonic() > deadline:
            result["excluded"][label(candidate)] = "deadline"
            continue
        name = label(candidate)
        checked = time.monotonic()
        try:
            errors = [_nrmse(bench.eager((candidate,), kind), references[kind]) for kind in kinds]
        except torch.cuda.OutOfMemoryError:
            result["excluded"][name] = "device memory"
            continue
        except ValueError as error:  # a launch this shape rejects; GPU faults still raise
            result["excluded"][name] = f"rejected: {error}"
            continue
        if not all(e <= MAX_NRMSE for e in errors):  # NaN fails too
            result["excluded"][name] = f"numerics {max(errors):.3g}"
            continue
        captured = time.monotonic()
        bench.capture((candidate,))
        result.setdefault("check_seconds", {})[name] = round(captured - checked, 3)
        result.setdefault("capture_seconds", {})[name] = round(time.monotonic() - captured, 3)
        live.append(candidate)
    if not live:
        return result
    # First calls compile each candidate once per process; only timing spends the row budget.
    deadline = min(deadline, time.monotonic() + seconds)
    samples = {(c, k): [] for c in live for k in kinds}
    for round_index in range(ROUNDS):
        for candidate in live:
            for kind in kinds:
                if time.monotonic() > deadline:
                    result["incomplete"] = "deadline"
                    return result
                samples[candidate, kind].append(bench.time((candidate,), kind))
        if round_index == 0:
            # A candidate far behind on every route kind cannot be chosen; stop timing it.
            first = {k: min(samples[c, k][0] for c in live) for k in kinds}
            dropped = [c for c in live if all(samples[c, k][0] > PRUNE * first[k] for k in kinds)]
            for candidate in dropped:
                result["excluded"][label(candidate)] = f"slower than {PRUNE}x the best"
            live = [c for c in live if c not in dropped]
    times = {key: statistics.median(samples[key]) for key in samples if key[0] in live}
    result["times_us"] = {label(c): {k: round(times[c, k], 2) for k in kinds} for c in live}
    result["candidates"] = {label(c): asdict(c) for c in live}
    result["works"] = {label(c): {k: _work(bench.routes[k][0], c.align_block(
        bench.rows, bench.top_k, problem.num_experts)) for k in kinds} for c in live}
    best = {k: min(times[c, k] for c in live) for k in kinds}
    score = {c: max(times[c, k] / best[k] for k in kinds) for c in live}
    single = min(live, key=score.get)
    result.update(choice=[asdict(single)], score=round(score[single], 4))
    winners = list(dict.fromkeys(min(live, key=lambda c: times[c, k]) for k in _FIT))
    if pairs and score[single] > 1 + TOLERANCE and len(winners) > 1:
        aligns = [c.align_block(bench.rows, bench.top_k, problem.num_experts) for c in winners[:2]]
        works = [[_work(bench.routes[k][0], a) for k in kinds] for a in aligns]
        pair = tuple(
            replace(c, base=base, slope=slope, work_low=min(w), work_high=max(w))
            for c, w in zip(winners[:2], works)
            for base, slope in [_fit_line([(w[i], times[c, k]) for i, k in enumerate(_FIT)])])
        if time.monotonic() < deadline:
            bench.capture(pair)
            gated = {k: statistics.median(bench.time(pair, k) for _ in range(ROUNDS))
                     for k in kinds}
            gated_score = max(gated[k] / best[k] for k in kinds)
            result["gated_us"] = {k: round(v, 2) for k, v in gated.items()}
            if gated_score < score[single]:
                result.update(choice=[asdict(c) for c in pair],
                              score=round(gated_score, 4))
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


@lru_cache(maxsize=1)
def _build_version() -> str | None:
    """This exact build: the commit of an unmodified source checkout, or the version of the
    installed package these modules come from; None when neither identifies it."""
    package = Path(__file__).resolve().parents[2]
    if any((parent / ".git").exists() for parent in package.parents):
        git = ["git", "-c", "safe.directory=*", "-C", str(package)]
        try:
            head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
            dirty = subprocess.run(git + ["status", "--porcelain", "--", "."],
                                   capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
        return None if dirty else head
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution("bigrabbit")
    except PackageNotFoundError:
        return None
    return dist.version if Path(dist.locate_file("bigrabbit")).resolve() == package else None


def _driver_version() -> str:
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlSystemGetDriverVersion()
    except Exception:  # an unreadable driver version only narrows reuse
        return "unknown"


def cache_key(problem: MoeProblem, *, phase: str, top_k: int, bank_rows: int,
              workspace_bytes: int, sample_rows: int) -> dict | None:
    """Every field a saved choice depends on; None when this build cannot be identified."""
    import triton

    build = _build_version()
    if build is None:
        return None
    props = torch.cuda.get_device_properties(problem.device_index)
    return {
        "strategy": STRATEGY_VERSION, "build": build, "torch": torch.__version__,
        "triton": triton.__version__, "cuda": torch.version.cuda, "driver": _driver_version(),
        "device": props.name, "capability": [props.major, props.minor],
        "sms": props.multi_processor_count, "memory": props.total_memory,
        "dtype": str(problem.dtype), "group_size": problem.group_size,
        "assignment_bits": problem.assignment_bits, "layout": problem.assignment_layout,
        "math": problem.math.profile_identity(), "hidden": problem.hidden_size,
        "intermediate": problem.intermediate_size, "experts": problem.num_experts,
        "sharded": problem.sharded, "bank_rows": bank_rows, "top_k": top_k,
        "phase": phase, "workspace_bytes": workspace_bytes, "sample_rows": sample_rows,
        "l2": "evicted",
    }


def cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "bigrabbit" / "nowag-auto"


def _cache_path(key: dict) -> Path:
    name = "_".join(str(key[f]) for f in ("device", "hidden", "intermediate", "experts",
                                          "bank_rows", "top_k", "phase"))
    return cache_dir() / (name.replace(" ", "-").replace("/", "-") + ".json")


def _load(key: dict) -> tuple[dict, str]:
    """Saved rows for exactly ``key`` and why nothing was reused, if so."""
    try:
        entries = json.loads(_cache_path(key).read_text())
    except FileNotFoundError:
        return {}, "no saved results"
    except (OSError, ValueError) as error:
        return {}, f"unreadable: {error}"
    for entry in entries:
        if entry.get("key") == key:
            return entry["rows"], ""
    return {}, "no compatible entry"


def _save(key: dict, rows: dict) -> str:
    """Merge ``rows`` into the saved entry for ``key``; returns an error, if any."""
    path = _cache_path(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            entries = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            entries = []
        entry = next((e for e in entries if e.get("key") == key), None)
        if entry is None:
            entries.append({"key": key, "rows": rows})
        else:
            entry["rows"].update(rows)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entries, indent=1))
        tmp.replace(path)
    except OSError as error:
        return str(error)
    return ""


def _estimate(covered: dict[str, dict]) -> tuple[MoeCandidate, ...]:
    """Prefill candidates from a few measured lengths: the smallest set (up to three) whose
    best member stays within ``MARGIN`` of the fastest at every measured length and route
    kind, grown greedily from the best single candidate. Several members are selected on
    the device by cost lines fitted over the lengths, each challenger needing a ``MARGIN``
    lower prediction than the first."""
    entries = list(covered.values())
    names = sorted(set.intersection(*(set(e["times_us"]) for e in entries)))
    ratios = {n: [e["times_us"][n][k] / min(t[k] for t in e["times_us"].values())
                  for e in entries for k in _KINDS] for n in names}

    def worst(members):
        return max(min(ratios[n][i] for n in members) for i in range(len(ratios[names[0]])))

    chosen = [min(names, key=lambda n: worst([n]))]
    while len(chosen) < 3 and worst(chosen) > 1 + MARGIN:
        best = min((n for n in names if n not in chosen), key=lambda n: worst(chosen + [n]),
                   default=None)
        if best is None or worst(chosen + [best]) >= worst(chosen):
            break
        chosen.append(best)
    record = {n: r for e in entries for n, r in e["candidates"].items()}
    if len(chosen) == 1:
        return (candidate_from_record(record[chosen[0]]),)
    result = []
    for i, name in enumerate(chosen):
        base, slope = _fit_line([(e["works"][name][k], e["times_us"][name][k])
                                 for e in entries for k in _FIT])
        works = [e["works"][name][k] for e in entries for k in _KINDS]
        scale = 1.0 if i == 0 else 1 + MARGIN
        result.append(replace(candidate_from_record(record[name]), base=base * scale,
                              slope=slope * scale, work_low=min(works), work_high=max(works)))
    return tuple(result)


def _check(bench_for, paths: dict[str, tuple], rows_list, deadline) -> dict[str, float] | None:
    """Each path's worst ratio to the fastest path over held-out rows and route kinds (a
    path whose output disagrees with the first path's counts as infinitely slow), or None
    when the deadline cuts the check short."""
    worst = dict.fromkeys(paths, 0.0)
    for rows in rows_list:
        if time.monotonic() > deadline:
            return None
        bench = bench_for(rows)
        names = list(paths)
        reference = bench.eager(paths[names[0]], _FIT[0])
        for name in names:
            if _nrmse(bench.eager(paths[name], _FIT[0]), reference) > MAX_NRMSE:
                worst[name] = float("inf")
            bench.capture(paths[name])
        for kind in _KINDS:
            times = {n: statistics.median(bench.time(paths[n], kind) for _ in range(ROUNDS))
                     for n in names}
            fastest = min(times.values())
            for name in names:
                worst[name] = max(worst[name], times[name] / fastest)
        del bench
    return {name: round(ratio, 4) for name, ratio in worst.items()}


def _spec(problem, candidates, rows, top_k, bank_rows) -> dict[str, torch.Tensor]:
    """Shapes of the buffers a call of ``candidates`` without a workspace allocates."""
    return {name: torch.empty(shape, dtype=dtype, device="meta")
            for name, (shape, dtype) in moe_auto_workspace_spec(
        candidates, rows=rows, top_k=top_k, hidden_size=problem.hidden_size,
        intermediate_size=problem.physical_intermediate_size, bank_rows=bank_rows,
        model_num_experts=problem.num_experts).items()}


def _baseline(problem, rows, top_k, bank_rows) -> dict[str, torch.Tensor]:
    return _spec(problem, (default_candidate(problem, rows, top_k, bank_rows, False),),
                 rows, top_k, bank_rows)


def _call_bytes(buffers: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in buffers.values())


def _measurable(baseline, graphs: bool, flush_bytes: int, temporary_bytes: int) -> bool:
    """Whether timing fits the temporary memory: graphs keep each timed candidate's buffers,
    eager calls free them in between; half of it is the candidates' own extra storage."""
    return (flush_bytes + (3 if graphs else 1) * _call_bytes(baseline) + temporary_bytes // 2
            <= temporary_bytes)


def _prepare_phase(problem, phase, *, banks, codebook, valid, rows_list, top_k, workspace,
                   temporary_bytes, deadline, flush_bytes, seconds=PROBLEM_SECONDS,
                   pairs=True) -> tuple[dict, dict]:
    """Saved or measured choices for one phase's row counts, and its report."""
    bank_rows = banks["gate_assignments"].shape[0]
    valid = torch.as_tensor(valid, device=codebook.device).flatten()
    extra = temporary_bytes // 2
    report = {"bank_rows": bank_rows, "uncovered": {}}
    if valid.numel() < top_k:
        report["skipped"] = "too few loaded experts to sample routes"
        return {}, report
    workspace_bytes = 0 if workspace is None else _call_bytes(workspace)
    key = cache_key(problem, phase=phase, top_k=top_k, bank_rows=bank_rows,
                    workspace_bytes=workspace_bytes, sample_rows=valid.numel())
    saved, reason = ({}, "build not identifiable") if key is None else _load(key)
    saved = {r: v for r, v in saved.items() if v["extra_bytes"] <= extra and (
        int(r) in rows_list or phase == "prefill" and rows_list[0] <= int(r) <= rows_list[-1])}
    report["cache"] = "hit" if saved else reason or "no saved choice for these rows within this memory allowance"
    measured = {}
    for rows in rows_list:
        if str(rows) in saved:
            continue
        if time.monotonic() > deadline:
            report["uncovered"][str(rows)] = "deadline"
            continue
        baseline = workspace or _baseline(problem, rows, top_k, bank_rows)
        # Release reusable eager blocks; graph-private reserves stay unavailable.
        torch.cuda.empty_cache()
        available = min(temporary_bytes, torch.cuda.mem_get_info(codebook.device)[0])
        if not _measurable(baseline, workspace is not None, flush_bytes, available):
            report["uncovered"][str(rows)] = "temporary memory"
            if phase != "prefill":
                continue
            # Compilation can shrink the allowance after the representative lengths were
            # planned. Still measure the longest smaller point that fits this live budget.
            while rows > rows_list[0] and not _measurable(
                    _baseline(problem, rows, top_k, bank_rows), False, flush_bytes, available):
                rows = max(rows_list[0], 1 << ((rows - 1).bit_length() - 1))
            if (str(rows) in saved or str(rows) in measured or not _measurable(
                    _baseline(problem, rows, top_k, bank_rows), False, flush_bytes, available)):
                continue
        candidates, excluded = shortlist(problem, rows, top_k, bank_rows, workspace,
                                         min(extra, available // 2), decode=phase == "decode")
        flush = torch.empty(flush_bytes // 4, dtype=torch.float32, device=codebook.device)
        bench = _Bench(problem, banks, codebook, valid, rows, top_k, workspace, flush)
        result = _measure_rows(problem, bench, candidates, deadline, seconds=seconds, pairs=pairs)
        del bench, flush
        result["excluded"].update(excluded)
        if "choice" in result and "incomplete" not in result:
            result["extra_bytes"] = _extra(
                problem, tuple(candidate_from_record(c) for c in result["choice"]), workspace,
                rows, top_k, bank_rows)
            measured[str(rows)] = result
        else:
            report["uncovered"][str(rows)] = result.get("incomplete", "no valid candidate")
    covered = {**saved, **measured}
    if measured and key is not None:
        error = _save(key, measured)
        if error:
            report["cache_write"] = error
    report["rows"] = {r: {"choice": [label(candidate_from_record(c)) for c in v["choice"]],
                          "score": v["score"], "extra_bytes": v["extra_bytes"],
                          "excluded": v["excluded"], "reused": r in saved,
                          "seconds": v.get("seconds"), "reference_seconds": v.get(
                              "reference_seconds")}
                      for r, v in covered.items()}
    report["extra_bytes"] = max((v["extra_bytes"] for v in covered.values()), default=0)
    report["source"] = ("measured" if measured else "saved") if covered else "default"
    return covered, report


def _prepare_prefill(problem, view, *, codebook, top_k, temporary_bytes, deadline,
                     flush_bytes, workspace_bytes) -> tuple[dict | None, dict]:
    """Estimated prefill choice for one bank view: a few representative lengths measured,
    then the estimate checked on held-out lengths against its members alone and the
    default, keeping whichever path holds up best."""
    low, high = view["min_rows"], view["max_rows"]
    banks, valid = view["banks"], torch.as_tensor(view["valid_bank_rows"], device=codebook.device)
    bank_rows = banks["gate_assignments"].shape[0]
    # A length too large to time within the temporary memory is replaced by the longest
    # power of two below it that fits; longer calls then extrapolate (and say so).
    lengths = set()
    for rows in {low, high} | {r for r in PREFILL_LENGTHS if low < r < high}:
        while rows > low and not _measurable(_baseline(problem, rows, top_k, bank_rows), False,
                                              flush_bytes, temporary_bytes):
            rows = max(low, 1 << ((rows - 1).bit_length() - 1))
        lengths.add(rows)
    lengths = sorted(lengths)
    covered, report = _prepare_phase(
        problem, "prefill", banks=banks, codebook=codebook, valid=valid, rows_list=lengths,
        top_k=top_k, workspace=None, temporary_bytes=temporary_bytes, deadline=deadline,
        flush_bytes=flush_bytes, seconds=PREFILL_SECONDS, pairs=False)
    report.update(min_rows=low, max_rows=high, status="default", extra_bytes=0)
    if report["uncovered"]:
        report["note"] = "lengths left unmeasured: " + ", ".join(sorted(report["uncovered"], key=int))
    # Two measured lengths still bound an estimate; segments then span the missing ones.
    measured = sorted(int(r) for r in covered)
    if len(measured) < min(2, len(lengths)):
        return None, report
    # Only lengths too large for the temporary memory extrapolate; above an unmeasured
    # longest length calls keep the default.
    top = high if all(reason == "temporary memory" for r, reason in report["uncovered"].items()
                      if int(r) > measured[-1]) else measured[-1]
    torch.cuda.empty_cache()
    temporary_bytes = min(temporary_bytes, torch.cuda.mem_get_info(codebook.device)[0])
    lengths = measured
    report["longest_measured"] = lengths[-1]
    # Neighbouring measured lengths bound a segment, estimated from those two alone: costs
    # are close to linear between them, not over the whole range.
    bounds = list(zip(lengths, lengths[1:])) or [(lengths[0], lengths[0])]
    segments = [[a if i == 0 else a + 1, b, _estimate({str(a): covered[str(a)],
                                                       str(b): covered[str(b)]}), (a, b)]
                for i, (a, b) in enumerate(bounds)]
    segments[0][0] = low
    if lengths[-1] < top:
        segments[-1][1] = top
        report["note"] = "; ".join(filter(None, (report.get("note"), (
            f"calls above {lengths[-1]} rows extrapolate from the measured lengths"))))
    elif top < high:
        report["note"] += f"; calls above {top} rows keep the default"
    key = cache_key(problem, phase="prefill-check", top_k=top_k, bank_rows=bank_rows,
                    workspace_bytes=workspace_bytes, sample_rows=valid.numel())
    saved = _load(key)[0] if key is not None else {}
    flush = torch.empty(flush_bytes // 4, dtype=torch.float32, device=codebook.device)
    report["holdout"] = {}
    for rows in PREFILL_HOLDOUTS:
        segment = next((seg for seg in segments if seg[0] <= rows <= min(seg[1], lengths[-1])
                        and rows not in lengths), None)
        if segment is None:
            continue
        # Guard against a clearly wrong estimate: on a held-out row the segment's estimate
        # competes with every candidate timed at its ends, alone, and the default; the path
        # with the lowest worst ratio to the fastest wins, the estimate keeping ties within
        # MARGIN.
        default = default_candidate(problem, rows, top_k, bank_rows, False)
        timed = {n: r for length in segment[3]
                 for n, r in covered[str(length)]["candidates"].items()}
        paths = {"estimate": segment[2], **{n: (candidate_from_record(r),)
                                            for n, r in sorted(timed.items())}}
        paths.setdefault(label(default), (default,))
        # Whole records, as saved: a fitted line can differ under the same labels.
        records = json.loads(json.dumps([[asdict(c) for c in path] for path in paths.values()]))
        cached = saved.get(str(rows), {})
        if cached.get("paths") == records:
            worst = cached["worst"]
        else:
            worst = _check(lambda r: _Bench(problem, banks, codebook, valid, r, top_k, None, flush),
                           paths, [rows], deadline)
            if worst is None:
                report["holdout"][str(rows)] = "deadline"
                continue
            if key is not None:
                _save(key, {str(rows): {"paths": records, "worst": worst}})
        best = min(worst, key=worst.get)
        pick = "estimate" if worst["estimate"] <= worst[best] * (1 + MARGIN) else best
        report["holdout"][str(rows)] = {"worst": worst, "selected": pick}
        segment[2] = paths[pick]
    # A segment's storage grows with its rows; past the allowance the default takes over.
    def fits(path, rows):
        return _extra(problem, path, None, rows, top_k, bank_rows) <= temporary_bytes // 2

    for segment in segments:
        a, end, path, _ = segment
        if not fits(path, end):
            low, high = a - 1, end
            while low < high - 1:
                mid = (low + high) // 2
                low, high = (mid, high) if fits(path, mid) else (low, mid)
            segment[1] = low
            report["note"] = "; ".join(filter(None, (report.get("note"), (
                f"rows {low + 1}-{end} keep the default: more storage than allowed"))))
    segments = [seg for seg in segments if seg[0] <= seg[1]]
    report["segments"] = [[a, b, [label(c) for c in path]] for a, b, path, _ in segments]
    report["estimated"] = sorted({name for _, _, names in report["segments"] for name in names})
    report["status"] = ("partial" if report["uncovered"] or "deadline" in report["holdout"].values()
                        else "estimated")
    # Only the deployed segments' storage counts; buffers grow with rows, so each segment's
    # longest call bounds it.
    report["extra_bytes"] = max((_extra(problem, path, None, b, top_k, bank_rows)
                                 for _, b, path, _ in segments), default=0)
    return {"segments": [(a, b, tuple(path)) for a, b, path, _ in segments]}, report


def prepare_moe_auto(
    problem: MoeProblem, *, banks: dict[str, torch.Tensor], codebook: torch.Tensor,
    valid_bank_rows: torch.Tensor, row_counts: list[int], top_k: int,
    workspace: dict[str, torch.Tensor], temporary_bytes: int, deadline: float,
    prefill: list[dict] | None = None,
) -> tuple[dict, dict]:
    """Choose candidates per decode row count and over the prefill row range, by reuse or
    bounded measurement.

    Decode covers exactly ``row_counts`` with ``workspace``, each row to within 5% of the
    best measured candidate where one achieves it. Each ``prefill`` view (``banks``,
    ``valid_bank_rows``, ``min_rows``, ``max_rows``) is estimated instead: a few
    representative lengths are measured and the chosen candidates, selected on the device
    by cost lines over all of them, are checked on held-out lengths only for clear
    regressions. Measures only until the monotonic ``deadline``; uncovered calls keep the
    default. Half of ``temporary_bytes`` bounds the per-call storage a chosen candidate may
    take beyond its baseline (inside decode graphs, from their pool); the other half is for
    measurement.

    Returns ``{("decode", bank_rows): {"points": {rows: candidates}}, ("prefill",
    bank_rows): {"low", "high", "candidates"}}`` and a public report with plain JSON keys
    (the engine ships it across processes): the decode fields at the top with
    ``below_target`` and ``coverage`` (``validated``, ``partial`` or ``outside_scope``),
    ``prefill`` per bank-row count with ``status`` (``estimated``, ``partial`` or
    ``default``), ``estimated`` and ``holdout``, ``prefill_coverage``, and a one-line
    ``summary``.
    """
    started = time.monotonic()
    report = {"source": "default", "rows": {}, "uncovered": {}}
    if not problem.plain:
        report.update(coverage="outside_scope", scope=(
            "routed experts compute other math than plain SiLU over D6/B12 BF16 from lane 0: "
            f"{problem.math.profile_identity()}, router weight on the Down input "
            f"{problem.router_weight_on_middle}, D{problem.group_size}/B{problem.assignment_bits}"
            f", Down start lane {problem.down_input_group_start_lane}, expert biases "
            f"{problem.biased}"))
        report["summary"] = f"NoWAG expert kernels: outside the measured scope ({report['scope']})"
        return {}, report
    flush_bytes = 2 * torch.cuda.get_device_properties(problem.device_index).L2_cache_size
    common = dict(codebook=codebook, top_k=top_k, temporary_bytes=temporary_bytes,
                  deadline=deadline, flush_bytes=flush_bytes)
    policy, gaps = {}, {}
    covered, decode = _prepare_phase(
        problem, "decode", banks=banks, valid=valid_bank_rows, rows_list=row_counts,
        workspace=workspace, **common)
    report.update(decode)
    policy[("decode", decode["bank_rows"])] = covered
    gaps["decode"] = [r for r in row_counts if str(r) not in covered]
    report["prefill"] = {}
    for view in prefill or ():
        entry, view_report = _prepare_prefill(problem, view, workspace_bytes=0, **common)
        report["prefill"][str(view_report["bank_rows"])] = view_report
        if entry is not None:
            policy[("prefill", view_report["bank_rows"])] = entry
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resolved = {key: entry if key[0] == "prefill" else {
        "points": {int(r): tuple(candidate_from_record(c) for c in v["choice"])
                   for r, v in entry.items()}}
        for key, entry in policy.items()}
    # A measured row whose best choice still misses the target is a gap, not coverage.
    report["below_target"] = sorted(int(r) for r, v in covered.items()
                                    if v["score"] > 1 + TOLERANCE)
    report["coverage"] = ("validated" if row_counts and not gaps["decode"]
                          and not report["below_target"] else "partial")
    statuses = {v["status"] for v in report["prefill"].values()}
    report["prefill_coverage"] = ("estimated" if statuses == {"estimated"} else "partial"
                                  if statuses else "none")
    report["extra_bytes"] = max([decode.get("extra_bytes", 0)] + [
        v.get("extra_bytes", 0) for v in report["prefill"].values()])
    report["seconds"] = round(time.monotonic() - started, 3)
    picks = []  # [first row, last row, choice] runs, as the prefill segments print
    for rows, record in sorted(report["rows"].items(), key=lambda item: int(item[0])):
        name = "+".join(record["choice"])
        if picks and picks[-1][2] == name:
            picks[-1][1] = rows
        else:
            picks.append([rows, rows, name])
    parts = [f"decode {report['coverage']} ({len(row_counts) - len(gaps['decode'])}/"
             f"{len(row_counts)} graph rows"
             + (f", {len(report['below_target'])} over {1 + TOLERANCE:.2f}x the best"
                if report["below_target"] else "")
             + "".join(f"; {a}-{b} {n}" if a != b else f"; {a} {n}" for a, b, n in picks)
             + ")"]
    for key, view in report["prefill"].items():
        checked = [v["worst"]["estimate"] for v in view.get("holdout", {}).values()
                   if isinstance(v, dict)]
        parts.append(f"prefill rows {view['min_rows']}-{view['max_rows']} on {key} bank rows "
                     f"{view['status']} ("
                     + (", ".join(f"{a}-{b} {'+'.join(names)}" for a, b, names
                                  in view["segments"]) if "segments" in view else "default")
                     + (f"; held-out estimate worst {max(checked):.2f}x" if checked else "")
                     + (f"; {view['note']}" if "note" in view else "") + ")")
    report["summary"] = ("NoWAG expert kernels: " + "; ".join(parts)
                         + f"; {report['extra_bytes'] / 2**20:.1f} MiB past the workspace"
                         + f"; cache {decode.get('cache', 'n/a')}; {report['seconds']} s")
    return resolved, report
