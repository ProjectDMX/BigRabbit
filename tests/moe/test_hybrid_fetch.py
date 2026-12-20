"""Hybrid decode's cost-driven fetch split.

Covers the two halves of --moe-hybrid-max-fetch auto: the profile reader that turns
`br bench bw` kernel costs into (c_pcie, t_pcie, c_cpu, t_cpu), and the ensure kernel's
per-step integer split (GPU kernel vs an in-test reference, and the balance rule). With
zero fixed costs the split is the bandwidth-matched fraction the kernel used before.
"""

import json
import logging
import math
import os

import pytest
import torch

from bigrabbit.moe.bench_profile import default_profile_path, load_backend_recommendation, load_hybrid_costs
from bigrabbit.moe.offload_cache import OffloadMoeCache
from bigrabbit.moe.offload_kernels import _ADMIT_FORWARDS

Q = 1 << 16


def _balanced_fetch(num_missing: int, frac_q16: int) -> int:
    """Bandwidth-matched reference: F ~ frac * misses, rounded to whichever integer neighbor
    minimizes the slower overlapped side (fetch ~ F*(1-frac), CPU ~ (M-F)*frac)."""
    lo = (num_missing * frac_q16) >> 16
    cost = lambda f: max(f * (Q - frac_q16), (num_missing - f) * frac_q16)  # noqa: E731
    return min(num_missing, lo if cost(lo) <= cost(lo + 1) else lo + 1)


def _frac_costs(frac_q16: int) -> tuple:
    """Zero fixed costs, per-expert times in the ratio (1 - frac) : frac -- the costs of a
    PCIe : CPU bandwidth pair whose balanced split is ``frac`` of the misses."""
    return (0.0, float(Q - frac_q16), 0.0, float(frac_q16))


def _cost_fetch(num_missing: int, costs: tuple) -> int:
    """Reference for the kernel's cost rule: of M misses fetch the F that minimizes the slower
    side, c_pcie + F*t_pcie against c_cpu + (M-F)*t_cpu (a side with nothing costs 0);
    ties fetch fewer."""
    c_pcie, t_pcie, c_cpu, t_cpu = costs

    def slower(f):
        rest = num_missing - f
        return max(c_pcie + f * t_pcie if f else 0.0, c_cpu + rest * t_cpu if rest else 0.0)

    return min(range(num_missing + 1), key=slower)


class _HybridRef:
    """Reference for the hybrid ensure kernel's cost policy: fetch the cost-optimal number of
    misses, most-recently-active first (ties -> lower id), each into the least-recently used
    slot not held by an active expert and not used in the last ``window`` calls (ties ->
    lower slot). The next misses in that order that were active in the last
    ``_ADMIT_FORWARDS`` forwards are admitted the same way for the next step, as many PCIe
    copies as fit in the CPU side's time beyond the fetch side's (rounded down); this step
    still routes them to the CPU."""

    def __init__(self, cache_size: int, window: int):
        self.slot = {}  # (layer, expert) -> slot
        self.owner = [None] * cache_size
        self.usage = [0] * cache_size
        self.recency = {}  # (layer, expert) -> last active step
        self.step = 0
        self.window = window

    def ensure(self, layer: int, ids: list, costs: tuple):
        self.step += 1
        c_pcie, t_pcie, c_cpu, t_cpu = costs
        active = {(layer, e) for e in ids}
        hits = {k for k in active if k in self.slot}
        for k in hits:
            self.usage[self.slot[k]] = self.step
        missing = sorted(active - hits, key=lambda k: (-self.recency.get(k, -1), k[1]))
        free = [s for s, o in enumerate(self.owner)
                if o not in active and self.usage[s] <= max(self.step - self.window, 0)]
        n_fetch = min(_cost_fetch(len(missing), costs), len(free))
        n_cpu = len(missing) - n_fetch
        recurring = sum(k in self.recency
                        and self.recency[k] >= self.step - _ADMIT_FORWARDS * self.window
                        for k in missing)
        # admit what the CPU side's time leaves over the fetch side's, in PCIe copies
        cpu_time = c_cpu + n_cpu * t_cpu if n_cpu else 0.0
        fetch_time = c_pcie + n_fetch * t_pcie if n_fetch else 0.0
        budget = math.floor(max(0.0, cpu_time - fetch_time) / t_pcie)
        n_admit = min(n_cpu, len(free) - n_fetch, budget, max(recurring - n_fetch, 0))
        fetched, admitted = missing[:n_fetch], missing[n_fetch:n_fetch + n_admit]
        for k in fetched + admitted:
            victim = min(free, key=lambda s: (self.usage[s], s))
            free.remove(victim)
            self.slot.pop(self.owner[victim], None)
            self.owner[victim], self.slot[k], self.usage[victim] = k, victim, self.step
        for k in active:
            self.recency[k] = self.step
        return hits, fetched, admitted


def test_balanced_fetch_tracks_fraction():
    # The split follows fetched : cpu = pcie : (cpu - pcie) up to integer rounding, and
    # never over/under-shoots by more than one expert; the cost rule with zero fixed
    # costs is the same split.
    for frac in (0.1, 0.415, 0.454, 0.7, 1.0):
        q = round(frac * Q)
        for m in range(0, 65):
            f = _balanced_fetch(m, q)
            assert 0 <= f <= m
            assert abs(f - frac * m) <= 1.0
            assert _cost_fetch(m, _frac_costs(q)) == f
    # ceil would over-fetch here (the regression this rule fixed): 41.5% of 3 misses is
    # 1.24 -> fetching 2 makes the PCIe side ~1.6x slower than balance; keep it at 1.
    assert _balanced_fetch(3, round(0.415 * Q)) == 1
    assert _balanced_fetch(4, round(0.415 * Q)) == 2


def test_load_hybrid_costs(tmp_path, caplog):
    prof = {
        "gpu": {"name": "FAKE GPU"},
        "dtype_kernels": {
            "bf16": {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0},
            # overlapped (contended) pair wins over the standalone numbers when present
            "nvfp4_x": {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0,
                        "cpu_moe_overlap_gbs": 90.0, "pcie_gather_overlap_gbs": 30.0,
                        "pcie_fetch_fixed_us": 325.0, "cpu_moe_fixed_us": 40.0,
                        "fixed_cost_bench": "gemv"},
        },
        "workloads": {
            "m": {"kernels": {"ds_fp4": {"cpu_moe_gbs": 80.0, "pcie_gather_gbs": 50.0}}}
        },
    }
    path = tmp_path / "benchbw.json"
    path.write_text(json.dumps(prof))
    # standalone fallback: full-contention assumption -> cpu keeps cpu - pcie; no fixed
    # costs in the profile -> 0 (the split is then pcie / (pcie + cpu) = 0.4 of the misses);
    # no overlapped pair -> contention 1.0
    assert load_hybrid_costs("bf16", path=str(path)) == pytest.approx((0.0, 40.0, 0.0, 60.0, 1.0))
    # overlapped pair preferred, with its fixed costs (split 30 / (30 + 90) = 0.25);
    # contention = pcie_gather_overlap_gbs / pcie_gather_gbs = 30 / 40
    assert load_hybrid_costs("nvfp4_x", path=str(path)) == pytest.approx((325.0, 30.0, 40.0, 90.0, 0.75))
    # per-model fallback when there is no per-dtype entry for the format (split 0.625)
    assert load_hybrid_costs("ds_fp4", path=str(path)) == pytest.approx((0.0, 50.0, 0.0, 30.0, 1.0))
    assert load_hybrid_costs("nvfp4", path=str(path)) is None
    # a profile from different hardware is ignored
    assert load_hybrid_costs("bf16", gpu_name="OTHER", path=str(path)) is None
    # fixed costs from a bench older than the marker count as 0, with one warning to rerun
    del prof["dtype_kernels"]["nvfp4_x"]["fixed_cost_bench"]
    path.write_text(json.dumps(prof))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert load_hybrid_costs("nvfp4_x", path=str(path)) == pytest.approx((0.0, 30.0, 0.0, 90.0, 0.75))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(path) in warnings[0].getMessage() and "br bench bw" in warnings[0].getMessage()


def test_profile_lookup_prefers_the_gpu_uuid_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("BIGRABBIT_BENCHBW_PATH", raising=False)
    uuid = "GPU-2f3a9b1c-0000-1111-2222-333344445555"

    # Bandwidths (GB/s) whose predicted hybrid gain, (pcie_ov + cpu_ov) / pcie alone, is
    # 1.5x for hybrid and 1.0x for offload -- both clear of the 1.1x margin.
    bandwidths = {
        "hybrid": {"pcie_gather_gbs": 20.0, "pcie_gather_overlap_gbs": 16.0,
                   "cpu_moe_overlap_gbs": 14.0},
        "offload": {"pcie_gather_gbs": 20.0, "pcie_gather_overlap_gbs": 16.0,
                    "cpu_moe_overlap_gbs": 4.0},
    }

    def write(path, name, verdict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"gpu": {"name": name}, "dtypes": {"bf16": verdict},
                       "dtype_kernels": {"bf16": bandwidths[verdict]}}, f)

    # A UUID-specific lookup never borrows the legacy file: identical cards can
    # sit behind different PCIe/NUMA paths and need different measurements.
    write(default_profile_path(), "FAKE GPU", "hybrid")
    assert load_backend_recommendation("bf16", gpu_name="FAKE GPU", gpu_uuid=uuid) is None
    assert load_backend_recommendation("bf16", gpu_name="OTHER", gpu_uuid=uuid) is None
    assert load_backend_recommendation("bf16", gpu_name="FAKE GPU") == "hybrid"
    # this card's own file wins over the legacy one
    write(default_profile_path(uuid), "FAKE GPU", "offload")
    assert load_backend_recommendation("bf16", gpu_name="FAKE GPU", gpu_uuid=uuid) == "offload"


_FRAC_Q16 = round(0.415 * Q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("costs", [
    pytest.param(_frac_costs(_FRAC_Q16), id="bandwidth-only"),
    # fixed costs in the benched range: a lone miss stays on the CPU (325 > 100)
    pytest.param((325.0, 20.0, 40.0, 60.0), id="fixed-costs"),
])
def test_hybrid_costs_gpu_matches_cpu_reference(costs):
    torch.manual_seed(0)
    num_layers, num_experts, cache_size, bs, top_k = 2, 32, 40, 2, 8
    cache = OffloadMoeCache(
        num_layers=num_layers, num_experts=num_experts, cache_size=cache_size,
        device=torch.device("cuda"), quant_format="bf16", decode_target="hybrid",
        hybrid_costs=costs,
        # this checks the cost split against an LRU reference, not the cache policy
        cache_policy="lru",
        moe_layer_ids=tuple(range(num_layers)),
        model_layers=num_layers,
    )
    cache.collect_stats = True
    ref = _HybridRef(cache_size, window=num_layers)
    stats = torch.zeros(num_layers, 4, dtype=torch.int64)  # (missing, fetched, active, calls)
    admitted_total = 0
    for step in range(64):
        layer, clamp = step % num_layers, bool(step & 2)
        # rows of a batch may route to the same expert
        ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(bs)]).to(torch.int32)
        w = torch.rand(bs, top_k)
        routes = cache.ensure_experts_hybrid(layer, ids.cuda(), w.cuda(), clamp=clamp)
        hits, fetched, admitted = ref.ensure(layer, ids.flatten().tolist(), costs)
        missing = len(set(ids.flatten().tolist()) - {e for _, e in hits})
        assert int(cache.num_missing_full.item()) == missing
        assert int(cache.num_indices.item()) == len(fetched) == _cost_fetch(missing, costs)
        if costs[0] == costs[2] == 0.0:  # zero fixed costs: the bandwidth-matched split
            assert len(fetched) == _balanced_fetch(missing, _FRAC_Q16)
        # eviction/fetch/admission decisions and LRU state match the reference
        slot_for_id = torch.full((num_layers, num_experts), -1, dtype=torch.int32)
        id_of_slot = torch.full((cache_size,), -1, dtype=torch.int32)
        for (l, e), s in ref.slot.items():
            slot_for_id[l, e], id_of_slot[s] = s, l * num_experts + e
        assert torch.equal(cache.slot_for_id.cpu(), slot_for_id)
        assert torch.equal(cache.id_of_slot.cpu(), id_of_slot)
        # route split: hits and this step's fetches keep their slot and weight, CPU routes
        # (including the admitted ones, resident only from the next step) their expert id
        resident = {e for _, e in hits} | {e for _, e in fetched}
        slot = torch.tensor([[ref.slot[(layer, e)] if e in resident else -1 for e in row]
                             for row in ids.tolist()], dtype=torch.int32)
        on_gpu = slot >= 0
        assert torch.equal(routes.cpu_ids.cpu(), torch.where(on_gpu, -1, ids))
        assert torch.equal(routes.gpu_w.cpu(), torch.where(on_gpu, w, 0.0))
        assert torch.equal(routes.gpu_slots.cpu(), slot.clamp_min(0) if clamp else slot)
        assert int(cache.admit_num[layer].item()) == len(admitted)
        stats[layer] += torch.tensor([missing, len(fetched), len(set(ids.flatten().tolist())), 1])
        admitted_total += len(admitted)
    global_stats, layer_stats = cache.hybrid_stats
    assert torch.equal(layer_stats.cpu().view(num_layers, 4), stats)
    assert torch.equal(global_stats.cpu()[:4], stats.sum(0))
    assert int(global_stats[4].item()) == admitted_total
    # with no fixed costs the bandwidth-matched split leaves the link less than one expert's
    # copy of idle time per step, so only the fixed-cost case admits anything
    if costs[0] != 0.0 or costs[2] != 0.0:
        assert admitted_total > 0  # 64 random steps over 32 experts do recur within the window


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hybrid_fixed_cap_unchanged():
    # no costs (no profile / explicit --moe-hybrid-max-fetch) keeps the fixed cap.
    cache = OffloadMoeCache(
        num_layers=1, num_experts=32, cache_size=40, device=torch.device("cuda"),
        quant_format="bf16", decode_target="hybrid", hybrid_max_fetch=1,
        moe_layer_ids=tuple(range(1)),
        model_layers=1,
    )
    ids = torch.arange(8, dtype=torch.int32).cuda().view(1, 8)
    w = torch.rand(1, 8, device="cuda")
    routes = cache.ensure_experts_hybrid(0, ids, w)
    assert int(cache.num_missing_full.item()) == 8
    assert int(cache.num_indices.item()) == 1
    # no expert has a history, so the lowest id is fetched; the other seven go to the CPU
    assert routes.gpu_slots[0, 0] >= 0 and (routes.gpu_slots[0, 1:] == -1).all()
    assert routes.cpu_ids.tolist() == [[-1, 1, 2, 3, 4, 5, 6, 7]]
    assert torch.equal(routes.gpu_w, torch.cat([w[:, :1], torch.zeros_like(w[:, 1:])], 1))
