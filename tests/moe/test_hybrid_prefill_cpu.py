"""Black-box tests for the hybrid backend's short-prefill CPU split, from the public contract only.

With the hybrid backend and benched costs, a short prefill chunk may hand missing experts to the
CPU executor (``submit_rows``) beside the GPU kernel, but only for expert formats whose prefill
kernels declare ``ExpertMethod.prefill_skips_empty_routes`` (GGUF). Whatever share of the routes
goes to the CPU -- all, some or none -- the layer output must be finite and match the
copy-everything path (``hybrid_prefill_cpu=False``, i.e. --disable-moe-hybrid-prefill-cpu)
within the CPU kernel's error. Formats that do not declare it (BF16, Triton NVFP4) never split:
their output is bit for bit the copy-everything output and the CPU executor gets no routes.

The three cases are forced through the cache's residency: experts made resident beforehand are
GPU hits, and costs that price a PCIe copy 10^4 times a CPU expert send every miss to the CPU.
Which routes reached the CPU is checked only to establish the case; the verdict is the output.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import bigrabbit.core as core
from bigrabbit.core import Batch, Context, Req, SamplingParams
from bigrabbit.distributed import set_tp_info, try_get_tp_info
from bigrabbit.layers.moe import OffloadMoELayer
from bigrabbit.moe.cpu_executor import CpuMoeExecutor
from bigrabbit.moe.expert_format import ExpertLayout, ExpertMath, GgufExpertState, bind_expert_method
from bigrabbit.moe.offload_cache import OffloadMoeCache
from bigrabbit.third_party.gguf import GGMLQuantizationType, quants

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEVICE = torch.device("cuda")
E, K = 8, 2
# Multiples of 512, so GGUF rows need no kernel tail padding.
H, I = 512, 512
# (c_pcie, t_pcie, c_cpu, t_cpu) in µs: a copy costs 10^4 CPU experts, so every miss goes to the CPU.
CPU_CHEAP = (0.0, 10000.0, 0.0, 1.0)
# Short chunks (T * K < E * ln(2E), fewer than E experts) that load only their routed experts.
ROUTES = {
    "2tok": [[1, 2], [2, 3]],
    "4tok": [[1, 2], [2, 3], [3, 5], [5, 1]],
}
# Experts made resident before the chunk: none, one shared by several rows, all routed ones.
RESIDENT = {"all-cpu": lambda used: [], "mixed": lambda used: [2], "gpu-hits": lambda used: used}
# Bound on ||out - copy-everything out|| / ||copy-everything out|| per row. The GGUF CPU kernel
# quantizes the activations to 8 bits like the GPU kernel but in its own blocks and order (0.008
# at most on an A6000); one wrong, missing or doubled route of weight >= 0.2 moves a row by
# about 0.2 or more.
SPLIT_REL_ERR = 0.05


class _ObservedCpu(CpuMoeExecutor):
    """Records the routes each prefill chunk hands to the CPU."""

    def submit_rows(self, layer_id, hidden_states, topk_weights, topk_ids):
        self.routes.append(topk_ids.cpu().clone())
        return super().submit_rows(layer_id, hidden_states, topk_weights, topk_ids)


def _randn(gen, *shape):
    return torch.randn(*shape, generator=gen) / shape[-1] ** 0.5


def _bf16_banks(gen):
    return {"gate_up": _randn(gen, E, 2 * I, H).bfloat16(), "down": _randn(gen, E, H, I).bfloat16()}


def _nvfp4_banks(gen):
    # Any byte is two valid E2M1 values; positive scales well inside e4m3's range.
    banks = {}
    for prefix, n, m in (("gate_up", H, 2 * I), ("down", I, H)):
        banks[prefix + "_packed"] = torch.randint(0, 256, (E, m, n // 2), generator=gen, dtype=torch.uint8)
        banks[prefix + "_scale"] = (torch.rand(E, m, n // 16, generator=gen) * 0.5 + 0.25).to(torch.float8_e4m3fn)
        banks[prefix + "_global"] = torch.full((E, m), 0.5 / n ** 0.5).half()
    return banks


def _q8_rows(w):
    """Q8_0-pack the rows of a [rows, K] float tensor; also return what they dequantize to."""
    packed = quants.quantize(w.numpy().astype(np.float32), GGMLQuantizationType.Q8_0)
    return torch.from_numpy(packed), torch.from_numpy(quants.dequantize(packed, GGMLQuantizationType.Q8_0))


def _gguf_banks(gen):
    """Q8_0 GGUF banks: an expert's slot is its packed gate rows, then up rows ([E, slot] uint8).
    Q8_0 rows of 512 values are 544 bytes, a multiple of lcm(16, 34), so no slot padding."""
    gate_up, down, ref_gu, ref_d = [], [], [], []
    for _ in range(E):
        packed, deq = _q8_rows(_randn(gen, 2 * I, H))
        gate_up.append(packed.flatten())
        ref_gu.append(deq)
        packed, deq = _q8_rows(_randn(gen, H, I))
        down.append(packed.flatten())
        ref_d.append(deq)
    banks = {"gate_up": torch.stack(gate_up), "down": torch.stack(down)}
    return banks, torch.stack(ref_gu), torch.stack(ref_d)


def _build(fmt, prefill_cpu, seed=0):
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    gen = torch.Generator().manual_seed(seed)
    state, ref = None, None
    if fmt == "gguf":
        banks, ref_gu, ref_d = _gguf_banks(gen)
        state = GgufExpertState(((int(GGMLQuantizationType.Q8_0),) * 2,), H, I)
        ref = (ref_gu, ref_d)
    else:
        banks = {"bf16": _bf16_banks, "nvfp4": _nvfp4_banks}[fmt](gen)
    cache = OffloadMoeCache(
        num_layers=1, num_experts=E, cache_size=E, device=DEVICE, quant_format=fmt,
        decode_target="hybrid", hybrid_costs=CPU_CHEAP, hybrid_prefill_cpu=prefill_cpu,
        moe_layer_ids=tuple(range(1)),
        model_layers=1,
    )
    cache.set_bank_sources({name: [bank.pin_memory()] for name, bank in banks.items()})
    math = ExpertMath()
    method = bind_expert_method(math, ExpertLayout(fmt, H, I, E), state, device=DEVICE, backend="hybrid")
    if method.for_layer is not None:
        method = method.for_layer(0)
    layer = OffloadMoELayer(layer_id=0, num_experts=E, top_k=K, hidden_size=H, intermediate_size=I)
    layer.offload_cache = cache
    layer.expert_method = method
    spec = method.workspace_spec(len(ROUTES["4tok"]), K, bank_rows=E)
    layer.expert_workspace = {n: torch.empty(s, dtype=d, device=DEVICE) for n, (s, d) in spec.items()}
    cpu = _ObservedCpu(cache, top_k=K, math=math, num_threads=2, max_tokens=64, device=DEVICE,
                       expert_method=method)
    cpu.routes = []
    cache.set_cpu_executor(cpu)
    return cache, layer, cpu, method, ref


def _inputs(routes, seed=1):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.tensor(routes, dtype=torch.int32)
    weights = torch.rand(len(routes), K, generator=gen) * 0.6 + 0.2
    x = torch.randn(len(routes), H, generator=gen).bfloat16()
    return x, weights, ids


def _prefill(monkeypatch, setup, x, weights, ids, resident):
    """Run one prefill chunk through the layer with `resident` experts already in the cache.
    Returns the output and the routes the CPU executor was given (all-skipped calls dropped)."""
    cache, layer, cpu, _, _ = setup
    ctx = Context(page_size=1, moe_offload_cache=cache)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    req = Req(torch.zeros(len(ids), dtype=torch.int32), 0, 0, 1, 0, SamplingParams(), None)
    batch = Batch(reqs=[req], decode_size=0)
    batch.positions = torch.arange(len(ids), dtype=torch.int32, device=DEVICE)
    with torch.inference_mode():
        cache.reset()
        if resident:
            cache.ensure_experts(0, torch.tensor([resident], dtype=torch.int32, device=DEVICE))
            cache.copy_missing()
        torch.cuda.synchronize()
        cpu.routes.clear()
        with ctx.forward_batch(batch):
            # The layer may write into its inputs (ids become slots), so it only gets copies.
            out = layer.routed_forward(x.to(DEVICE), weights.to(DEVICE), ids.to(DEVICE, copy=True))
        out = out.float().cpu()
    return out, [r for r in cpu.routes if (r >= 0).any()]


def _gguf_reference(x, weights, ids, ref_gu, ref_d):
    """sum_k w_k * W_d[e_k] @ (silu(gate) * up) in float32 on the dequantized Q8_0 weights."""
    h = torch.einsum("tkoh,th->tko", ref_gu[ids.long()], x.float())
    a = F.silu(h[..., :I]) * h[..., I:]
    return (weights[..., None] * torch.einsum("tkhi,tki->tkh", ref_d[ids.long()], a)).sum(1)


def _rel(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()


@pytest.mark.parametrize("routes", list(ROUTES), ids=list(ROUTES))
@pytest.mark.parametrize("case", list(RESIDENT))
def test_declared_format_split_matches_copy_everything(monkeypatch, case, routes):
    routes = ROUTES[routes]
    used = sorted({e for row in routes for e in row})
    resident = RESIDENT[case](used)
    x, weights, ids = _inputs(routes)

    on = _build("gguf", prefill_cpu=True)
    assert on[3].prefill_skips_empty_routes
    out, cpu_routes = _prefill(monkeypatch, on, x, weights, ids, resident)

    # The case is what it claims: exactly the non-resident routes went to the CPU, once.
    expected_cpu = ids.masked_fill(torch.isin(ids, torch.tensor(resident, dtype=ids.dtype)), -1)
    if (expected_cpu >= 0).any():
        assert len(cpu_routes) == 1 and torch.equal(cpu_routes[0][: len(ids)], expected_cpu), cpu_routes
    else:
        assert cpu_routes == []

    off = _build("gguf", prefill_cpu=False)
    copy_all, off_routes = _prefill(monkeypatch, off, x, weights, ids, resident)
    assert off_routes == []
    assert copy_all.isfinite().all()
    # The copy-everything path itself computes this layer (not zeros or another expert).
    assert _rel(copy_all, _gguf_reference(x, weights, ids, *off[4])) < SPLIT_REL_ERR

    assert out.isfinite().all(), f"{(~out.isfinite()).sum().item()} of {out.numel()} outputs not finite"
    assert out.shape == copy_all.shape
    assert _rel(out, copy_all) < SPLIT_REL_ERR


@pytest.mark.parametrize("routes", list(ROUTES), ids=list(ROUTES))
@pytest.mark.parametrize("case", ["all-cpu", "mixed"])
@pytest.mark.parametrize("fmt", ["bf16", "nvfp4"])
def test_undeclared_format_never_splits(monkeypatch, fmt, case, routes):
    routes = ROUTES[routes]
    resident = RESIDENT[case](sorted({e for row in routes for e in row}))
    x, weights, ids = _inputs(routes)

    on = _build(fmt, prefill_cpu=True)
    assert not on[3].prefill_skips_empty_routes
    out, cpu_routes = _prefill(monkeypatch, on, x, weights, ids, resident)
    copy_all, _ = _prefill(monkeypatch, _build(fmt, prefill_cpu=False), x, weights, ids, resident)

    assert cpu_routes == []
    assert copy_all.isfinite().all()
    assert torch.equal(out, copy_all)
