import pytest
import torch
import torch.nn.functional as F

from bigrabbit.moe.cpu_executor import CpuMoeExecutor
from bigrabbit.moe.expert_format import ExpertMath
from bigrabbit.moe.offload_cache import OffloadMoeCache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = torch.device("cuda:0")


@pytest.fixture(scope="module")
def model():
    rng = torch.Generator().manual_seed(170)
    gate_up = (torch.randn(8, 512, 256, generator=rng) / 16).bfloat16().pin_memory()
    down = (torch.randn(8, 256, 256, generator=rng) / 16).bfloat16().pin_memory()
    cache = OffloadMoeCache(
        num_layers=1, num_experts=8, cache_size=8, device=DEVICE,
        moe_layer_ids=(0,), model_layers=1, quant_format="bf16", decode_target="hybrid",
    )
    cache.set_bank_sources({"gate_up": [gate_up], "down": [down]})
    executor = CpuMoeExecutor(
        cache, top_k=2, math=ExpertMath(), num_threads=2, max_tokens=64, device=DEVICE,
    )
    return executor, gate_up, down


def batch(model, routes):
    _, gate_up, down = model
    rng = torch.Generator().manual_seed(len(routes))
    hidden = torch.randn(len(routes), 256, generator=rng).bfloat16()
    ids = torch.tensor(routes, dtype=torch.int32)
    weights = torch.rand(ids.shape, generator=rng).softmax(-1)
    experts = ids.clamp_min(0).long()
    gate, up = (gate_up[experts].float() @ hidden[:, None, :, None].float()).chunk(2, dim=2)
    outputs = (down[experts].float() @ (F.silu(gate) * up)).squeeze(-1)
    expected = (outputs * weights.masked_fill(ids < 0, 0)[..., None]).sum(1)
    inputs = tuple(t.to(DEVICE) for t in (hidden, weights, ids))
    return inputs, expected.bfloat16().to(DEVICE)


def test_sparse_decode_reuses_buffers(model):
    executor, _, _ = model
    for routes in (
        [(0, 7)] * 64,
        [(-1, -1)] * 64,
        [(1, -1), (-1, 7), (-1, -1), (1, 4)] * 3,
        [(-1, 0)],
        [(2, 3), (3, 2), (6, 3)],
    ):
        inputs, expected = batch(model, routes)
        result = executor.decode(0, *inputs)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.03)
        skipped = (inputs[-1] == -1).all(dim=1)
        assert result[skipped].count_nonzero() == 0


def test_split_decode_add_to(model):
    executor, _, _ = model
    for routes in ([(-1, 4), (1, 2), (-1, -1)], [(-1, -1)] * 3):
        inputs, expected = batch(model, routes)
        residual = inputs[0].clone()
        expected = expected + residual
        pending = executor.decode_submit(0, *inputs)
        result = executor.decode_sync(pending, add_to=residual)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.03)
        assert torch.equal(result[-1], inputs[0][-1])
