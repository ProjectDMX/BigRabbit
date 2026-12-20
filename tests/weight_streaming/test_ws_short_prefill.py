"""Short-prefill advice: direct execution iff rows * k < E * ln(2E)."""

import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from bigrabbit.core import Batch, Req, SamplingParams
from bigrabbit.distributed import set_tp_info, try_get_tp_info
from bigrabbit.engine.resident_execution import ResidentWaveExecutor
from bigrabbit.moe.offload_cache import OffloadMoeCache, short_prefill_rows

EXPERTS = (64, 128, 256, 512)
TOP_K = (4, 6, 8, 10)


@pytest.fixture(autouse=True)
def _tp():
    if try_get_tp_info() is None:
        set_tp_info(0, 1)


def _cache(num_experts):
    return OffloadMoeCache(num_layers=1, num_experts=num_experts, cache_size=2 * num_experts,
                           device=torch.device("cpu"), cache_policy="lru", quant_format="bf16",
                           decode_target="hybrid", prefill_overlap=True,
                           moe_layer_ids=tuple(range(1)), model_layers=1)


def _rows_near(num_experts, top_k):
    threshold = num_experts * math.log(2 * num_experts) / top_k
    lo = math.floor(threshold)
    return [1, max(1, lo - 1), lo, lo + 1, lo + 2, 4 * lo]


def _expected(rows, num_experts, top_k):
    return rows * top_k < num_experts * math.log(2 * num_experts)


def _req(uid, prompt_len, cached_len):
    return Req(input_ids=torch.arange(1, prompt_len + 1, dtype=torch.int32), table_idx=uid,
               cached_len=cached_len, output_len=4, uid=uid,
               sampling_params=SamplingParams(max_tokens=4), cache_handle=SimpleNamespace())


@pytest.mark.parametrize("num_experts", EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K)
def test_short_prefill_rows_threshold(num_experts, top_k):
    assert short_prefill_rows(num_experts, top_k) == pytest.approx(
        num_experts * math.log(2 * num_experts) / top_k, rel=1e-12)


@pytest.mark.parametrize("num_experts", EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K)
def test_executor_prefers_direct_sums_prefill_rows_only(num_experts, top_k):
    batches = mock.MagicMock()
    batches.engine.config.model_config.num_experts = num_experts
    batches.engine.config.model_config.num_experts_per_tok = top_k
    # E comes from the model config; the cache's own expert count deliberately differs.
    executor = ResidentWaveExecutor(batches, _cache(32))
    for rows in _rows_near(num_experts, top_k):
        # Two prefill requests (one with a cached prefix) carry `rows` new tokens between them.
        first = rows // 2
        prefill = [_req(1, first + 7, 7), _req(2, rows - first, 0)] if first else [_req(2, rows, 0)]
        decode = _req(0, 40, 39)  # one decode row that must not count
        batch = Batch(reqs=[decode, *prefill], decode_size=1)
        assert sum(r.extend_len for r in batch.prefill_reqs) == rows
        assert executor.prefers_direct(batch) == _expected(rows, num_experts, top_k), rows
