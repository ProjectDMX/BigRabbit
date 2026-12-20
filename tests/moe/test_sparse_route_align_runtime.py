"""Black-box tests for BigRabbit's sparse route-align dispatch contract."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable

import pytest
import torch

pytest.importorskip("triton")


@dataclass
class _PublicModules:
    fused: Any
    cuda_ops: Any
    moe_ops: Any
    legacy_align: Any


@pytest.fixture
def public_modules() -> _PublicModules:
    return _PublicModules(
        fused=importlib.import_module("bigrabbit.kernel.nowag.moe_auto"),
        cuda_ops=importlib.import_module("bigrabbit.kernel.nowag.cuda_ops"),
        moe_ops=importlib.import_module("bigrabbit.kernel.nowag.moe_ops"),
        legacy_align=importlib.import_module("bigrabbit.kernel.triton.moe_align"),
    )


def _dummy_call_tensors(m: int, *, top_k: int = 8, num_experts: int = 4):
    hidden = 6
    intermediate = 6
    routes = m * top_k

    topk_ids = (
        torch.arange(routes, dtype=torch.int32).remainder(num_experts).view(m, top_k)
    )
    return {
        "args": (
            torch.zeros((m, hidden), dtype=torch.bfloat16),
            topk_ids,
            torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32),
            torch.zeros((4096, 6), dtype=torch.bfloat16),
            torch.zeros((num_experts, 1, intermediate), dtype=torch.int32),
            torch.ones((num_experts, hidden), dtype=torch.bfloat16),
            torch.ones((num_experts, intermediate), dtype=torch.bfloat16),
            torch.zeros((num_experts, 1, intermediate), dtype=torch.int32),
            torch.ones((num_experts, hidden), dtype=torch.bfloat16),
            torch.ones((num_experts, intermediate), dtype=torch.bfloat16),
            torch.zeros((num_experts, 1, hidden), dtype=torch.int32),
            torch.ones((num_experts, intermediate), dtype=torch.bfloat16),
            torch.ones((num_experts, hidden), dtype=torch.bfloat16),
        ),
        "output": torch.empty((m, hidden), dtype=torch.bfloat16),
        "topk_ids": topk_ids,
    }


def _install_runtime_stubs(
    monkeypatch: pytest.MonkeyPatch,
    modules: _PublicModules,
    *,
    sparse_align: Callable[..., Any],
    legacy_align: Callable[..., Any],
):
    captured: dict[str, Any] = {}

    def plugin_stub(*args, **kwargs):
        assert not args
        captured["align_routes"] = kwargs["align_routes"]
        return kwargs["output"]

    # Patch both public providers and the public wrapper's imported bindings. This
    # keeps the test independent of whether the wrapper uses a module-qualified
    # name or a directly imported public callable.
    monkeypatch.setattr(modules.moe_ops, "nowag_fused_moe", plugin_stub)
    monkeypatch.setattr(modules.fused, "nowag_fused_moe", plugin_stub, raising=False)
    monkeypatch.setattr(
        modules.fused, "moe_sum_reduce_triton", lambda routes, output: None
    )

    monkeypatch.setattr(
        modules.cuda_ops, "moe_sparse_route_align", sparse_align, raising=False
    )
    monkeypatch.setattr(
        modules.fused, "moe_sparse_route_align", sparse_align, raising=False
    )
    monkeypatch.setattr(
        modules.legacy_align, "moe_align_block_size", legacy_align, raising=False
    )
    monkeypatch.setattr(
        modules.fused, "moe_align_block_size", legacy_align, raising=False
    )
    return captured


def _capture_align_callback(
    monkeypatch: pytest.MonkeyPatch,
    modules: _PublicModules,
    *,
    m: int,
    sparse_align: Callable[..., Any],
    legacy_align: Callable[..., Any],
):
    captured = _install_runtime_stubs(
        monkeypatch,
        modules,
        sparse_align=sparse_align,
        legacy_align=legacy_align,
    )
    from bigrabbit.moe.expert_format import (
        _BANK_SCHEMAS,
        ExpertLayout,
        ExpertMath,
        bind_expert_method,
    )
    from bigrabbit.moe.nowag.weights import NowagState

    tensors = _dummy_call_tensors(m)
    x, slots, weights, codebook, *banks = tensors["args"]
    method = bind_expert_method(
        ExpertMath(),
        ExpertLayout("nowag", x.shape[1], banks[2].shape[1], 4),
        NowagState(codebook.shape[1], 12, banks[2].shape[1]),
        device=x.device,
        backend="offload",
    )
    result = method.run(
        x,
        slots,
        weights,
        dict(zip(_BANK_SCHEMAS["nowag"], banks)),
        {"codebook": codebook},
        out=tensors["output"],
    )
    assert result is tensors["output"]
    return captured["align_routes"], tensors["topk_ids"]


def _recording_stub(result, calls: list[tuple[tuple[Any, ...], dict[str, Any]]]):
    def stub(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    return stub


def _assert_public_call(call, ids, block_size: int, num_experts: int):
    args, kwargs = call
    if args:
        assert len(args) == 3
        actual_ids, actual_block_size, actual_num_experts = args
    else:
        actual_ids = kwargs.get("topk_ids", kwargs.get("ids"))
        actual_block_size = kwargs.get("block_size")
        actual_num_experts = kwargs.get("num_experts")
    assert actual_ids is ids
    assert actual_block_size == block_size
    assert actual_num_experts == num_experts


def test_r256_uses_sparse_route_align(monkeypatch, public_modules):
    sparse_calls = []
    legacy_calls = []
    expected = (
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
    )

    callback, ids = _capture_align_callback(
        monkeypatch,
        public_modules,
        m=32,
        sparse_align=_recording_stub(expected, sparse_calls),
        legacy_align=_recording_stub(None, legacy_calls),
    )
    result = callback(ids, 16, 4)

    assert result is expected
    assert len(sparse_calls) == 1
    assert not legacy_calls
    _assert_public_call(sparse_calls[0], ids, 16, 4)


def test_r264_delegates_to_legacy(monkeypatch, public_modules):
    sparse_calls = []
    legacy_calls = []
    expected = (
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([6], dtype=torch.int32),
    )

    callback, ids = _capture_align_callback(
        monkeypatch,
        public_modules,
        m=33,
        sparse_align=_recording_stub(None, sparse_calls),
        legacy_align=_recording_stub(expected, legacy_calls),
    )
    result = callback(ids, 32, 4)

    assert result is expected
    assert not sparse_calls
    assert len(legacy_calls) == 1
    _assert_public_call(legacy_calls[0], ids, 32, 4)


def test_r256_with_alignment_storage_delegates_to_legacy(monkeypatch, public_modules):
    # The in-tree extension always has the sparse aligner; only caller-owned
    # alignment storage sends a small route set to the legacy aligner.
    sparse_calls = []
    legacy_calls = []
    expected = (
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([9], dtype=torch.int32),
    )
    storage = torch.empty(1, dtype=torch.int32)

    callback, ids = _capture_align_callback(
        monkeypatch,
        public_modules,
        m=32,
        sparse_align=_recording_stub(None, sparse_calls),
        legacy_align=_recording_stub(expected, legacy_calls),
    )
    result = callback(ids, 64, 4, alignment_storage=storage)

    assert result is expected
    assert not sparse_calls
    assert len(legacy_calls) == 1
    _assert_public_call(legacy_calls[0], ids, 64, 4)
    assert legacy_calls[0][1]["alignment_storage"] is storage


def test_sparse_route_align_error_propagates_unchanged(monkeypatch, public_modules):
    class SparseRouteError(RuntimeError):
        pass

    expected_error = SparseRouteError("public sparse-route failure")
    legacy_calls = []

    def sparse_align(*args, **kwargs):
        raise expected_error

    callback, ids = _capture_align_callback(
        monkeypatch,
        public_modules,
        m=32,
        sparse_align=sparse_align,
        legacy_align=_recording_stub(None, legacy_calls),
    )

    with pytest.raises(SparseRouteError) as caught:
        callback(ids, 128, 4)
    assert caught.value is expected_error
    assert not legacy_calls
