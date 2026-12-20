from contextlib import contextmanager

import pytest
import torch

from bigrabbit.distributed import set_tp_info, try_get_tp_info


def _init_tp():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _bind_bf16_method(layer):
    # The engine binds the offload layers' expert method; these tests build layers directly.
    from bigrabbit.moe.expert_format import ExpertLayout, bind_expert_method, expert_math

    layer.expert_method = bind_expert_method(
        expert_math(layer),
        ExpertLayout("bf16", layer.hidden_size, layer.intermediate_size, layer.num_experts),
        None,
        device=torch.device("cpu"),
        backend="offload",
    )


def _make_layer_and_cache():
    from bigrabbit.layers.moe import OffloadMoELayer
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    _init_tp()
    layer = OffloadMoELayer(
        layer_id=0,
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=16,
    )
    cache = OffloadMoeCache(
        num_layers=1,
        num_experts=4,
        cache_size=6,
        device=torch.device("cpu"),
        moe_layer_ids=tuple(range(1)),
        model_layers=1,
    )
    cache.set_bank_sources({"gate_up": [torch.randn(4, 32, 8)], "down": [torch.randn(4, 8, 16)]})
    layer.offload_cache = cache
    _bind_bf16_method(layer)
    return layer, cache


def _batch_context(monkeypatch, *, decode_size):
    import bigrabbit.core as core
    from bigrabbit.core import Batch, Context, Req

    ctx = Context(page_size=1)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    req = Req(
        input_ids=torch.tensor([0], dtype=torch.int32), table_idx=0, cached_len=0,
        output_len=1, uid=0, sampling_params=None, cache_handle=None,
    )
    batch = Batch(reqs=[req], decode_size=decode_size)
    batch.positions = torch.zeros(1, dtype=torch.int32)
    batch.num_token_non_padded = torch.tensor(1, dtype=torch.int32) if decode_size else None
    return ctx.forward_batch(batch)


def test_dummy_expert_sources_use_moe_layer_count(monkeypatch):
    from types import SimpleNamespace

    import bigrabbit.models.weight as weight

    _init_tp()
    config = SimpleNamespace(
        num_layers=5,
        num_moe_layers=3,
        num_experts=4,
        hidden_size=6,
        moe_intermediate_size=16,
    )

    gate_up, down = weight.dummy_moe_expert_sources(config, dtype=torch.float16)

    assert len(gate_up) == 3 and all(t.shape == (4, 32, 6) for t in gate_up)
    assert len(down) == 3 and all(t.shape == (4, 6, 16) for t in down)

    monkeypatch.setattr(
        weight,
        "alloc_pinned_tensor",
        lambda *shape, dtype: torch.empty(*shape, dtype=dtype),
    )
    banks = weight.dummy_nvfp4_expert_sources(config)

    assert {len(layers) for layers in banks.values()} == {3}
    assert {t.shape[0] for layers in banks.values() for t in layers} == {4}


def test_offload_moe_cache_prefill_overlap_requires_two_layer_slots():
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    with pytest.raises(AssertionError):
        OffloadMoeCache(
            num_layers=3,
            num_experts=4,
            cache_size=7,
            device=torch.device("cpu"),
            prefill_overlap=True,
            moe_layer_ids=tuple(range(3)),
            model_layers=3,
        )


def test_offload_moe_cache_marlin_rejects_slot_count_beyond_kernel_limit():
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    with pytest.raises(ValueError, match="992"):
        OffloadMoeCache(
            num_layers=2,
            num_experts=8,
            cache_size=1024,
            device=torch.device("cpu"),
            quant_format="nvfp4_marlin",
            moe_layer_ids=tuple(range(2)),
            model_layers=2,
        )









def test_lru_gpu_cache_assigns_unique_slots_for_large_miss_batch():
    import pytest
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the GPU offload cache kernel")

    cache = OffloadMoeCache(
        num_layers=40,
        num_experts=256,
        cache_size=1664,
        device=torch.device("cuda"),
        moe_layer_ids=tuple(range(40)),
        model_layers=40,
    )
    expert_ids = torch.arange(256, dtype=torch.int32, device="cuda").view(32, 8)

    cache.ensure_experts(0, expert_ids)
    torch.cuda.synchronize()

    assert int(cache.num_indices.item()) == 256
    assert expert_ids.min().item() >= 0
    assert expert_ids.max().item() < cache.cache_size
    evict_slots = cache.evict_slots[:256]
    assert evict_slots.min().item() >= 0
    assert evict_slots.max().item() < cache.cache_size
    assert torch.unique(evict_slots).numel() == evict_slots.numel()
    assert cache.src_indices[:256].tolist() == list(range(256))


def test_adjust_config_converts_moe_cache_rate_to_cache_size():
    from types import SimpleNamespace

    from bigrabbit.distributed import DistributedInfo
    from bigrabbit.engine.config import EngineConfig
    from bigrabbit.engine.resolve import resolve_config

    config = EngineConfig(
        model_path="/tmp/bigrabbit-test-model",
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.float16,
        attention_backend="fi",
        batching_policy="legacy",
        moe_cache_rate=0.3,
    )
    object.__setattr__(
        config,
        "model_config",
        SimpleNamespace(
            has_swa_attention=False,
            has_linear_attention=False,
            is_moe=True,
            num_layers=10,
            num_moe_layers=10,
            num_experts=8,
            expert_quant="none",
            moe_backend="auto",
            moe_weight_format=None,
            nowag_expert_path=None,
        ),
    )

    resolve_config(config)

    from bigrabbit.moe import is_offload_moe_backend

    assert config.moe_cache_size == 24
    # Family, not member: auto makes hybrid the candidate where the CPU MoE executor runs bf16.
    assert is_offload_moe_backend(config.moe_backend)


def test_graph_capture_reuses_warm_offload_cache_before_capture(monkeypatch):
    import bigrabbit.core as core
    from bigrabbit.core import Context, Req, get_global_ctx
    from bigrabbit.engine.graph import GraphRunner

    events = []
    _init_tp()
    ctx = Context(page_size=1)
    ctx.page_table = torch.zeros((1, 1), dtype=torch.int32)  # dummy_req row, max_seq_len=1
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)

    class FakeGraph:
        def pool(self):
            return "pool"

    @contextmanager
    def fake_cuda_graph(graph, pool=None, stream=None):
        events.append("graph_enter")
        yield
        events.append("graph_exit")

    class FakeAttnBackend:
        def init_capture_graph(self, max_seq_len, bs_list):
            pass

        def prepare_for_capture(self, batch):
            pass

    class FakeModel:
        def forward(self):
            events.append("forward")
            batch = get_global_ctx().batch
            return torch.zeros(batch.size, 3)

    class FakeOffloadCache:
        def reset(self):
            events.append("reset")

    monkeypatch.setattr("torch.cuda.CUDAGraph", FakeGraph)
    monkeypatch.setattr("torch.cuda.graph", fake_cuda_graph)
    monkeypatch.setattr("torch.cuda.synchronize", lambda device=None: None)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)
    monkeypatch.setattr("torch.cuda.reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr("torch.cuda.memory_reserved", lambda device=None: 0)
    monkeypatch.setattr("bigrabbit.engine.graph.get_free_memory", lambda device: 1024)

    dummy_req = Req(
        input_ids=torch.tensor([0], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=1,
        uid=-1,
        sampling_params=None,
        cache_handle=None,
    )
    GraphRunner(
        stream=None,
        device=torch.device("cpu"),
        model=FakeModel(),
        attn_backend=FakeAttnBackend(),
        cuda_graph_bs=[1],
        cuda_graph_max_bs=None,
        free_memory=1024,
        max_seq_len=1,
        vocab_size=3,
        dummy_req=dummy_req,
        moe_offload_cache=FakeOffloadCache(),
    )

    assert events == [
        "reset",
        "forward",
        "graph_enter",
        "forward",
        "graph_exit",
        "reset",
        "reset",
    ]


def test_nvfp4_materialize_keeps_bookkeeping_consistent_across_requests():
    """Regression: a full-layer prefill loads the layer's experts into slots [0, E).
    If that overwrite does not invalidate the previous owners' mappings, a later
    decode "hits" a stale slot_for_id entry and silently reads another expert's
    weights. materialize_layer must keep bookkeeping == slot contents."""
    import pytest
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the GPU offload cache kernel")

    L, E, S = 2, 8, 8
    OUT, IN = 64, 512  # keep rows >= 128B so the fast_index_copy JIT has a kernel
    dev = torch.device("cuda")

    def bank(out, inner, dtype):
        # one independently allocated [E, out, inner] tensor per layer (the per-layer host
        # bank contract); row idx within layer l keeps the old flat fingerprint l*E+idx.
        layers = []
        for l in range(L):
            t = torch.zeros(E, out, inner, dtype=dtype)
            for e in range(E):
                t[e].view(torch.uint8).fill_(l * E + e)
            layers.append(t)
        return layers

    def pinned(layers):
        return [t.pin_memory() for t in layers]

    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=S, device=dev, quant_format="nvfp4",
        moe_layer_ids=tuple(range(L)),
        model_layers=L,
    )
    cache.set_bank_sources(
        {
            "gate_up_packed": pinned(bank(OUT, IN // 2, torch.uint8)),
            "gate_up_scale": pinned(bank(OUT, IN // 16, torch.float8_e4m3fn)),
            "gate_up_global": pinned([t.squeeze(-1).contiguous() for t in bank(OUT, 1, torch.float16)]),
            "down_packed": pinned(bank(OUT, IN // 2, torch.uint8)),
            "down_scale": pinned(bank(OUT, IN // 16, torch.float8_e4m3fn)),
            "down_global": pinned([t.squeeze(-1).contiguous() for t in bank(OUT, 1, torch.float16)]),
        }
    )
    cache.reset()

    def fingerprint(slot):  # which source row's bytes live in this slot?
        return int(cache.pool_caches[0]["gate_up_packed"][slot].view(torch.uint8).flatten()[0].item())

    # Request A, decode: layer 0 loads experts 3 and 5 somewhere in the cache.
    ids = torch.tensor([3, 5], dtype=torch.int32, device=dev)
    cache.ensure_experts(0, ids)
    cache.copy_missing()
    torch.cuda.synchronize()
    assert [fingerprint(s) for s in ids.tolist()] == [3, 5]

    # Request B, prefill: layer 1 is materialized into slots [0, E), overwriting
    # every slot (S == E), including the ones decode A used.
    cache.materialize_layer(1)
    cache.copy_missing()
    torch.cuda.synchronize()
    # The layer's experts fill slots [0, E) bijectively and the bookkeeping agrees.
    assert [fingerprint(s) for s in range(E)] == [E + e for e in range(E)]
    assert cache.slot_for_id[1].tolist() == list(range(E))

    # Request B, decode: layer 0 routes to experts 3/5 again. Their old slots were
    # overwritten, so this must be a miss + reload -- never a stale hit serving
    # layer-1 bytes.
    ids2 = torch.tensor([3, 5], dtype=torch.int32, device=dev)
    cache.ensure_experts(0, ids2)
    cache.copy_missing()
    torch.cuda.synchronize()
    assert [fingerprint(s) for s in ids2.tolist()] == [3, 5]

    # The prefilled layer's own experts still resolve to correct bytes (S == E, so
    # the layer-0 reload above evicted two layer-1 slots -- hit or miss, the
    # bookkeeping must never serve another expert's bytes).
    ids3 = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    cache.ensure_experts(1, ids3)
    cache.copy_missing()
    torch.cuda.synchronize()
    assert [fingerprint(s) for s in ids3.tolist()] == [E + 1, E + 2]


def test_offload_cache_rebuild_resizes_and_preserves_sources():
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    _init_tp()
    cache = OffloadMoeCache(num_layers=1, num_experts=4, cache_size=6, device=torch.device("cpu"),
                            moe_layer_ids=tuple(range(1)), model_layers=1)
    gate_up = torch.randn(4, 32, 8)
    down = torch.randn(4, 8, 16)
    cache.set_bank_sources({"gate_up": [gate_up], "down": [down]})

    cache.rebuild(10)

    assert cache.cache_size == 10
    # host sources preserved (same objects, not reloaded)
    assert cache.bank_sources["gate_up"][0] is gate_up
    assert cache.bank_sources["down"][0] is down
    # GPU slot caches resized to the new cache_size, row shape unchanged
    assert cache.pool_caches[0]["gate_up"].shape == (10, 32, 8)
    assert cache.pool_caches[0]["down"].shape == (10, 8, 16)
    # bookkeeping resized + reset
    assert cache.id_of_slot.shape == (10,)
    assert cache.usage.shape == (10,)
    assert torch.all(cache.slot_for_id == -1)
    assert torch.all(cache.id_of_slot == -1)




def test_offload_cache_rebuild_keeps_overlap_at_boundary():
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    _init_tp()
    cache = OffloadMoeCache(
        num_layers=1, num_experts=4, cache_size=8, device=torch.device("cpu"),
        prefill_overlap=True,
        moe_layer_ids=tuple(range(1)),
        model_layers=1,
    )
    cache.set_bank_sources({"gate_up": [torch.randn(4, 32, 8)], "down": [torch.randn(4, 8, 16)]})
    cache.rebuild(8)  # exactly 2*num_experts -> overlap stays on
    assert cache.prefill_overlap is True
    assert cache.cache_size == 8


def test_offload_cache_validate_rebuild_enforces_marlin_cap_and_floor():
    # The constructor caps nvfp4_marlin slots at 992; a runtime rebuild must enforce the
    # same upper cap (and the num_experts floor), else marlin decode kernels later break.
    from bigrabbit.moe.offload_cache import MARLIN_MAX_CACHE_SIZE, OffloadMoeCache

    _init_tp()
    marlin = OffloadMoeCache(
        num_layers=1, num_experts=8, cache_size=16,
        device=torch.device("cpu"), quant_format="nvfp4_marlin",
        moe_layer_ids=tuple(range(1)),
        model_layers=1,
    )
    with pytest.raises(ValueError, match="992"):
        marlin.validate_rebuild(MARLIN_MAX_CACHE_SIZE + 1)
    marlin.validate_rebuild(MARLIN_MAX_CACHE_SIZE)  # exactly at the cap: allowed

    bf16 = OffloadMoeCache(num_layers=1, num_experts=4, cache_size=6, device=torch.device("cpu"),
                           moe_layer_ids=tuple(range(1)), model_layers=1)
    with pytest.raises(ValueError, match="num_experts"):
        bf16.validate_rebuild(3)  # below the num_experts floor
