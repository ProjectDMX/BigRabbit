"""Tensor-parallel building blocks for Qwen3.8-Flash-Next (qwen4_exp), checked in one CPU process:
each rank's layer is built in turn and the ranks' partial results are combined by hand, so a
sharding or reduction mistake shows up as a mismatch against the TP=1 layer."""

from dataclasses import dataclass, field

import pytest
import torch
from bigrabbit.distributed import info as tp_info_module
from bigrabbit.distributed.impl import DistributedCommunicator, DistributedImpl
from bigrabbit.kernel.triton import fp8_pertensor_linear as fp8_module
from bigrabbit.quant.dense import quant_fp8_per_row


@dataclass
class FakeComm(DistributedImpl):
    """Records collective calls; ``all_gather`` stacks this rank's tensor with ``peers``."""

    reduces: list = field(default_factory=list)
    gathers: list = field(default_factory=list)
    peers: dict = field(default_factory=dict)  # rank -> tensor of the other ranks

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.reduces.append(x.clone())
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        self.gathers.append(x.clone())
        rank = tp_info_module.get_tp_info().rank
        parts = [x if r == rank else self.peers[r] for r in range(len(self.peers) + 1)]
        return torch.cat(parts, dim=0)

    def broadcast(self, x: torch.Tensor) -> torch.Tensor:
        return x


@pytest.fixture
def tp_rank(monkeypatch):
    def set_rank(rank: int, size: int) -> None:
        monkeypatch.setattr(tp_info_module, "_TP_INFO", tp_info_module.DistributedInfo(rank, size))
    return set_rank


@pytest.fixture
def comm():
    fake = FakeComm()
    DistributedCommunicator.plugins.append(fake)
    yield fake
    DistributedCommunicator.plugins.remove(fake)


def _cpu_fp8_linear(x, weight, weight_scale, bias=None, *args, **kwargs):
    """CPU reference of the per-row FP8 GEMM: dequantize, then a float matmul."""
    out = x.float() @ (weight.float() * weight_scale[:, None]).t()
    return (out if bias is None else out + bias.float()).to(x.dtype)


@pytest.fixture
def cpu_fp8(monkeypatch):
    monkeypatch.setattr(fp8_module, "fp8_pertensor_linear", _cpu_fp8_linear)


def _load(layer, **tensors):
    for name, value in tensors.items():
        setattr(layer, name, value)
    if hasattr(layer, "_uniform_scale"):
        layer._uniform_scale = False
        layer._scale_segments = None
    return layer


# ---------------------------------------------------------------------------- Task 3: dense linears


def test_fp8_colmerged_holds_local_parts(tp_rank):
    from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorColMerged

    tp_rank(1, 2)
    layer = Fp8PerTensorColMerged(64, [96, 32, 32])
    assert tuple(layer.weight.shape) == (80, 64)
    assert tuple(layer.weight_scale.shape) == (80,)
    assert layer.output_sizes == [48, 16, 16]


def test_fp8_row_parallel_partials_sum_to_tp1(tp_rank, comm, cpu_fp8):
    from bigrabbit.kernel.triton.fp8_pertensor_linear import (
        Fp8PerTensorLinear, Fp8PerTensorRowParallel)

    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    q, scale = quant_fp8_per_row(w)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    tp_rank(0, 1)
    full = _load(Fp8PerTensorLinear(64, 32), weight=q, weight_scale=scale).forward(x)

    partials = []
    for rank in range(2):
        tp_rank(rank, 2)
        layer = Fp8PerTensorRowParallel(64, 32, reduce=False)
        assert tuple(layer.weight.shape) == (32, 32)
        cols = slice(rank * 32, (rank + 1) * 32)
        _load(layer, weight=q[:, cols].contiguous(), weight_scale=scale)
        partials.append(layer.forward(x[:, cols].contiguous()))
    assert comm.reduces == []
    torch.testing.assert_close(partials[0].float() + partials[1].float(), full.float(),
                               atol=2e-2, rtol=2e-2)


def test_fp8_row_parallel_reduces_by_default(tp_rank, comm, cpu_fp8):
    from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorRowParallel

    tp_rank(1, 2)
    q, scale = quant_fp8_per_row(torch.randn(8, 16, dtype=torch.bfloat16))
    layer = _load(Fp8PerTensorRowParallel(32, 8), weight=q, weight_scale=scale)
    layer.forward(torch.randn(2, 16, dtype=torch.bfloat16))
    assert len(comm.reduces) == 1


def test_linear_row_parallel_reduce_flag(tp_rank, comm):
    from bigrabbit.layers import LinearRowParallel

    tp_rank(0, 2)
    x = torch.randn(2, 4)
    LinearRowParallel(8, 3, has_bias=False, reduce=False).forward(x)
    assert comm.reduces == []
    LinearRowParallel(8, 3, has_bias=False).forward(x)
    assert len(comm.reduces) == 1


def test_make_row_parallel_dispatch(tp_rank):
    from bigrabbit.kernel.triton.fp8_block_linear import Fp8BlockLinear
    from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorRowParallel
    from bigrabbit.layers import LinearRowParallel
    from bigrabbit.models.quant_linear import make_row_parallel_quant

    tp_rank(0, 1)
    assert isinstance(make_row_parallel_quant("none", 64, 32, dense_precision="fp8"),
                      Fp8PerTensorRowParallel)
    assert isinstance(make_row_parallel_quant("none", 64, 32, dense_precision="bf16"),
                      LinearRowParallel)
    assert isinstance(make_row_parallel_quant("none", 64, 32), LinearRowParallel)
    # TP=1 keeps the checkpoint-quant classes the replicated factory returns today.
    assert isinstance(make_row_parallel_quant("fp8_block", 128, 128), Fp8BlockLinear)
    tp_rank(0, 2)
    with pytest.raises(NotImplementedError):
        make_row_parallel_quant("fp8_block", 128, 128)


def test_fp8_lm_head_vocab_parallel(tp_rank, comm, cpu_fp8):
    from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8LMHead

    torch.manual_seed(1)
    vocab, hidden = 10, 8
    q, scale = quant_fp8_per_row(torch.randn(vocab, hidden, dtype=torch.bfloat16))
    x = torch.randn(3, hidden, dtype=torch.bfloat16)
    tp_rank(0, 1)
    full = _load(Fp8LMHead(vocab, hidden), weight=q, weight_scale=scale).forward_selected(x)

    local = {}
    for rank in (1, 0):  # rank 1 first: rank 0 then gathers rank 1's logits
        tp_rank(rank, 2)
        head = Fp8LMHead(vocab, hidden)
        assert tuple(head.weight.shape) == (5, hidden)
        rows = slice(rank * 5, rank * 5 + 5)
        _load(head, weight=q[rows].contiguous(), weight_scale=scale[rows].contiguous())
        comm.peers = {1 - rank: local.get(1 - rank, torch.zeros(3, 5, dtype=x.dtype))}
        out = head.forward_selected(x)
        local[rank] = comm.gathers[-1]
    torch.testing.assert_close(out.float(), full.float(), atol=2e-2, rtol=2e-2)


# ------------------------------------------------------------ Task 4: attention and GatedDeltaNet

def _qsa_config(dense_precision="fp8"):
    from types import SimpleNamespace

    return SimpleNamespace(
        num_qo_heads=24, num_kv_heads=2, head_dim=256, hidden_size=2560, rms_norm_eps=1e-6,
        attn_quant="none", dense_precision=dense_precision,
        rotary_config=SimpleNamespace(rotary_dim=64, max_position=4096, base=1e7, scaling=None),
        qwen4_args=SimpleNamespace(index_n_heads=4, index_head_dim=128, hidden_size=2560),
    )


def _gdn(dense_precision="fp8"):
    from bigrabbit.layers.gated_delta import GatedDeltaNet

    return GatedDeltaNet(hidden_size=2560, num_k_heads=16, num_v_heads=48, head_k_dim=128,
                         head_v_dim=128, conv_kernel_size=4, rms_norm_eps=1e-6, layer_id=0,
                         output_gate="sigmoid", dense_precision=dense_precision)


@pytest.mark.parametrize("split", [False, True])
def test_qsa_attention_local_shapes(tp_rank, split):
    from bigrabbit.models.qwen4_exp.attention import Qwen4ExpAttention

    tp_rank(1, 2)
    attn = Qwen4ExpAttention(_qsa_config(), layer_id=3, split=split)
    assert (attn.num_q, attn.num_kv) == (12, 1)
    if split:
        assert tuple(attn.q_proj.weight.shape) == (12 * 512, 2560)
        assert tuple(attn.k_proj.weight.shape) == (256, 2560)
    else:
        assert tuple(attn.qkv_proj.weight.shape) == (12 * 512 + 256 + 256, 2560)
    assert tuple(attn.o_proj.weight.shape) == (2560, 12 * 256)
    # The indexer is whole on every rank: each rank selects the same blocks.
    if split:
        assert tuple(attn.indexer.index_q_proj.weight.shape) == (4 * 128, 2560)
    else:
        assert tuple(attn.indexer.index_qk_proj.weight.shape) == (4 * 128 + 128, 2560)


def test_gdn_local_shapes(tp_rank):
    tp_rank(0, 2)
    gdn = _gdn()
    assert (gdn.num_k_heads, gdn.num_v_heads) == (8, 24)
    assert tuple(gdn.conv1d.weight.shape) == (2 * 8 * 128 + 24 * 128, 1, 4)
    assert tuple(gdn.A_log.shape) == (24,) and tuple(gdn.dt_bias.shape) == (24,)
    assert tuple(gdn.in_proj.weight.shape) == (2 * 1024 + 2 * 3072 + 48, 2560)
    assert gdn._in_proj_split == [2 * 1024 + 3072, 3072, 24, 24]
    assert tuple(gdn.out_proj.weight.shape) == (2560, 3072)


@pytest.mark.parametrize("dense_precision", ["fp8", "bf16", "source"])
def test_gdn_tp1_unchanged(tp_rank, dense_precision):
    tp_rank(0, 1)
    gdn = _gdn(dense_precision)
    assert tuple(gdn.in_proj.weight.shape) == (2 * 2048 + 2 * 6144 + 96, 2560)
    assert tuple(gdn.conv1d.weight.shape) == (10240, 1, 4)
    assert gdn._in_proj_split == [10240, 6144, 48, 48]
    assert tuple(gdn.out_proj.weight.shape) == (2560, 6144)


# ---------------------------------------------------------------- Task 5: one reduce per MoE block

class _StubExperts:
    """Routed experts returning a fixed partial sum, recording whether they reduced it."""

    def __init__(self, out: torch.Tensor):
        self.out, self.calls = out, []

    def forward(self, hidden_states, router_logits, reduce=True):
        self.calls.append(reduce)
        return self.out.clone()


def _moe(routed: torch.Tensor):
    from types import SimpleNamespace

    from bigrabbit.models.qwen3_5_moe.moe import Qwen3_5MoE

    config = SimpleNamespace(expert_quant="none", num_experts=4, num_experts_per_tok=2,
                             hidden_size=64, moe_intermediate_size=32,
                             shared_expert_intermediate_size=32, dense_precision="bf16",
                             dense_quant="none")
    moe = Qwen3_5MoE(config, experts=_StubExperts(routed))
    for linear in (moe.gate, moe.shared_expert_gate, moe.shared_expert.gate_up_proj,
                   moe.shared_expert.down_proj):
        linear.weight = torch.randn_like(linear.weight)
    moe.router.merge()
    return moe


@pytest.fixture
def cpu_silu_mul(monkeypatch):
    import torch.nn.functional as F
    from bigrabbit.layers import activation

    def silu_and_mul(x):
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]

    monkeypatch.setattr(activation, "silu_and_mul", silu_and_mul)


def test_moe_block_reduces_once(tp_rank, comm, cpu_silu_mul):
    import torch.nn.functional as F

    torch.manual_seed(2)
    tp_rank(1, 2)
    x, routed = torch.randn(3, 64), torch.randn(3, 64)
    moe = _moe(routed)
    out = moe.forward(x)
    assert moe.experts.calls == [False]
    assert len(comm.reduces) == 1
    gate_up = x @ moe.shared_expert.gate_up_proj.weight.t()
    shared = (F.silu(gate_up[:, :16]) * gate_up[:, 16:]) @ moe.shared_expert.down_proj.weight.t()
    gate = x @ moe.shared_expert_gate.weight.t()
    expected = routed + torch.sigmoid(gate) * shared
    torch.testing.assert_close(comm.reduces[0], expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


def test_moe_block_tp1_path_unchanged(tp_rank, comm, cpu_silu_mul):
    torch.manual_seed(3)
    tp_rank(0, 1)
    x, routed = torch.randn(3, 64), torch.randn(3, 64)
    moe = _moe(routed)
    moe.forward(x)
    assert moe.experts.calls == [True]
    assert comm.reduces == []


def test_dense_mlp_still_reduces_at_tp2(tp_rank, comm, cpu_silu_mul):
    """A dense Qwen3.x MLP shares the shared expert's layers but has no block to reduce for it."""
    from types import SimpleNamespace

    from bigrabbit.models.qwen3_5_moe.moe import Qwen3_5DenseMLP

    tp_rank(0, 2)
    mlp = Qwen3_5DenseMLP(SimpleNamespace(hidden_size=64, intermediate_size=32,
                                          dense_precision="bf16", dense_quant="none"))
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        linear.weight = torch.randn_like(linear.weight)
    mlp.forward(torch.randn(2, 64))
    assert len(comm.reduces) == 1


# --------------------------------------------------- Task 6: checkpoint slicing and the expert split

def test_expert_intermediate_range_qwen4_exp():
    expert_intermediate_range = _d6_intermediate_range

    assert expert_intermediate_range(640, rank=0, world_size=2) == (0, 336)
    assert expert_intermediate_range(640, rank=1, world_size=2) == (336, 640)
    assert expert_intermediate_range(640, rank=0, world_size=1) == (0, 640)
    # Both ranks start on a NoWAG codeword (6) and an NVFP4 block (16) boundary.
    assert all(expert_intermediate_range(640, rank=r, world_size=2)[0] % 48 == 0 for r in (0, 1))


_H, _Q, _KV, _HD, _GK, _GV, _GD, _SI, _VOCAB = 64, 4, 2, 16, 2, 4, 16, 32, 20


def _tiny_checkpoint(path):
    """An HF-style Flash-Next checkpoint at toy sizes: one QSA layer (0) and one GDN layer (1)."""
    import json

    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(4)
    key, value = _GK * _GD, _GV * _GD

    def t(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    p = "model.language_model."
    tensors = {
        p + "embed_tokens.weight": t(_VOCAB, _H), "lm_head.weight": t(_VOCAB, _H),
        p + "layers.0.self_attn.q_proj.weight": t(_Q * 2 * _HD, _H),
        p + "layers.0.self_attn.k_proj.weight": t(_KV * _HD, _H),
        p + "layers.0.self_attn.v_proj.weight": t(_KV * _HD, _H),
        p + "layers.0.self_attn.o_proj.weight": t(_H, _Q * _HD),
        p + "layers.0.self_attn.q_norm.weight": t(_HD),
        p + "layers.1.linear_attn.in_proj_qkv.weight": t(2 * key + value, _H),
        p + "layers.1.linear_attn.in_proj_z.weight": t(value, _H),
        p + "layers.1.linear_attn.in_proj_b.weight": t(_GV, _H),
        p + "layers.1.linear_attn.in_proj_a.weight": t(_GV, _H),
        p + "layers.1.linear_attn.conv1d.weight": t(2 * key + value, 1, 4),
        p + "layers.1.linear_attn.A_log": t(_GV).float(),
        p + "layers.1.linear_attn.dt_bias": t(_GV).float(),
        p + "layers.1.linear_attn.norm.weight": t(_GD),
        p + "layers.1.linear_attn.out_proj.weight": t(_H, value),
    }
    for layer in (0, 1):
        m = f"{p}layers.{layer}.mlp."
        tensors.update({m + "gate.weight": t(4, _H), m + "shared_expert_gate.weight": t(1, _H),
                        m + "shared_expert.gate_proj.weight": t(_SI, _H),
                        m + "shared_expert.up_proj.weight": t(_SI, _H),
                        m + "shared_expert.down_proj.weight": t(_H, _SI)})
    save_file(tensors, str(path / "model-00001.safetensors"))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model-00001.safetensors" for name in tensors}}))
    (path / "config.json").write_text(json.dumps({"text_config": {
        "linear_num_key_heads": _GK, "linear_key_head_dim": _GD,
        "linear_num_value_heads": _GV, "linear_value_head_dim": _GD}}))
    return tensors


def _load_rank(tp_rank, path, rank, size, dense_precision="bf16"):
    from bigrabbit.models.qwen4_exp.weight import iter_weights

    tp_rank(rank, size)
    return dict(iter_weights(str(path), torch.device("cpu"), include_moe_experts=False,
                             include_non_moe=True, dense_precision=dense_precision))


def _half(t, rank, dim=0):
    return t.chunk(2, dim=dim)[rank]


def test_loader_slices_concat_to_tp1(tp_rank, tmp_path):
    raw = _tiny_checkpoint(tmp_path)
    p = "model.language_model."
    key, value = _GK * _GD, _GV * _GD
    full = _load_rank(tp_rank, tmp_path, 0, 1)
    for rank in (0, 1):
        part = _load_rank(tp_rank, tmp_path, rank, 2)
        assert part.keys() == full.keys()
        a = p + "layers.0.self_attn."
        torch.testing.assert_close(part["model.layers.0.self_attn.qkv_proj.weight"], torch.cat(
            [_half(raw[a + n + "_proj.weight"], rank) for n in "qkv"]))
        torch.testing.assert_close(part["model.layers.0.self_attn.o_proj.weight"],
                                   _half(raw[a + "o_proj.weight"], rank, 1))
        g = p + "layers.1.linear_attn."
        qkv = [_half(x, rank) for x in raw[g + "in_proj_qkv.weight"].split([key, key, value])]
        zba = [_half(raw[g + f"in_proj_{n}.weight"], rank) for n in "zba"]
        torch.testing.assert_close(part["model.layers.1.linear_attn.in_proj.weight"],
                                   torch.cat(qkv + zba))
        torch.testing.assert_close(part["model.layers.1.linear_attn.conv1d.weight"], torch.cat(
            [_half(x, rank) for x in raw[g + "conv1d.weight"].split([key, key, value])]))
        for name in ("A_log", "dt_bias"):
            torch.testing.assert_close(part[f"model.layers.1.linear_attn.{name}"],
                                       _half(raw[g + name], rank))
        torch.testing.assert_close(part["model.layers.1.linear_attn.out_proj.weight"],
                                   _half(raw[g + "out_proj.weight"], rank, 1))
        s = p + "layers.0.mlp.shared_expert."
        torch.testing.assert_close(part["model.layers.0.mlp.shared_expert.gate_up_proj.weight"],
                                   torch.cat([_half(raw[s + "gate_proj.weight"], rank),
                                              _half(raw[s + "up_proj.weight"], rank)]))
        torch.testing.assert_close(part["model.layers.0.mlp.shared_expert.down_proj.weight"],
                                   _half(raw[s + "down_proj.weight"], rank, 1))
        torch.testing.assert_close(part["model.embed_tokens.weight"],
                                   _half(raw[p + "embed_tokens.weight"], rank))
        torch.testing.assert_close(part["lm_head.weight"], _half(raw["lm_head.weight"], rank))
        for whole in ("model.layers.1.linear_attn.norm.weight", "model.layers.0.mlp.gate.weight",
                      "model.layers.0.self_attn.q_norm.weight"):
            torch.testing.assert_close(part[whole], full[whole])


def test_loader_fp8_row_parallel_columns_share_scale(tp_rank, tmp_path):
    _tiny_checkpoint(tmp_path)
    name = "model.layers.0.self_attn.o_proj.weight"
    full = _load_rank(tp_rank, tmp_path, 0, 1, "fp8")
    for rank in (0, 1):
        part = _load_rank(tp_rank, tmp_path, rank, 2, "fp8")
        assert torch.equal(part[name].view(torch.uint8),
                           _half(full[name], rank, 1).contiguous().view(torch.uint8))
        torch.testing.assert_close(part[name + "_scale"], full[name + "_scale"])


def test_mtp_loader_slices_experts_evenly(tp_rank, tmp_path):
    import json
    from types import SimpleNamespace

    from bigrabbit.models.qwen4_exp.weight import iter_mtp_weights
    from safetensors.torch import save_file

    gate_up, down = torch.randn(2, 2 * _SI, _H), torch.randn(2, _H, _SI)
    tensors = {"mtp.layers.0.mlp.experts.gate_up_proj": gate_up,
               "mtp.layers.0.mlp.experts.down_proj": down,
               "mtp.layers.0.self_attn.o_proj.weight": torch.randn(_H, _Q * _HD)}
    save_file(tensors, str(tmp_path / "mtp.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {n: "mtp.safetensors" for n in tensors}}))
    config = SimpleNamespace(qwen4_args=SimpleNamespace(index_n_heads=4, index_head_dim=16),
                             dense_precision="source")
    tp_rank(1, 2)
    part = dict(iter_mtp_weights(str(tmp_path), config, torch.device("cpu")))
    gate, up = gate_up.chunk(2, dim=1)
    torch.testing.assert_close(part["layer.mlp.experts.gate_up_proj"],
                               torch.cat([_half(gate, 1, 1), _half(up, 1, 1)], dim=1))
    torch.testing.assert_close(part["layer.mlp.experts.down_proj"], _half(down, 1, 2))
    torch.testing.assert_close(part["layer.self_attn.o_proj.weight"],
                               _half(tensors["mtp.layers.0.self_attn.o_proj.weight"], 1, 1))


# ------------------------------------------------------------------- Task 7: MTP drafting over TP

def test_qsa_sparse_verifies_over_tp():
    from bigrabbit.attention import attention_backend_info

    assert attention_backend_info("qsa_sparse").speculative_tp


# ------------------------------------------------------------- Final review fixes

def test_nvfp4_auto_avoids_marlin_on_uneven_tp_shards(monkeypatch):
    """Marlin repacks gate_up with size_n = 2 * local I, which must be a multiple of 64; the
    336 + 304 split is not, so ``auto`` takes the Triton kernels there."""
    import importlib.util

    from bigrabbit.moe import nvfp4_backends as backends

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "vllm" else real_find_spec(name, *a, **k))
    monkeypatch.setattr(backends, "_donor_symbols_ok", lambda name: True)
    device = torch.device("cuda", 0)
    assert backends.select_nvfp4_backend(device, 640, local_intermediate_size=320) == "marlin"
    assert backends.select_nvfp4_backend(device, 640, local_intermediate_size=336) == "triton"
    assert backends.select_nvfp4_backend(device, 640, local_intermediate_size=304) == "triton"
    assert backends.select_nvfp4_backend(device, 640) == "marlin"


def _d6_intermediate_range(intermediate_size: int, *, rank: int, world_size: int) -> tuple[int, int]:
    """Expert intermediate split for D=6 NoWAG lanes (48-aligned)."""
    from types import SimpleNamespace

    from bigrabbit.models.loader import expert_intermediate_range

    return expert_intermediate_range(
        SimpleNamespace(moe_intermediate_size=intermediate_size), rank, world_size, alignment=48
    )
