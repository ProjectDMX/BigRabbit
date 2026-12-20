"""NoWAG D6 expert banks split at a 48-lane encoding boundary (640 -> 336 + 304):
the two ranks' outputs, summed, equal the whole experts' output for every kernel family."""

import math

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="NoWAG kernels need CUDA")

H, I, E, TOP_K, D, BITS = 2560, 640, 16, 10, 6, 12


def _words(inputs: int) -> int:
    return math.ceil(math.ceil(inputs / D) * BITS / 32)


def _full_banks(device):
    g = torch.Generator(device="cpu").manual_seed(5)

    def norm(*shape):
        return (0.05 + 0.05 * torch.rand(*shape, generator=g)).to(torch.bfloat16).to(device)

    def words(*shape):
        return torch.randint(-2**31, 2**31 - 1, shape, generator=g, dtype=torch.int64).to(
            torch.int32).to(device)

    banks = {}
    for proj in ("gate", "up"):
        banks[f"{proj}_assignments"] = words(E, _words(H), I)
        banks[f"{proj}_input_norm"], banks[f"{proj}_output_norm"] = norm(E, H), norm(E, I)
    banks["down_assignments"] = words(E, _words(I), H)
    banks["down_input_norm"], banks["down_output_norm"] = norm(E, I), norm(E, H)
    codebook = (0.02 * torch.randn(4096, D, generator=g)).to(torch.bfloat16).to(device)
    return banks, codebook


def _shard(banks, rank, device):
    expert_intermediate_range = _d6_intermediate_range
    from bigrabbit.moe.nowag.weights import _Shard

    start, end = expert_intermediate_range(I, rank=rank, world_size=2)
    shard = _Shard(start, end, start // D, -(-end // D))
    assert shard.state(D, BITS).down_start_lane == 0
    # As the loader does: slice the host banks, then move the rank's part to its GPU.
    return {name: shard.apply(name, t.cpu()).contiguous().to(device)
            for name, t in banks.items()}, end - start


def _run(candidate, banks, codebook, x, ids, weights):
    from bigrabbit.kernel.nowag.moe_auto import nowag_moe_auto

    out = torch.empty_like(x)
    return nowag_moe_auto(hidden_states=x, topk_ids=ids, topk_weights=weights, codebook=codebook,
                          banks=banks, candidates=(candidate,), workspace=None,
                          output=out, model_num_experts=E)


def _shortlist():
    """Candidates accepting this unprepared BF16-bank fixture. Adaptive tiles and explicit
    codebook-cache policies require a prepared Exact-K48 layout."""
    from bigrabbit.kernel.nowag.moe_prepare import _SHORTLIST

    return [c for c in _SHORTLIST if not (c.launch_plan and (
        c.launch_plan.adaptive_m_tiles or c.launch_plan.gate_up.shared_codebook_entries
        or c.launch_plan.gate_up.assignment_l2_only))]


@needs_cuda
@pytest.mark.parametrize("rows", [1, 8, 32])
@pytest.mark.parametrize("index", range(len(_shortlist())), ids=lambda i: f"shortlist{i}")
def test_nowag_rank_shards_sum_to_full(index, rows):
    """The measured candidates on both ranks' lane-aligned shards, routewise included."""
    from bigrabbit.kernel.nowag.moe_auto import TRITON, MoeCandidate

    candidate = _shortlist()[index]
    device = torch.device("cuda")
    banks, codebook = _full_banks(device)
    g = torch.Generator(device="cpu").manual_seed(rows)
    x = torch.randn(rows, H, generator=g).to(torch.bfloat16).to(device)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(rows)]).to(
        torch.int32).to(device)
    weights = torch.softmax(torch.randn(rows, TOP_K, generator=g), -1).to(device)
    full = _run(MoeCandidate(TRITON), banks, codebook, x, ids.clone(), weights).float()
    total = torch.zeros_like(full)
    for rank in (0, 1):
        part, _ = _shard(banks, rank, device)
        total += _run(candidate, part, codebook, x, ids.clone(), weights).float()
    error = (total - full).abs().max() / full.abs().max()
    assert error < 2e-2, f"{candidate} rows={rows}: relative error {error:.3e}"


def test_routewise_allowed_on_lane_aligned_shards():
    from bigrabbit.kernel.nowag.moe_auto import MoeProblem

    aligned = MoeProblem(device_index=0, hidden_size=H, intermediate_size=336, num_experts=512,
                         sharded=True)
    assert aligned.routewise
    straddling = MoeProblem(device_index=0, hidden_size=H, intermediate_size=320, num_experts=512,
                            down_input_group_start_lane=2, sharded=True)
    assert not straddling.routewise


@pytest.mark.parametrize("first,last", [(0, 56), (56, 107), (0, 107), (0, 50), (8, 40)])
def test_word_aligned_regroup_matches_the_bit_loop(monkeypatch, first, last):
    """A shard starting on a 32-bit boundary re-packs by slicing words (the 336 cut: 56 groups =
    21 words); it must equal the per-group loop bit for bit, tail bits of the next group cleared."""
    from bigrabbit.moe.nowag import weights

    words = torch.randint(-2**31, 2**31 - 1, (3, 41, 5), dtype=torch.int64).to(torch.int32)
    expected = weights._regroup_bits(words, first, last)

    def no_loop(*args):
        raise AssertionError("a word-aligned shard must not take the per-group loop")

    monkeypatch.setattr(weights, "_regroup_bits", no_loop)
    assert torch.equal(weights._regroup(words, first, last), expected)


def test_unaligned_regroup_keeps_the_bit_loop():
    from bigrabbit.moe.nowag import weights

    words = torch.randint(-2**31, 2**31 - 1, (2, 41, 3), dtype=torch.int64).to(torch.int32)
    assert torch.equal(weights._regroup(words, 53, 107), weights._regroup_bits(words, 53, 107))


def _d6_intermediate_range(intermediate_size: int, *, rank: int, world_size: int) -> tuple[int, int]:
    """Expert intermediate split for D=6 NoWAG lanes (48-aligned)."""
    from types import SimpleNamespace

    from bigrabbit.models.loader import expert_intermediate_range

    return expert_intermediate_range(
        SimpleNamespace(moe_intermediate_size=intermediate_size), rank, world_size, alignment=48
    )
