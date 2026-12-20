"""Compare reported attention mass to dense softmax over just the selected keys."""

import pytest
import torch
import torch.nn.functional as F


def reference(q, keys, values, valid):
    heads = q.float().view(len(q), 2, 12, 256)
    logits = torch.einsum("rhqd,rthd->rhqt", heads, keys.float()) / 16
    probs = logits.masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
    mass = F.pad(probs.mean((1, 2)), (0, -valid.size(1) % 4))
    output = torch.einsum("rhqt,rthd->rhqd", probs, values.float())
    return output.reshape_as(q), mass.view(len(q), -1, 4).sum(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,width,mode", [
    (5, 19, "bf16"),
    (5, 67, "bf16"),
    (5, 67, "int8"),
    (97, 19, "mixed"),
    (97, 67, "shared"),
])
def test_group_mass(rows, width, mode):
    from bigrabbit.kernel.triton.qsa import qsa_sparse_paged_attention

    rng = torch.Generator(device="cuda").manual_seed(27)
    with torch.device("cuda"):
        row = torch.arange(rows, dtype=torch.int32)
        col = torch.arange(width, dtype=torch.int32)
        requests = row % 2
        table = torch.tensor([[3, 0, 5], [1, 4, 2]], dtype=torch.int32)
        group = (11 * (col // 4) + 7 * row[:, None]) % 48
        valid = col < width - row[:, None] % 11
        position = group * 4 + col % 4
        logical = position.masked_fill(~valid, -1)
        block = table[requests[:, None], position // 64]
        offset = position % 64
        q = torch.randn(rows, 24, 256, dtype=torch.bfloat16, generator=rng)
        mass = torch.empty((rows, (width + 3) // 4), dtype=torch.float32)

        shape = (6, 64, 2, 256)
        options = {}
        if mode == "int8":
            cache = [torch.randint(-64, 65, shape, dtype=torch.int8, generator=rng)
                     for _ in range(2)]
            scales = [torch.rand(shape[:-1], generator=rng) * 0.02 + 0.02 for _ in range(2)]
            options["k_scale"], options["v_scale"] = scales
            dense = [(x.float() * scale[..., None]).bfloat16() for x, scale in zip(cache, scales)]
        else:
            cache = [torch.randn(shape, dtype=torch.bfloat16, generator=rng) for _ in range(2)]
            dense = cache
        selected = [tensor[block, offset] for tensor in dense]

        if mode in ("mixed", "shared"):
            resident = torch.arange(6, dtype=torch.int32) % 2
            options["resident"] = resident
            gathered = [torch.zeros_like(x) for x in selected]
            if mode == "shared":
                options["gather_indices"] = block * 64 + offset
            for source, target, expected in zip(cache, gathered, selected):
                if mode == "shared":
                    packed = target.view(-1, 2, 256)[:6 * 64].view(shape)
                    packed[resident == 0] = source[resident == 0]
                else:
                    target[resident[block] == 0] = expected[resident[block] == 0]
                source[resident == 0] = 0
            options["gathered"] = (*gathered, None, None)

    def attention(**kwargs):
        return qsa_sparse_paged_attention(q, *cache, logical, table, requests, **options, **kwargs)

    def check(output):
        assert torch.equal(output, attention())
        expected, weights = reference(q, *selected, valid)
        torch.testing.assert_close(output.float(), expected, atol=0.015, rtol=0.015)
        torch.testing.assert_close(mass, weights, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(mass.sum(1), torch.ones_like(mass[:, 0]), atol=2e-5, rtol=0)
        return weights

    mass.fill_(torch.nan)
    output = attention(group_mass=mass)
    expected = check(output)
    if mode == "bf16" and width == 67:
        slots = torch.tensor([1, -1, -1, 0, -1], dtype=torch.int32, device=q.device)
        compact = torch.full_like(mass[:2], torch.nan)
        assert torch.equal(output, attention(group_mass=compact, row_slots=slots))
        torch.testing.assert_close(compact, expected[[3, 0]], atol=2e-5, rtol=2e-4)

    graph = torch.cuda.CUDAGraph()
    out = torch.empty_like(q)
    with torch.cuda.graph(graph):
        attention(out=out, group_mass=mass)
    q.neg_()
    mass.fill_(torch.nan)
    graph.replay()
    check(out)
