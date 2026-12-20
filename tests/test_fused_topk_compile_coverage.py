"""Exercise routing across decode batches and changing prefill lengths."""

from multiprocessing import get_context

import pytest


def _check_routing(rows, dtype, k, renormalize, padded):
    import torch

    from bigrabbit.moe.fused import fused_topk

    hidden = torch.zeros((rows, 2048), device="cuda", dtype=torch.bfloat16)
    logits = torch.randn((rows, 256), device="cuda", dtype=dtype)
    logits[1::16] = 0
    logits[2::16, 3::5] = 8
    valid = rows - rows % 2 if padded else rows
    count = torch.tensor([valid], device="cuda", dtype=torch.int32) if padded else None

    scores = logits.float()
    order = scores.argsort(descending=True, stable=True)[:, :k].sort().values
    if renormalize:
        expected = scores.gather(1, order).softmax(1)
    else:
        expected = scores.softmax(1).gather(1, order)
    order[valid:] = -1

    weights, ids = fused_topk(hidden, logits, k, renormalize, count)
    torch.testing.assert_close(ids, order.int())
    assert weights.shape == ids.shape
    torch.testing.assert_close(weights[:valid], expected[:valid], rtol=1e-5, atol=1e-6)


def _check_lengths(cache):
    import torch

    torch.manual_seed(161)
    extra_builds = {}
    for config in (
        (torch.float32, 8, True, False),
        (torch.bfloat16, 8, True, True),
        (torch.float32, 8, False, True),
        (torch.bfloat16, 8, False, False),
        (torch.float32, 4, True, True),
    ):
        builds = {}
        for rows in (8, 1, 15, 16, 17, 50, 127, 128, 129, 1023, 1024, 1025, 8192):
            before = set(cache.rglob("*.cubin"))
            _check_routing(rows, *config)
            builds[rows] = len(set(cache.rglob("*.cubin")) - before)
        warmup = builds.pop(8)
        print(f"{config} warmup={warmup} later={sum(builds.values())}")
        if any(builds.values()):
            extra_builds[config] = builds
    assert not extra_builds, extra_builds


def test_fused_topk_reuses_compilation(tmp_path, monkeypatch):
    if not pytest.importorskip("torch.cuda").is_available():
        pytest.skip("requires CUDA")

    # A fresh interpreter isolates both the disk cache and in-memory specializations.
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    process = get_context("spawn").Process(target=_check_lengths, args=(tmp_path,))
    process.start()
    process.join()
    assert process.exitcode == 0
