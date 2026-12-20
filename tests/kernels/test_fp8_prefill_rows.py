import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="FP8 GEMV requires SM89 or newer",
)
@pytest.mark.parametrize(
    "rows,k,n,stride,act",
    [
        (17, 640, 2560, 1280, "silu_mul"),
        (33, 10240, 336, 10240, None),
        (66, 1280, 3072, 2560, None),
        (198, 2560, 1024, 2560, None),
    ],
)
def test_fp8_prefill_matches_row_slices(rows, k, n, stride, act):
    from bigrabbit.kernel.triton.fp8_pertensor_linear import _gemv

    rng = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(rows, stride, device="cuda", dtype=torch.bfloat16, generator=rng)
    a = a[:, : 2 * k if act else k]
    weight = torch.randn(n, k, device="cuda", generator=rng).to(torch.float8_e4m3fn)
    scale = torch.rand(n, device="cuda", generator=rng)

    def prefill(x):
        return _gemv(
            x, weight, scale, torch.bfloat16, act=act, path="triton", decode=False
        )

    actual = prefill(a)
    expected = torch.cat([prefill(chunk) for chunk in a.split(16)])
    assert actual.shape == (rows, n)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
