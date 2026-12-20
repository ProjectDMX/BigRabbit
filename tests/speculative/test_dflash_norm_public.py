"""Source-blind checks of DFlash's public two-round RMS normalization."""

import importlib

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA normalization interface")


def _rmsnorm(*args, **kwargs):
    return importlib.import_module("bigrabbit.kernel.triton.norm").rmsnorm(*args, **kwargs)


def _reference(x, weight, eps):
    value = x.float()
    normalized = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    return (normalized.bfloat16().float() * weight.float()).bfloat16()


@pytest.mark.parametrize("shape", [(3, 20, 128), (8, 2560)])
def test_stable_rounding_distinguishes_new_and_legacy_modes(shape):
    pattern = torch.tensor([0.5, 1, 1.5, 2], dtype=torch.bfloat16)
    x = pattern.repeat(*shape[:-1], shape[-1] // 4).cuda()
    weight = torch.tensor([1.4921875, -1.6953125, 1.7734375, -1.4921875], dtype=torch.bfloat16)
    weight = weight.repeat(shape[-1] // 4).cuda()
    # Mean square is exactly 1.875; every normalized value is well away from a BF16 midpoint.
    two_round = torch.tensor([0.546875, -1.2421875, 1.9375, -2.1875], dtype=torch.bfloat16)
    one_round = torch.tensor([0.54296875, -1.234375, 1.9453125, -2.171875], dtype=torch.bfloat16)
    for options, expected in [({"round_before_scale": True}, two_round),
                              ({"round_before_scale": False}, one_round), ({}, one_round)]:
        with torch.inference_mode():
            actual = _rmsnorm(x, weight, **options)
        assert actual.shape == x.shape
        assert actual.dtype == x.dtype
        assert actual.device == x.device
        expected = expected.repeat(x.numel() // 4).reshape(shape)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape,eps", [
    ((1, 8, 128), 1e-5),
    ((8, 20, 128), 1e-6),
    ((40, 2560), 1e-5),
    ((80, 2560), 1e-6),
])
def test_strided_rows_output_buffer_and_changed_input_graph(shape, eps):
    generator = torch.Generator().manual_seed(6183 + shape[0])
    storage = torch.randn((2 * shape[0], *shape[1:]), generator=generator).bfloat16().cuda()
    x = storage[::2]
    assert x.stride(-1) == 1
    weight_cpu = torch.linspace(-1.75, 1.5, shape[-1]).bfloat16()
    weight = weight_cpu.cuda()
    original = x.cpu()
    out = torch.full(shape, float("nan"), dtype=x.dtype, device=x.device)
    with torch.inference_mode():
        actual = _rmsnorm(x, weight, eps, out=out, round_before_scale=True)
        assert actual.data_ptr() == out.data_ptr()
        assert actual.shape == x.shape
        assert actual.dtype == x.dtype
        assert actual.device == x.device
        torch.testing.assert_close(actual.cpu(), _reference(original, weight_cpu, eps), rtol=0.016, atol=1e-4)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _rmsnorm(x, weight, eps, out=out, round_before_scale=True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = _rmsnorm(x, weight, eps, out=out, round_before_scale=True)
        changed = (original.flip(-1) * 0.75 + 0.125).bfloat16()
        x.copy_(changed)
        graph.replay()
        assert captured.data_ptr() == out.data_ptr()
        torch.testing.assert_close(out.cpu(), _reference(changed, weight_cpu, eps), rtol=0.016, atol=1e-4)
