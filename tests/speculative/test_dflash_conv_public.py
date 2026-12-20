"""Source-blind checks of grouped dynamic causal convolution's public arithmetic."""

import importlib
import itertools

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA convolution interface")


def _conv(*args):
    module = importlib.import_module("bigrabbit.kernel.triton.dflash_conv")
    return module.grouped_dynamic_causal_conv(*args)


def _reference(hidden, dynamic, base, starts):
    rows, channels = hidden.shape
    starts = torch.zeros(rows, dtype=torch.int64) if starts is None else starts.long()
    result = torch.zeros_like(hidden)
    for offset in range(base.shape[0]):
        source_rows = torch.arange(rows) - offset
        valid = source_rows >= starts
        source = torch.zeros_like(hidden)
        source[valid] = hidden[source_rows[valid]]
        product = (base[offset].float() * source.float()).bfloat16()
        accumulated = (result.float() + product.float()).bfloat16()
        coefficients = dynamic[:, offset].repeat_interleave(channels // dynamic.shape[-1], dim=1)
        # BF16 factors are exact in FP64; the float cast models the specified FP32 fused operation.
        result = (accumulated.double() + coefficients.double() * source.double()).float().bfloat16()
    return result


def _request_starts(rows, reverse=False):
    starts = []
    lengths = range(8, 0, -1) if reverse else range(1, 9)
    for length in itertools.cycle(lengths):
        start = len(starts)
        if start + length > rows:
            return starts + list(range(start, rows))
        starts.extend([start] * length)


def _assert_output(output, hidden, expected):
    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert output.device == hidden.device
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def test_stable_group_and_request_boundaries():
    hidden = torch.tensor([
        [0.73046875, 1.09375, 1.4609375, 0.365234375], [1, 2, 3, 4],
        [-0.5, 0.75, -1.25, 1.5], [2, -3, 0.625, -0.875], [0.25, -0.375, 0.5, -0.625],
    ], dtype=torch.bfloat16).cuda()
    base = torch.tensor([[1.6953125, -1.7734375, 1.4921875, -1.1953125],
                         [0.75, -0.625, 1.5, -1.25]], dtype=torch.bfloat16).cuda()
    dynamic = torch.tensor([[[0.375, -0.25], [-0.5, 0.75]]] * 5, dtype=torch.bfloat16).cuda()
    starts = torch.tensor([0, 0, 2, 2, 4], dtype=torch.int32, device="cuda")
    expected = torch.tensor([
        [1.515625, -1.53125, 1.8203125, -0.52734375], [2.25, -4.03125, 7, -5.96875],
        [-1.03125, -1.046875, -1.5546875, -2.171875], [4, 3.34375, -2.03125, 0.515625],
        [0.515625, 0.5234375, 0.62109375, 0.90234375],
    ], dtype=torch.bfloat16)
    with torch.inference_mode():
        _assert_output(_conv(hidden, dynamic, base, starts), hidden, expected)


@pytest.mark.parametrize("rows,channels,kernel,groups,start_dtype", [
    (1, 2560, 2, 160, None),
    (5, 2560, 2, 160, None),
    (40, 2560, 2, 160, torch.int32),
    (80, 2560, 2, 160, torch.int64),
    (160, 2560, 2, 160, torch.int32),
    (5, 64, 1, 8, torch.int32),
    (5, 64, 3, 8, torch.int64),
])
def test_strided_dynamic_ragged_requests_and_graph(rows, channels, kernel, groups, start_dtype):
    generator = torch.Generator().manual_seed(8459 + rows + kernel)
    hidden_cpu = (torch.randn(rows, channels, generator=generator) * 0.5).bfloat16()
    base_cpu = (torch.randn(kernel, channels, generator=generator) * 0.2).bfloat16()
    storage = (torch.randn(2 * rows, kernel, groups, generator=generator) * 0.25).bfloat16().cuda()
    hidden, base, dynamic = hidden_cpu.cuda(), base_cpu.cuda(), storage[::2]
    assert dynamic.stride() == (2 * kernel * groups, groups, 1)
    starts_cpu = None if start_dtype is None else torch.tensor(_request_starts(rows), dtype=start_dtype)
    starts = None if starts_cpu is None else starts_cpu.cuda()
    expected = _reference(hidden_cpu, dynamic.cpu(), base_cpu, starts_cpu)
    with torch.inference_mode():
        _assert_output(_conv(hidden, dynamic, base, starts), hidden, expected)
        if rows == 40:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _conv(hidden, dynamic, base, starts)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = _conv(hidden, dynamic, base, starts)
            changed_hidden = (hidden_cpu.flip(-1) * 0.75 + 0.125).bfloat16()
            changed_dynamic = (dynamic.cpu().flip(-1) * -0.5 + 0.25).bfloat16()
            changed_starts = torch.tensor(_request_starts(rows, reverse=True), dtype=start_dtype)
            hidden.copy_(changed_hidden)
            dynamic.copy_(changed_dynamic)
            starts.copy_(changed_starts)
            graph.replay()
            expected = _reference(changed_hidden, changed_dynamic, base_cpu, changed_starts)
            _assert_output(output, hidden, expected)
