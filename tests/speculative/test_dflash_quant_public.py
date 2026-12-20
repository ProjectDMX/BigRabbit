"""Source-blind tests of the published DFlash dense quantization contract."""

import importlib

import pytest
import torch


def _linear(k, n, dtype, bias):
    generator = torch.Generator().manual_seed(7321 + k + n)
    layer = torch.nn.Linear(k, n, bias=bias, dtype=dtype)
    weight = torch.randn(n, k, generator=generator) * 0.04
    weight *= torch.logspace(-2, 1, n)[:, None]
    weight[0].zero_()
    weight[2, :16].zero_()
    weight[-1] *= 0.1
    weight[-1, 0] = 4
    with torch.no_grad():
        layer.weight.copy_(weight)
        if bias:
            layer.bias.copy_(torch.linspace(-0.3, 0.3, n))
    return layer


def _quantize(kind, layer):
    module = importlib.import_module("bigrabbit.speculative.dflash_quant")
    return getattr(module, {"fp8": "Fp8DraftLinear", "nvfp4": "Nvfp4DraftLinear"}[kind])(layer)


def _fp8_state(weight):
    weight = weight.float()
    scale = (weight.abs().amax(dim=1) / 448).clamp_min(1e-12)
    codes = (weight / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale": scale}


def _nvfp4_state(weight):
    n, k = weight.shape
    blocks = weight.float().reshape(n, k // 16, 16)
    global_scale = (weight.float().abs().amax(dim=1) / (6 * 448)).clamp_min(2**-14).half()
    scale = (blocks.abs().amax(dim=2) / (6 * global_scale.float()[:, None])).to(torch.float8_e4m3fn)
    normalized = blocks / (scale.float() * global_scale.float()[:, None]).clamp_min(1e-30)[:, :, None]
    thresholds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    codes = (normalized.abs()[..., None] > thresholds).sum(dim=-1)
    codes += (normalized < 0).long() * 8
    shifts = torch.arange(8, dtype=torch.int64) * 4
    packed = (codes.reshape(n, k // 8, 8) << shifts).sum(dim=-1).int()
    return {
        "weight": packed.t().contiguous(),
        "weight_scale": scale.t().contiguous(),
        "weight_global": global_scale,
    }


def _nvfp4_codes(packed):
    words = packed.t().long()
    shifts = torch.arange(8, dtype=torch.int64) * 4
    return ((words[:, :, None] >> shifts) & 15).reshape(words.shape[0], -1)


def _decoded(kind, state, rows):
    if kind == "fp8":
        return state["weight"].float(), state["weight_scale"].float()
    codes = _nvfp4_codes(state["weight"])
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    weight = magnitudes[codes & 7] * torch.where(codes < 8, 1, -1)
    weight *= state["weight_scale"].t().float().repeat_interleave(16, dim=1)
    global_scale = state["weight_global"].float()
    if rows > 64:
        return (weight * global_scale[:, None]).bfloat16().float(), torch.ones_like(global_scale)
    return weight, global_scale


def _assert_state(kind, layer, quantized):
    source = layer.weight.detach()
    expected = _fp8_state(source) if kind == "fp8" else _nvfp4_state(source.cpu())
    expected = {name: value.cpu() for name, value in expected.items()}
    if layer.bias is not None:
        expected["bias"] = layer.bias.detach().cpu()
    actual = quantized.state_dict()
    assert set(actual) == set(expected)
    assert quantized.in_features == layer.in_features
    assert quantized.out_features == layer.out_features
    assert (quantized.bias is None) == (layer.bias is None)
    assert set(dict(quantized.named_parameters())) == ({"bias"} if layer.bias is not None else set())
    for name, reference in expected.items():
        observed = actual[name].detach().cpu()
        assert observed.dtype == reference.dtype, name
        assert observed.shape == reference.shape, name
        assert observed.is_contiguous(), name
        torch.testing.assert_close(observed.view(torch.uint8), reference.view(torch.uint8), rtol=0, atol=0, msg=name)
    n, k = layer.weight.shape
    expected_bytes = n * k + 4 * n if kind == "fp8" else n * k // 2 + n * k // 16 + 2 * n
    if layer.bias is not None:
        assert isinstance(quantized.bias, torch.nn.Parameter)
        expected_bytes += n * layer.bias.element_size()
    actual_bytes = sum(tensor.numel() * tensor.element_size() for tensor in actual.values())
    assert actual_bytes == expected_bytes
    return expected


@pytest.mark.parametrize("kind", ["fp8", "nvfp4"])
@pytest.mark.parametrize("dtype,bias", [(torch.float32, True), (torch.bfloat16, False)])
def test_cpu_state_and_persistent_bytes(kind, dtype, bias):
    layer = _linear(256, 128, dtype, bias)
    _assert_state(kind, layer, _quantize(kind, layer))


def test_nvfp4_exact_ties_and_signed_nibble_order():
    layer = torch.nn.Linear(256, 128, bias=False, dtype=torch.float32)
    values = [0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5, -5, 6]
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, :16] = torch.tensor(values)
        layer.weight[0, 16] = 10.5
    quantized = _quantize("nvfp4", layer)
    _assert_state("nvfp4", layer, quantized)
    codes = _nvfp4_codes(quantized.weight.cpu())
    assert codes[0, :16].tolist() == [0, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7]
    assert quantized.weight_global[0].item() == 1 / 256
    assert quantized.weight_scale[0, 0].float().item() == 256


def _add_bias(result, bias):
    return result if bias is None else result + bias.bfloat16()


def _reference(x, weight, scale, bias):
    result = ((x.float() @ weight.t()) * scale[None, :]).bfloat16()
    return _add_bias(result, bias)


def _bf16_linear_reference(x, weight, bias):
    result = torch.nn.functional.linear(x.cuda(), weight.bfloat16().cuda()).cpu()
    return _add_bias(result, bias)


def _relative_rmse(actual, expected):
    return ((actual.float() - expected.float()).square().mean().sqrt()
            / expected.float().square().mean().sqrt().clamp_min(1e-12)).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the public forward interface")
@pytest.mark.parametrize("kind", ["fp8", "nvfp4"])
@pytest.mark.parametrize("shape,n,bias", [
    ((1, 256), 128, False),
    ((2, 4, 256), 128, True),
    ((2, 4, 4, 2560), 1024, False),
    ((2, 32, 2560), 1024, True),
    ((5, 13, 2560), 1024, True),
])
def test_cuda_forward_against_quantized_reference(kind, shape, n, bias, record_property):
    layer = _linear(shape[-1], n, torch.bfloat16, bias)
    quantized = _quantize(kind, layer.cuda())
    state = _assert_state(kind, layer, quantized)
    generator = torch.Generator().manual_seed(1907 + shape[-1])
    x = torch.randn(shape, generator=generator).bfloat16()
    flat = x.reshape(-1, shape[-1])
    flat *= torch.linspace(0.25, 2, flat.shape[0]).bfloat16()[:, None]
    if flat.shape[0] > 1:
        flat[0].zero_()
    weight, scale = _decoded(kind, state, flat.shape[0])
    device_x = x.cuda()
    with torch.inference_mode():
        observations = [("", x, quantized(device_x).cpu())]
        if flat.shape[0] >= 32:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    quantized(device_x)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = quantized(device_x)
            changed = (x.flip(-1) * 0.75 + 0.125).bfloat16()
            device_x.copy_(changed)
            graph.replay()
            observations.append(("graph_", changed, captured.cpu()))
    for mode, inputs, actual in observations:
        flat = inputs.reshape(-1, shape[-1])
        assert actual.shape == (*shape[:-1], n)
        assert actual.dtype == torch.bfloat16
        assert torch.isfinite(actual).all()
        actual = actual.reshape(flat.shape[0], n)
        bias = state.get("bias")
        expected_pre_bias = _reference(flat, weight, scale, None)
        expected = _add_bias(expected_pre_bias, bias)
        original_weight = layer.weight.detach().cpu().float()
        original = _reference(flat, original_weight, torch.ones(n), state.get("bias"))
        if kind == "nvfp4" and flat.shape[0] > 64:
            record_property(mode + "cpu_fp32_kernel_relative_rmse", _relative_rmse(actual, expected))
            record_property(mode + "cpu_fp32_quantization_relative_rmse", _relative_rmse(expected, original))
            expected_pre_bias = _bf16_linear_reference(flat, weight, None)
            expected = _add_bias(expected_pre_bias, bias)
            original = _bf16_linear_reference(flat, original_weight, state.get("bias"))
        kernel_error = _relative_rmse(actual, expected)
        quantization_error = _relative_rmse(expected, original)
        record_property(mode + "kernel_relative_rmse", kernel_error)
        record_property(mode + "quantization_relative_rmse", quantization_error)
        # The additive allowance scales with each input/output pair, including near-cancellation outputs.
        signal = flat.float().square().mean(dim=1).sqrt()[:, None]
        signal = signal * (weight * scale[:, None]).square().sum(dim=1).sqrt()[None, :]
        tolerance = 0.016 * expected.float().abs() + 0.003 * signal
        error = (actual.float() - expected.float()).abs()
        failures = error > tolerance
        record_property(mode + "original_final_tolerance_failures", failures.sum().item())
        if bias is not None:
            # Bias cancellation must not shrink the budget for the preceding BF16 rounding.
            pre_bias = expected_pre_bias.float()
            tolerance = 0.016 * pre_bias.abs() + 0.003 * signal
            lower = (pre_bias - tolerance + bias.bfloat16().float()).bfloat16().float()
            upper = (pre_bias + tolerance + bias.bfloat16().float()).bfloat16().float()
            failures = (actual.float() < lower) | (actual.float() > upper)
        assert not failures.any(), (
            f"{mode}{failures.sum().item()} outputs exceed BF16 tolerance; "
            f"kernel_relative_rmse={kernel_error:.6g}, quantization_relative_rmse={quantization_error:.6g}, "
            f"max_absolute_kernel_error={error.max().item():.6g}"
        )
