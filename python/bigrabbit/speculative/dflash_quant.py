"""Optional quantized storage for the external drafter's dense projections."""

import torch
from torch import nn

from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8KernelUser
from bigrabbit.quant.dense import quant_fp8_per_row


class Fp8DraftLinear(nn.Module, Fp8KernelUser):
    """FP8 weights with FP32 row scales; the existing CUDA W8A16 path keeps activations BF16."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        weight, scale = quant_fp8_per_row(linear.weight.detach())
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", scale)
        self.bias = (None if linear.bias is None else
                     nn.Parameter(linear.bias.detach(), requires_grad=False))
        self._register()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._linear(x, self.weight, self.weight_scale, self.bias)


class Nvfp4DraftLinear(nn.Module):
    """Native NVFP4 weights with BF16 activations through the existing W4A16 path."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        from bigrabbit.kernel.triton.nvfp4_linear import nvfp4_transpose_resident
        from bigrabbit.models.nvfp4_banks import quantize_nvfp4

        self.in_features, self.out_features = linear.in_features, linear.out_features
        weight, scale, global_scale = quantize_nvfp4(linear.weight.detach())
        weight, scale = nvfp4_transpose_resident(weight, scale)
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("weight_global", global_scale)
        self.bias = (None if linear.bias is None else
                     nn.Parameter(linear.bias.detach(), requires_grad=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from bigrabbit.kernel.triton.nvfp4_linear import nvfp4_dense_linear_t

        return nvfp4_dense_linear_t(x, self.weight, self.weight_scale, self.weight_global, self.bias)


def quantize_dense(model: nn.Module, precision: str) -> None:
    """Only attention/MLP projections and context fusion; selector and convolution stay as loaded."""
    linear_type = Fp8DraftLinear if precision == "fp8" else Nvfp4DraftLinear
    for layer in model.layers:
        for component, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                setattr(component, name, linear_type(getattr(component, name)))
    model.fc = linear_type(model.fc)
