"""SwiGLU MLP of GLM-5.3's leading dense layers (NVFP4) and of its shared experts (BF16)."""

from __future__ import annotations

import torch
from bigrabbit.layers import BaseOP, silu_and_mul
from bigrabbit.layers.base import _concat_prefix
from bigrabbit.utils import nvtx_annotate


class Glm5NextMLP(BaseOP):
    """``down(silu(min(gate, limit)) * clamp(up, -limit, limit))``. A rank holds its share of the
    intermediate channels: ``gate_up_proj`` its gate rows then its up rows, ``down_proj`` the
    matching input columns, summing the ranks' outputs. gate and up are one GEMM here but two
    tensors in the checkpoint, and the state dict names them as the checkpoint does."""

    _PARTS = ("gate_proj", "up_proj")

    def __init__(self, gate_up_proj: BaseOP, down_proj: BaseOP, limit: float) -> None:
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.limit = limit

    def state_dict(self, *, prefix: str = "", result=None):
        result = self.down_proj.state_dict(prefix=_concat_prefix(prefix, "down_proj"), result=result)
        for kind, merged in self.gate_up_proj.state_dict().items():
            for part, rows in zip(self._PARTS, merged.chunk(2)):
                result[_concat_prefix(prefix, f"{part}.{kind}")] = rows
        return result

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        for kind in self.gate_up_proj.state_dict():
            state_dict[_concat_prefix(prefix, f"gate_up_proj.{kind}")] = torch.cat(
                [state_dict.pop(_concat_prefix(prefix, f"{part}.{kind}")) for part in self._PARTS]
            )
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x), limit=self.limit))


__all__ = ["Glm5NextMLP"]
