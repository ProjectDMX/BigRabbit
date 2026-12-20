from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from bigrabbit.distributed import DistributedCommunicator, get_tp_info
from bigrabbit.utils import div_even

from .base import BaseOP


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LinearReplicated(_LinearTPImpl):
    """
    Linear layer where weights are replicated (not sharded) across all TP ranks.
    Each GPU holds the full weight matrix.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
        )


class MergedGemv:
    """Replicated linears that share an input, run as one GEMV.

    ``merge`` (once the parts are loaded) stacks their weights into one buffer padded to a
    multiple of 16 rows, where cuBLAS keeps its fast kernels, and re-points each part's weight
    at a view of it: nothing is held twice and the parts keep serving ``state_dict``.
    ``forward`` returns one output per part.
    """

    def __init__(self, *parts: _LinearTPImpl):
        assert all(part.bias is None for part in parts)
        self.parts = parts
        self.weight: torch.Tensor | None = None

    def merge(self) -> None:
        weights = [part.weight for part in self.parts]
        rows = sum(w.shape[0] for w in weights)
        self.weight = weights[0].new_zeros((-(-rows // 16) * 16, weights[0].shape[1]))
        start = 0
        for part, w in zip(self.parts, weights):
            self.weight[start:start + w.shape[0]] = w
            part.weight = self.weight[start:start + w.shape[0]]
            start += w.shape[0]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = F.linear(x, self.weight)
        outputs, start = [], 0
        for part in self.parts:
            outputs.append(out[:, start:start + part.weight.shape[0]])
            start += part.weight.shape[0]
        return outputs


class LinearColParallelMerged(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # check that all output sizes are divisible by tp_size
        tp_info = get_tp_info()
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


class LinearQKVMerged(_LinearTPImpl):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        local_num_qo = div_even(num_qo_heads, tp_info.size)
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


class LinearOProj(_LinearTPImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


class LinearRowParallel(_LinearTPImpl):
    """``reduce=False`` leaves this rank's partial sum for the caller to reduce with others."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
        reduce: bool = True,
    ):
        tp_info = get_tp_info()
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        self._reduce = reduce
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1 and self._reduce:
            y = self._comm.all_reduce(y)
        return y
