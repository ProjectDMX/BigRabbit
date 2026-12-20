"""Kimi Delta Attention (KDA), GLM-5.3's linear attention, on TP-local heads. The conv, the
linear-state slots and the verify/decode/prefill dispatch are GatedDeltaNet's
(``DeltaRuleLayer``); the chunked prefill is FLA's ``chunk_kda``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from bigrabbit.distributed import get_tp_info
from bigrabbit.utils import div_even

from .base import BaseOP
from .gated_delta import DeltaRuleLayer, _DepthwiseConv1d, _GatedRMSNorm
from .linear import LinearColParallelMerged, LinearOProj, LinearReplicated, MergedGemv


class KimiDeltaAttention(DeltaRuleLayer):
    """KDA: q|k|v through a depthwise causal conv with fp32 weights and SiLU; a forget gate
    ``lower_bound * sigmoid(exp(A_log) * (f_b(f_a x) + dt_bias))`` per key channel;
    ``beta = sigmoid(b_proj x)``; the delta rule with in-kernel q/k L2 norm; then
    ``o_proj(RMSNorm(o) * sigmoid(g_b(g_a x)))``.

    A rank holds ``num_heads / tp`` heads: q/k/v/b, f_b/g_b, the conv channels, A_log and
    dt_bias by head; f_a/g_a and o_norm whole; o_proj sums the ranks' outputs. Parameters load
    from the checkpoint names under the layer prefix (``q_proj`` ... ``o_proj``)."""

    is_kda = True
    # A GGUF model swaps the six input projections for one packed module (glm5_next.gguf).
    in_proj: BaseOP | None = None

    def __init__(self, hidden_size, num_heads, head_dim, conv_kernel_size, lower_bound,
                 rms_norm_eps, layer_id):
        heads = div_even(num_heads, get_tp_info().size)
        super().__init__(layer_id, heads, heads, head_dim, head_dim)
        self.lower_bound = lower_bound
        width = num_heads * head_dim
        self.q_proj = LinearColParallelMerged(hidden_size, [width], has_bias=False)
        self.k_proj = LinearColParallelMerged(hidden_size, [width], has_bias=False)
        self.v_proj = LinearColParallelMerged(hidden_size, [width], has_bias=False)
        self.b_proj = LinearColParallelMerged(hidden_size, [num_heads], has_bias=False)
        self.f_a_proj = LinearReplicated(hidden_size, head_dim, has_bias=False)
        self.g_a_proj = LinearReplicated(hidden_size, head_dim, has_bias=False)
        # Every projection of x in one GEMM, q|k|v first: that slice is the conv input.
        self._proj = MergedGemv(self.q_proj, self.k_proj, self.v_proj, self.b_proj,
                                self.f_a_proj, self.g_a_proj)
        self._proj_split = [self.conv_dim, heads, head_dim, head_dim]
        self.f_b_proj = LinearColParallelMerged(head_dim, [width], has_bias=False)
        self.g_b_proj = LinearColParallelMerged(head_dim, [width], has_bias=False)
        self.q_conv1d = _DepthwiseConv1d(self.key_dim, conv_kernel_size, torch.float32)
        self.k_conv1d = _DepthwiseConv1d(self.key_dim, conv_kernel_size, torch.float32)
        self.v_conv1d = _DepthwiseConv1d(self.value_dim, conv_kernel_size, torch.float32)
        self.A_log = torch.empty(heads, dtype=torch.float32)
        self.dt_bias = torch.empty(self.key_dim, dtype=torch.float32)
        self.o_norm = _GatedRMSNorm(head_dim, rms_norm_eps, "sigmoid")
        self.o_proj = LinearOProj(width, hidden_size, has_bias=False)

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        if self.in_proj is None:
            self._proj.merge()
        self._conv = torch.cat(
            [conv.weight for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)]).squeeze(1)

    def _conv_weight(self) -> torch.Tensor:
        return self._conv

    def _chunk(self, q, k, v, a, b, state, fla, checkpoints):
        """``chunk_kda`` from each request's slot state; its final state goes back to the slot."""
        from bigrabbit.kernel.fla import chunk_kda

        size = q.shape[1]
        o, final = chunk_kda(
            q, k, v, a.reshape(1, size, self.num_v_heads, self.head_k_dim),
            b.float().sigmoid().reshape(1, size, self.num_v_heads),
            scale=self.head_k_dim ** -0.5, initial_state=state[fla.cache_indices],
            output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            lower_bound=self.lower_bound, checkpoints=checkpoints, state_v_first=True,
            cu_seqlens=fla.cu_seqlens, A_log=self.A_log, dt_bias=self.dt_bias,
        )
        state[fla.cache_indices] = final
        return o[0]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        total = hidden_states.shape[0]
        # The merged weight may end in padding rows.
        proj = (F.linear(hidden_states, self._proj.weight)[:, :sum(self._proj_split)]
                if self.in_proj is None else self.in_proj.forward(hidden_states))
        conv_in, b, f_a, g_a = proj.split(self._proj_split, dim=-1)
        core_out = self._core(conv_in, self.f_b_proj.forward(f_a), b, hidden_states.dtype)
        gate = self.g_b_proj.forward(g_a).reshape(-1, self.head_v_dim)
        out = self.o_norm.forward(core_out.reshape(-1, self.head_v_dim), gate)
        return self.o_proj.forward(out.reshape(total, -1))


__all__ = ["KimiDeltaAttention"]
