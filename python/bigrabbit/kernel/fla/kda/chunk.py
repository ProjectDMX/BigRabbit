# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# MIT license, see ../LICENSE. From flash-linear-attention@329b534 fla/ops/kda/chunk.py
# and chunk_fwd.py: inference forward only.

# related files are modified and supported by the Moonshot AI Team

import torch

from bigrabbit.kernel.fla.checkpoints import RecurrentCheckpoints
from bigrabbit.kernel.fla.cumsum import chunk_local_cumsum
from bigrabbit.kernel.fla.index import prepare_chunk_indices
from bigrabbit.kernel.fla.kda.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from bigrabbit.kernel.fla.kda.chunk_intra import chunk_kda_fwd_intra
from bigrabbit.kernel.fla.kda.chunk_o import chunk_gla_fwd_o_gk
from bigrabbit.kernel.fla.kda.gate import kda_gate_chunk_cumsum
from bigrabbit.kernel.fla.kda.op import RCP_LN2
from bigrabbit.kernel.fla.l2norm import l2norm_fwd
from bigrabbit.kernel.fla.utils import input_guard

# Fixed rather than a chunk_kda argument: the state pool captures h at this granularity.
CHUNK_SIZE = 64


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    checkpoints: RecurrentCheckpoints | None = None,
):
    # Apply gate activation
    if use_gate_in_kernel:
        g = kda_gate_chunk_cumsum(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=RCP_LN2,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
    else:
        g = chunk_local_cumsum(
            g=g,
            scale=RCP_LN2,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    w, u, _, kg, Aqk, _ = chunk_kda_fwd_intra(
        q=q,
        k=k,
        v=v,
        gk=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
    )

    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        checkpoints=checkpoints,
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
    )

    o = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=g,
        A=Aqk,
        h=h,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
    )
    return o, final_state, h


@torch.compiler.disable
@input_guard
def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    checkpoints: RecurrentCheckpoints | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            values of shape ``[B, T, HV, V]``.
            GVA (Grouped Value Attention) is applied if ``HV > H``, where ``HV`` must be divisible by ``H``.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape ``[B, T, HV, K]``.
            When ``use_gate_in_kernel=False`` (default), ``g`` should be the pre-computed decay value.
            When ``use_gate_in_kernel=True``, ``g`` is the raw input before gate activation.
        beta (torch.Tensor):
            betas of shape ``[B, T, HV]``, already in post-sigmoid space.
        scale (float, Optional):
            Scale factor for the KDA attention scores.
            If not provided, it will default to ``1 / sqrt(K)``. Default: ``None``.
        initial_state (torch.Tensor, Optional):
            Float32 initial state of shape ``[N, HV, K, V]`` (``[N, HV, V, K]`` with ``state_v_first``)
            for ``N`` input sequences. For equal-length input sequences, ``N`` equals the batch size ``B``.
            Default: ``None``.
        output_final_state (bool, Optional):
            Whether to output the float32 final state of shape ``[N, HV, K, V]`` (``[N, HV, V, K]`` with
            ``state_v_first``). Default: ``False``.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply L2norm to the q,k tensor internally. Default: ``False``.
        use_gate_in_kernel (bool, Optional):
            Whether to compute the log-space KDA decay internally from the raw ``g``:
            ``-exp(A_log) * softplus(g + dt_bias)``, or ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
            when ``lower_bound`` is set. ``A_log`` has shape ``[HV]`` and the optional ``dt_bias`` ``[HV * K]``.
            When ``lower_bound`` is set, ``A_log`` may be ``None``, in which case the gate is
            ``lower_bound * sigmoid(g + dt_bias)``. Default: ``False``.
        safe_gate (bool, Optional):
            Whether to enable M=16 TensorCore acceleration for bounded gates.
            With ``use_gate_in_kernel=True``, requires ``lower_bound`` in ``[-5, 0)``.
            Otherwise, the caller must provide pre-computed bounded gates.
            Default: ``False``.
        lower_bound (float, Optional):
            Lower bound for the forget gate (in log space), see ``use_gate_in_kernel``. Default: ``None``.
        return_intermediate_states (bool, Optional):
            If ``True``, also returns the intermediate states ``h``. Default: ``False``.
        state_v_first (bool, Optional):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` used for variable-length inputs,
            consistent with the FlashAttention API; every sequence needs at least one token. Default: `None`.

    Returns:
        A tuple ``(o, final_state)``, or ``(o, final_state, h)`` with ``return_intermediate_states``:
            o (torch.Tensor):
                Outputs of shape ``[B, T, HV, V]``.
            final_state (torch.Tensor):
                Final state if ``output_final_state=True`` else ``None``.
            h (torch.Tensor):
                Intermediate states of shape ``[B, NT, HV, K, V]`` (``[B, NT, HV, V, K]`` with
                ``state_v_first``) in the dtype of ``k``: the state before each chunk of ``CHUNK_SIZE`` tokens.
                - For equal-length sequences: ``NT = ceil(T / CHUNK_SIZE)``
                - For variable-length sequences (cu_seqlens): B is always 1 (flattened),
                  NT is the total number of chunks across all sequences.
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, "initial_state must be in float32."

    if not use_gate_in_kernel:
        A_log, dt_bias = None, None
    elif A_log is None and lower_bound is None:
        raise ValueError("`A_log` must be provided when `use_gate_in_kernel=True` and `lower_bound` is not set.")

    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    B, T, H, K, HV = *q.shape, v.shape[2]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert K <= 256, f"Currently we only support key headdim <=256 for KDA, got {K}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), "
        f"but got HV % H = {HV % H}"
    )
    assert g.shape == (B, T, HV, K), f"g must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(g.shape)}"
    assert beta.shape == (B, T, HV), f"beta must have shape [B, T, HV]={[B, T, HV]}, got {list(beta.shape)}"

    if scale is None:
        scale = K ** -0.5
    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q)
        k = l2norm_fwd(k)
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE) if cu_seqlens is not None else None
    o, final_state, h = chunk_kda_fwd(
        checkpoints=checkpoints,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=CHUNK_SIZE,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    if return_intermediate_states:
        return o.type_as(q), final_state, h
    return o.type_as(q), final_state
