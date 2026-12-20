"""GLM-5.3-Flash native MTP draft layer (checkpoint layer ``num_layers``: one MLA + MoE layer, BF16).

Row ``t`` pairs the target's head input ``h[t]`` (``norm`` of the mean of its final streams,
``[hidden]``) with the embedding of token ``t+1`` at logical position ``t``, and predicts token
``t+2``. The layer has a plain residual, no mHC::

    z  = eh_proj(cat(enorm(embed(token[t+1])), hnorm(h[t])))
    z  = z + attn(input_layernorm(z))                        # GLM MLA with its indexer
    h' = shared_head.norm(z + moe(post_attention_layernorm(z)))

``h'`` feeds the target's head and replaces ``h`` for the next draft step. The embedding and
head are the target's (one copy of each). The attention history belongs to the caller's
``attend``/``write``, which store the latent as both K and V. References: SGLang 4eb606b
``models/glm5_next_nextn.py`` over ``models/deepseek_nextn.py``, Project Maya a4e1ff0
``src/core/glm_mtp.cu``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable

import torch
from bigrabbit.layers import BaseOP, LinearReplicated, RMSNorm
from bigrabbit.utils import torch_dtype

from .attention import GlmMlaAttention
from .config import MTP_TAIL_STATE
from .moe import Glm5NextMoE

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig


class Glm5NextMTPLayer(BaseOP):
    """The draft layer's block: GLM MLA, then the GLM MoE with its routed experts resident."""

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        args = config.glm5_args
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = RMSNorm(hidden, eps)
        self.self_attn = GlmMlaAttention(
            hidden, args.num_heads, args.q_lora_rank, args.kv_lora_rank, args.qk_head_dim,
            args.v_head_dim, args.index_n_heads, args.index_head_dim, args.index_kpool, eps,
            layer_id,
        )
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        # BF16 routed experts on the GPU (TP-sharded), whatever the target's MoE backend.
        self.mlp = Glm5NextMoE(
            dataclasses.replace(config, moe_backend="fused", expert_quant="none", shared_expert_quant="none"),
            layer_id,
        )

    def forward(self, z: torch.Tensor, attend: Callable[..., torch.Tensor]) -> torch.Tensor:
        z = z + self.self_attn.attend(self.input_layernorm.forward(z), attend)
        return z + self.mlp.forward(self.post_attention_layernorm.forward(z))


class _SharedHead(BaseOP):
    """``shared_head``: its norm only; the head itself is the target's."""

    def __init__(self, hidden: int, eps: float) -> None:
        self.norm = RMSNorm(hidden, eps)


class Glm5NextMTP(BaseOP):
    """The draft layer. Its history is the attention layer ``layer_id``; the target's head
    input of each request's last consumed token waits in slot state ``tail_state``, whose
    width is the feature width."""

    tail_state = MTP_TAIL_STATE

    def __init__(self, config: ModelConfig) -> None:
        args = config.glm5_args
        if config.mtp_layers != 1:
            raise ValueError(f"native MTP drafting needs one MTP layer; the checkpoint has {config.mtp_layers}")
        if not args.index_share_for_mtp_iteration:
            raise ValueError("GLM-5.3 MTP drafting reuses a round's first index selection, but the "
                             "checkpoint sets index_share_for_mtp_iteration false")
        hidden, eps = config.hidden_size, config.rms_norm_eps
        # Draft-head rows: the whole vocabulary.
        self.draft_vocab = config.vocab_size
        # logical layer id past the target's layers: the attention history's key
        self.layer_id = config.num_layers
        self.eh_proj = LinearReplicated(2 * hidden, hidden, has_bias=False)
        self.enorm = RMSNorm(hidden, eps)
        self.hnorm = RMSNorm(hidden, eps)
        self.layer = Glm5NextMTPLayer(config, self.layer_id)
        self.shared_head = _SharedHead(hidden, eps)

    def forward(self, features: torch.Tensor, embeddings: torch.Tensor, positions: torch.Tensor,
                attend: Callable[..., torch.Tensor], first: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """One draft step over ``T`` rows: ``features [T, hidden]`` (the target's head inputs,
        or the previous step's output), ``embeddings [T, hidden]`` of each row's next token;
        ``positions`` go unused (no RoPE; ``attend`` addresses the history), and every step
        computes its latent and index rows whether or not it is the round's ``first`` (the one
        that stores them). Returns the head input, which is also the next step's features."""
        z = self.layer.forward(self._fuse(features, embeddings),
                               lambda q, latent, index: attend(q, latent, latent, index))
        h = self.shared_head.norm.forward(z)
        return h, h

    def write_history(self, features: torch.Tensor, embeddings: torch.Tensor,
                      positions: torch.Tensor, write: Callable[..., None]) -> None:
        """The attention history of rows built from the target's real features: only the
        input fusion, the attention norm and the latent and index rows run."""
        x = self.layer.input_layernorm.forward(self._fuse(features, embeddings))
        self.layer.self_attn.write_history(x, lambda latent, index: write(latent, latent, index))

    def _fuse(self, features: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.enorm.forward(embeddings), self.hnorm.forward(features)], dim=-1)
        return self.eh_proj.forward(x)


# Checkpoint names (``iter_mtp_weights``, ``mtp.`` dropped) of what sits outside the block,
# and the stacked experts' names on the resident MoE layer.
_OUTSIDE_BLOCK = ("eh_proj.", "enorm.", "hnorm.", "shared_head.")
_EXPERTS = {"mlp.experts.gate_up": "mlp.experts.gate_up_proj",
            "mlp.experts.down": "mlp.experts.down_proj"}


def load_mtp(model_path: str, config: ModelConfig, device: torch.device,
             experts_format: str) -> Glm5NextMTP:
    """The draft layer with this rank's part of its checkpoint weights, resident on ``device``."""
    from .weight import iter_mtp_weights

    if experts_format not in ("source", "bf16"):
        raise ValueError(f"GLM-5.3's MTP layer serves its BF16 routed experts as stored; "
                         f"--mtp-experts {experts_format} is not supported")
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        mtp = Glm5NextMTP(config)
    weights = {}
    for name, tensor in iter_mtp_weights(model_path, device):
        name = name.removeprefix("mtp.")
        name = _EXPERTS.get(name, name)
        weights[name if name.startswith(_OUTSIDE_BLOCK) else f"layer.{name}"] = tensor
    mtp.load_state_dict(weights)
    return mtp


__all__ = ["Glm5NextMTP", "Glm5NextMTPLayer", "load_mtp"]
