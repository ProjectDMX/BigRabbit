from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Tuple

from bigrabbit.attention.glm_mla import MTP_OPEN_GROUP_STATE, glm_mla_group
from bigrabbit.models.config import (
    LinearKimiDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
    SlotStateSpec,
    detect_expert_quant,
)

# The head input of a request's last consumed token, which the MTP layer pairs with the next one.
MTP_TAIL_STATE = "glm_mtp_tail"


@dataclass(frozen=True)
class Glm5NextArgs:
    """GLM-5.3 geometry beyond the generic ModelConfig fields (ModelConfig.glm5_args)."""

    # Each decoder layer runs Kimi delta attention (KDA) or MLA with the DSA indexer.
    kda_layer_ids: Tuple[int, ...]
    mla_layer_ids: Tuple[int, ...]
    kda_num_heads: int
    kda_head_dim: int
    kda_conv_kernel_dim: int
    kda_gate_lower_bound: float
    # MLA without RoPE: the cached latent is kv_lora_rank wide.
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    v_head_dim: int
    # The indexer scores groups of index_kpool keys and keeps index_topk positions.
    index_topk: int
    index_kpool: int
    index_n_heads: int
    index_head_dim: int
    # mHC: hc_mult residual streams mixed by Sinkhorn-normalized matrices.
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    # MTP drafting reuses the first index selection of a draft round.
    index_share_for_mtp_iteration: bool
    # The llama.cpp GGUF the model loads from (glm5_next.gguf); None for a HF checkpoint.
    gguf_path: str | None = None


def _shared_expert_quant(hf_config: Any, expert_quant: str, first_k: int) -> str:
    """Detect whether MoE shared_experts are NVFP4-quantized in this checkpoint."""
    if expert_quant != "nvfp4":
        return "none"
    qcfg = getattr(hf_config, "quantization_config", None)
    if not isinstance(qcfg, dict):
        return "none"
    excludes = qcfg.get("exclude_modules") or qcfg.get("ignore") or ()
    probes = (
        f"model.language_model.layers.{first_k}.mlp.shared_experts.gate_proj",
        f"model.language_model.layers.{first_k}.mlp.shared_experts",
        f"model.layers.{first_k}.mlp.shared_experts.gate_proj",
        f"model.layers.{first_k}.mlp.shared_experts",
    )
    if any(fnmatchcase(probe, pat) for pat in excludes for probe in probes):
        return "none"
    return "nvfp4"


def parse_config(hf_config: Any) -> ModelConfig:
    """The top-level ``Glm5NextConfig``: text geometry from ``text_config``, quantization and
    architectures from the wrapper. Global sizes: the frontend parses this without TP info."""
    text = hf_config.text_config
    # Via to_dict(): under the raw config.json fallback (RawConfigShim) it is not a dict.
    linear = text.to_dict()["linear_attn_config"]
    # Only the KDA spelling is matched: MLA layers are "deepseek_sparse_attention" in the
    # checkpoint (and transformers 5.16) but "indexed_attention" under the pinned transformers.
    kda_ids = tuple(i for i, t in enumerate(text.layer_types) if t == "linear_attention")
    mla_ids = tuple(i for i, t in enumerate(text.layer_types) if t != "linear_attention")
    if kda_ids != tuple(linear["kda_layers"]) or mla_ids != tuple(linear["full_attn_layers"]):
        raise ValueError(
            f"GLM-5.3 layer_types put KDA on {kda_ids} and MLA on {mla_ids}, but "
            f"linear_attn_config says {linear['kda_layers']} and {linear['full_attn_layers']}"
        )
    args = Glm5NextArgs(
        kda_layer_ids=kda_ids,
        mla_layer_ids=mla_ids,
        kda_num_heads=int(linear["num_heads"]),
        kda_head_dim=int(linear["head_dim"]),
        kda_conv_kernel_dim=int(linear["short_conv_kernel_size"]),
        kda_gate_lower_bound=float(linear["gate_lower_bound"]),
        num_heads=int(text.num_attention_heads),
        q_lora_rank=int(text.q_lora_rank),
        kv_lora_rank=int(text.kv_lora_rank),
        qk_head_dim=int(text.qk_head_dim),
        v_head_dim=int(text.v_head_dim),
        index_topk=int(text.index_topk),
        # Read explicitly: transformers defaults index_kpool to 16, the checkpoint says 4.
        index_kpool=int(text.index_kpool),
        index_n_heads=int(text.index_n_heads),
        index_head_dim=int(text.index_head_dim),
        hc_mult=int(text.hc_mult),
        hc_sinkhorn_iters=int(text.hc_sinkhorn_iters),
        hc_eps=float(text.hc_eps),
        index_share_for_mtp_iteration=bool(text.index_share_for_mtp_iteration),
    )
    # No RoPE anywhere; the engine still takes the context ceiling from max_position.
    rotary = RotaryConfig(
        head_dim=text.qk_head_dim,
        rotary_dim=0,
        max_position=text.max_position_embeddings,
        base=0.0,
        scaling=None,
    )
    mla_group, open_group = glm_mla_group(
        mla_ids, args.kv_lora_rank, args.index_head_dim, args.index_kpool, args.index_topk, rotary
    )
    # The MTP drafter's own states, dropped while it does not run: the open group of its history
    # layer (ids past the target's) and the head input it drafts from.
    mtp_ids = tuple(range(text.num_hidden_layers,
                          text.num_hidden_layers + text.num_nextn_predict_layers))
    mtp_states = (
        SlotStateSpec(name=MTP_OPEN_GROUP_STATE, shape=open_group.shape, layer_ids=mtp_ids,
                      draft=True),
        SlotStateSpec(name=MTP_TAIL_STATE, shape=(text.hidden_size,), draft=True),
    )
    kda_group = LinearKimiDeltaGroupConfig(
        name="linear",
        layer_ids=kda_ids,
        num_heads=args.kda_num_heads,
        head_dim=args.kda_head_dim,
        conv_kernel_dim=args.kda_conv_kernel_dim,
    )
    return ModelConfig(
        num_layers=text.num_hidden_layers,
        num_qo_heads=text.num_attention_heads,
        num_kv_heads=1,  # one shared MLA latent
        head_dim=text.kv_lora_rank,
        hidden_size=text.hidden_size,
        vocab_size=text.vocab_size,
        intermediate_size=text.intermediate_size,
        hidden_act=text.hidden_act,
        rms_norm_eps=text.rms_norm_eps,
        tie_word_embeddings=bool(text.tie_word_embeddings),
        rotary_config=rotary,
        attention_groups=(kda_group, mla_group),
        slot_states=(open_group, *mtp_states),
        # MLA scores scale by the q/k head dim, not by the 512-wide latent the pool stores.
        attn_sm_scale=args.qk_head_dim**-0.5,
        # The leading dense MLPs run NVFP4 W4A16; shared experts follow quantization_config
        # (NVFP4 in RadixArk/GLM-5.3-Flash-NVFP4, BF16 when excluded).
        dense_quant="nvfp4",
        shared_expert_quant=_shared_expert_quant(
            hf_config, detect_expert_quant(hf_config), text.first_k_dense_replace
        ),
        num_experts=text.n_routed_experts,
        num_experts_per_tok=text.num_experts_per_tok,
        moe_intermediate_size=text.moe_intermediate_size,
        norm_topk_prob=bool(text.norm_topk_prob),
        model_type=hf_config.model_type,
        architectures=list(hf_config.architectures),
        moe_enabled=True,
        expert_quant=detect_expert_quant(hf_config),
        first_k_dense_replace=text.first_k_dense_replace,
        n_shared_experts=text.n_shared_experts,
        routed_scaling_factor=float(text.routed_scaling_factor),
        n_group=text.n_group,
        topk_group=text.topk_group,
        swiglu_limit=float(text.swiglu_limit),
        mtp_layers=text.num_nextn_predict_layers,
        glm5_args=args,
        vision_config=getattr(hf_config, "vision_config", None),
        image_token_id=getattr(hf_config, "image_token_id", None),
    )


__all__ = ["Glm5NextArgs", "MTP_TAIL_STATE", "parse_config"]
