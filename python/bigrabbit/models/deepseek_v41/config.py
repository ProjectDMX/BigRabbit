"""DeepSeek-V4.1-Flash configuration: the ``text_config`` of the checkpoint's ``config.json``.

Field names follow the official ``inference/model.py`` ``ModelArgs`` so the model code reads
like the reference; ``load_args`` maps them from the HF names. The text model is the 40
backbone layers: the three trailing ``compress_ratios`` entries and the ``dspark_*`` fields
belong to the draft stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

from bigrabbit.models.config import (
    CompressedTier,
    DSV4AttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
)


@dataclass(frozen=True)
class DeepseekV41Args:
    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    norm_eps: float
    # MoE
    n_routed_experts: int
    n_activated_experts: int
    route_scale: float
    swiglu_limit: float
    # RoPE: window-only layers use rope_theta; compressed layers compress_rope_theta + YaRN.
    max_position: int
    rope_theta: float
    compress_rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    original_seq_len: int
    # CSA2: every layer attends over its own sliding window plus, when its ratio is
    # nonzero, the compressed KV of the nearest preceding kv source.
    window_size: int
    compress_ratios: Tuple[int, ...]
    kv_source_layers: Tuple[int, ...]
    index_source_layers: Tuple[int, ...]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    # Hyper-connections
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    # Engram
    engram_layer_ids: Tuple[int, ...]
    engram_num_embeddings: Tuple[int, ...]
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_id: int
    engram_compressed_vocab_size: int


def load_args(hf_config: Any) -> DeepseekV41Args:
    t = hf_config.text_config.to_dict()
    rope = t["rope_scaling"]
    n_layers = int(t["num_hidden_layers"])
    return DeepseekV41Args(
        vocab_size=int(t["vocab_size"]),
        dim=int(t["hidden_size"]),
        moe_inter_dim=int(t["moe_intermediate_size"]),
        n_layers=n_layers,
        n_heads=int(t["num_attention_heads"]),
        head_dim=int(t["head_dim"]),
        rope_head_dim=int(t["qk_rope_head_dim"]),
        q_lora_rank=int(t["q_lora_rank"]),
        o_lora_rank=int(t["o_lora_rank"]),
        o_groups=int(t["o_groups"]),
        norm_eps=float(t["rms_norm_eps"]),
        n_routed_experts=int(t["n_routed_experts"]),
        n_activated_experts=int(t["num_experts_per_tok"]),
        route_scale=float(t["routed_scaling_factor"]),
        swiglu_limit=float(t["swiglu_limit"]),
        max_position=int(t["max_position_embeddings"]),
        rope_theta=float(t["rope_theta"]),
        compress_rope_theta=float(t["compress_rope_theta"]),
        rope_factor=float(rope["factor"]),
        beta_fast=int(rope["beta_fast"]),
        beta_slow=int(rope["beta_slow"]),
        original_seq_len=int(rope["original_max_position_embeddings"]),
        window_size=int(t["sliding_window"]),
        compress_ratios=tuple(int(r) for r in t["compress_ratios"][:n_layers]),
        kv_source_layers=tuple(t["kv_source_layer_ids"]),
        index_source_layers=tuple(t["index_source_layer_ids"]),
        index_n_heads=int(t["index_n_heads"]),
        index_head_dim=int(t["index_head_dim"]),
        index_topk=int(t["index_topk"]),
        candidate_source_layer=int(t["candidate_source_layer_id"]),
        candidate_topk_blocks=int(t["candidate_topk_blocks"]),
        candidate_block_size=int(t["candidate_block_size"]),
        hc_mult=int(t["hc_mult"]),
        hc_sinkhorn_iters=int(t["hc_sinkhorn_iters"]),
        hc_eps=float(t["hc_eps"]),
        engram_layer_ids=tuple(t["engram_layer_ids"]),
        engram_num_embeddings=tuple(t["engram_num_embeddings"]),
        engram_max_ngram_size=int(t["engram_max_ngram_size"]),
        engram_vocab_size=int(t["engram_vocab_size"]),
        engram_n_heads=int(t["engram_n_heads"]),
        engram_head_dim=int(t["engram_head_dim"]),
        engram_pad_id=int(t["engram_pad_token_id"]),
        engram_compressed_vocab_size=int(t["engram_compressed_vocab_size"]),
    )


# The precision this implementation computes: FP8 dense weights in 32x32 blocks and FP4
# routed experts, both with power-of-two (UE8M0) scales, and dynamic activation scales.
_QUANTIZATION = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}


def parse_config(hf_config: Any) -> ModelConfig:
    quant = hf_config.to_dict().get("quantization_config")
    if quant != _QUANTIZATION:
        raise ValueError(
            f"DeepSeek-V4.1 serves the official FP8/FP4 release {_QUANTIZATION}; "
            f"this checkpoint declares quantization_config={quant}"
        )
    args = load_args(hf_config)
    return ModelConfig(
        num_layers=args.n_layers,
        num_qo_heads=args.n_heads,
        num_kv_heads=1,  # one shared latent KV head (K == V)
        head_dim=args.head_dim,
        hidden_size=args.dim,
        vocab_size=args.vocab_size,
        intermediate_size=args.moe_inter_dim,
        hidden_act="silu",
        rms_norm_eps=args.norm_eps,
        tie_word_embeddings=False,
        rotary_config=RotaryConfig(
            head_dim=args.head_dim,
            rotary_dim=args.rope_head_dim,
            max_position=args.max_position,
            base=args.rope_theta,
            scaling={
                "rope_type": "yarn",
                "factor": args.rope_factor,
                "beta_fast": args.beta_fast,
                "beta_slow": args.beta_slow,
                "original_max_position_embeddings": args.original_seq_len,
            },
        ),
        num_experts=args.n_routed_experts,
        num_experts_per_tok=args.n_activated_experts,
        moe_intermediate_size=args.moe_inter_dim,
        norm_topk_prob=True,
        model_type="deepseek_v41",
        architectures=["DeepseekV41ForCausalLM"],
        moe_enabled=True,
        expert_quant="ds_fp4",
        # The modules build their block-FP8 attention and shared-expert linears themselves;
        # these declare it for the precision report.
        attn_quant="fp8_block",
        shared_expert_quant="fp8_block",
        attn_sm_scale=args.head_dim**-0.5,
        dsv41_args=args,
        vision_config=getattr(hf_config, "vision_config", None),
        image_token_id=getattr(hf_config, "image_token_id", None),
        # Only the kv source layers own compressed history, read by the layers up to the next
        # source; a ratio-2 source carries a pair's first token until its partner arrives.
        # Storage is the reference precision: FP8 window, FP4 compressed KV with E4M3 scales
        # per 16, FP4 index keys with UE8M0 scales per 32. Decode reads the tokens before
        # each row for the Engram n-grams.
        attention_groups=(
            DSV4AttentionGroupConfig(
                name="csa2",
                layer_ids=tuple(range(args.n_layers)),
                num_kv_heads=1,
                head_dim=args.head_dim,
                sliding_window=args.window_size,
                compressed=tuple(
                    CompressedTier(layer, args.compress_ratios[layer], args.head_dim,
                                   args.compress_ratios[layer] if args.compress_ratios[layer] > 1 else 0,
                                   format="fp4_e4m3")
                    for layer in args.kv_source_layers
                ),
                index=tuple(
                    CompressedTier(layer, args.compress_ratios[layer], args.index_head_dim, format="fp4")
                    for layer in args.kv_source_layers
                ),
                window_format="fp8",
                token_history=args.engram_max_ngram_size - 1,
            ),
        ),
    )


__all__ = ["DeepseekV41Args", "load_args", "parse_config"]
