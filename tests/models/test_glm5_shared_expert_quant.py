"""Unit tests for GLM-5.3-Flash shared_experts NVFP4 vs BF16 detection."""
from types import SimpleNamespace

from bigrabbit.models.glm5_next.config import _shared_expert_quant


def test_shared_expert_quant_detects_nvfp4_and_exclusions():
    # RadixArk/GLM-5.3-Flash-NVFP4 excludes self_attn*, mlp.gate, layers.45*, etc.,
    # leaving layers 3..44 mlp.shared_experts quantized as NVFP4.
    radixark_cfg = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "exclude_modules": [
                "lm_head",
                "model.language_model.embed_tokens",
                "model.language_model.layers.3.self_attn*",
                "model.language_model.layers.3.mlp.gate",
                "model.language_model.layers.45*",
            ],
        }
    )
    assert _shared_expert_quant(radixark_cfg, "nvfp4", 3) == "nvfp4"

    # Checkpoints that explicitly exclude shared_experts keep BF16 ("none").
    bf16_shared_cfg = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "exclude_modules": [
                "*shared_experts*",
                "model.language_model.layers.3.self_attn*",
            ],
        }
    )
    assert _shared_expert_quant(bf16_shared_cfg, "nvfp4", 3) == "none"

    # Non-NVFP4 checkpoints always return "none".
    assert _shared_expert_quant(radixark_cfg, "none", 3) == "none"
    assert _shared_expert_quant(SimpleNamespace(), "nvfp4", 3) == "none"
