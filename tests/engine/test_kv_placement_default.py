import json

import pytest
import torch

from bigrabbit.distributed import DistributedInfo
from bigrabbit.engine.config import EngineConfig
from bigrabbit.engine.resolve import resolve_config


@pytest.fixture(params=["qwen4", "flash-next"])
def checkpoint(request, tmp_path):
    # Text metadata from Qwen4-35B-A3B and Qwen3.8-Flash-Next.
    flash = request.param == "flash-next"
    kind = "qwen4_exp" if flash else "qwen4_moe"
    arch = "Qwen4ExpForConditionalGeneration" if flash else "Qwen4MoeForConditionalGeneration"
    layers = 48 if flash else 40
    width = 2560 if flash else 2048
    text = {
        "model_type": f"{kind}_text",
        "hidden_size": width,
        "hidden_act": "silu",
        "num_hidden_layers": layers,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * (layers // 4),
        "num_attention_heads": 24 if flash else 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "max_position_embeddings": 262144 if flash else 1048576,
        "vocab_size": 248320,
        "eos_token_id": 248044,
        "rms_norm_eps": 1e-6,
        "partial_rotary_factor": 0.25,
        "num_experts": 512 if flash else 256,
        "num_experts_per_tok": 10 if flash else 8,
        "moe_intermediate_size": width // 4,
        "shared_expert_intermediate_size": width // 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48 if flash else 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "hc_count": 4,
        "hc_lowrank": width // 8,
        "ple_layer_ids": [2],
        "ple_embed_dim": width,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "ngram_vocab_size_base": 20000000 if flash else 10000000,
        "make_ngram_vocab_size_divisible_by": 128 if flash else 512,
        "split_ngram_parts": 128,
        "heads_per_ngram": 8,
    }
    model = {"architectures": [arch], "model_type": kind, "text_config": text}
    (tmp_path / "config.json").write_text(json.dumps(model))
    return str(tmp_path), "tiered" if flash else "overflow"


def placement(path, **options):
    config = EngineConfig(
        path,
        DistributedInfo(0, 1),
        torch.bfloat16,
        use_dummy_weight=True,
        speculative_method="none",
        **options,
    )
    resolve_config(config)
    return config.kv_placement


@pytest.mark.parametrize("options", [{}, {"kv_placement": "auto", "prefix_cache_host_gib": 1}])
def test_auto_placement(checkpoint, options):
    path, expected = checkpoint
    assert placement(path, **options) == expected


def test_host_disabled(checkpoint):
    path, _ = checkpoint
    assert placement(path, prefix_cache_host_gib=0) == "gpu"
    for mode in ("tiered", "overflow"):
        with pytest.raises(ValueError, match="--kv-placement"):
            placement(path, kv_placement=mode, prefix_cache_host_gib=0)


@pytest.mark.parametrize("mode", ["tiered", "overflow", "gpu"])
def test_explicit_placement(checkpoint, mode):
    path, _ = checkpoint
    assert placement(path, kv_placement=mode, prefix_cache_host_gib=1) == mode
