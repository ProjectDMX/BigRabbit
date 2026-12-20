"""Compare Qwen3.6 resident FP8 experts to their Hugging Face safetensors on CPU."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    root = parser.parse_args().checkpoint

    import torch
    from safetensors import safe_open
    from bigrabbit.distributed import set_tp_info
    from bigrabbit.models.qwen3_5_moe import iter_weights

    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    experts = config["num_experts"]
    outputs = {}
    for layer in (0, config["num_hidden_layers"] - 1):
        for member, part, projections in [
            ("gate_up_proj", "weight", ("gate_proj", "up_proj")),
            ("down_proj", "weight", ("down_proj",)),
            ("gate_up_scale_inv", "weight_scale_inv", ("gate_proj", "up_proj")),
            ("down_scale_inv", "weight_scale_inv", ("down_proj",)),
        ]:
            outputs[f"model.layers.{layer}.mlp.experts.{member}"] = (layer, part, projections)

    set_tp_info(0, 1)
    seen = set()
    for name, tensor in iter_weights(
        str(root), device=torch.device("cpu"), include_moe_experts=True, include_non_moe=False,
    ):
        if name not in outputs:
            continue
        layer, part, projections = outputs[name]
        assert tensor.shape[0] == experts, f"{name}: {tensor.shape[0]} experts, expected {experts}"
        for expert in (0, experts // 2, experts - 1):
            expected = []
            for projection in projections:
                key = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}.{part}"
                with safe_open(root / manifest[key], framework="pt", device="cpu") as file:
                    expected.append(file.get_tensor(key))
            source = torch.cat(expected, dim=0) if len(expected) == 2 else expected[0]
            actual = tensor[expert]
            label = f"{name}, expert {expert}"
            assert actual.shape == source.shape, f"{label}: shape {actual.shape}, expected {source.shape}"
            if part == "weight":
                actual, source = actual.contiguous().view(torch.uint8), source.contiguous().view(torch.uint8)
            else:
                actual, source = actual.float(), source.float()
            assert torch.equal(actual, source), f"{label}: differs from safetensors"
        seen.add(name)
    assert seen == outputs.keys(), f"missing resident weights: {sorted(outputs.keys() - seen)}"
    print("PASS: first/last layers, first/middle/last experts, FP8 weights and block inverse scales")


if __name__ == "__main__":
    main()
