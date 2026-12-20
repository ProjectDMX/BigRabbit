"""Compare the two real BF16 visual towers using identical, saved processor tensors."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def prepare(checkpoint, directory):
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    with Image.open(Path(__file__).with_name("dashboard.jpg")) as image:
        inputs = processor.image_processor(images=image, return_tensors="np")
    assert inputs.image_grid_thw.tolist() == [[1, 16, 260]]
    np.savez_compressed(directory / "input.npz", pixel_values=inputs.pixel_values,
                        image_grid_thw=inputs.image_grid_thw)


def visual_weights(checkpoint):
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for name, shard in index.items():
        if name.startswith(("visual.", "model.visual.")):
            shards.setdefault(shard, []).append(name)
    state = {}
    for shard, names in shards.items():
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as data:
            for name in names:
                state[name.split("visual.", 1)[1]] = data.get_tensor(name)
    return state


def export(checkpoint, directory, engine, device):
    import torch
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True).vision_config
    state = visual_weights(checkpoint)
    with np.load(directory / "input.npz") as data:
        pixels = torch.from_numpy(data["pixel_values"]).to(device, dtype=torch.bfloat16)
        grid = torch.from_numpy(data["image_grid_thw"]).to(device, dtype=torch.long)
    torch.set_default_dtype(torch.bfloat16)
    with torch.inference_mode():
        if engine == "hf":
            from transformers import AutoModel

            model = AutoModel.from_config(config)
            model.load_state_dict(state, strict=True)
            model.eval().to(device)
            result = model(pixels, grid)
            matrix = getattr(result, "pooler_output", result)
        else:
            from bigrabbit.models.qwen_vl.vision import QwenVision

            with torch.device(device):
                model = QwenVision(config)
            model.load_state_dict({key: weight.to(device) for key, weight in state.items()})
            shape = grid[0].tolist()
            item = SimpleNamespace(feature=pixels, grid_thw=shape, model_specific_data={"grid_thw": shape})
            matrix = model.forward(item)
    assert matrix.shape == (1040, config.out_hidden_size), matrix.shape
    np.save(directory / f"{engine}.npy", matrix.float().cpu().numpy())


def compare(directory, checkpoint):
    reference = np.load(directory / "hf.npy")
    actual = np.load(directory / "bigrabbit.npy")
    hidden = json.loads((checkpoint / "config.json").read_text())["vision_config"]["out_hidden_size"]
    assert reference.shape == actual.shape == (1040, hidden)
    assert np.isfinite(reference).all() and np.isfinite(actual).all()
    # A merged column contains two adjacent ViT columns. Columns 128 and 129 cover 256–259.
    columns = np.arange(len(reference)) % 130
    results = {}
    for label, select in (("columns_0_255", columns < 128), ("columns_256_259", columns >= 128)):
        ref, got = reference[select], actual[select]
        diff = got - ref
        ref_norm = np.linalg.norm(ref, axis=1)
        relative = np.linalg.norm(diff, axis=1) / ref_norm
        cos = (ref * got).sum(axis=1) / (ref_norm * np.linalg.norm(got, axis=1))
        results[label] = {"rows": len(ref), "min_cosine": float(cos.min()),
                          "max_relative_l2": float(relative.max()), "max_abs": float(abs(diff).max()),
                          "rms": float(np.sqrt(np.mean(diff ** 2)))}
    print(json.dumps(results, indent=2), flush=True)
    for metrics in results.values():
        assert metrics["min_cosine"] >= 0.999 and metrics["max_relative_l2"] <= 0.04, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "hf", "bigrabbit", "compare"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.checkpoint, args.directory)
    elif args.stage == "compare":
        compare(args.directory, args.checkpoint)
    else:
        export(args.checkpoint, args.directory, args.stage, args.device)
