#!/usr/bin/env python3
"""Stage the Flash-Next NoWAG release from its recorded NVFP4 base revision.

The base must store routed experts separately. Staged files may be symlinks;
uploading to Hugging Face publishes their full contents.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct


EXPERT = re.compile(r"^model\.(?:language_model\.)?layers\.\d+\.mlp\.experts\.")
MODEL_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
    "tokenizer.model", "chat_template.jinja", "preprocessor_config.json",
    "video_preprocessor_config.json", "processor_config.json", "hf_quant_config.json",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def link_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source.resolve(), target)
    except OSError:
        # Shared model stores can disallow hardlinks or live on another filesystem.
        target.symlink_to(source.resolve())


def read_header(path):
    with path.open("rb") as source:
        length = struct.unpack("<Q", source.read(8))[0]
        return json.loads(source.read(length))


def prepare(base, experts, output, base_repo, base_revision):
    manifest = json.loads((experts / "manifest.json").read_text())
    index = json.loads((base / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    retained = {name: shard for name, shard in weights.items() if not EXPERT.match(name)}
    if len(retained) == len(weights):
        raise ValueError("Base index contains no routed model.layers experts to replace")
    expert_files = {manifest["codebook"]["file"]}
    for layer in manifest["layers"]:
        expert_files.update((layer["file"], layer["index"]))
    required = [base / "config.json", base / "tokenizer_config.json"]
    required += [base / shard for shard in set(retained.values())]
    required += [experts / name for name in expert_files]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    total_size = 0
    for shard in sorted(set(retained.values())):
        source = base / shard
        header = read_header(source)
        names = [name for name, filename in retained.items() if filename == shard]
        if set(names) != header.keys() - {"__metadata__"}:
            raise ValueError(f"{shard}: this tool requires non-expert tensors in separate shards")
        total_size += sum(header[name]["data_offsets"][1] - header[name]["data_offsets"][0]
                          for name in names)
        link_file(source, output / shard)
    write_json(output / "model.safetensors.index.json", {
        "metadata": {**index.get("metadata", {}), "total_size": total_size},
        "weight_map": retained,
    })
    for name in MODEL_FILES:
        if (base / name).is_file():
            shutil.copyfile(base / name, output / name)
    for pattern in ("LICENSE*", "NOTICE*"):
        for source in base.glob(pattern):
            shutil.copyfile(source, output / source.name)
    if (base / "README.md").is_file():
        shutil.copyfile(base / "README.md", output / "BASE_MODEL.md")
    nowag = output / "nowag"
    nowag.mkdir()
    for name in sorted(expert_files):
        link_file(experts / name, nowag / name)
    manifest["source_model"] = base_repo
    manifest["base_revision"] = base_revision
    manifest.pop("calibration_manifest", None)
    if "recovery" in manifest:
        manifest["recovery"].pop("source_sidecar", None)
    write_json(nowag / "manifest.json", manifest)
    return {"output": str(output), "base_tensors": len(retained),
            "removed_expert_tensors": len(weights) - len(retained),
            "base_tensor_bytes": total_size, "nowag_files": len(expert_files) + 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--nowag-expert-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New staging directory; upload dereferences its links")
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--base-revision", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.base_model, args.nowag_expert_path, args.output,
                             args.base_repo, args.base_revision), indent=2))


if __name__ == "__main__":
    main()
