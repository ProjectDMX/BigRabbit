"""Find the encoder carried by a checkpoint before reserving its GPU weights."""

from __future__ import annotations

import json
import re
from pathlib import Path

from bigrabbit.utils import init_logger

logger = init_logger(__name__)


def has_image_weights(model_path: str, prefixes: tuple[str, ...]) -> bool:
    from bigrabbit.checkpoint.brw import BRWReader, is_brw_checkpoint
    from bigrabbit.models.loader import safetensors_header

    folder = Path(model_path)
    if is_brw_checkpoint(model_path):
        return any(k.startswith("visual.") for k in BRWReader(model_path).tensors)
    if folder.is_dir():
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            with index.open() as f:
                names = json.load(f)["weight_map"]
            return any(k.startswith(prefixes) and (folder / shard).is_file() for k, shard in names.items())
        return any(k.startswith(prefixes) for shard in folder.glob("*.safetensors")
                   for k in safetensors_header(str(shard))[0])
    from huggingface_hub import get_safetensors_metadata, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        index = hf_hub_download(model_path, "model.safetensors.index.json")
    except EntryNotFoundError:  # single-shard HF model
        names = get_safetensors_metadata(model_path).weight_map
    else:
        with open(index) as f:
            names = json.load(f)["weight_map"]
    return any(k.startswith(prefixes) for k in names)


def _model_name(metadata):
    name = metadata.get("general.basename") or metadata.get("general.name") or ""
    return re.sub(r"[^a-z0-9]", "", name.rsplit("/", 1)[-1].lower())


def select_mmproj(shim, override: str | None, read_config) -> None:
    """Select a compatible llama.cpp projector beside the model or above its quantization directory."""
    from bigrabbit.models.gguf.reader import load_gguf_metadata
    from bigrabbit.third_party.gguf import LlamaFileType

    if override:
        candidates = [Path(override)]
    else:
        folder = Path(shim.model_path).parent
        folders = [folder]
        # Unsloth keeps each split in a quantization folder and the shared tower at the root.
        if folder.name.startswith("UD-") or folder.name in ("BF16", "Q8_0"):
            folders.append(folder.parent)
        candidates = sorted(p for d in folders for p in d.glob("*mmproj*.gguf"))
    selected = []
    model_name = _model_name(shim.metadata)
    priority = {LlamaFileType.MOSTLY_BF16: 0, LlamaFileType.ALL_F32: 1, LlamaFileType.MOSTLY_F16: 2}
    for path in candidates:
        try:
            md = load_gguf_metadata(str(path))
            if md.get("general.architecture") != "clip" or not md.get("clip.has_vision_encoder"):
                raise ValueError(f"{path} does not contain a vision encoder")
            tower_name = _model_name(md)
            if model_name and tower_name and tower_name != model_name:
                raise ValueError(f"projector is for {md.get('general.name')}, decoder is {shim.metadata.get('general.name')}")
            fields, processor = read_config(shim, str(path))
        except (KeyError, IndexError, ValueError, OSError) as e:
            if override:
                raise ValueError(f"incompatible --mmproj {path}: {e}") from e
            logger.warning("Skipping image projector %s: %s", path, e)
            continue
        selected.append((priority.get(md.get("general.file_type"), 3), path, fields, processor))
    if selected:
        _, path, shim.hf_fields, shim.preprocessor_config = min(selected, key=lambda value: value[:2])
        shim.mmproj_path = str(path)
        logger.info("Image projector: %s", path)


def iter_hf_visual_weights(model_path, device):
    """The visual.* or model.visual.* namespace shared by HF patch-grid models."""
    from bigrabbit.runtime.shards import ShardReader

    reader = ShardReader(model_path, device)
    try:
        for key in reader.names():
            name = key.removeprefix("model.")
            if name.startswith("visual."):
                yield name, reader.get_tensor(key)
    finally:
        reader.close()
