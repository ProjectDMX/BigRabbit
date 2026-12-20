"""Match installed Safety plans for the launcher and the inference runtime."""

import hashlib
import json
from importlib.metadata import files
from pathlib import Path


def _bundles():
    root = Path(__file__).resolve().parents[1]
    if root.name == "python":
        paths = (root.parent / "guards").glob("*/match.json")
    else:
        paths = (entry.locate() for entry in files("bigrabbit")
                 if entry.match("share/bigrabbit/guards/*/match.json"))
    for path in paths:
        yield json.loads(path.read_text()), path.with_name("plan.json")


def offers_gguf_guard(repo: str, variant: str, shards: int) -> bool:
    """Preview coverage before download. The runtime checks the complete tensor layout."""
    return any(
        match.get("model_id") == repo and match.get("gguf_variant") == variant
        and match["gguf"]["split.count"] == shards
        for match, _ in _bundles()
    )


def _matches(experts: Path, match: dict) -> bool:
    manifest = experts / "manifest.json"
    if not manifest.is_file():
        return False
    metadata = json.loads(manifest.read_text())
    return all(metadata.get(k) == v for k, v in match["manifest"].items())


def _matches_hf(root: Path, spec: dict) -> bool:
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        return False
    if (root / "nowag" / "manifest.json").is_file():
        return False
    config = json.loads(config_path.read_text())
    if not all(config.get(k) == v for k, v in spec["config"].items()):
        return False
    index = json.loads(index_path.read_text())
    if index.get("metadata", {}).get("total_size") != spec["index_total_size"]:
        return False
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        return False
    digest = hashlib.sha256(
        json.dumps(weight_map, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return digest == spec["weight_map_sha256"]


def _default_gguf_plan(model_path: str) -> Path | None:
    from bigrabbit.models.gguf.reader import gguf_tensor_index, is_gguf_path, load_gguf_metadata

    if not is_gguf_path(model_path):
        return None
    metadata = load_gguf_metadata(model_path)
    for match, plan in _bundles():
        if match["expert_quant"] != "gguf":
            continue
        if not all(metadata.get(k) == v for k, v in match["gguf"].items()):
            continue
        # Different GGUF quantizations can have the same general.file_type.
        expected = {
            tensor["name"].format(layer=layer): (tensor["type"], tuple(tensor["shape"]))
            for tensor in match["tensors"] for layer in tensor.get("layers", (None,))
        }
        index = gguf_tensor_index(model_path)
        if len(index) == len(expected) and all(
            expected.get(name) == (info.ggml_type, info.ne) for name, info in index.items()
        ):
            return plan
    return None


def offers_guard(model: str) -> bool:
    """The engine still validates effective precision and the actual expert source."""
    root = Path(model)
    if root.is_file():
        return _default_gguf_plan(model) is not None
    # A GGUF repository can contain multiple quantizations. Only a local file identifies one.
    bundles = [(match, plan) for match, plan in _bundles() if "manifest" in match or "hf" in match]
    if root.is_dir():
        from bigrabbit.checkpoint.brw import is_brw_checkpoint

        if is_brw_checkpoint(model):
            return False
        return any(
            _matches(root / match["expert_quant"], match) if "manifest" in match
            else _matches_hf(root, match["hf"])
            for match, _ in bundles
        )
    return any(model == match["model_id"] for match, _ in bundles)


def default_plan(model_path, expert_quant, dense_precision, expert_path) -> Path | None:
    from bigrabbit.checkpoint.brw import is_brw_checkpoint

    if not model_path or not expert_quant or is_brw_checkpoint(model_path):
        return None
    if expert_quant == "gguf":
        return None if expert_path else _default_gguf_plan(model_path)
    root = Path(model_path)
    local = root.is_dir()
    if not expert_path:
        for match, plan in _bundles():
            if "hf" not in match or match["expert_quant"] != expert_quant:
                continue
            if dense_precision != match["dense_precision"]:
                continue
            if local:
                if _matches_hf(root, match["hf"]):
                    return plan
            elif model_path == match["model_id"]:
                return plan
        return None
    experts = Path(expert_path)
    if local and experts.resolve() != (root / expert_quant).resolve():
        return None
    for match, plan in _bundles():
        if "manifest" not in match or match["expert_quant"] != expert_quant:
            continue
        if not local and model_path != match["model_id"]:
            continue
        if dense_precision != match["dense_precision"]:
            continue
        if _matches(experts, match):
            return plan
    return None
