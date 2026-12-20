"""The config object a ``.gguf`` model resolves to instead of a HF ``PretrainedConfig``: the
registry key (so ``models.register`` dispatches to the family's GGUF spec), the raw metadata and
the facts that need the tensor table. The family's ``parse_gguf_config`` builds the ModelConfig."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .reader import gguf_architecture, gguf_tensor_index, load_gguf_metadata

# GGUF ``general.architecture`` -> registry key
GGUF_ARCH_TO_REGISTRY: dict[str, str] = {
    "qwen4exp": "Qwen4ExpGGUFForCausalLM",
    # unsloth's GLM-5.3-Flash files; older converters spell it without the dash
    "glm5-next": "Glm5NextGGUFForCausalLM",
    "glm5next": "Glm5NextGGUFForCausalLM",
}


@dataclass
class GgufConfigShim:
    architectures: list[str]
    model_path: str
    model_type: str
    metadata: dict[str, Any]
    vocab_size: int
    tie_word_embeddings: bool
    # HF config keys an image encoder would derive (vision_config, image_token_id, ...), read as
    # attributes like a HF config; empty while GGUF serves text only
    hf_fields: dict[str, Any] = field(default_factory=dict)
    preprocessor_config: dict[str, Any] | None = None
    mmproj_path: str | None = None

    def __getattr__(self, name: str) -> Any:
        from bigrabbit.utils.hf import RawConfigShim

        # __dict__ lookup: copy.copy probes attributes before the fields exist
        return getattr(RawConfigShim(self.__dict__.get("hf_fields") or {}), name)

    def to_dict(self) -> dict[str, Any]:
        """The HF-config-like dict server argument parsing reads (``torch_dtype`` for --dtype auto)."""
        return {"architectures": list(self.architectures), "model_type": self.model_type,
                "torch_dtype": "bfloat16", "vocab_size": self.vocab_size,
                "tie_word_embeddings": self.tie_word_embeddings, **self.hf_fields}


def build_gguf_shim(model_path: str) -> GgufConfigShim:
    arch = gguf_architecture(model_path)
    registry_key = GGUF_ARCH_TO_REGISTRY.get(arch)
    if registry_key is None:
        raise ValueError(f"GGUF architecture {arch!r} is not supported (known: {sorted(GGUF_ARCH_TO_REGISTRY)})")
    index = gguf_tensor_index(model_path)
    if "token_embd.weight" not in index:
        raise ValueError(f"GGUF {model_path}: no token_embd.weight to size the vocab")
    return GgufConfigShim(
        architectures=[registry_key],
        model_path=model_path,
        model_type=arch,
        metadata=load_gguf_metadata(model_path),
        vocab_size=index["token_embd.weight"].ne[-1],  # ggml [hidden, vocab]
        # no separate output projection -> embeddings are tied
        tie_word_embeddings="output.weight" not in index,
    )
