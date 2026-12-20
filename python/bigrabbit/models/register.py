from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import ModelConfig


@dataclass(frozen=True)
class TextProtocol:
    """How an architecture's conversations become prompts and its output becomes messages: the
    parsers that read its tool calls and reasoning, and the prompt encoder ("chat_template": the
    checkpoint's Jinja template; "dsv4"/"dsv41": the official encoder file the checkpoint ships).
    Bound per architecture here, never inferred from paths; it builds on the CPU at tokenizer
    time."""

    tool_call_parser: str
    reasoning_parser: str | None = None
    encoder: str = "chat_template"
    # (marker, parser): a checkpoint whose chat template contains marker calls tools in that
    # parser's format instead -- Qwen3-MoE ships as Qwen3 (JSON calls) and Qwen3-Coder (XML).
    template_tool_call_parser: tuple[str, str] | None = None
    # A serialized fast tokenizer in this subfolder; an empty path uses root auto-discovery.
    hf_tokenizer_subfolder: str = ""

    def tool_parser_for(self, chat_template: str | None) -> str:
        if self.template_tool_call_parser:
            marker, parser = self.template_tool_call_parser
            if marker in (chat_template or ""):
                return parser
        return self.tool_call_parser


@dataclass(frozen=True)
class ImageSpec:
    """CPU processor, encoder weight reader and checkpoint evidence for image input."""

    processor: str
    weights: str
    source_prefixes: tuple[str, ...]
    config_field: str = "vision_config"
    gguf_config: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    module: str
    model_cls: str
    protocol: TextProtocol
    parse_config: str = "parse_config"
    iter_weights: str = "iter_weights"
    # The reader applies the public dense plan (--dense-quant); other readers follow their
    # checkpoint's scheme and reject an explicit choice.
    dense_plan: bool = False
    # A GGUF architecture can serve multiple chat protocols. tokenizer.ggml.pre selects one.
    gguf_protocols: dict[str, TextProtocol] | None = None
    image: ImageSpec | None = None


_QWEN4_PROTOCOL = TextProtocol("qwen4", "qwen4", encoder="qwen4", hf_tokenizer_subfolder="tokenizer-compat")


_QWEN_IMAGE = ImageSpec(
    processor="bigrabbit.mm.processors.qwen_vl:QwenVLMMProcessor",
    weights="bigrabbit.models.qwen_vl.weight:iter_image_weights",
    source_prefixes=("model.visual.", "visual."),
    gguf_config="bigrabbit.models.qwen_vl.gguf:gguf_mm_config",
)

_GLM_IMAGE = ImageSpec(
    processor="bigrabbit.mm.processors.patch_grid:PatchGridProcessor",
    weights="bigrabbit.models.glm5_next.vision:iter_image_weights",
    source_prefixes=("model.visual.",),
    gguf_config="bigrabbit.models.glm5_next.mmproj:gguf_mm_config",
)


_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "Qwen3MoeForCausalLM": ModelSpec(
        "bigrabbit.models.qwen3_moe",
        "Qwen3MoeForCausalLM",
        TextProtocol("qwen25", "qwen3", template_tool_call_parser=("<function=", "qwen3_coder")),
    ),
    "DeepseekV4ForCausalLM": ModelSpec(
        "bigrabbit.models.deepseek_v4",
        "DeepseekV4ForCausalLM",
        TextProtocol("deepseekv32", "deepseekv32", encoder="dsv4"),
        image=ImageSpec(
            processor="bigrabbit.mm.processors.deepseek_v4:DeepseekV4MMProcessor",
            weights="bigrabbit.models.deepseek_v4.vision_tower:iter_image_weights",
            source_prefixes=("vision.",), config_field="vision_n_layers",
        ),
    ),
    "Qwen3_5MoeForConditionalGeneration": ModelSpec(
        "bigrabbit.models.qwen3_5_moe",
        "Qwen3_5MoEForCausalLM",
        TextProtocol("qwen3_coder", "qwen3"),
        image=_QWEN_IMAGE,
    ),
    # Qwen3.8-Flash-Next (model_type qwen4_exp): multimodal wrapper config (text tower in
    # text_config, weights under model.language_model.).
    "Qwen4ExpForConditionalGeneration": ModelSpec(
        "bigrabbit.models.qwen4_exp",
        "Qwen4ExpForCausalLM",
        TextProtocol("qwen3_coder", "qwen3"),
        dense_plan=True,
        image=_QWEN_IMAGE,
    ),
    "Qwen4MoeForConditionalGeneration": ModelSpec(
        "bigrabbit.models.qwen4_exp",
        "Qwen4ExpForCausalLM",
        _QWEN4_PROTOCOL,
        dense_plan=True,
        image=_QWEN_IMAGE,
    ),
    # The same model from a llama.cpp qwen4exp GGUF (models.gguf.config.GGUF_ARCH_TO_REGISTRY):
    # dense projections and routed experts stay in the file's ggml types.
    "Qwen4ExpGGUFForCausalLM": ModelSpec(
        "bigrabbit.models.qwen4_exp.gguf",
        "Qwen4ExpGGUFForCausalLM",
        TextProtocol("qwen3_coder", "qwen3"),
        parse_config="parse_gguf_config",
        iter_weights="iter_gguf_weights",
        gguf_protocols={"qwen4": _QWEN4_PROTOCOL},
        image=_QWEN_IMAGE,
    ),
    # Dense Qwen3.x (no "Moe" in the arch name, num_experts==0, e.g. Qwen3.6-27B). Shares the
    # qwen3_5_moe package: the decoder routes its MLP through the dense Qwen3_5DenseMLP and the
    # loader handles the compressed-tensors NVFP4 layout.
    "Qwen3_5ForConditionalGeneration": ModelSpec(
        "bigrabbit.models.qwen3_5_moe",
        "Qwen3_5MoEForCausalLM",
        TextProtocol("qwen3_coder", "qwen3"),
        image=_QWEN_IMAGE,
    ),
    # GLM-5.3-Flash (model_type glm5_next): multimodal wrapper config (text tower in text_config,
    # weights under model.language_model.). KDA linear attention and MLA with a
    # pooled-group indexer on four mHC residual streams; NVFP4 routed experts and leading MLPs.
    "Glm5NextForConditionalGeneration": ModelSpec(
        "bigrabbit.models.glm5_next",
        "Glm5NextForCausalLM",
        TextProtocol("glm47", "glm"),
        image=_GLM_IMAGE,
    ),
    # The same model from a llama.cpp glm5-next GGUF: dense projections and routed experts stay in
    # the file's ggml types.
    "Glm5NextGGUFForCausalLM": ModelSpec(
        "bigrabbit.models.glm5_next.gguf",
        "Glm5NextGGUFForCausalLM",
        TextProtocol("glm47", "glm"),
        image=_GLM_IMAGE,
        parse_config="parse_gguf_config",
        iter_weights="iter_gguf_weights",
    ),
    # DeepSeek-V4.1 (model_type deepseek_v41) has no Jinja template; the
    # checkpoint's encoding/encoding.py renders prompts and its DSML tags carry a leading space.
    "DeepseekV41ForCausalLM": ModelSpec(
        "bigrabbit.models.deepseek_v41",
        "DeepseekV41ForCausalLM",
        TextProtocol("deepseekv41", "deepseekv32", encoder="dsv41"),
        image=ImageSpec(
            processor="bigrabbit.mm.processors.deepseek_v41:DeepseekV41Processor",
            weights="bigrabbit.models.deepseek_v4.vision_tower:iter_image_weights",
            source_prefixes=("vision.",),
        ),
    ),
}


def get_model_spec(model_architecture: str) -> ModelSpec:
    try:
        return _MODEL_REGISTRY[model_architecture]
    except KeyError as exc:
        raise ValueError(f"Model architecture {model_architecture} not supported") from exc


def text_protocol(model_path: str) -> TextProtocol:
    """The text protocol registered for the checkpoint's architecture."""
    from bigrabbit.utils import cached_load_hf_config

    config = cached_load_hf_config(model_path)
    spec = get_model_spec(config.architectures[0])
    if spec.gguf_protocols:
        metadata = getattr(config, "metadata", None) or {}
        return spec.gguf_protocols.get(metadata.get("tokenizer.ggml.pre"), spec.protocol)
    return spec.protocol


def _load_attr(module_path: str, attr_name: str) -> Any:
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def image_model_config(model_path: str, text_model_only: bool = False, mmproj: str | None = None):
    """An independent config with the available image source selected for this launch."""
    from bigrabbit.models.gguf.config import GgufConfigShim
    from bigrabbit.models.image_source import has_image_weights, select_mmproj
    from bigrabbit.utils import cached_load_hf_config

    config = cached_load_hf_config(model_path)
    spec = get_model_spec(config.architectures[0]).image
    if mmproj and (not isinstance(config, GgufConfigShim) or spec is None or not spec.gguf_config):
        raise ValueError("--mmproj needs a GGUF with a registered image projector")
    if spec is None:
        return config
    if isinstance(config, GgufConfigShim):
        if not text_model_only and spec.gguf_config:
            select_mmproj(config, mmproj, _load_attr(*spec.gguf_config.split(":")))
        return config
    section = getattr(config, spec.config_field, None)
    if section and (text_model_only or not has_image_weights(model_path, spec.source_prefixes)):
        setattr(config, spec.config_field, 0 if isinstance(section, int) else None)
    return config


def image_processor_cls(model_path: str, mmproj: str | None = None):
    config = image_model_config(model_path, mmproj=mmproj)
    spec = get_model_spec(config.architectures[0]).image
    if spec is None or not getattr(config, spec.config_field, None):
        return None
    return _load_attr(*spec.processor.split(":"))


def get_model_class(model_architecture: str, model_config: ModelConfig):
    spec = get_model_spec(model_architecture)
    model_cls = _load_attr(spec.module, spec.model_cls)
    return model_cls(model_config)


__all__ = ["ImageSpec", "ModelSpec", "image_processor_cls", "image_model_config", "TextProtocol", "get_model_spec", "get_model_class", "text_protocol"]
