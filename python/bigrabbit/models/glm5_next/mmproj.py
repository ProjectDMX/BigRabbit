"""GLM-5.3-Flash glm5v projector layout. See NOTICE for attribution."""

from bigrabbit.models.gguf.mmproj import PATCH_WEIGHTS, patch_projector_weights
from bigrabbit.models.gguf.reader import gguf_tensor_index, load_gguf_metadata

_TOP = {
    "v.patch_embd.bias": "patch_embed.proj.bias",
    "v.post_ln.weight": "post_layernorm.weight",
    "mm.patch_merger.weight": "downsample.weight",
    "mm.patch_merger.bias": "downsample.bias",
    "mm.model.fc.weight": "merger.proj.weight",
    "mm.post_norm.weight": "merger.post_projection_norm.weight",
    "mm.post_norm.bias": "merger.post_projection_norm.bias",
    "mm.gate.weight": "merger.gate_proj.weight",
    "mm.up.weight": "merger.up_proj.weight",
    "mm.down.weight": "merger.down_proj.weight",
}
_BLOCK = {
    "attn_qkv": "attn.qkv", "attn_out": "attn.proj",
    "attn_q_norm": "attn.q_norm", "attn_k_norm": "attn.k_norm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "ln1": "norm1", "ln2": "norm2",
}


def gguf_mm_config(shim, path):
    md, index = load_gguf_metadata(path), gguf_tensor_index(path)
    if (md.get("clip.vision.projector_type") or md.get("clip.projector_type")) != "glm5v":
        raise ValueError("expected a glm5v projector")
    if not md.get("clip.use_silu") or PATCH_WEIGHTS[1] not in index:
        raise ValueError("GLM-5.3 needs the SiLU vision tower with two temporal patch slices")

    def kv(name):
        return md[f"clip.vision.{name}"]

    width = int(shim.metadata[f"{shim.model_type}.embedding_length"])
    if int(kv("projection_dim")) != width:
        raise ValueError(f"projector outputs {kv('projection_dim')} features, decoder needs {width}")
    patch, merge = int(kv("patch_size")), int(kv("spatial_merge_size"))
    vision = dict(
        depth=int(kv("block_count")), hidden_size=int(kv("embedding_length")),
        intermediate_size=int(kv("feed_forward_length")), num_heads=int(kv("attention.head_count")),
        out_hidden_size=width, projection_intermediate_size=index["mm.gate.weight"].ne[1],
        patch_size=patch, spatial_merge_size=merge, temporal_patch_size=2,
        in_channels=index[PATCH_WEIGHTS[0]].ne[2], rms_norm_eps=float(kv("attention.layer_norm_epsilon")),
        swiglu_limit=float(kv("swiglu_clamp")), attention_bias="v.blk.0.attn_qkv.bias" in index,
    )
    pixels = (patch * merge) ** 2
    processor = dict(
        image_processor_type="Glm5NextImageProcessor", patch_size=patch, temporal_patch_size=2,
        merge_size=merge, image_mean=kv("image_mean"), image_std=kv("image_std"),
        min_image_tokens=int(kv("image_min_pixels")) // pixels,
        max_image_tokens=int(kv("image_max_pixels")) // pixels,
    )
    image_id = shim.metadata["tokenizer.ggml.tokens"].index("<|image|>")
    return dict(vision_config=vision, image_token_id=image_id), processor


def iter_mmproj_weights(path):
    yield from patch_projector_weights(path, _TOP, _BLOCK)
