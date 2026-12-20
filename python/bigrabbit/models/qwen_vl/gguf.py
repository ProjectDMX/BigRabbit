"""Qwen VL mmproj metadata and tensor layout. See NOTICE for attribution."""

from bigrabbit.models.gguf.reader import gguf_tensor_index, load_gguf_metadata
from bigrabbit.models.gguf.mmproj import PATCH_WEIGHTS, patch_projector_weights

_TOP = {
    "v.patch_embd.bias": "patch_embed.proj.bias",
    "v.position_embd.weight": "pos_embed.weight",
    "v.post_ln.weight": "merger.norm.weight",
    "v.post_ln.bias": "merger.norm.bias",
    "mm.0.weight": "merger.linear_fc1.weight",
    "mm.0.bias": "merger.linear_fc1.bias",
    "mm.2.weight": "merger.linear_fc2.weight",
    "mm.2.bias": "merger.linear_fc2.bias",
}
_BLOCK = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1",
          "ffn_down": "mlp.linear_fc2", "ln1": "norm1", "ln2": "norm2"}


def gguf_mm_config(shim, path: str):
    md, index = load_gguf_metadata(path), gguf_tensor_index(path)
    if (md.get("clip.vision.projector_type") or md.get("clip.projector_type")) != "qwen3vl_merger":
        raise ValueError("expected a Qwen VL patch merger")
    if any(k.startswith("v.deepstack.") for k in index):
        raise ValueError("this decoder consumes no DeepStack layers")

    def kv(name):
        return md[f"clip.vision.{name}"]

    width = int(shim.metadata[f"{shim.model_type}.embedding_length"])
    if int(kv("projection_dim")) != width:
        raise ValueError(f"projector outputs {kv('projection_dim')} features, decoder needs {width}")
    vision = dict(
        hidden_size=int(kv("embedding_length")), depth=int(kv("block_count")),
        num_heads=int(kv("attention.head_count")), intermediate_size=int(kv("feed_forward_length")),
        patch_size=int(kv("patch_size")), temporal_patch_size=1 + int(PATCH_WEIGHTS[1] in index),
        spatial_merge_size=int(kv("spatial_merge_size")), out_hidden_size=width,
        num_position_embeddings=index["v.position_embd.weight"].ne[1], in_channels=index[PATCH_WEIGHTS[0]].ne[2],
    )
    tokens = shim.metadata["tokenizer.ggml.tokens"]
    sections = shim.metadata[f"{shim.model_type}.rope.dimension_sections"][:3]
    fields = dict(vision_config=vision, image_token_id=tokens.index("<|image_pad|>"),
                  text_config=dict(vocab_size=shim.vocab_size, rope_parameters=dict(mrope_section=sections)))
    processor = dict(image_processor_type="Qwen2VLImageProcessor",
                     size={"shortest_edge": 65536, "longest_edge": 16777216},
                     patch_size=vision["patch_size"], temporal_patch_size=vision["temporal_patch_size"],
                     merge_size=vision["spatial_merge_size"], image_mean=kv("image_mean"), image_std=kv("image_std"))
    return fields, processor


def iter_mmproj_weights(path: str):
    yield from patch_projector_weights(path, _TOP, _BLOCK)
