"""Read the Qwen visual tower separately from the quantized or sharded text weights."""

from bigrabbit.models.image_source import iter_hf_visual_weights


def iter_image_weights(model_path, config, device):
    if config.mmproj_path:
        from .gguf import iter_mmproj_weights

        yield from iter_mmproj_weights(config.mmproj_path)
        return
    yield from iter_hf_visual_weights(model_path, device)
