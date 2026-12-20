"""The GLM-5.3 vision tower from the pinned Transformers release."""

from bigrabbit.models.vision import PatchGridVision


class Glm5NextVision(PatchGridVision):
    def __init__(self, vc):
        from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

        super().__init__(vc, Glm5NextVisionConfig, Glm5NextVisionModel)


def iter_image_weights(model_path, config, device):
    if config.mmproj_path:
        from .mmproj import iter_mmproj_weights

        yield from iter_mmproj_weights(config.mmproj_path)
    else:
        from bigrabbit.models.image_source import iter_hf_visual_weights

        yield from iter_hf_visual_weights(model_path, device)
