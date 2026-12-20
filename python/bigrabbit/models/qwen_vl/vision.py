"""Qwen3.5 through Qwen4 use the same patch transformer and spatial merger."""

from bigrabbit.models.vision import PatchGridVision


class QwenVision(PatchGridVision):
    def __init__(self, vc):
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        super().__init__(vc, Qwen3_5VisionConfig, Qwen3_5VisionModel)


class QwenVisionMixin:
    def encode(self, item):
        return self.visual.forward(item)
