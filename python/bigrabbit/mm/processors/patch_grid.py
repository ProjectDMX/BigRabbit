"""Checkpoint image processors that return pixel_values and a mergeable image_grid_thw."""

import struct

import torch

from bigrabbit.message import MMItem
from bigrabbit.mm import mm_pad_value
from bigrabbit.mm.processor import MMProcessor, PromptReplacement, content_hash


class PatchGridProcessor(MMProcessor):
    def __init__(self, hf_config, model_path, mm):
        super().__init__(model_path, mm)
        self.image_token_id = hf_config.image_token_id
        self.placeholder = [self.image_token_id]
        self.merge = hf_config.vision_config.spatial_merge_size

    def process(self, images):
        processor = self._image_processor()
        items = []
        for image in images:
            out = processor(images=image, return_tensors="pt")
            pixels = out["pixel_values"].to(dtype=torch.bfloat16)
            t, h, w = out["image_grid_thw"][0].tolist()
            if t != 1:
                raise ValueError("image input requires a static patch grid")
            key = content_hash(pixels, struct.pack("<3i", t, h, w))
            items.append(MMItem(modality="image", hash=key, pad_value=mm_pad_value(key), offsets=[],
                                feature=pixels, model_specific_data={"grid_thw": [t, h, w]}))
        return items

    def prompt_replacement(self, item, start):
        _, h, w = item.model_specific_data["grid_thw"]
        return PromptReplacement([self.image_token_id] * ((h * w) // self.merge**2))
