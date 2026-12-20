"""DeepSeek-V4.1 native-resolution grid and learned image delimiters."""

import math
import struct

from bigrabbit.mm import MMItem, mm_pad_value
from bigrabbit.mm.processor import MMProcessor, PromptReplacement, content_hash

from .deepseek_v4_image import patchify


def image_grid(width, height, vc):
    p, cell = vc.patch_size, vc.patch_size * vc.downsample_ratio
    if vc.max_wh_ratio is not None:
        width = min(width, height * vc.max_wh_ratio)
    if width * height < vc.min_pixels:
        scale = math.sqrt(vc.min_pixels / (width * height))
        width, height = int(width * scale), int(height * scale)
    w, h = math.ceil(width / p) * p, math.ceil(height / p) * p
    limit = vc.max_image_tokens
    if math.ceil(h / cell) * (math.ceil(w / cell) + 1) + 2 <= limit:
        return h, w
    aspect = height / width
    cols = math.sqrt((limit - 2) / aspect + 0.25) - 0.5
    rows = cols * aspect
    if cols < 1:
        return (limit - 2) // 2 * cell, cell
    if rows < 1:
        return cell, (limit - 3) * cell
    scale = min(math.floor(cols) * cell / width, math.floor(rows) * cell / height)
    return math.floor(height * scale / p) * p, math.floor(width * scale / p) * p


class DeepseekV41Processor(MMProcessor):
    def __init__(self, hf_config, model_path, mm):
        super().__init__(model_path, mm)
        self.vc = hf_config.vision_config
        self.placeholder = [hf_config.image_token_id]

    def process(self, images):
        items = []
        p = self.vc.patch_size
        for image in images:
            h, w = image_grid(image.width, image.height, self.vc)
            pixels = patchify(image, h, w, p, self.vc.max_wh_ratio)
            grid = [1, h // p, w // p]
            key = content_hash(pixels, struct.pack("<3i", *grid))
            items.append(MMItem("image", key, mm_pad_value(key), [], pixels, {"grid_thw": grid}))
        return items

    def prompt_replacement(self, item, start):
        _, h, w = item.grid_thw
        r = self.vc.downsample_ratio
        # Start/end and the newline after each grid row have their own visual embeddings.
        return PromptReplacement(self.placeholder * (math.ceil(h / r) * (math.ceil(w / r) + 1) + 2))
