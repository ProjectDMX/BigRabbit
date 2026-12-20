"""DeepSeek-V4's position-dependent image token blocks."""

import math
import struct

from bigrabbit.mm import MMItem, mm_pad_value
from bigrabbit.mm.processor import MMProcessor, PromptReplacement, content_hash
from bigrabbit.utils import load_checkpoint_module

from .deepseek_v4_image import patchify

# The V4 tokenizer's <｜deepseek_image｜>. Its expanded block uses vocab_size + the native type.
IMAGE_TOKEN_ID = 129264


class DeepseekV4MMProcessor(MMProcessor):
    placeholder = [IMAGE_TOKEN_ID]

    def __init__(self, hf_config, model_path, mm):
        super().__init__(model_path, mm)
        self.config = hf_config
        self.native = load_checkpoint_module(model_path, "inference/image_processor.py")

    def process(self, images):
        cfg = self.config
        patch = cfg.vision_patch_size
        items = []
        for image in images:
            width, height = image.size
            if cfg.vision_max_wh_ratio is not None:
                width = min(width, height * cfg.vision_max_wh_ratio)
            if width * height < cfg.vision_min_pixels:
                scale = math.sqrt(cfg.vision_min_pixels / (width * height))
                width, height = int(width * scale), int(height * scale)
            llm_h, llm_w, height, width = self.native.safe_resize(
                height, width, math.ceil(height / patch) * patch, math.ceil(width / patch) * patch,
                patch, cfg.vision_downsample_ratio, cfg.vision_max_n_token,
            )
            pixels = patchify(image, height, width, patch, cfg.vision_max_wh_ratio)
            grid = (height // patch, width // patch)
            key = content_hash(pixels, struct.pack("<2I", *grid))
            items.append(MMItem("image", key, mm_pad_value(key), [], pixels,
                                {"grid": grid, "llm_grid": (llm_h, llm_w)}))
        return items

    def prompt_replacement(self, item, start):
        types, patch_order = self.native.build_image_block(*item.llm_grid, start)
        # First five rows are the native sentinel table; the aligner's rows follow it.
        rows = types.clone()
        rows[types == self.native.IMAGE] = 5 + patch_order
        item.model_specific_data["embedding_rows"] = rows
        first = (types == self.native.IMAGE_START).nonzero().item()
        return PromptReplacement((self.config.vocab_size + types).tolist(), attention_span=(first, len(types)))
