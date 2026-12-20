"""Qwen patch-grid images use temporal, row and column decoder positions."""

from bigrabbit.mm.processor import image_positions

from .patch_grid import PatchGridProcessor


class QwenVLMMProcessor(PatchGridProcessor):
    def positions(self, length, items):
        blocks = []
        for item in items:
            ((lo, hi),) = item.offsets
            _, h, w = item.model_specific_data["grid_thw"]
            blocks.append((lo, hi - lo, h // self.merge, w // self.merge))
        return image_positions(length, blocks)
