"""Adapt Transformers patch-grid visual encoders to BigRabbit's model and weight interfaces."""

import torch

from bigrabbit.layers import BaseOP


class PatchGridVision(BaseOP):
    def __init__(self, vc, config_type, model_type):
        config = config_type.from_dict(vc.to_dict(), attn_implementation="sdpa")
        self._tower = model_type(config).eval()

    def state_dict(self, *, prefix="", result=None):
        return self._tower.state_dict(destination=result, prefix=f"{prefix}." if prefix else "")

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        keys = self.state_dict()
        prefix = f"{prefix}." if prefix else ""
        self._tower.load_state_dict({k: state_dict.pop(prefix + k) for k in keys}, assign=True)
        # HF builds these nonpersistent frequencies on CPU before transferring the tower.
        # Computing pow on CUDA instead changes the FP32 table for 72-wide heads.
        rotary = self._tower.rotary_pos_emb
        with torch.device("cpu"):
            rotary = type(rotary)(rotary.dim, rotary.theta)
        self._tower.rotary_pos_emb = rotary.to(self._tower.patch_embed.proj.weight.device)

    @torch.inference_mode()
    def forward(self, item):
        grid = torch.tensor([item.grid_thw], device=item.feature.device)
        return self._tower(item.feature, grid).pooler_output
