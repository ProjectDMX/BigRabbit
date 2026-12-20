"""DeepSeek-V4.1 image embeddings and image-only router weights."""

import torch
from torch import nn

from bigrabbit.models.deepseek_v4.vision_tower import VisionAligner, VisionTransformer


class DeepseekV41Vision(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, vc = config.hidden_size, config.vision_config
        self.vision = VisionTransformer(vc)
        self.aligner = VisionAligner(vc, dim)
        self.image_start = nn.Parameter(torch.empty(dim))
        self.image_end = nn.Parameter(torch.empty(dim))
        self.image_newline = nn.Parameter(torch.empty(dim))
        self.routing_bias = nn.Parameter(torch.empty(config.num_layers, config.num_experts, dtype=torch.float32))

    @torch.inference_mode()
    def forward(self, item):
        _, h, w = item.grid_thw
        x = self.aligner(self.vision(item.feature, h, w), h, w)
        r = self.aligner.ratio
        height, width = (h + r - 1) // r, (w + r - 1) // r
        out = x.new_empty(height * (width + 1) + 2, x.shape[-1])
        out[0], out[-1] = self.image_start, self.image_end
        rows = out[1:-1].view(height, width + 1, -1)
        rows[:, :width] = x.view(height, width, -1)
        rows[:, width] = self.image_newline
        return out
