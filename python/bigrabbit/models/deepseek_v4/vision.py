"""The learned embeddings and decoder routing biases of DeepSeek-V4-Flash-Vision."""

import torch
from torch import nn

from .vision_tower import VisionAligner, VisionTransformer


class DeepseekV4Vision(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_tokens = config.vision_config.max_tokens
        self.vision = VisionTransformer(config.vision_config)
        self.aligner = VisionAligner(config.vision_config, config.hidden_size)
        for name in ("image_start", "image_pad", "image_newline", "image_end"):
            setattr(self, name, nn.Parameter(torch.empty(config.hidden_size, dtype=torch.bfloat16),
                                             requires_grad=False))
        self.routing_bias = nn.Parameter(torch.empty(config.num_layers, config.num_experts, dtype=torch.float32),
                                         requires_grad=False)

    @torch.inference_mode()
    def forward(self, item):
        patches = self.vision(item.feature, *item.grid)
        aligned = self.aligner(patches, *item.grid)
        # Native types 0..4 are START, PAD, IMAGE, NEWLINE, END. Real IMAGE rows come from aligned.
        sentinels = torch.stack((self.image_start, self.image_pad, self.image_pad, self.image_newline, self.image_end))
        return torch.cat((sentinels, aligned)).index_select(0, item.embedding_rows.to(aligned.device))

    def window_bounds(self, ids, positions, block_ends, vocab_size, window):
        # Only START..END sees the whole image. The preceding alignment pads are causal.
        is_start = ids == vocab_size
        span_start = torch.where(is_start, positions, 0).cummax(0).values
        span_end = torch.where(is_start, block_ends, 0).cummax(0).values
        inside = positions < span_end
        first = (positions - window + 1).clamp_min(0)
        first = torch.where(inside, torch.minimum(first, span_start), first)
        last = torch.where(inside, span_end - 1, positions)
        return first, last, window + self.max_tokens
