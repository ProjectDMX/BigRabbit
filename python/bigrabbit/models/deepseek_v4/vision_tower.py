"""DeepSeek-V4 Vision-Exp and V4.1 share the ViT and 3×3 aligner from inference/vision.py."""

import torch
import torch.nn.functional as F
from torch import nn

from .layers import RMSNorm


class PatchEmbed(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.proj = nn.Linear(3 * vc.patch_size**2, vc.hidden_size)

    def forward(self, patches):
        return self.proj(patches.flatten(1).to(self.proj.weight.dtype))


class Attention(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.heads = vc.num_attention_heads
        self.wqkv = nn.Linear(vc.hidden_size, 3 * vc.hidden_size)
        self.wo = nn.Linear(vc.hidden_size, vc.hidden_size)

    def forward(self, x, cos, sin):
        rows = len(x)
        q, k, v = self.wqkv(x).view(rows, 3, self.heads, -1).unbind(1)

        def rotate(t):
            a, b = t.float().chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(t.dtype)

        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (rotate(q), rotate(k), v))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.wo(y[0].transpose(0, 1).reshape(rows, -1))


class MLP(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.w1 = nn.Linear(vc.hidden_size, 2 * vc.intermediate_size, bias=False)
        self.w2 = nn.Linear(vc.intermediate_size, vc.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.w1(x).chunk(2, -1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.norm1 = RMSNorm(vc.hidden_size)
        self.attn = Attention(vc)
        self.norm2 = RMSNorm(vc.hidden_size)
        self.mlp = MLP(vc)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.rope_dim = vc.hidden_size // vc.num_attention_heads // 2
        self.rope_theta = vc.rope_theta
        self.patch_embed = PatchEmbed(vc)
        self.blocks = nn.ModuleList([Block(vc) for _ in range(vc.num_hidden_layers)])
        self.norm = RMSNorm(vc.hidden_size)

    def forward(self, patches, h, w):
        x = self.patch_embed(patches)
        dims = torch.arange(0, self.rope_dim, 2, dtype=torch.float32, device=x.device)
        inv_freq = 1.0 / self.rope_theta ** (dims / self.rope_dim)
        rows, cols = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device),
                                    indexing="ij")
        angles = (torch.stack((rows, cols), -1).reshape(-1, 2, 1) * inv_freq).flatten(1)
        cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class VisionAligner(nn.Module):
    def __init__(self, vc, dim):
        super().__init__()
        self.ratio = vc.downsample_ratio
        self.w1 = nn.Linear(vc.hidden_size * self.ratio**2, dim)
        self.w2 = nn.Linear(dim, dim)

    def forward(self, x, h, w):
        r = self.ratio
        x = x.view(h, w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -w % r, 0, -h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).T
        return self.w2(F.gelu(self.w1(x)))


def iter_image_weights(model_path, config, device):
    from bigrabbit.runtime.shards import ShardReader

    reader = ShardReader(model_path, device)
    try:
        for name in reader.names():
            if name.startswith(("vision.", "aligner.")) or name in {"image_start", "image_end", "image_newline", "image_pad"}:
                yield f"visual.{name}", reader.get_tensor(name)
        yield "visual.routing_bias", torch.stack([
            reader.get_tensor(f"layers.{i}.ffn.gate.bias_vl") for i in range(config.num_layers)
        ])
    finally:
        reader.close()
