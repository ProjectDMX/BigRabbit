"""The pixel transform and row-major ViT patch order shared by DeepSeek-V4 and V4.1."""

import numpy as np
import torch
from PIL import ImageOps


def patchify(image, height, width, patch, max_wh_ratio):
    if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
        image = image.resize((width, height))
    else:
        image = ImageOps.pad(image, (width, height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    h, w = height // patch, width // patch
    return x.reshape(3, h, patch, w, patch).permute(1, 3, 0, 2, 4).reshape(h * w, 3, patch, patch).contiguous()
