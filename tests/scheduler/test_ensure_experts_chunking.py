import torch

from bigrabbit.moe import offload_kernels
from bigrabbit.moe.offload_cache import OffloadMoeCache


def _cache() -> OffloadMoeCache:
    cache = object.__new__(OffloadMoeCache)
    cache.collect_decode_freq = False
    cache.decode_freq = [torch.zeros(16, dtype=torch.long)]
    return cache


