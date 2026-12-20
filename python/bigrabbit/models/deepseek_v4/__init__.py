"""DeepSeek-V4-Flash support for BigRabbit.

This package ports the official ``inference/model.py`` reference (MLA + CSA/HCA
compressors + Lightning Indexer + manifold-constrained Hyper-Connections) onto
BigRabbit's primitives. The exotic ops are reimplemented as Triton kernels (see
``bigrabbit/kernel/triton/dsv4_*.py``); the routed FP4 experts are served from
BigRabbit's :class:`~bigrabbit.moe.offload_cache.OffloadMoeCache` so only a subset
of experts is resident on the GPU (the framework's core acceleration).

DeepSeek-V4-Flash is a first-class registered model on the shared paged-KV engine:
its window / compressed-attention / compressed-index KV live in DSV4-owned pools
addressed by page tables, and sparse attention is a physical-slot gather (see
:mod:`bigrabbit.attention.dsv4_sparse` and :mod:`bigrabbit.kvcache.dsv4_paged_pool`).
"""

from .args import DeepseekV4Args, load_args
from .config import parse_config
from .model import DeepseekV4ForCausalLM
from .weight import expert_tensor_filter, iter_weights, setup_offload_expert_banks

__all__ = [
    "DeepseekV4Args",
    "load_args",
    "parse_config",
    "DeepseekV4ForCausalLM",
    "iter_weights",
    "setup_offload_expert_banks",
    "expert_tensor_filter",
]
