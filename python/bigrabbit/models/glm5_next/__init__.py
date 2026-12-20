"""GLM-5.3-Flash (model_type glm5_next), served text-only: 34 KDA + 11 MLA/DSA layers on four mHC
residual streams, three NVFP4 dense MLP layers, then 42 MoE layers of 288 NVFP4 routed experts
(top-8) plus a BF16 shared expert, and one BF16 MTP layer."""

from .config import parse_config
from .model import Glm5NextForCausalLM
from .weight import (
    iter_mtp_weights,
    iter_weights,
    load_nvfp4_expert_sources,
    load_nvfp4_expert_sources_parallel,
)

__all__ = [
    "Glm5NextForCausalLM",
    "iter_mtp_weights",
    "iter_weights",
    "load_nvfp4_expert_sources",
    "load_nvfp4_expert_sources_parallel",
    "parse_config",
]
