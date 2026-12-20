"""Qwen3.8-Flash-Next and Qwen4 MoE text towers with GDN, QSA, hyper-connections and PLE."""

from bigrabbit.models.qwen_fp8_experts import expert_bank_format, setup_offload_expert_banks

from .config import parse_config
from .model import Qwen4ExpForCausalLM
from .weight import (
    brw_side_files,
    iter_weights,
    iter_weights_parallel,
    load_nvfp4_expert_sources,
    load_nvfp4_expert_sources_parallel,
    load_ple_table,
)

__all__ = [
    "Qwen4ExpForCausalLM",
    "brw_side_files",
    "expert_bank_format",
    "iter_weights",
    "iter_weights_parallel",
    "load_nvfp4_expert_sources",
    "load_nvfp4_expert_sources_parallel",
    "load_ple_table",
    "parse_config",
    "setup_offload_expert_banks",
]
