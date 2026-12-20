"""DeepSeek-V4.1-Flash text model: CSA2 attention over shared compressed KV sources,
single-pass mHC, Engram n-gram memory and FP4 routed experts served from the offload cache."""

from .config import DeepseekV41Args, load_args, parse_config
from .model import DeepseekV41ForCausalLM
from .weight import (
    EngramTable,
    expert_tensor_filter,
    iter_weights,
    load_engram_tables,
    resident_tensor_names,
    setup_offload_expert_banks,
)

__all__ = [
    "DeepseekV41Args",
    "DeepseekV41ForCausalLM",
    "EngramTable",
    "expert_tensor_filter",
    "iter_weights",
    "load_args",
    "load_engram_tables",
    "parse_config",
    "resident_tensor_names",
    "setup_offload_expert_banks",
]
