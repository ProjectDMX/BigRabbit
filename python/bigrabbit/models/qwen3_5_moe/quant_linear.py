"""Re-export of the shared quant-aware dense-linear factories (models/quant_linear.py).

Kept as a module so existing imports stay valid.
"""

from bigrabbit.models.quant_linear import (
    make_col_merged,
    make_col_merged_quant,
    make_replicated,
    make_replicated_quant,
)

__all__ = [
    "make_col_merged_quant",
    "make_replicated_quant",
    "make_replicated",
    "make_col_merged",
]
