"""BigRabbit Weight (BRW) checkpoint: a unified, O_DIRECT-friendly on-disk weight format.

See :mod:`bigrabbit.checkpoint.brw` for the format and :mod:`bigrabbit.checkpoint.convert`
for the safetensors -> BRW converter (also exposed as ``br checkpoint``).
"""

from .brw import (
    BRWReader,
    BRWWriter,
    is_brw_checkpoint,
    iter_brw_weights,
    load_brw_banks,
)
from .convert import convert_checkpoint

__all__ = [
    "BRWReader", "BRWWriter", "is_brw_checkpoint",
    "iter_brw_weights", "load_brw_banks", "convert_checkpoint",
]
