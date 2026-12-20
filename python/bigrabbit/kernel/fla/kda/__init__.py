"""KDA chunked prefill: the forward path of ``fla.ops.kda.chunk_kda`` from
flash-linear-attention 329b534 (https://github.com/fla-org/flash-linear-attention, MIT, see
../LICENSE). Kernel bodies are verbatim. Mechanical changes: imports use the existing
``bigrabbit.kernel.fla`` helpers, ``fla_cache_autotune`` is ``triton.autotune`` (what FLA's
default cache mode runs), and ``@dispatch``, autograd/backward, context parallelism and graph
mode are removed. ``chunk_kda`` takes ``A_log``/``dt_bias`` as named keywords and fixes the
chunk size at ``CHUNK_SIZE``."""

from bigrabbit.kernel.fla.kda.chunk import CHUNK_SIZE, chunk_kda

__all__ = ["CHUNK_SIZE", "chunk_kda"]
