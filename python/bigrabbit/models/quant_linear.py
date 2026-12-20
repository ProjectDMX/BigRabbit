"""Quant-aware dense-linear factories, used by the models that serve quantized
dense projections (qwen3_5_moe).

Maps the resolved precision to the right ``BaseOP`` linear: an explicit public plan
(``dense_precision`` "fp8" or "bf16", see ``bigrabbit.quant.dense``) decides outright; under
"source" the checkpoint's ``attn_quant`` does for attention + GatedDeltaNet projections:
block-FP8, per-tensor-FP8 and NVFP4 implementations live under ``bigrabbit.kernel.triton``;
the bf16 fallback is the framework's TP-aware ``bigrabbit.layers``. Only the *dispatch*
(config -> layer class) lives here.
"""

from __future__ import annotations


def make_col_merged_quant(attn_quant: str, in_f: int,
                          output_sizes: list[int], has_bias: bool = False,
                          dense_precision: str = "source"):
    """Column-merged linear for a dense projection: block-fp8 / per-tensor-fp8 / nvfp4 / bf16."""
    if dense_precision == "fp8":
        from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorColMerged

        return Fp8PerTensorColMerged(in_f, output_sizes, has_bias)
    if dense_precision == "bf16":
        from bigrabbit.layers import LinearColParallelMerged

        return LinearColParallelMerged(in_f, output_sizes, has_bias=has_bias)
    if attn_quant == "fp8_block":
        from bigrabbit.kernel.triton.fp8_block_linear import Fp8BlockColMerged

        return Fp8BlockColMerged(in_f, output_sizes, has_bias)
    if attn_quant == "fp8_pertensor":
        from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorColMerged

        return Fp8PerTensorColMerged(in_f, output_sizes, has_bias)
    if attn_quant == "nvfp4":  # compressed-tensors W4A16 attention (q/k/v fused)
        from bigrabbit.kernel.triton.nvfp4_linear import Nvfp4DenseColMerged

        return Nvfp4DenseColMerged(in_f, output_sizes, has_bias)
    from bigrabbit.layers import LinearColParallelMerged

    return LinearColParallelMerged(in_f, output_sizes, has_bias=has_bias)


def make_replicated_quant(attn_quant: str, in_f: int, out_f: int,
                          has_bias: bool = False, dense_precision: str = "source"):
    """Replicated linear for a dense projection: block-fp8 / per-tensor-fp8 / nvfp4 / bf16."""
    if dense_precision == "fp8":
        from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorLinear

        return Fp8PerTensorLinear(in_f, out_f, has_bias)
    if dense_precision == "bf16":
        from bigrabbit.layers import LinearReplicated

        return LinearReplicated(in_f, out_f, has_bias=has_bias)
    if attn_quant == "fp8_block":
        from bigrabbit.kernel.triton.fp8_block_linear import Fp8BlockLinear

        return Fp8BlockLinear(in_f, out_f, has_bias)
    if attn_quant == "fp8_pertensor":
        from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorLinear

        return Fp8PerTensorLinear(in_f, out_f, has_bias)
    if attn_quant == "nvfp4":  # compressed-tensors W4A16 attention o_proj / GDN out_proj
        from bigrabbit.kernel.triton.nvfp4_linear import Nvfp4DenseLinear

        return Nvfp4DenseLinear(in_f, out_f, has_bias)
    from bigrabbit.layers import LinearReplicated

    return LinearReplicated(in_f, out_f, has_bias=has_bias)


def make_row_parallel_quant(attn_quant: str, in_f: int, out_f: int, has_bias: bool = False,
                            dense_precision: str = "source", reduce: bool = True):
    """Row-parallel linear for a dense projection whose input is TP-sharded (``o_proj``, GDN
    ``out_proj``, a shared expert's ``down``): per-row FP8 under ``fp8``, else the bf16
    ``LinearRowParallel`` (``reduce=False``: the caller sums the ranks). The checkpoint-quant
    classes (block-FP8, per-tensor-FP8, NVFP4) stay TP=1-only and are what TP=1 returns."""
    if dense_precision == "fp8":
        from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8PerTensorRowParallel

        return Fp8PerTensorRowParallel(in_f, out_f, has_bias, reduce=reduce)
    if dense_precision != "bf16" and attn_quant in ("fp8_block", "fp8_pertensor", "nvfp4"):
        from bigrabbit.distributed import get_tp_info

        if get_tp_info().size > 1:
            raise NotImplementedError(f"{attn_quant} dense projections serve at TP=1 only")
        return make_replicated_quant(attn_quant, in_f, out_f, has_bias, dense_precision)
    from bigrabbit.layers import LinearRowParallel

    return LinearRowParallel(in_f, out_f, has_bias=has_bias, reduce=reduce)


def make_row_parallel(config, in_f: int, out_f: int, has_bias: bool = False, reduce: bool = True):
    """Config-driven row-parallel linear (see ``make_row_parallel_quant``)."""
    return make_row_parallel_quant(
        config.attn_quant, in_f, out_f, has_bias, getattr(config, "dense_precision", "source"),
        reduce,
    )


def make_replicated(config, in_f: int, out_f: int, has_bias: bool = False):
    """Config-driven replicated linear: ``Fp8BlockLinear`` under block-fp8, ``Fp8PerTensorLinear``
    under per-tensor-fp8 attention, ``Nvfp4DenseLinear`` under nvfp4, else ``LinearReplicated``."""
    return make_replicated_quant(
        config.attn_quant, in_f, out_f, has_bias, getattr(config, "dense_precision", "source"),
    )


def make_col_merged(config, in_f: int, output_sizes: list[int], has_bias: bool = False):
    """Config-driven column-merged linear: ``Fp8BlockColMerged`` under block-fp8,
    ``Fp8PerTensorColMerged`` under per-tensor-fp8 attention, ``Nvfp4DenseColMerged`` under
    nvfp4, else ``LinearColParallelMerged``."""
    return make_col_merged_quant(
        config.attn_quant, in_f, output_sizes, has_bias, getattr(config, "dense_precision", "source"),
    )


def make_lm_head(config, embed_tokens):
    """The output head for the resolved dense precision: per-row FP8 under ``fp8``, else the
    bf16 ``ParallelLMHead`` (tied to ``embed_tokens`` when the checkpoint ties them)."""
    if getattr(config, "dense_precision", "source") == "fp8":
        from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8LMHead

        assert not config.tie_word_embeddings, "FP8 lm_head assumes untied embeddings"
        return Fp8LMHead(config.vocab_size, config.hidden_size)
    from bigrabbit.layers import ParallelLMHead

    return ParallelLMHead(
        num_embeddings=config.vocab_size,
        embedding_dim=config.hidden_size,
        tie_word_embeddings=config.tie_word_embeddings,
        tied_embedding=embed_tokens if config.tie_word_embeddings else None,
    )


__all__ = [
    "make_col_merged_quant",
    "make_replicated_quant",
    "make_row_parallel_quant",
    "make_row_parallel",
    "make_replicated",
    "make_col_merged",
    "make_lm_head",
]
