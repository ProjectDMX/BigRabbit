"""GGUF projections and tables: packed ggml rows multiplied or looked up by llama.cpp's kernels.

A fused projection runs one GEMM per run of parts that share a ggml type (float runs use the
model dtype); its state-dict leaves are ``weight``, ``weight_1``, ... in that order, as
``models.gguf.tensors.fused`` yields them.
"""

from __future__ import annotations

from typing import Sequence

import torch

from bigrabbit.distributed import DistributedCommunicator, get_tp_info
from bigrabbit.models.gguf.types import Segment, is_quantized, pad_rows, row_bytes, segment_param, segments

from .base import BaseOP
from .embedding import ParallelLMHead, VocabParallelEmbedding, gather_vocab_logits


def _apply(segs: list[Segment], weights: Sequence[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    from bigrabbit.kernel import ggml

    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    y = torch.empty(m, sum(s.rows for s in segs), dtype=x.dtype, device=x.device)
    # every segment reads the same x: quantize it once for all the vector-kernel segments, unless
    # the kernel that produced x already wrote its q8_1 rows
    # an attribute of the tensor object: a view, reshape or copy in between drops it (quantized here then)
    xq = getattr(x, "ggml_q8_1", None)
    vector = sum(is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, m) for s in segs)
    if xq is None and vector > 1:
        xq = ggml.quantize_q8_1(x2)
    for s, w in zip(segs, weights):
        out = y[:, s.out_start: s.out_start + s.rows]
        if is_quantized(s.ggml_type):
            ggml.mul_mat(w[: s.rows], s.ggml_type, x2, out=out, xq=xq)
        else:
            torch.mm(x2, w.t(), out=out)
    return y.reshape(*x.shape[:-1], y.shape[-1])


class GgmlLinear(BaseOP):
    """A (fused) projection over packed ggml rows; ``output_sizes`` / ``part_types`` per part.
    ``reduce``: a row-parallel projection that sums the TP ranks' partial outputs."""

    def __init__(self, in_features: int, output_sizes: Sequence[int], part_types: Sequence[int],
                 reduce: bool = False):
        self._comm = DistributedCommunicator() if reduce and get_tp_info().size > 1 else None
        self._segments = segments(tuple(part_types), tuple(output_sizes))
        for i, s in enumerate(self._segments):
            if is_quantized(s.ggml_type):
                shape = (s.rows + pad_rows(s.ggml_type, in_features), row_bytes(s.ggml_type, in_features))
                setattr(self, segment_param(i), torch.empty(shape, dtype=torch.uint8))
            else:
                setattr(self, segment_param(i), torch.empty(s.rows, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _apply(self._segments, [getattr(self, segment_param(i)) for i in range(len(self._segments))], x)
        return y if self._comm is None else self._comm.all_reduce(y)


class GgmlEmbedding(VocabParallelEmbedding):
    """A packed token table: each looked-up row is decoded by ggml ``get_rows``. Under TP a rank
    holds its ``vocab_range`` rows and the ranks' rows are summed."""

    def __init__(self, num_embeddings: int, embedding_dim: int, ggml_type: int):
        super().__init__(num_embeddings, embedding_dim)
        self._output_dtype = self.weight.dtype
        self._ggml_type, self._dim = ggml_type, embedding_dim
        self.weight = torch.empty(self.num_embeddings_tp + pad_rows(ggml_type, embedding_dim),
                                  row_bytes(ggml_type, embedding_dim), dtype=torch.uint8)

    def set_placement(self, placement: str) -> None:
        # a pinned packed table is read in place by get_rows, like the bf16 one by indexing
        if placement not in ("gpu", "host"):
            raise ValueError("embedding placement must be gpu or host")
        self._placement = placement

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        placement, self._placement = self._placement, "gpu"
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        if placement == "host":
            from bigrabbit.kernel import _vmm
            from bigrabbit.kernel.pinned import alloc_pinned_tensor, device_ptr

            host = alloc_pinned_tensor(*self.weight.shape, dtype=self.weight.dtype)
            host.copy_(self.weight)
            self._host_weight = host
            self.weight = _vmm.view(device_ptr(host), list(host.shape), list(host.stride()),
                                    host.dtype, torch.cuda.current_device())
        self._placement = placement

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from bigrabbit.kernel import ggml

        ids = x.reshape(-1).to(torch.int32)
        if self.tp_size == 1:
            return ggml.get_rows(self.weight, self._ggml_type, self._dim, ids,
                                 dtype=self._output_dtype).view(*x.shape, self._dim)
        start, count = self.vocab_range
        ids = ids - start
        mine = (ids >= 0) & (ids < count)
        rows = ggml.get_rows(self.weight, self._ggml_type, self._dim, torch.where(mine, ids, 0),
                             dtype=self._output_dtype)
        return self._comm.all_reduce(rows * mine.unsqueeze(1)).view(*x.shape, self._dim)


class GgmlLMHead(ParallelLMHead):
    """The output head over packed rows (its own, or the tied ``GgmlEmbedding``'s)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, ggml_type: int,
                 tied_embedding: GgmlEmbedding | None = None):
        super().__init__(num_embeddings, embedding_dim, tie_word_embeddings=tied_embedding is not None,
                         tied_embedding=tied_embedding)
        self._segments = [Segment(ggml_type, 0, 1, 0, self.num_embeddings_tp)]
        if tied_embedding is None:
            self.weight = torch.empty(self.num_embeddings_tp + pad_rows(ggml_type, embedding_dim),
                                      row_bytes(ggml_type, embedding_dim), dtype=torch.uint8)

    def forward_selected(self, x: torch.Tensor, rows: int | None = None) -> torch.Tensor:
        """Logits of rows already selected as one output position per request; ``rows``: only
        the first that many vocabulary rows (a draft head; single rank only)."""
        weight = (self.tied_embedding or self).weight
        # like ParallelLMHead, a draft head under TP scores the whole head
        segs = (self._segments if rows is None or self.tp_size > 1
                else [Segment(self._segments[0].ggml_type, 0, 1, 0, rows)])
        logits = _apply(segs, [weight], x)
        return logits if self.tp_size == 1 else gather_vocab_logits(self._comm, logits, self.tp_size, self.num_embeddings)


def swap_module(model: BaseOP, path: str, module: BaseOP) -> None:
    """Replace the submodule at dotted ``path`` (e.g. ``model.layers.3.self_attn.o_proj``)."""
    parent_path, _, leaf = path.rpartition(".")
    parent = model
    for name in parent_path.split(".") if parent_path else ():
        parent = parent.op_list[int(name)] if name.isdigit() else getattr(parent, name)
    setattr(parent, leaf, module)


__all__ = ["GgmlEmbedding", "GgmlLMHead", "GgmlLinear", "swap_module"]
