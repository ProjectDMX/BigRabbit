from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from bigrabbit.core import get_global_ctx
from bigrabbit.distributed import DistributedCommunicator, get_tp_info
from bigrabbit.utils import div_ceil, nvtx_annotate

from .base import BaseOP, _concat_prefix


class VocabParallelEmbedding(BaseOP):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        tp_info = get_tp_info()
        tp_rank = tp_info.rank
        self.tp_size = tp_info.size
        self.num_embeddings = num_embeddings
        self.num_embeddings_tp = div_ceil(num_embeddings, self.tp_size)
        start_idx = self.num_embeddings_tp * tp_rank
        finish_idx = min(start_idx + self.num_embeddings_tp, num_embeddings)
        self.vocab_range = (start_idx, finish_idx - start_idx)
        self.weight = torch.empty(self.num_embeddings_tp, embedding_dim)
        self._comm = DistributedCommunicator()
        self._placement = "gpu"
        self._loaded = False
        self._host_weight: torch.Tensor | None = None

    def set_placement(self, placement: str) -> None:
        """Select storage before loading; host preserves an ordinary BF16 table exactly."""
        if placement not in ("gpu", "host"):
            raise ValueError("embedding placement must be gpu or host")
        if self._loaded:
            raise RuntimeError("embedding placement must be selected before loading weights")
        if placement == "host" and self.weight.dtype != torch.bfloat16:
            raise ValueError("host embedding placement requires BF16 weights")
        self._placement = placement

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        if self._placement == "host":
            weight = state_dict[_concat_prefix(prefix, "weight")]
            if weight.dtype != torch.bfloat16:
                raise ValueError("host embedding placement requires BF16 weights")
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        if self._placement == "host":
            from bigrabbit.kernel import _vmm
            from bigrabbit.kernel.pinned import alloc_pinned_tensor, device_ptr

            host = alloc_pinned_tensor(*self.weight.shape, dtype=self.weight.dtype)
            host.copy_(self.weight)
            # The view owns no storage. Keep the pinned table with the component, which
            # outlives every graph that calls this embedding (including shared MTP use).
            self._host_weight = host
            self.weight = _vmm.view(device_ptr(host), list(host.shape), list(host.stride()),
                                    host.dtype, torch.cuda.current_device())
        self._loaded = True

    @nvtx_annotate("Embedding")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from bigrabbit.kernel import indexing

        y = indexing(
            weights=self.weight,
            indices=x,
            vocab_range=self.vocab_range if self.tp_size > 1 else None,
        )

        if self.tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        tie_word_embeddings: bool = False,
        tied_embedding: VocabParallelEmbedding | None = None,
    ):
        super().__init__(num_embeddings, embedding_dim)
        self.bias = torch.empty(self.num_embeddings_tp) if bias else None
        self.tied_embedding = tied_embedding
        assert (tied_embedding is not None) == tie_word_embeddings

    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not self.tied_embedding:
            return super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        else:
            # pop the lm_head.weights and lm_head.bias if they exist
            possible_weight = f"{prefix}.weight"
            possible_bias = f"{prefix}.bias"
            if possible_weight in state_dict:
                state_dict.pop(possible_weight)
            if possible_bias in state_dict:
                state_dict.pop(possible_bias)

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        if not self.tied_embedding:
            return super().state_dict(prefix=prefix, result=result)
        return {} if result is None else result

    @nvtx_annotate("LMHead")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        if batch.uses_extend_path and not batch.is_speculative_verify:
            indices = batch.attn_metadata.get_last_indices(batch.size)
            x = x[indices].contiguous()
            del indices

        return self.forward_selected(x)

    def forward_selected(self, x: torch.Tensor, rows: int | None = None) -> torch.Tensor:
        """Project rows already selected as one output position per request; ``rows``: only the
        first that many vocabulary rows (a draft head; single rank only)."""
        module = self.tied_embedding or self
        if rows is not None and self.tp_size == 1:
            return F.linear(x, module.weight[:rows], None if self.bias is None else self.bias[:rows])
        logits = F.linear(x, module.weight, self.bias)
        if self.tp_size == 1:
            return logits
        return gather_vocab_logits(self._comm, logits, self.tp_size, self.num_embeddings)


def gather_vocab_logits(comm: DistributedCommunicator, logits: torch.Tensor, tp_size: int,
                        num_embeddings: int) -> torch.Tensor:
    """Every rank's ``[bs, vocab/tp]`` logits gathered to ``[bs, vocab]`` in rank order."""
    input_shape = logits.shape
    output_tensor = comm.all_gather(logits)

    if input_shape[0] == 1:
        return output_tensor.view(1, -1)[:, :num_embeddings]

    output_tensor = output_tensor.view((tp_size,) + input_shape)
    output_tensor = output_tensor.permute(1, 0, 2).contiguous()
    output_tensor = output_tensor.reshape(input_shape[:1] + (tp_size * input_shape[1],))
    return output_tensor[:, :num_embeddings]
