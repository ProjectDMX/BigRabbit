from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import torch

from bigrabbit.core import Batch, Req

if TYPE_CHECKING:
    from bigrabbit.engine import BatchSamplingArgs, ForwardOutput


Indice2D: TypeAlias = tuple[torch.Tensor, torch.Tensor]


class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs | None
    input_tuple: Indice2D | None  # (token_mapping, positions); deferred until SD admission
    write_tuple: Indice2D | None  # (req_mapping, seq_lens or -1)


ForwardData: TypeAlias = "tuple[ForwardInput, ForwardOutput]"


class ForwardOOM(Exception):
    """Only rows owned by the failed forward, without retaining its device tensors."""

    def __init__(self, batch: Batch, riders: Batch | None):
        self.rows = {r: r.device_len if batch.pages_allocated else r.cached_len for r in batch.reqs}
        if riders is not None and riders.pages_allocated:
            self.rows.update((r, r.device_len) for r in riders.reqs)


def prefill_tiles(reqs: list[Req], limit: int):
    """Pack FIFO (request, absolute start, end) ranges; a bidirectional block must fit one tile."""
    tile, rows = [], 0
    for index, req in enumerate(reqs):
        start = req.cached_len
        while start < req.device_len:
            end = min(req.device_len, start + limit - rows)
            image = getattr(req, "mm_input", None)
            if image is not None and image.attention_spans:
                end = image.prefill_end(start, end, limit, 1)
            if end == start and not tile:
                raise ValueError("image block exceeds its admitted execution tile")
            if end > start:
                tile.append((index, start, end))
                rows += end - start
                start = end
            if rows == limit or start < req.device_len:
                yield tile
                tile, rows = [], 0
    if tile:
        yield tile
