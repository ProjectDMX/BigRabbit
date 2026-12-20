"""Materialize the forced token selected by a request's thinking budget."""

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.engine.sample import make_device_tensor


def forcing(req: Req) -> bool:
    return req.forced_taken < len(req.forced_ids)


def take_forced(batch: Batch) -> list[int] | None:
    """Each request's forced token for this step (-1: sample), or None when nothing is forced.
    A forcing step emits one token per request, so a batch takes its tokens once: its decode
    input and the verify round that may replace it share them."""
    if batch.forced is None:
        batch.forced = []
        if any(forcing(req) for req in batch.reqs):
            for req in batch.reqs:
                batch.forced.append(req.forced_ids[req.forced_taken] if forcing(req) else -1)
                req.forced_taken += batch.forced[-1] >= 0
    return batch.forced or None


def forced_rows(batch: Batch, device: torch.device) -> torch.Tensor | None:
    rows = take_forced(batch)
    return None if rows is None else make_device_tensor(rows, torch.int32, device)
