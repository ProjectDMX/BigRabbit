from dataclasses import dataclass

import torch


@dataclass
class DraftResult:
    tokens: torch.Tensor
    probabilities: torch.Tensor | None
    lengths: list[int]
    confidence: torch.Tensor
    # The drafter's own history for this round: ``commit(retained)`` with the target's state.
    history: object | None = None


def empty_draft(batch, device, history=None):
    return DraftResult(torch.zeros(batch.size, 1, dtype=torch.int32, device=device), None,
                       [0] * batch.size, torch.empty(batch.size, 0, device=device), history)


def proposal_confidence(logits, tokens, probabilities, greedy=None):
    """Greedy token probability or the sampling distribution's peak before the draw.

    Gating sampling rows by the drawn token would condition q and bias rejection sampling.
    """
    chosen = tokens.long().unsqueeze(1)
    if probabilities is not None:
        q = probabilities.amax(-1)
        if greedy is None:
            return q
    raw = (logits.float().gather(1, chosen).flatten() - logits.float().logsumexp(-1)).exp()
    return raw if probabilities is None else torch.where(greedy, raw, q)


def store_drafts(token_pool, batch, tokens, lengths):
    """Each request's drafts into its token row after its query start; padding rows write none."""
    import triton  # local: this package must not pull bigrabbit.engine in at import time
    from bigrabbit.engine.sample import make_device_tensor
    from bigrabbit.kernel.triton.speculative_metadata import store_tokens_kernel

    width = tokens.shape[1]
    tables, counts = make_device_tensor([req.table_idx for req in batch.reqs] + lengths,
                                        torch.int32, tokens.device).split(batch.size)
    if batch.query_lengths_device is not None:
        counts = counts * (batch.query_lengths_device > 0).int()
    store_tokens_kernel[(batch.size,)](token_pool, tables, batch.query_starts_device, tokens, counts,
                                       token_pool.shape[1], width, triton.next_power_of_2(width))
