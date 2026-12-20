"""Experimental, not supported.

Self drafting: the target model drafts with a few routed experts per token."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.engine.sample import make_device_tensor
from bigrabbit.kernel.triton.speculative_metadata import store_tokens_kernel

from . import DraftResult, empty_draft, proposal_confidence

if TYPE_CHECKING:
    from bigrabbit.engine import Engine
    from bigrabbit.engine.table import TableManager


class SelfDrafter:
    uses_target_state = True
    tensor_parallel = False  # each rank would sample its own drafts

    def __init__(
        self,
        engine: Engine,
        table: TableManager,
        logits: Callable[[Batch], torch.Tensor],
        generator: torch.Generator,
    ) -> None:
        self.engine = engine
        self.table = table
        self.logits = logits
        self.generator = generator

    def snapshot(self) -> dict:
        return {}

    def plan(self, batch: Batch, lengths: list[int], *, window, reserve=None) -> list[int]:
        return reserve(lengths) if reserve is not None else lengths

    def propose(
        self,
        batch: Batch,
        views: list[Req],
        starts: list[int],
        lengths: list[int],
    ) -> DraftResult:
        engine, sampler = self.engine, self.engine.sampler
        if not any(lengths):
            return empty_draft(batch, engine.device)
        steps = max(lengths)
        greedy = all(req.sampling_params.is_greedy for req in batch.reqs)
        draft_probs = (None if greedy else torch.zeros(
            batch.size, steps + 1, sampler.vocab_size, dtype=torch.float32, device=engine.device))
        proposals = torch.zeros(batch.size, steps + 1, dtype=torch.int32, device=engine.device)
        confidence = torch.zeros(batch.size, steps, dtype=torch.float32, device=engine.device)
        staged, segments = [], []
        for step in range(steps):
            selected = [i for i, length in enumerate(lengths) if length > step]
            staged.extend(selected + [views[i].table_idx for i in selected])
            segments.append(2 * len(selected))
        staged = make_device_tensor(staged, torch.int64, engine.device).split(segments)
        for step in range(steps):
            active = [i for i, length in enumerate(lengths) if length > step]
            selected, rows = staged[step].split(len(active))
            draft_reqs = [views[i] for i in active]
            for i in active:
                views[i].cached_len = starts[i] + step - 1
                views[i].device_len = starts[i] + step
            draft = Batch(
                draft_reqs, decode_size=len(draft_reqs),
                draft_experts=engine.config.speculative_draft_experts,
                query_starts_device=batch.query_starts_device[selected] + step,
                query_lengths_device=(torch.ones(len(active), dtype=torch.int32, device=engine.device)
                                      if batch.query_lengths_device is None else
                                      (batch.query_lengths_device[selected] > 0).int()),
            )
            logits = self.logits(draft)
            logits = logits.index_select(0, (draft.query_indptr_device[1:].long() - 1).clamp_min(0))
            if greedy:
                tokens = logits.argmax(-1).to(torch.int32)
                probs, args = None, None
            else:
                args = sampler.prepare(Batch(draft_reqs))
                probs = sampler.probabilities(logits, args)
                tokens = torch.multinomial(probs, 1, generator=self.generator).flatten().to(torch.int32)
                draft_probs[selected, step] = probs
            proposals[selected, step] = tokens
            sampled = args is not None and args.temperatures is not None
            confidence[selected, step] = proposal_confidence(
                logits, tokens, probs if sampled else None, args.greedy if sampled else None)
            store_tokens_kernel[(len(active),)](
                self.table.token_pool, rows, batch.query_starts_device[selected] + step,
                tokens, draft.query_lengths_device, self.table.token_pool.shape[1], 1, 1)
        return DraftResult(proposals, draft_probs, lengths, confidence)
