from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from bigrabbit.core import Batch, Req

from .decode import DecodeManager
from .prefill import ChunkedReq, PrefillManager


@dataclass
class LegacyBatchComposer:
    """Original scheduler policy: run available prefill before decode."""

    prefill_manager: PrefillManager
    decode_manager: DecodeManager

    def schedule_next_batch(self, token_budget: int) -> Batch | None:
        return (
            self.prefill_manager.schedule_next_batch(token_budget)
            or self.decode_manager.schedule_next_batch()
        )


@dataclass
class DecodeBatchSelector:
    """Fairly select decode requests that fit a shared query-token budget."""

    cursor: int = 0

    def select(
        self, decode_batch: Batch | None, token_budget: int
    ) -> tuple[list[Req], int]:
        if decode_batch is None or not decode_batch.reqs:
            return [], 0

        reqs = decode_batch.reqs
        total_tokens = sum(req.extend_len for req in reqs)
        if total_tokens <= token_budget:
            return list(reqs), total_tokens

        start = self.cursor % len(reqs)
        selected: list[Req] = []
        selected_tokens = 0
        for offset in range(len(reqs)):
            req = reqs[(start + offset) % len(reqs)]
            if selected_tokens + req.extend_len <= token_budget:
                selected.append(req)
                selected_tokens += req.extend_len
        self.cursor = (start + 1) % len(reqs)
        return selected, selected_tokens


def compose_mixed_batch(
    decode_reqs: list[Req], prefill_batch: Batch | None
) -> Batch | None:
    """Build one mixed batch while preserving prefill admission accounting."""
    prefill_reqs = prefill_batch.reqs if prefill_batch is not None else []
    if not decode_reqs and not prefill_reqs:
        return None

    batch = Batch(
        reqs=[*decode_reqs, *prefill_reqs],
        decode_size=len(decode_reqs),
    )
    if prefill_batch is not None:
        batch.log_new_tokens = prefill_batch.log_new_tokens
        batch.log_cached_tokens = prefill_batch.log_cached_tokens
        batch.prompt_admissions = prefill_batch.prompt_admissions
    return batch


def direct_prefill_batch_is_eligible(
    batch: Batch,
    *,
    token_budget: int,
    continuation_uids: Collection[int],
) -> bool:
    """Reject paths whose wave-specific continuation semantics must be retained."""
    if not batch.has_prefill:
        return False
    if sum(req.extend_len for req in batch.reqs) > token_budget:
        return False
    admitted_uids = {uid for uid, _, _ in batch.prompt_admissions}
    return all(
        not isinstance(req, ChunkedReq)
        and req.uid not in continuation_uids
        and req.uid in admitted_uids
        for req in batch.prefill_reqs
    )


__all__ = [
    "DecodeBatchSelector",
    "LegacyBatchComposer",
    "compose_mixed_batch",
    "direct_prefill_batch_is_eligible",
]
