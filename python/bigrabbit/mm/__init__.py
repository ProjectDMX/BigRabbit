"""Image inputs shared by tokenizer workers and engine ranks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


def mm_pad_value(item_hash: int) -> int:
    """Negative radix key for an image row, outside the language model's vocabulary."""
    return -1 - item_hash


@dataclass
class MMItem:
    modality: str
    hash: int
    pad_value: int
    offsets: list[list[int]]
    feature: torch.Tensor | None
    model_specific_data: dict[str, Any] = field(default_factory=dict)
    embeddings: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        data = self.__dict__.get("model_specific_data", {})
        if name in data:
            return data[name]
        raise AttributeError(name)

    @property
    def num_tokens(self) -> int:
        return sum(end - start for start, end in self.offsets)


@dataclass
class ImagePrompt:
    items: list[MMItem]
    mrope_positions: torch.Tensor | None
    mrope_delta: int
    attention_spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def largest_block(self) -> int:
        """Rows of the largest bidirectional image block, which one prefill must hold whole."""
        return max((stop - start for start, stop in self.attention_spans), default=0)

    def block_at(self, start: int) -> int:
        """Rows of the bidirectional image block beginning at ``start``; 0 when none does."""
        return next((stop - lo for lo, stop in self.attention_spans if lo == start), 0)

    def chunk_end(self, end: int, alignment: int = 1) -> int:
        """A bidirectional image is one attention block and cannot end at a chunk boundary inside it."""
        for start, stop in reversed(self.attention_spans):
            if start < end < stop:
                end = start // alignment * alignment
        return end

    def prefill_end(self, start: int, end: int, limit: int, alignment: int) -> int:
        """Respect ordinary alignment except at an image boundary, where the compressor carries its partial page."""
        aligned = end // alignment * alignment
        for lo, hi in self.attention_spans:
            if hi <= start:
                continue
            if lo >= end:
                break
            if hi > end or hi - lo > limit:
                return lo
            if lo <= aligned < hi or end == hi:
                aligned = hi
        return aligned

    def positions(self, start: int, end: int) -> torch.Tensor:
        """Three-axis coordinates of an arbitrary slice of the prompt and its continuation."""
        axes = self.mrope_positions
        if axes is None or start >= axes.size(1):
            return torch.arange(start + self.mrope_delta, end + self.mrope_delta,
                                dtype=torch.int32).expand(3, -1)
        prompt = axes[:, start:end]
        if end <= axes.size(1):
            return prompt
        return torch.cat((prompt, self.positions(axes.size(1), end)), dim=1)

    def prefix_ids(self, ids: torch.Tensor) -> torch.Tensor:
        keys = ids.long()
        for item in self.items:
            for start, end in item.offsets:
                keys[start:end] = item.pad_value
        return keys
