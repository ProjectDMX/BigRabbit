"""DFlash2 convolutions and conditional candidate selection.

Adapted from z-lab/dflash@07ebd93db9f472af339b644bb70221ad8428328a.

MIT License
Copyright (c) 2026 Z Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
from torch import nn
from torch.nn import functional as F


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, group_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.base_kernel = nn.Parameter(torch.empty(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * (hidden_size // group_size), bias=False,
        )

    def _convolve(self, hidden, dynamic, base, request_starts):
        if hidden.is_cuda:
            from bigrabbit.kernel.triton.dflash_conv import grouped_dynamic_causal_conv

            return grouped_dynamic_causal_conv(hidden, dynamic, base, request_starts)
        rows, width = hidden.shape
        groups = width // self.group_size
        blocks = hidden.view(rows, groups, self.group_size)
        output = torch.zeros_like(blocks)
        row_ids = torch.arange(rows, device=hidden.device)
        starts = 0 if request_starts is None else request_starts
        for offset in range(self.kernel_size):
            values = blocks
            if offset:
                source = row_ids - offset
                values = blocks[source.clamp_min(0)]
                values = torch.where((source >= starts)[:, None, None], values, 0)
            kernel = base[offset].view(1, groups, self.group_size).to(hidden.dtype)
            output = output + kernel * values
            output = torch.addcmul(output, dynamic[:, offset, :, None], values)
        return output.view_as(hidden)

    def prepare(self, hidden, request_starts):
        dynamic = self.kernel_projection(hidden).view(
            hidden.shape[0], 2, self.kernel_size, hidden.shape[-1] // self.group_size,
        )
        return (
            self._convolve(hidden, dynamic[:, 0], self.base_kernel[0], request_starts),
            dynamic[:, 1],
        )

    def finish(self, hidden, dynamic, request_starts):
        return self._convolve(hidden, dynamic, self.base_kernel[1], request_starts)


class CandidateSelector(nn.Module):
    def __init__(self, config):
        super().__init__()
        rank = int(config.selector_rank)
        self.top_k = int(config.selector_top_k)
        self.predecessor_codebook = nn.Embedding(config.vocab_size, rank)
        self.successor_codebook = nn.Embedding(config.vocab_size, rank)
        self.hidden_projection = nn.Linear(config.hidden_size, rank, bias=False)

    def select(self, hidden, logits, anchor_ids, temperatures, generator=None):
        unary, candidates = torch.topk(logits, self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        predecessor = anchor_ids
        path, q_rows, confidence = [], [], []
        if temperatures is not None:
            greedy = temperatures == 0
            scale = torch.where(greedy, 1, temperatures)[:, None]
        for position in range(hidden.shape[1]):
            scores = unary[:, position] + torch.einsum(
                "br,bkr->bk",
                self.predecessor_codebook(predecessor) * hidden[:, position],
                self.successor_codebook(candidates[:, position]),
            )
            index = scores.argmax(-1)
            q = torch.softmax(scores.float() / (1 if temperatures is None else scale), dim=-1)
            confidence.append(q.max(-1).values)
            if temperatures is not None:
                q = torch.where(greedy[:, None], F.one_hot(index, self.top_k).float(), q)
                index = torch.multinomial(q, 1, generator=generator)[:, 0]
                q_rows.append(q)
            predecessor = candidates[:, position].gather(-1, index[:, None])[:, 0]
            path.append(predecessor)
        return (
            torch.stack(path, dim=1),
            candidates,
            torch.stack(q_rows, dim=1) if q_rows else None,
            torch.stack(confidence, dim=1),
        )
