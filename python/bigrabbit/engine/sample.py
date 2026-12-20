from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from bigrabbit.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from bigrabbit.core import Batch


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    greedy: torch.Tensor | None = None
    forced: torch.Tensor | None = None  # a row's token instead of a sample (-1: sample)

    def select(self, index) -> "BatchSamplingArgs":
        """The rows ``index`` (a slice or a list) of every per-row tensor."""
        pick = lambda t: None if t is None else t[index]
        return BatchSamplingArgs(pick(self.temperatures), top_k=pick(self.top_k),
                                 top_p=pick(self.top_p), greedy=pick(self.greedy),
                                 forced=pick(self.forced))


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def _sampling_ops():
    from bigrabbit.kernel.backend import is_flashinfer_installed

    if is_flashinfer_installed():
        import flashinfer.sampling as sampling
    else:
        import bigrabbit.kernel.triton.sampling as sampling
    return sampling


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
) -> torch.Tensor:
    sampling = _sampling_ops()
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int

    def prepare(self, batch: Batch, repeats: list[int] | None = None) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        dynamic = batch.query_requests_device
        if repeats is not None and dynamic is None:
            params = [p for p, n in zip(params, repeats, strict=True) for _ in range(n)]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        MIN_P = MIN_T = 1e-6
        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        greedy = (
            make_device_tensor([p.is_greedy for p in params], torch.bool, self.device)
            if any(p.is_greedy for p in params) else None
        )
        if dynamic is not None:
            temperatures, top_k, top_p, greedy = (None if t is None else t.index_select(0, dynamic)
                                                  for t in (temperatures, top_k, top_p, greedy))
        return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p, greedy=greedy)

    def probabilities(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        """The requested distribution, retained for speculative rejection sampling."""
        if args.temperatures is None:
            return torch.zeros_like(logits, dtype=torch.float32).scatter_(
                1, logits.argmax(dim=-1, keepdim=True), 1.0
            )
        sampling = _sampling_ops()
        probs = sampling.softmax(logits.float(), args.temperatures, enable_pdl=is_sm90_supported())
        if args.top_k is not None:
            probs = sampling.top_k_renorm_probs(probs, args.top_k)
        if args.top_p is not None:
            probs = sampling.top_p_renorm_probs(probs, args.top_p)
        if args.greedy is not None:
            greedy = torch.zeros_like(probs).scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
            probs = torch.where(args.greedy[:, None], greedy, probs)
        return probs / probs.sum(dim=-1, keepdim=True)

    @nvtx_annotate("Sampler")
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        with torch.cuda.nvtx.range("Sampler"):
            if args.temperatures is None:  # greedy sampling
                tokens = torch.argmax(logits, dim=-1)
            else:
                tokens = sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)
                if args.greedy is not None:
                    tokens = torch.where(args.greedy, logits.argmax(dim=-1), tokens)
            if args.forced is not None:
                tokens = torch.where(args.forced >= 0, args.forced.to(tokens.dtype), tokens)
            return tokens
