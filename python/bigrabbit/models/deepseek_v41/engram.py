"""DeepSeek-V4.1 Engram: hashed n-gram memory gated into the residual streams.

Port of the official ``inference/engram.py`` (hashing) and ``inference/model.py``
``Engram`` (injection). Per token and Engram layer: the current token and up to
``max_ngram_size - 1`` before it form 2..max-grams, each hashed by ``n_heads`` heads into its
own prime-sized bucket range of the layer's table; the fetched FP8 rows are projected to one
key per residual stream plus a shared value, and each stream adds the value scaled by a
signed-sqrt sigmoid gate of its normalized dot product with its key. The hash is the model's
table addressing, not a checksum.
"""

from __future__ import annotations

import numpy as np
import torch
from sympy import isprime
from torch import nn

from bigrabbit.models.deepseek_v4.layers import Linear

from .config import DeepseekV41Args


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse
    together; returns the lookup and the compressed vocab size (every hash multiplier derives
    from it)."""
    from tokenizers import Regex, normalizers

    # a private-use char keeps a token that is exactly one space from collapsing to "" under
    # Strip() and merging with unrelated tokens
    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    # the raw Rust tokenizer, as training decodes (no clean_up_tokenization_spaces)
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:  # a partial UTF-8 byte token: keyed by its raw form
            key = backend.id_to_token(token_id)
        else:
            key = normalizer.normalize_str(text) or text
        lookup[token_id] = key_to_new.setdefault(key, len(key_to_new))
    return lookup, len(key_to_new)


def _primes(args: DeepseekV41Args) -> list[list[list[int]]]:
    """``[layer][n-gram size][head]`` bucket moduli: primes drawn in order above
    ``engram_vocab_size - 1`` and never reused, so the bucket ranges are disjoint."""
    seen: set[int] = set()
    out = []
    for _ in args.engram_layer_ids:
        per_ngram = []
        for _ in range(args.engram_max_ngram_size - 1):
            sizes, current = [], args.engram_vocab_size - 1
            for _ in range(args.engram_n_heads):
                current += 1
                while not isprime(current) or current in seen:
                    current += 1
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        out.append(per_ngram)
    return out


def _multipliers(args: DeepseekV41Args, vocab_size: int) -> np.ndarray:
    """One odd multiplier per (layer, lookback) from a per-layer RNG, bounded so that
    ``token_id * multiplier`` cannot overflow int64."""
    bound = max(1, (np.iinfo(np.int64).max // vocab_size) // 2)
    return np.stack([
        np.random.default_rng(10007 * layer).integers(
            low=0, high=bound, size=(args.engram_max_ngram_size,), dtype=np.int64) * 2 + 1
        for layer in args.engram_layer_ids
    ])


class EngramHash:
    """Global table rows of the n-grams ending at each token, for every Engram layer."""

    def __init__(self, args: DeepseekV41Args, tokenizer, device: torch.device) -> None:
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        if vocab_size != args.engram_compressed_vocab_size:
            raise ValueError(
                f"the tokenizer compresses to {vocab_size} ids; the Engram tables were hashed "
                f"over {args.engram_compressed_vocab_size}"
            )
        primes = _primes(args)
        for layer, rows, per_layer in zip(args.engram_layer_ids, args.engram_num_embeddings, primes):
            if sum(map(sum, per_layer)) != rows:
                raise ValueError(f"Engram layer {layer}: the bucket ranges cover "
                                 f"{sum(map(sum, per_layer))} rows, the table has {rows}")
        self.max_ngram = args.engram_max_ngram_size
        self.pad_id = token_map[args.engram_pad_id]
        self.token_map = torch.tensor(token_map, dtype=torch.int64, device=device)
        self.multipliers = torch.from_numpy(_multipliers(args, vocab_size)).to(device)  # [L, n]
        self.primes = torch.tensor(primes, dtype=torch.int64, device=device)  # [L, n-1, heads]
        flat = self.primes.flatten(1)
        self.offsets = flat.cumsum(1) - flat  # each (n-gram, head) range's first row

    def row_ids(self, window: torch.Tensor) -> torch.Tensor:
        """``window`` ``[T, max_ngram]`` raw token ids, newest first (``window[:, s]`` is the
        token ``s`` positions back, ``-1`` before the sequence start) -> int64
        ``[T, n_layers, (max_ngram - 1) * n_heads]`` table rows."""
        tokens = torch.where(window < 0, self.pad_id, self.token_map[window.clamp_min(0)])
        products = tokens.unsqueeze(1) * self.multipliers  # [T, L, n]
        # XOR the multiplied ids one lookback at a time: after step i the running value is
        # the hash of the (i+1)-gram, reduced into each head's prime-sized range
        rolling, hashes = products[..., 0], []
        for i in range(1, self.max_ngram):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class Engram(nn.Module):
    """Gates the n-gram lookup into each of the ``hc_mult`` residual streams. The table is
    attached after loading (:class:`~bigrabbit.layers.host_table.PinnedUVATable`)."""

    def __init__(self, args: DeepseekV41Args, layer_id: int) -> None:
        super().__init__()
        self.index = args.engram_layer_ids.index(layer_id)
        self.dim = args.dim
        self.hc_mult = args.hc_mult
        self.eps = args.norm_eps
        n_rows = (args.engram_max_ngram_size - 1) * args.engram_n_heads
        self.wkv = Linear(n_rows * args.engram_head_dim, args.dim * (args.hc_mult + 1), block=32)
        self.q_weight = nn.Parameter(torch.empty(args.hc_mult, args.dim, dtype=torch.bfloat16), requires_grad=False)
        self.k_weight = nn.Parameter(torch.empty(args.hc_mult, args.dim, dtype=torch.bfloat16), requires_grad=False)
        self.table = None

    def forward(self, x: torch.Tensor, rows: torch.Tensor, image_rows=None) -> torch.Tensor:
        """``x`` ``[T, hc_mult, dim]``; ``rows`` ``[T, n_rows]`` this layer's table rows."""
        kv = self.wkv(self.table.lookup(rows))
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()  # only ever used as a product
        h = x.float()
        # normalized per (token, stream) over dim, not jointly over the streams
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5
        # signed sqrt before the sigmoid, matching the training kernel
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        if image_rows is not None:
            gate.index_fill_(0, image_rows, 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


__all__ = ["Engram", "EngramHash", "build_compressed_token_map"]
