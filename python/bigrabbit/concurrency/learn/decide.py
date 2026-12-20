"""The target of the paper's learner: the k with the least modelled time per token,
T(k, C(k)) / k, among the captured CUDA graph batch sizes at most one size past the measured
ones (no far extrapolation; a count between two sizes pads up to the larger graph), never a
banned one. With probability EXPLORE it is the next allowed size off the best instead, to keep
measuring both sides."""
from __future__ import annotations

import random
from bisect import bisect_left, bisect_right

EXPLORE = 0.2


class Decider:
    def __init__(self, sizes: list[int]) -> None:
        self.sizes = sizes  # ascending
        self.rng = random.Random(0)
        self.costs: dict[int, float] = {}  # modelled ms per token of the last candidates

    def target(self, price, measured: list[int], slots_left, banned: set[int]) -> int:
        """``price(k, slots)``: modelled step ms; ``slots_left(k)``: the expert slots k
        requests leave, None when they do not fit; ``banned``: k a recent move made worse."""
        lo = max(0, bisect_right(self.sizes, min(measured)) - 2)
        hi = bisect_left(self.sizes, max(measured)) + 1
        self.costs = {k: price(k, slots) / k for k in self.sizes[lo:hi + 1]
                      if (slots := slots_left(k)) is not None}
        allowed = {k: v for k, v in self.costs.items() if k not in banned}
        if not allowed:
            return min((k for k in measured if k not in banned), default=min(measured))
        best = min(allowed, key=allowed.get)
        if self.rng.random() < EXPLORE:
            near = list(allowed)
            i = near.index(best) + self.rng.choice((-1, 1))
            best = near[min(len(near) - 1, max(0, i))]
        return best
