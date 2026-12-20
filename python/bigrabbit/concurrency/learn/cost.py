"""The expert reuse law of the paper's decode step time T(k, C) = base(k) + d*D(k) + pi*X(k, C),
D the distinct experts a step of k requests uses and X the experts it misses with C cache
slots: X = W[1 - (1 + theta k T^beta)^(-alpha)] (W = J*H slots in all), whose two parameters
are fitted on mean misses of steady rounds at several k."""
from __future__ import annotations

import math

import numpy as np

# What the law allows: alpha > 0 has no upper bound (infinite alpha is uniform expert heat), beta < 1
# is what its single-peak proof needs. The first grid keeps the steps a 25 x 25 grid had on
# alpha [0.15, 4] x beta [0.30, 0.999] (0.137 in ln alpha, 0.029 in beta); the five refinements
# stay 25 x 25.
A_BOX, B_BOX, FIRST = (0.02, 1000.0), (0.05, 0.999), (81, 33)


class MissLaw:
    def __init__(self, layers: int, experts: int, topk: int) -> None:
        self.W, self.q, self.H = float(layers * experts), topk, experts
        self.ab = (1.0, 0.5)

    def _theta(self, a):
        return (1.0 - self.q / self.H) ** (-1.0 / a) - 1.0

    def distinct(self, k: float) -> float:
        a = self.ab[0]
        return self.W * (1.0 - (1.0 + self._theta(a) * k) ** (-a)) if self.W else 0.0

    def misses(self, k: float, slots: float, a, b):
        """Expected misses per step; vectorised in (a, b)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        W = self.W
        if W == 0 or slots >= W:
            return np.zeros(np.broadcast(a, b).shape)
        theta = self._theta(a)
        u1 = W * (1.0 - (1.0 + theta * k) ** (-a))
        u2 = W * (1.0 - (1.0 + theta * k * 2.0 ** b) ** (-a))
        below = u1 - slots * (2.0 * u1 - u2) / np.maximum(u1, 1e-300)
        with np.errstate(all="ignore"):
            reach = ((1.0 - slots / W) ** (-1.0 / a) - 1.0) / theta
            window = np.maximum(reach / k, 1.0) ** (1.0 / b)
            above = W * (1.0 - (1.0 + theta * k * (window + 1.0) ** b) ** (-a)) - slots
        out = np.where(slots < u1, below, above)
        return np.maximum(np.nan_to_num(out, nan=0.0, posinf=W, neginf=0.0), 0.0)

    def fit(self, rounds: dict[int, list[float]]) -> None:
        """Grid refinement on (ln alpha, beta): least squares of log mean misses, weighted by
        steps; ``rounds``: k -> [steps, sum of cache slots, sum of misses, ...]."""
        points = [(k, r[1] / r[0], math.log(r[2] / r[0]), r[0]) for k, r in rounds.items()
                  if r[2] > 0]
        if not points or not self.W:
            return
        lo, hi = np.array([math.log(A_BOX[0]), B_BOX[0]]), np.array([math.log(A_BOX[1]), B_BOX[1]])
        c0, c1 = lo.copy(), hi.copy()
        for r in range(6):
            na, nb = FIRST if r == 0 else (25, 25)
            ga, gb = np.linspace(c0[0], c1[0], na), np.linspace(c0[1], c1[1], nb)
            a, b = np.meshgrid(np.exp(ga), gb, indexing="ij")
            sse = sum(w * (np.log(np.maximum(self.misses(k, slots, a, b), 1e-12)) - lx) ** 2
                      for k, slots, lx, w in points)
            i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
            best = np.array([ga[i], gb[j]])
            half = (c1 - c0) / 8.0
            c0, c1 = np.maximum(lo, best - half), np.minimum(hi, best + half)
        self.ab = (float(math.exp(best[0])), float(best[1]))
