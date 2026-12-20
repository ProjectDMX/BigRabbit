"""The paper's online concurrency learner (Algorithm 1) as the only controller: the expert miss
law (cost.py) and the target it implies (decide.py). The engine prices the experts (runtime
``expert_ms``: pi per expert a step misses, d per cached expert it reads); everything else comes
from served steps. Only the MoE layers whose experts a GPU cache holds (runtime
``expert_layers``) miss; with none (a dense model, every MoE layer on the CPU) a step is its
base time. Every decode step at the target, once the expert cache has filled and SETTLE
steps after the target changed, counts towards its k. It starts with one round (ROUND counted
steps) at k_b = M / (2 J q + x) slots (M the pool, x a running request's share, J q a step's
experts) and one at k_b / 2. After that every round refits the law's two parameters, takes each
measured k's base step time (its steps' ms less d D + pi X; an unmeasured k's from the measured
bases' line in k) and moves to the k with the least modelled time per token. Targets are
captured CUDA graph batch sizes (runtime ``graph_sizes``): a count between two pads up to the
larger graph and pays for the padding rows. A move whose round is slower per token than the
round before it, by more than rounds at one k vary, goes back. The model's step time against
the round's is only reported (beyond TOLERANCE counted). It asks for immediate pauses only when the target
halves or after a whole round above it."""
from __future__ import annotations

import numpy as np

from bigrabbit.scheduler.llm.control_port import Decision, Queue, Step, at_size, select_for_target, target_sizes

from .cost import MissLaw
from .decide import Decider

ROUND, SETTLE, TOLERANCE = 128, 8, 0.05
# A reverted move's k is not chosen again for BAN rounds; NOISE stands for the rounds' own
# variation until 3 same-k pairs are seen.
NOISE, BAN = 0.10, 4
# Only recent rounds: every round's end discounts all counted steps by DECAY (half-life
# HALF_LIFE rounds, about six minutes at the served load's ~45 s rounds, while its step time at
# one k drifted ~40% in fifteen), and a k counts as measured while RECENT steps remain.
HALF_LIFE = 8
DECAY, RECENT = 0.5 ** (1 / HALF_LIFE), ROUND / 4


def _holders(queue: Queue) -> int:
    """The requests whose memory the ledger's request bytes hold: running ones and those
    still on the GPU while being paused or parked (paused, not yet on the host)."""
    return max(1, len(queue.running) + sum(not on_host for _, _, on_host in queue.paused))


class Learner:
    name = "learn"
    wide_admission = True
    expert_prices = True

    @staticmethod
    def unsupported(config, runtime: dict) -> str | None:
        """The step model knows no draft acceptance."""
        if config.speculative_num_steps:
            return "speculative decoding is on"
        if runtime["expert_layers"] and runtime["expert_ms"] is None:
            return "learn needs the expert prices of a `br bench bw` profile, which is missing"
        return None

    @classmethod
    def from_config(cls, config, runtime: dict) -> Learner:
        """The miss law's geometry: the cached MoE layers and the model's experts."""
        model, layers = config.model_config, runtime["expert_layers"]
        geometry, prices = (((layers, model.num_experts, model.num_experts_per_tok),
                             runtime["expert_ms"]) if layers else ((0, 1, 1), (0.0, 0.0)))
        return cls(config.max_running_req, prices, geometry, runtime["graph_sizes"])

    def __init__(self, max_running: int, prices: tuple[float, float],
                 geometry: tuple[int, int, int], sizes: list[int]) -> None:
        self.miss_ms, self.read_ms = prices
        self.sizes = target_sizes(sizes, max_running)
        self.law, self.decider = MissLaw(*geometry), Decider(self.sizes)
        self.experts_per_step, self.max_running = geometry[0] * geometry[2], max_running
        self.failure: str | None = None
        self.reason, self.phase = None, "start"
        self.beyond, self.deviations = 0, []  # rounds beyond TOLERANCE; the last 64 deviations
        self.first_round: int | None = None  # the first round the model fitted
        self.kb = self.ka = None
        # k -> [steps, sum of slots, misses, distinct experts, ms], decayed every round
        self.rounds: dict[int, list[float]] = {}
        self.now = [0.0] * 5  # the same sums for this round at the target
        self.filled, self.missed, self.settle, self.counted_target = False, 0.0, 0, None
        self.round_done, self.round_count, self.check = False, 0, None
        self.target, self.over, self.short, self.starved = self.sizes[-1], 0, 0, False
        self.cut, self.paused = False, 0
        self.last = None  # (k, ms per token) of the previous round
        self.moved_from = None  # the k the last chosen move left
        self.changes: list[float] = []  # relative change of ms per token between same-k rounds
        self.banned: dict[int, int] = {}  # k -> rounds it stays banned
        self.reverts = 0
        # measured base ms by k; the bases' slope in k when two or more were last measured
        # (flat before that)
        self.base: dict[int, float] = {}
        self.slope = 0.0

    def on_step(self, step: Step) -> None:
        if not self.filled:  # until the cache has turned over once, misses are cold ones
            self.missed += step.misses
            self.filled = self.missed >= step.expert_slots or step.misses == 0
        if self.target != self.counted_target:
            self.counted_target, self.settle, self.now = self.target, 0, [0.0] * 5
        if self.filled and step.k == self.target and self.phase != "start":
            if self.settle < SETTLE:
                self.settle += 1
            else:
                row = (1, step.expert_slots, step.misses, step.distinct, step.wall_ms)
                total = self.rounds.setdefault(step.k, [0.0] * 5)
                total[:] = [a + b for a, b in zip(total, row)]
                self.now = [a + b for a, b in zip(self.now, row)]
                self.round_done = self.now[0] >= ROUND
        self.short = self.short + 1 if self.starved else 0
        if self.short >= ROUND:  # a whole round short of memory: the target comes down
            self.target, self.short = at_size(self.sizes, step.k), 0
        self.over = self.over + 1 if step.k > self.target else 0
        if self.over >= ROUND:
            self.cut, self.over = True, 0

    def decide(self, queue: Queue, ledger) -> Decision:
        try:
            if self.phase == "start" and queue.running:
                self._start(queue, ledger())
            if self.round_done:
                self._round(queue, ledger())
        except Exception as e:  # noqa: BLE001 -- any learner error hands over to AIMD
            self.failure = f"{type(e).__name__}: {e}"
            return Decision()
        active = len(queue.running)
        self.starved = queue.mem_short and active < self.target
        decision = select_for_target(queue, self.target, self.cut)
        self.cut = False
        self.paused += len(decision.pause)
        return decision

    def _start(self, queue: Queue, ledger) -> None:
        """The first round's k: as many requests as leave every one of them two steps' worth
        of experts in the cache, k_b = M / (2 J q + x), in [2, the request limit]."""
        if ledger.pool_bytes and ledger.slot_bytes:
            slots = ledger.pool_bytes / ledger.slot_bytes
            share = ledger.request_bytes / _holders(queue) / ledger.slot_bytes
            self.kb = int(slots // (2 * self.experts_per_step + share))
        else:
            self.kb = self.max_running
        self.kb = at_size(self.sizes, max(2, min(self.max_running, self.kb)))
        self.ka, self.phase, self.target = at_size(self.sizes, self.kb // 2), "init", self.kb

    def _round(self, queue: Queue, ledger) -> None:
        """A round at the target is done: after k_b, go to k_a; after that, undo a move that
        made it slower, or refit the law, report it against this round and choose the next
        target."""
        self.round_done, self.round_count = False, self.round_count + 1
        (n, slots, _, _, ms), k, self.now = self.now, self.counted_target, [0.0] * 5
        for r in self.rounds.values():
            r[:] = [v * DECAY for v in r]
        if self.phase == "init" and k == self.kb != self.ka:  # one size: nothing to halve
            self.target, self.cut = self.ka, True  # a halving: the extra requests pause now
            return
        self.phase = "follow"
        per_token, previous = ms / n / k, self.last
        self.last = (k, per_token)
        if previous is not None and previous[0] == k:
            self.changes = self.changes[-15:] + [abs(per_token / previous[1] - 1)]
        noise = sum(self.changes) / len(self.changes) if len(self.changes) >= 3 else NOISE
        self.banned = {j: r - 1 for j, r in self.banned.items() if r > 1}
        if (self.moved_from is not None and previous is not None and previous[0] != k
                and per_token > previous[1] * (1 + noise)):
            self.banned[k], self.reverts = BAN, self.reverts + 1
            self.cut = self.cut or self.moved_from <= k // 2
            self.target, self.moved_from = self.moved_from, None
            return
        measured = sorted(j for j, r in self.rounds.items() if r[0] >= RECENT)
        self.law.fit(self.rounds)
        price = self._price(measured)
        predicted, actual = price(k, slots / n), ms / n
        self.check = dict(k=k, measured_ms=round(actual, 3), predicted_ms=round(predicted, 3))
        deviation = actual / predicted - 1
        self.deviations = self.deviations[-63:] + [round(deviation, 4)]
        if abs(deviation) > TOLERANCE:
            self.beyond += 1
            self.reason = (f"step time at k={k}: measured {actual:.2f} ms, model "
                           f"{predicted:.2f} ms ({deviation:+.1%}), beyond {TOLERANCE:.0%}")
        if self.first_round is None:
            self.first_round = self.round_count
        per_request = ledger.request_bytes / _holders(queue)

        def slots_left(j: int) -> float | None:
            if not ledger.pool_bytes or not ledger.slot_bytes:
                return slots / n  # a pool that does not move expert slots
            left = ledger.pool_bytes - j * per_request
            return left / ledger.slot_bytes if left >= ledger.floor_bytes else None

        target = self.decider.target(price, measured, slots_left, set(self.banned))
        self.cut = self.cut or target <= self.target // 2
        self.moved_from = k if target != k else None
        self.target = target

    def _price(self, measured: list[int]):
        """Step ms at k and C slots: the base measured at k, else the measured bases' line in
        k, plus the modelled d D(k) + pi X(k, C)."""
        d, pi = self.read_ms, self.miss_ms
        rounds = [self.rounds[j] for j in measured]
        self.base = {j: (r[4] - d * r[3] - pi * r[2]) / r[0] for j, r in zip(measured, rounds)}
        ks, bases = np.array(measured, float), np.array(list(self.base.values()))
        if len(ks) >= 2:
            self.slope, offset = np.polyfit(ks, bases, 1, w=np.sqrt([r[0] for r in rounds]))
        else:
            offset = bases[0] - self.slope * ks[0]

        def price(k: int, slots: float) -> float:
            base = self.base.get(k, offset + self.slope * k)
            return base + d * self.law.distinct(k) + pi * float(
                self.law.misses(k, slots, *self.law.ab))
        return price

    def report(self) -> dict:
        return dict(
            phase=self.phase, k_b=self.kb, k_a=self.ka, reason=self.reason,
            beyond_tolerance=self.beyond, deviations=self.deviations,
            first_round=self.first_round, rounds=self.round_count, target=self.target,
            paused=self.paused, last_round=self.check, reverts=self.reverts,
            prices=dict(miss_ms=round(self.miss_ms, 5), read_ms=round(self.read_ms, 5)),
            alpha=round(self.law.ab[0], 4), beta=round(self.law.ab[1], 4),
            samples={str(k): int(r[0]) for k, r in sorted(self.rounds.items())},
            base={str(k): round(v, 3) for k, v in sorted(self.base.items())},
            ms_per_token={str(k): round(v, 4) for k, v in sorted(self.decider.costs.items())},
            banned={str(k): r for k, r in sorted(self.banned.items())},
            noise=round(sum(self.changes) / len(self.changes), 4) if self.changes else None)
