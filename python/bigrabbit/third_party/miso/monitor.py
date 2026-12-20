"""The monitoring interface.

A monitor pairs a scoring program with a declaration of the internal states it
reads and an optional delivery policy::

    p = (f_p, <kind, layers, steps, consumes>, delta_p)

The controller plans capture from the declaration alone and the host executor
schedules scoring from the delivery policy, so neither inspects the program.
Registering an entity monitor on the layer-31 residual stream::

    from miso import register, policy, within_steps, resid, per_token, stateless

    entity = register(
        scorer=entity_score,
        kind=resid,
        layers={31},
        steps=per_token,
        consumes=stateless,
        delivery=policy(within_steps(2), allow_drop=False),
    )

``scorer`` is a scoring program (a :class:`miso.probes.Probe`). The
resulting :class:`Monitor` registers with a running deployment through
``await runtime.register(monitor)`` and can be passed to ``ProbeWorker``
directly. ``allow_drop=False`` travels with the declaration, so capture and
compute overload control protect the monitor without further configuration;
:func:`protected_monitors` lists such monitors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .declarations import Deadline, MonitorDeclaration, Steps

# Tensor kinds.
resid = "resid"
attention_output = "attention_output"
mlp_output = "mlp_output"

# Capture positions.
per_token = Steps("per_token")          # every generated token
prefill = Steps("prompt_final")         # the last prompt token, during prefill
last_token = Steps("last_content")      # the last response token, resolved at completion

# Consumption modes.
stateless = "stateless"                 # score each observation on its own
stateful = "stateful"                   # accumulate observations across steps


@dataclass(frozen=True)
class WithinSteps:
    """Latency target: the score arrives before the request generates ``k`` more tokens."""
    k: int

    def __post_init__(self):
        if type(self.k) is not int or self.k < 0:
            raise ValueError("within_steps(k) requires a nonnegative integer k")


def within_steps(k: int) -> WithinSteps:
    return WithinSteps(k)


@dataclass(frozen=True)
class DeliveryPolicy:
    """Score timeliness and overload behavior (the policy delta_p).

    ``latency`` is ``None`` for monitors without a latency target, such as
    offline logging; their scores arrive with the request's completion.
    ``allow_drop=False`` marks a critical monitor that overload control never
    skips. Under sustained overload, droppable monitors without a latency
    target are skipped before droppable ``within_steps(k)`` monitors.
    """
    latency: Optional[WithinSteps] = None
    allow_drop: bool = True

    def __post_init__(self):
        if self.latency is not None and not isinstance(self.latency, WithinSteps):
            raise TypeError("latency must come from within_steps(k)")
        if type(self.allow_drop) is not bool:
            raise TypeError("allow_drop must be a bool")

    @property
    def deadline(self) -> Deadline:
        if self.latency is None:
            return Deadline("request_boundary")
        return Deadline("streaming", self.latency.k)


def policy(latency: Optional[WithinSteps] = None, *, allow_drop: bool = True) -> DeliveryPolicy:
    return DeliveryPolicy(latency, allow_drop)


@dataclass(frozen=True)
class Monitor:
    scorer: object
    declaration: MonitorDeclaration
    delivery: DeliveryPolicy = DeliveryPolicy()

    @property
    def name(self) -> str:
        return self.scorer.name

    @property
    def protected(self) -> bool:
        return not self.delivery.allow_drop


def register(scorer, *, kind: str, layers: Iterable[int], steps=per_token, consumes: str = stateless,
             delivery: Optional[DeliveryPolicy] = None, **options) -> Monitor:
    """Build a monitor from a scoring program, its declaration and its policy.

    Extra keyword ``options`` are passed to :class:`MonitorDeclaration`
    (for example ``terminal_input`` or ``bindings``).
    """
    delivery = DeliveryPolicy() if delivery is None else delivery
    if not isinstance(delivery, DeliveryPolicy):
        raise TypeError("delivery must come from policy(...)")
    if not getattr(scorer, "name", None):
        raise ValueError("a scoring program must have a nonempty name")
    declaration = MonitorDeclaration(kind, tuple(layers), steps, consumes,
                                     deadline=delivery.deadline, allow_drop=delivery.allow_drop, **options)
    return Monitor(scorer, declaration, delivery)


def protected_monitors(monitors: Iterable[Monitor]) -> list:
    """Names of monitors declared with ``allow_drop=False``."""
    return sorted(m.name for m in monitors if m.protected)


def as_binding(monitor, declaration=None):
    """``(scorer, declaration)`` from a :class:`Monitor` or from an explicit pair."""
    if isinstance(monitor, Monitor):
        if declaration is not None:
            raise TypeError("a Monitor already carries its declaration")
        return monitor.scorer, monitor.declaration
    if declaration is None:
        raise TypeError("register a Monitor, or a scoring program with its declaration")
    return monitor, declaration


def as_bindings(additions):
    """Normalize registry additions given as Monitors or (scorer, declaration) pairs."""
    return tuple(as_binding(*item) if isinstance(item, tuple) else as_binding(item) for item in additions)
