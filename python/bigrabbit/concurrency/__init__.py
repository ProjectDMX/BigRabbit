"""Concurrency components and the one place that knows them by name: the scheduler asks
``build`` for its control port and sees only the port.

A target strategy is a class in TARGETS with a ``name`` (its key in the report),
``from_config(config, runtime)`` and, on the instance, ``on_step(step)``, ``decide(queue,
ledger) -> Decision`` and ``report() -> dict``. Optional, off when absent: ``unsupported(config,
runtime) -> reason | None`` when it needs more than any configuration offers,
``wide_admission = True`` to have the engine give as many request rows as memory holds,
``expert_prices = True`` to have it measure what experts cost a decode step (runtime
``expert_ms``), and a ``failure`` reason that hands the run to AIMD."""
from __future__ import annotations

from bigrabbit.scheduler.llm.control_port import ControlPort, failed

from .ahead import Ahead
from .aimd import Aimd
from .learn import Learner

TARGETS = {"aimd": Aimd, "learn": Learner}


def _target(name: str):
    """The registered strategy ``name``; a clear error when this process has none by it."""
    if name not in TARGETS:
        raise ValueError(
            f"--concurrency-control {name!r} is not registered in bigrabbit.concurrency.TARGETS "
            f"in this process (registered: {', '.join(TARGETS)}). br serve runs the scheduler "
            "in a new process that imports bigrabbit.concurrency again: register a strategy in "
            "that module, not at run time from the launching code.")
    return TARGETS[name]


def wide_admission(config) -> bool:
    """Whether the strategy ``--concurrency-control`` names (or AIMD, which replaces one that
    a run does not support) sets the running count itself and wants every row memory holds."""
    control = config.concurrency_control
    return control != "off" and getattr(_target(control), "wide_admission", False)


def wants_expert_prices(config) -> bool:
    """Whether the strategy ``--concurrency-control`` names asks for the engine's expert prices."""
    control = config.concurrency_control
    return control != "off" and getattr(_target(control), "expert_prices", False)


def build(config, runtime: dict) -> ControlPort | None:
    """The components ``--concurrency-control`` and ``--prefill-ahead`` ask for; None when
    there are none, so the scheduler runs exactly as without concurrency control. A strategy
    this run does not support, or one that fails, gives way to AIMD. ``runtime``: facts of
    this run, ``expert_layers`` (MoE layers whose experts a GPU expert cache holds; 0 without
    one), ``default_rows`` (the request count the engine's default admission plan gives),
    ``graph_sizes`` (the captured CUDA graph batch sizes) and ``expert_ms`` (ms a decode step pays
    per missed expert and per cached expert read; None unless a strategy asks for them and
    the engine has them)."""
    components, switched = [], []
    control = config.concurrency_control
    if control != "off":
        target = _target(control)
        try:
            reason = (target.unsupported(config, runtime)
                      if hasattr(target, "unsupported") else None)
            component = None if reason else target.from_config(config, runtime)
            if not reason and not isinstance(component, target):
                raise TypeError(f"from_config returned {type(component).__name__}")
        except Exception as error:
            reason = failed(error)
        if reason:
            switched.append({"from": control, "to": "aimd", "reason": reason})
            component = Aimd.from_config(config, runtime)
        components.append(component)
    if config.prefill_ahead == "on":
        components.append(Ahead())
    if not components:
        return None
    port = ControlPort(components, fallback=lambda failed: Aimd.from_config(config, runtime))
    port.switched += switched
    return port

