"""Monitor requirements shared by capture planning and ordinary probe execution.

Positions identify the input token whose internal state is observed, not the
next token predicted by that state. Intervals are absolute and half open after
resolving the request's prompt length. No serving/native imports live here.
"""
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType


def _validate_position_context(prompt_length, terminal_position):
    if type(prompt_length) is not int or prompt_length < 0:
        raise ValueError("declared positions require an explicit nonnegative prompt length")
    if terminal_position is not None and (
            type(terminal_position) is not int or terminal_position < max(0, prompt_length - 1)):
        raise ValueError("terminal position must identify a computed content input row")


def union_intervals(intervals):
    result = []
    for start, end in sorted(intervals, key=lambda x: x[0]):
        if result and (result[-1][1] is None or start <= result[-1][1]):
            lo, hi = result[-1]
            result[-1] = (lo, None if hi is None or end is None else max(hi, end))
        else:
            result.append((start, end))
    return tuple(result)


@dataclass(frozen=True)
class Steps:
    mode: str = "per_token"
    index: int = 0
    count: int = 1
    intervals: tuple = ()

    def __post_init__(self):
        if self.mode not in {"per_token", "prompt_and_decode", "prompt_final", "prompt_tail", "at_index", "all_tokens", "absolute", "terminal_row", "last_content"}:
            raise ValueError(f"unsupported steps mode: {self.mode!r}")
        if type(self.index) is not int or self.index < 0:
            raise ValueError("steps.index must be a nonnegative integer")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("steps.count must be a positive integer")
        spans = []
        for start, end in self.intervals:
            if (type(start) is not int or start < 0 or
                    (end is not None and (type(end) is not int or end <= start))):
                raise ValueError("absolute positions require 0 <= start < end (or end=None)")
            spans.append((start, end))
        if spans and self.mode != "absolute":
            raise ValueError("intervals are only used by absolute steps")
        object.__setattr__(self, "intervals", union_intervals(spans))

    def resolve(self, prompt_length, *, terminal_position=None):
        _validate_position_context(prompt_length, terminal_position)
        if self.mode == "prompt_and_decode":
            # Ordinary streaming demand spanning exactly the last prompt row
            # and computed response rows; no completion-time readout contract.
            return ((max(0, prompt_length - 1), None),)
        if self.mode in {"terminal_row", "last_content"}:
            # Completion is unknown during capture. Include the prompt fallback
            # for a one-token response, then retain the latest computed row.
            return ((max(0, prompt_length - 1), None),)
        if self.mode == "per_token":
            return ((prompt_length, None),)
        if self.mode in ("prompt_final", "prompt_tail"):
            n = 1 if self.mode == "prompt_final" else self.count
            return ((max(0, prompt_length - n), prompt_length),) if prompt_length else ()
        if self.mode == "at_index":
            start = prompt_length + self.index
            return ((start, start + 1),)
        if self.mode == "all_tokens":
            return ((0, None),)
        return self.intervals


@dataclass(frozen=True)
class Deadline:
    kind: str = "request_boundary"
    tokens: int = 0

    def __post_init__(self):
        if self.kind not in {"streaming", "request_boundary", "best_effort"}:
            raise ValueError(f"unsupported deadline class: {self.kind!r}")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("deadline token lag must be a nonnegative integer")
        if self.kind != "streaming" and self.tokens:
            raise ValueError("only a streaming deadline has a token lag")


# In-graph linear heads: the scores of a head node at a hookpoint are a
# separate capture point (DMI HOOK_TYPE_*_HEAD) named after its source.
HEAD_ACT = {"blocks.hook_resid_pre": "blocks.hook_resid_pre_head", "hook_final_ln": "hook_final_ln_head"}
HEAD_SOURCE = {head: act for act, head in HEAD_ACT.items()}


def head_order(hook):
    """Execution order of head-node inputs inside one forward: resid_pre by
    layer, then the final norm (global HookPoint, physical layer -1)."""
    kind, layer = hook
    return (1, 0) if kind == "hook_final_ln" else (0, layer)
PLACEMENTS = ("auto", "host", "in-graph")


_KIND_ALIASES = {"resid": "blocks.hook_resid_pre", "residual_stream": "blocks.hook_resid_pre",
                 "attention_output": "blocks.hook_attn_out", "mlp_output": "blocks.hook_mlp_out"}


@dataclass(frozen=True)
class MonitorDeclaration:
    """Probe input and delivery requirements.

    Public ``stateless`` is the existing independent-per-observation contract.
    Normalize it to the legacy name so stored declarations, rank fingerprints
    and consumers keep the same semantics and wire representation.
    """
    kind: str
    layers: tuple
    steps: Steps = Steps()
    consumes: str = "independent"
    deadline: Deadline = Deadline()
    # Optional compatibility binding: (logical layer, physical kind, physical
    # layer). Global HookPoints use physical layer -1. Scoring programs keep
    # their trained coordinate system; capture uses only physical identities.
    bindings: tuple = ()
    # Input completeness, distinct from a program's semantic score position.
    # Last requires the final computed content row; complete requires its prefix.
    terminal_input: str = "none"
    # Legacy declarations may leave validation to the program. Registered bank
    # policies require every declared input before a complete result is valid.
    input_completeness: str = "none"
    # Preserve mixed catalog capture demand without adding a prompt score to
    # the independent response-token contract.
    capture_prompt_final: bool = False
    # Placement: where the monitor's compute runs. "auto" lets the
    # deployment decide by the eligibility rule (inline_heads.py); "host"
    # forces the host scorer; "in-graph" requires an in-graph head. A resolved
    # in-graph declaration carries its weight slot (head_slot >= 0) and then
    # captures the head node's score column instead of the hidden rows.
    placement: str = "auto"
    head_slot: int = -1
    # Multi-layer linear heads: the physical inputs (kind, layer) whose
    # per-layer partial sums the head accumulates in-graph, in execution
    # order; the last one emits the score and is the declaration's only
    # delivered hook (``hooks``). Empty for every other declaration.
    head_inputs: tuple = ()
    # Overload control: False marks a critical monitor (``policy(allow_drop=False)``)
    # that neither capture nor compute reduction may skip.
    allow_drop: bool = True

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("kind must name an internal tensor")
        layers = tuple(self.layers)
        if not layers or any(type(n) is not int or n < 0 for n in layers):
            raise ValueError("layers must contain nonnegative layer indices")
        object.__setattr__(self, "layers", tuple(sorted(set(layers))))
        bindings = tuple(tuple(b) for b in self.bindings)
        if bindings:
            if any(len(b) != 3 or type(b[0]) is not int or
                   not isinstance(b[1], str) or not b[1] or
                   type(b[2]) is not int or b[2] < -1 for b in bindings):
                raise ValueError("bindings require (logical layer, physical kind, physical layer)")
            if (len(bindings) != len(self.layers) or
                    {b[0] for b in bindings} != set(self.layers) or
                    len({b[1:] for b in bindings}) != len(bindings)):
                raise ValueError("bindings must map every logical layer to a distinct physical input")
        object.__setattr__(self, "bindings", tuple(sorted(bindings)))
        if isinstance(self.steps, str):
            object.__setattr__(self, "steps", Steps(self.steps))
        if not isinstance(self.steps, Steps) or not isinstance(self.deadline, Deadline):
            raise TypeError("steps and deadline must be Steps and Deadline values")
        if type(self.capture_prompt_final) is not bool or (self.capture_prompt_final and
                (self.steps.mode != "per_token" or self.consumes not in {"independent", "stateless"})):
            raise ValueError("prompt fallback capture requires independent per-token scoring")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"unsupported placement: {self.placement!r}")
        if type(self.head_slot) is not int or self.head_slot < -1 or (
                self.head_slot >= 0 and (self.placement != "in-graph" or len(self.hooks) != 1
                                         or self.hooks[0][0] not in HEAD_ACT)):
            raise ValueError("a head slot requires one in-graph head input")
        head_inputs = tuple(tuple(h) for h in self.head_inputs)
        if head_inputs:
            if (self.head_slot < 0 or len(head_inputs) < 2 or len(set(head_inputs)) != len(head_inputs)
                    or any(len(h) != 2 or h[0] not in HEAD_ACT or type(h[1]) is not int for h in head_inputs)
                    or head_inputs[-1] != self.hooks[0]
                    or list(head_inputs) != sorted(head_inputs, key=head_order)):
                raise ValueError("multi-layer head inputs must be >= 2 distinct head-node inputs in "
                                 "execution order, ending at the declaration's delivered input")
        object.__setattr__(self, "head_inputs", head_inputs)
        if type(self.allow_drop) is not bool:
            raise TypeError("allow_drop must be a bool")
        if self.consumes == "stateless":
            object.__setattr__(self, "consumes", "independent")
        if self.consumes not in {"independent", "stateful", "trajectory"}:
            raise ValueError(f"unsupported consumption mode: {self.consumes!r}")
        if self.terminal_input not in {"none", "last", "complete"}:
            raise ValueError("terminal_input must be none, last or complete")
        if self.input_completeness not in {"none", "declared"}:
            raise ValueError("input_completeness must be none or declared")
        if self.steps.mode == "terminal_row" and self.terminal_input != "last":
            raise ValueError("terminal-row capture requires terminal_input='last'")
        if self.steps.mode == "last_content" and (self.terminal_input != "none" or self.consumes == "independent"):
            raise ValueError("last-content capture requires stateful semantic position resolution")
        if self.terminal_input != "none" and (
                self.consumes == "independent" or self.steps.mode not in {"per_token", "terminal_row"}):
            raise ValueError("terminal inputs require stateful response capture")

    @cached_property
    def act_name(self):
        return _KIND_ALIASES.get(self.kind, self.kind)

    @cached_property
    def hooks(self):
        if self.bindings:
            return tuple((kind, layer) for _, kind, layer in self.bindings)
        return tuple((self.act_name, layer) for layer in self.layers)

    @cached_property
    def capture_hooks(self):
        """Capture points the engine plans for this monitor: the hidden rows,
        or, once placed in-graph (head_slot >= 0), the head node's scores."""
        if self.head_slot >= 0:
            return tuple((HEAD_ACT[kind], layer) for kind, layer in (self.head_inputs or self.hooks))
        return self.hooks

    @property
    def in_graph(self):
        return self.head_slot >= 0

    @cached_property
    def _hook_set(self):
        # Declarations are frozen; replacement/rebinding creates a new object.
        # Keep derived caches out of dataclass serialization and fingerprints.
        return frozenset(self.hooks)

    def restricted_to(self, inventory):
        """Rank-local projection retaining the logical/physical distinction."""
        if self.head_inputs:
            # Per-layer partial sums live in one forward on one rank: all or nothing.
            present = [c in inventory for c in self.capture_hooks]
            if all(present):
                return self
            if any(present):
                raise ValueError("a multi-layer in-graph head must have all its inputs on one rank")
            return None
        layers = tuple(l for l, h, c in zip(self.layers, self.hooks, self.capture_hooks) if c in inventory)
        if not layers:
            return None
        return replace(self, layers=layers,
                       bindings=tuple(b for b in self.bindings if b[0] in layers))

    def positions(self, prompt_length, *, terminal_position=None):
        """Capture ordinary computed rows; completion never expands demand."""
        spans = self.steps.resolve(prompt_length, terminal_position=terminal_position)
        if self.capture_prompt_final and prompt_length:
            spans = union_intervals(((prompt_length - 1, prompt_length), *spans))
        if terminal_position is None:
            return spans
        limit = terminal_position + 1
        return tuple((lo, min(hi, limit) if hi is not None else limit)
                     for lo, hi in spans if lo < limit)

    def inputs(self, observation, *, terminal_position=None):
        if (observation.act_name, observation.layer_no) not in self._hook_set:
            return
        for start, end in self.positions(observation.prompt_length, terminal_position=terminal_position):
            start = max(start, observation.start_token)
            if self.capture_prompt_final:
                start = max(start, observation.prompt_length)
            end = observation.end_token if end is None else min(end, observation.end_token)
            if start >= end:
                continue
            if self.consumes == "independent":
                for pos in range(start, end):
                    yield observation.at_positions(pos, pos + 1)
            else:
                yield (observation if (start, end) == (observation.start_token, observation.end_token)
                       else observation.at_positions(start, end))


def protected_names(declarations, configured=()):
    """Monitors overload control must keep: deployment-configured names plus
    every declaration registered with ``allow_drop=False``."""
    return frozenset(configured) | frozenset(n for n, d in declarations.items() if not d.allow_drop)


@dataclass(frozen=True)
class CaptureDemands:
    rows: object
    windows: object


class DeclaredMonitors:
    """Initial monitor bank, admitted to an engine's actual capture inventory.

    A stable selection/context snapshot returns the same immutable demand value.
    Native row planning still intersects that value with each serving step.
    Live registry replacement and capture-epoch dispatch are separate lifecycle
    work; this object never silently substitutes a new program for queued data.
    """
    def __init__(self, probes, declarations):
        self.declarations = MappingProxyType(dict(declarations))
        if set(self.declarations) != {p.name for p in probes}:
            raise ValueError("provide exactly one declaration for every monitor")
        for p in probes:
            d = self.declarations[p.name]
            if not isinstance(d, MonitorDeclaration):
                raise TypeError(f"{p.name}: expected MonitorDeclaration")
            if any(not p.matches(act, layer) for act, layer in d.hooks):
                raise ValueError(f"{p.name}: program subscriptions do not cover declared inputs")
            if d.consumes == "independent" and getattr(p, "pooling", None) in {"mean", "final", "at_index"}:
                raise ValueError(f"{p.name}: pooled scoring requires stateful consumption")
            if d.consumes == "independent" and getattr(p, "finalizes_on_input", False):
                raise ValueError(f"{p.name}: early-completing scoring requires stateful consumption")
            if d.terminal_input != "none" and (getattr(p, "streaming", False) or
                    getattr(p, "finalizes_on_input", False) or getattr(p, "requires_position", False)):
                raise ValueError(f"{p.name}: terminal input completeness requires completion-time scoring")
            if getattr(p, "requires_position", False) and (
                    d.consumes == "independent" or p.streaming or not callable(getattr(p, "finalize_at", None))):
                raise ValueError(f"{p.name}: resolved positions require stateful finalize_at scoring")
        self._inventory = None
        self._cache_key = None
        self._cache = None

    def admit(self, inventory):
        inventory = dict(inventory)
        for name, d in self.declarations.items():
            missing = set(d.capture_hooks) - inventory.keys()
            if missing:
                raise ValueError(f"{name}: capture points not installed: {sorted(missing)}")
        self._inventory = inventory
        self._cache_key = self._cache = None

    def demand(self, req_ids, prompt_lengths, selection, excluded=frozenset(), *, terminal_positions=None):
        if self._inventory is None:
            raise RuntimeError("monitor declarations have not been admitted to a capture inventory")
        if selection is None:
            selected = tuple((rid, tuple(self.declarations)) for rid in req_ids)
        else:
            rows, default, version = selection.rows()
            selected = tuple((rid, tuple(sorted(selection.resolve(rows.get(rid, default))))) for rid in req_ids)
        terminal_positions = {} if terminal_positions is None else terminal_positions
        context = tuple((rid, prompt_lengths.get(rid), terminal_positions.get(rid)) for rid in req_ids)
        # Validate before lookup: Python treats e.g. 3 and 3.0 as equal cache
        # keys, but wire/context positions must remain exact integer indices.
        for _, prompt, terminal in context:
            if terminal is not None:
                _validate_position_context(prompt, terminal)
        excluded = frozenset(excluded)
        key = selected, context, excluded
        if key == self._cache_key:
            return self._cache
        rows, windows = {}, {}
        for rid, names in selected:
            spans = {}
            for name in names:
                if name in excluded:
                    continue
                d = self.declarations[name]
                positions = d.positions(prompt_lengths.get(rid), terminal_position=terminal_positions.get(rid))
                if not positions:
                    continue
                for hook in d.capture_hooks:
                    spans.setdefault(self._inventory[hook], []).extend(positions)
            rows[rid] = frozenset(spans)
            windows[rid] = MappingProxyType({hook: union_intervals(intervals) for hook, intervals in spans.items()})
        result = CaptureDemands(MappingProxyType(rows), MappingProxyType(windows))
        self._cache_key, self._cache = key, result
        return result

    def request_demand(self, names, prompt_length, terminal_position, excluded):
        """One request's demand entry, exactly as :meth:`demand` builds it.

        ``names`` is the request's resolved monitor set. Returns the
        ``(rows, windows)`` values :meth:`demand` stores for that request.
        """
        if self._inventory is None:
            raise RuntimeError("monitor declarations have not been admitted to a capture inventory")
        if terminal_position is not None:
            _validate_position_context(prompt_length, terminal_position)
        spans = {}
        for name in sorted(names):
            if name in excluded:
                continue
            d = self.declarations[name]
            positions = d.positions(prompt_length, terminal_position=terminal_position)
            if not positions:
                continue
            for hook in d.capture_hooks:
                spans.setdefault(self._inventory[hook], []).extend(positions)
        return (frozenset(spans),
                MappingProxyType({hook: union_intervals(intervals) for hook, intervals in spans.items()}))
