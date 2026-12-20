"""Placement of monitors: in-graph linear heads vs the host scorer.

A monitor's compute runs IN-GRAPH when it is a single affine map w.h + b on
one captured row, optionally followed by a monotone scalar transform the host
applies (sigmoid for probability-space heads), and its delivered output is
that per-position score or a per-request aggregate of it (last row, mean over
rows, the prompt-final row, an indexed row). Everything else stays on the
host: multi-layer concatenation, MLP/transformer compute, cross-step tensor
state (trajectories, attention, drift), positions resolved after completion,
and programs that do not expose their affine map.

In-graph monitors are realized with pre-captured head nodes and data
indirection (DMI ``ring::producer_head``): one node per installed hookpoint,
a K-slot weight arena per node, and the per-step row table of that node.
Placement assigns a slot; registering writes the slot's weights out of step
(no graph recapture); retiring frees it. The resolved declaration carries
``placement="in-graph"`` and ``head_slot`` on the selection wire, so every
rank captures the head node's score column instead of the hidden rows, and
every host process routes the column to the monitor's scalar program.

The host side keeps the monitor's ordinary program (state, aggregation,
completion, validity, score delivery) and replaces only its head math: the
program receives a [rows, 1] tensor of in-graph scores at the physical
hookpoint identity, so delivered events are identical in form.
"""
from copy import copy
from dataclasses import replace
import math

import torch

from .declarations import HEAD_ACT, HEAD_SOURCE, head_order

# Steps whose output per token is the score itself or a per-request aggregate
# (last / prompt-final / indexed row; mean pooling is applied by the program).
# last_content: the program keeps a position window of per-row scores and the
# host's completion resolver picks one position (a per-request aggregate).
# all_tokens / absolute: fixed absolute rows, each scored (or pooled) as is.
INLINE_STEPS = frozenset({"per_token", "prompt_final", "terminal_row", "at_index", "prompt_and_decode",
                          "last_content", "all_tokens", "absolute"})
_LINEAR_POOLING = frozenset({"last", "stream", "final", "mean", "at_index"})


def declaration_reason(d):
    """None when the declaration admits an in-graph head, else the reason."""
    for kind, _ in d.hooks:
        if kind not in HEAD_ACT:
            return f"input {kind} has no head node"
    if d.steps.mode not in INLINE_STEPS:
        return f"steps {d.steps.mode} need host position resolution"
    if d.consumes == "trajectory":
        return "trajectory consumption"
    return None


class ScalarScore:
    """Monotone host transform of an in-graph affine score (bias included).

    The program receives the head node's K-wide score rows (all slots of the
    hookpoint, routed once per batch); this picks the monitor's own slot at
    scoring time. Every aggregate the programs apply (last row, mean, indexed
    row, position window) commutes with picking a column.
    """
    __slots__ = ("score_space", "slot")

    def __init__(self, score_space, slot=0):
        self.score_space = score_space
        self.slot = slot

    def __call__(self, h):
        v = float(h.reshape(-1)[self.slot])
        if self.score_space == "logit":
            return v
        return float(torch.sigmoid(torch.tensor(v, dtype=torch.float32)))

    # CatalogProbe calls head._score(tensor)
    def _score(self, h):
        return self(h)


def affine_program(probe):
    """(weight fp32 [hidden], bias, scalar program) or a reason string.

    Only exact repository-owned types are inspected: a user subclass may
    override its scoring, so it is never rewritten.
    """
    from .probes import LinearProbe
    if type(probe) is LinearProbe:
        if probe.weight is None or probe.pooling not in _LINEAR_POOLING:
            return "linear probe without weights or with unsupported pooling"
        scalar = copy(probe)
        scalar._score = ScalarScore(probe.score_space)   # instance override: callback path
        return probe.weight.float().reshape(-1), float(probe.bias), scalar
    from .catalog_bank import CatalogProbe
    from .input_binding import BoundInputProbe
    if type(probe) is BoundInputProbe:
        inner = affine_program(probe.program)
        if isinstance(inner, str):
            return inner
        # BoundInputProbe delegates unknown attributes to .program, which
        # copy() would hit before .program exists; rebuild its dict instead.
        bound = BoundInputProbe.__new__(BoundInputProbe)
        bound.__dict__.update(probe.__dict__)
        bound.program = inner[2]
        return inner[0], inner[1], bound
    if type(probe) is CatalogProbe:
        head = probe.head
        if type(head) is not LinearProbe or head.weight is None:
            return "head compute is not linear"
        scalar = copy(probe)
        scalar.head = ScalarScore(head.score_space)
        w = head.weight.float().reshape(-1)
        if len(probe.layers) == 1:
            return w, float(head.bias), scalar
        # a linear head on the concatenation (or mean) of per-layer rows
        # at ONE position is a sum of per-layer partial dot products:
        #   w . concat(h_l1 .. h_lk) + b = sum_l w_l . h_l + b
        #   w . mean_l(h_l) + b          = sum_l (w / k) . h_l + b
        # (logical layer -> per-layer weight), computed in-graph per row.
        k, hidden = len(probe.layers), w.numel() if probe.layer_reduction == "mean" else w.numel() // len(probe.layers)
        if probe.layer_reduction == "mean":
            parts = {layer: w / k for layer in probe.layers}
        elif w.numel() == k * hidden:
            parts = {layer: w[i * hidden:(i + 1) * hidden] for i, layer in enumerate(probe.layers)}
        else:
            return "multi-layer head weight does not split per layer"
        return MultiLayer(parts), float(head.bias), scalar
    from .policy_bank.cot_probe import CotLastContentProbe
    from .policy_bank.apollo import ApolloLastContentProbe
    if type(probe) in (CotLastContentProbe, ApolloLastContentProbe):
        # Standardized logistic folded to one affine map:
        #   ((h - mu) / sigma) . c + b  =  h . (c / sigma) + (b - sum(mu * c / sigma))
        c = probe.coef.double() / probe.scaler_scale.double()
        bias = float(probe.intercept - (probe.scaler_mean.double() * c).sum())
        scalar = copy(probe)
        scalar._score_row = ScalarScore(probe.score_space)
        return c.float().reshape(-1), bias, scalar
    inline = getattr(type(probe), "inline_affine", None)
    if callable(inline):
        # Opt-in for bank programs that own their affine readout (returns the
        # same triple or a reason string).
        return inline(probe)
    known = _NOT_LINEAR.get(type(probe).__name__)
    if known:
        return known
    return f"{type(probe).__name__} does not expose a single affine map"


_NOT_LINEAR = {
    "MultiLayerLinearProbe": "LayerNorm over the response-mean-pooled layer concatenation: the score needs "
                             "||mean_t h||^2 of the pooled vector, not a sum of per-row terms",
    "DriftProbe": "pairwise inter-layer cos / norm features of mean-pooled taps (nonlinear)",
    "LCFProbe": "per-layer diagonal Mahalanobis of inter-layer deltas + Ledoit-Wolf aggregate (quadratic)",
    "MLPProbe": "MLP head (nonlinear)",
}


class MultiLayer:
    """Per-logical-layer weights of a multi-layer linear head (see affine_program)."""
    __slots__ = ("parts",)

    def __init__(self, parts):
        self.parts = parts


def head_interval(inputs, depth=256):
    """Head nodes a multi-layer head spans (first .. last input in execution
    order, inclusive; ``depth`` bounds the resid_pre layers before the final
    norm). Its slot k is reserved on all of them, so the head's accumulator
    column (= k) is never shared with an overlapping head."""
    first, last = head_order(inputs[0]), head_order(inputs[-1])
    resid, final = HEAD_ACT["blocks.hook_resid_pre"], HEAD_ACT["hook_final_ln"]
    out = []
    if first[0] == 0:
        out = [(resid, l) for l in range(first[1], (last[1] + 1) if last[0] == 0 else depth)]
    if last[0] == 1:
        out.append((final, -1))
    return out


def _weight_bytes(weight):
    """Serialize a probe's affine weights for DMI registration."""
    return weight.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()


def assign_placements(bindings, slots, default="auto", reserved=None):
    """Resolve placement for (program, declaration) pairs, in order.

    ``slots`` is K per head node (0 disables in-graph placement). ``default``
    applies to declarations whose own placement is "auto": "auto" places
    eligible monitors in-graph, "host" keeps every monitor on the host.
    ``reserved`` maps head hook -> slots already in use (runtime additions).
    Returns (bindings, registration entries, report). Host-resolved
    declarations are returned unchanged so all-host wires stay identical.
    Deterministic: every process that resolves the same bank in the same
    order assigns the same slots.
    """
    if default not in ("auto", "host"):
        raise ValueError("default placement must be auto or host")
    used = {hook: set(v) for hook, v in (reserved or {}).items()}
    out, entries = [], []
    report = {"in_graph": [], "host": {}}
    for probe, d in bindings:
        requested = d.placement if d.placement != "auto" else default
        if d.head_slot >= 0:
            raise ValueError(f"{probe.name}: placement already resolved")
        if requested == "host" or not slots:
            if d.placement == "in-graph":
                raise ValueError(f"{probe.name}: in-graph placement requested but heads are disabled")
            out.append((probe, d))
            report["host"][probe.name] = "placement host" if requested == "host" else "no head slots"
            continue
        reason = declaration_reason(d)
        program = None if reason else affine_program(probe)
        if isinstance(program, str):
            reason = program
        multi = not reason and isinstance(program[0], MultiLayer)
        if not reason and (len(d.hooks) > 1) != multi:
            reason = "program and declaration disagree on the number of inputs"
        span = []
        if not reason:
            if multi:
                logical = dict(zip(d.hooks, d.layers))
                inputs = sorted(d.hooks, key=head_order)
                if set(program[0].parts) != set(d.layers):
                    reason = "multi-layer head weights do not match the declared layers"
                span = head_interval(inputs)
            else:
                span = [(HEAD_ACT[d.hooks[0][0]], d.hooks[0][1])]
        slot = None
        if span and not reason:
            free = [k for k in range(slots) if all(k not in used.setdefault(h, set()) for h in span)]
            if free:
                slot = free[0]
            else:
                reason = f"no free slot at {span[-1]}" + (" across the head's layer span" if multi else "")
        if slot is None:
            if d.placement == "in-graph":
                raise ValueError(f"{probe.name}: in-graph placement impossible: {reason}")
            out.append((probe, d))
            report["host"][probe.name] = reason
            continue
        weight, bias, scalar = program
        for h in span:
            used[h].add(slot)
        _set_slot(scalar, slot)
        scalar.inline_slot = slot
        if not multi:
            head = span[0]
            scalar.inline_hooks = {d.hooks[0]: head}
            out.append((scalar, replace(d, placement="in-graph", head_slot=slot)))
            entries.append({"monitor": probe.name, "hook": [head[0], head[1]], "slot": slot,
                            "weight": _weight_bytes(weight), "bias": bias})
        else:
            # per-layer partial sums; the last input in execution order
            # emits, and is the declaration's only delivered (scored) input.
            emit = inputs[-1]
            _set_layers(scalar, [logical[emit]])
            scalar.inline_hooks = {emit: (HEAD_ACT[emit[0]], emit[1])}
            scalar.inline_inputs = tuple(inputs)
            keep = logical[emit]
            out.append((scalar, replace(d, layers=(keep,),
                                        bindings=tuple(b for b in d.bindings if b[0] == keep),
                                        placement="in-graph", head_slot=slot, head_inputs=tuple(inputs))))
            for i, h in enumerate(inputs):
                mode = "first" if i == 0 else "last" if i == len(inputs) - 1 else "mid"
                entries.append({"monitor": probe.name, "hook": [HEAD_ACT[h[0]], h[1]], "slot": slot,
                                "weight": _weight_bytes(weight.parts[logical[h]]),
                                "bias": bias if mode == "last" else 0.0, "mode": mode, "acc": slot})
            report.setdefault("multi_layer", []).append(probe.name)
        report["in_graph"].append(probe.name)
    return out, entries, report


def _set_layers(program, layers):
    """Restrict a placed multi-layer program to its emitting (logical) layer:
    it receives one score row there, and its combine of one row is the row."""
    target = getattr(program, "program", program)
    target.layers = list(layers)


def _set_slot(program, slot):
    """Point the scalar head of a placed program at its slot column."""
    target = getattr(program, "program", program)   # BoundInputProbe wraps the program
    for attr in ("head", "_score", "_score_row"):
        value = target.__dict__.get(attr)
        if isinstance(value, ScalarScore):
            value.slot = slot


def head_batches(batch, probes):
    """Route one head-node score batch [rows, K] to its in-graph programs.

    Returns [(programs, batch)]: one batch carrying the PHYSICAL hookpoint
    identity and all K score columns, routed ONCE to every in-graph program
    placed at that hookpoint (each program's scalar head picks its slot), so
    the program, coverage and the delivered event see the same identity as
    host scoring would.
    """
    source = HEAD_SOURCE.get(batch.act_name)
    if source is None:
        return []
    physical = (source, batch.layer_no)
    placed = tuple(p for p in probes if physical in (getattr(p, "inline_hooks", None) or ()))
    return [(placed, replace(batch, act_name=source))] if placed else []


def is_head_act(act_name):
    return act_name in HEAD_SOURCE


def place_bank(bindings, config, reserved=None):
    """assign_placements with the deployment's slot count and default."""
    return assign_placements(bindings, getattr(config, "inline_head_slots", 0),
                             getattr(config, "inline_placement", "auto"), reserved=reserved)


def slots_in_use(declarations):
    """head hook -> slots held by registered in-graph declarations (a
    multi-layer head holds its slot over its whole layer span)."""
    used = {}
    for d in declarations.values():
        if d.head_slot >= 0:
            span = head_interval(d.head_inputs) if d.head_inputs else d.capture_hooks[:1]
            for h in span:
                used.setdefault(h, set()).add(d.head_slot)
    return used


def retire_entries(declarations, names):
    """Engine entries freeing the slots of removed in-graph monitors (every
    participating node of a multi-layer head)."""
    return [{"hook": list(h), "slot": declarations[n].head_slot, "retire": True}
            for n in names if n in declarations and declarations[n].head_slot >= 0
            for h in declarations[n].capture_hooks]
