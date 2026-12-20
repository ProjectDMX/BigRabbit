"""Explicit compatibility bindings for frozen HF-trained scoring programs.

Physical HookPoint identities remain intact in capture plans, loss attribution
and score events. Only the original program's input view is renamed. No tensor
copy, model operation or scoring-parameter change is performed here.
"""
from dataclasses import replace

from .declarations import union_intervals
from .probes import Probe, Slice


class BoundInputProbe(Probe):
    def __init__(self, program, declaration):
        self.program = program
        self.name = program.name
        self.act_name = program.act_name
        self.layer_no = program.layer_no
        self.streaming = program.streaming
        self.deadline_class = program.deadline_class
        self.finalizes_on_input = program.finalizes_on_input
        self._inputs = {physical: logical for logical, physical in
                        zip(declaration.layers, declaration.hooks)}

    def __getattr__(self, name):
        return getattr(self.program, name)

    def matches(self, act_name, layer_no):
        return (act_name, layer_no) in self._inputs

    def _program_input(self, observation):
        logical = self._inputs[(observation.act_name, observation.layer_no)]
        if type(observation) is Slice:
            return observation.at_hook(self.program.act_name, logical)
        return replace(observation, act_name=self.program.act_name, layer_no=logical)

    def on_slice(self, observation, state):
        return self.program.on_slice(self._program_input(observation), state)

    def prepare_input(self, observation, state):
        return self.program.prepare_input(self._program_input(observation), state)

    def accumulate_batch(self, act_name, layer_no, tensor, items):
        # Batched accumulation renames the HookPoint exactly as per-row inputs.
        return self.program.accumulate_batch(
            self.program.act_name, self._inputs[(act_name, layer_no)], tensor, items)

    def finalize(self, req_id, state):
        return self.program.finalize(req_id, state)


def bind_llama_hidden_states(program, declaration, num_layers):
    """Bind legacy HF hidden-state coordinates to audited Llama HookPoints.

    HF h[0..N-1] are block inputs; h[N] is the final normalized output.
    The frozen bank historically names both as residual-pre. This opt-in
    adapter corrects that boundary without relabeling the physical tensor.
    Other architectures need their own semantic audit, not a name-based alias.
    """
    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError("num_layers must be a positive integer")
    if declaration.bindings or declaration.act_name != "blocks.hook_resid_pre":
        raise ValueError("expected an unbound HF hidden-state declaration")
    if any(l > num_layers for l in declaration.layers):
        raise ValueError("hidden-state index exceeds model depth")
    if not all(program.matches(*h) for h in declaration.hooks):
        raise ValueError("program does not accept declared logical inputs")
    if num_layers not in declaration.layers:
        return program, declaration
    bound = replace(declaration, bindings=tuple(
        (l, "hook_final_ln", -1) if l == num_layers else
        (l, declaration.act_name, l) for l in declaration.layers))
    return BoundInputProbe(program, bound), bound


class InputCoverage:
    def __init__(self):
        self.ranges = {}
        self.duplicates = {}

    def record(self, hook, lo, hi):
        old = self.ranges.get(hook, ())
        if not old:
            self.ranges[hook] = ((lo, hi),)
            return
        if len(old) == 1 and old[0][1] == lo and hi > lo:
            # Ordinary contiguous decode extends one span with no overlap.
            # Keep any previously recorded duplicates: a later valid suffix
            # cannot repair duplicated inputs earlier in this trajectory.
            self.ranges[hook] = ((old[0][0], hi),)
            return
        overlaps = tuple((max(lo, a), min(hi, b)) for a, b in old
                         if lo < b and a < hi)
        if overlaps:
            self.duplicates[hook] = union_intervals((*self.duplicates.get(hook, ()), *overlaps))
        self.ranges[hook] = union_intervals((*old, (lo, hi)))

    def error(self, hooks, required):
        for hook in hooks:
            spans = self.ranges.get(hook, ())
            for lo, hi in required:
                if not any(a <= lo and hi <= b for a, b in spans):
                    return "missing_declared_inputs"
                if any(lo < b and a < hi for a, b in self.duplicates.get(hook, ())):
                    return "duplicate_declared_inputs"
        return ""


def required_inputs(declaration, prompt, *, progress=None, position=None):
    """Return (finite required ranges, error), without guessing completion.

    Semantic candidates are not all required: only the resolved score position
    is. Fixed positions are required even when a response is too short, in
    which case the missing-input check must abstain instead of using a fallback.
    """
    if declaration.steps.mode == "last_content":
        return ((), "unresolved_position") if position is None else (((position, position + 1),), "")
    spans = declaration.steps.resolve(prompt)
    if declaration.terminal_input == "last" or any(hi is None for _, hi in spans):
        if progress is None or not progress.finished:
            return (), "unresolved_input_extent"
        if progress.generated_tokens == 0:
            return (), "missing_declared_inputs"
        if declaration.terminal_input != "none" and position is None:
            return (), "unresolved_terminal_input"
        end = position + 1 if declaration.terminal_input != "none" else progress.position
        spans = (((position, end),) if declaration.terminal_input == "last" else
                 tuple((lo, min(hi, end) if hi is not None else end)
                       for lo, hi in spans if lo < end))
    return spans, ""
