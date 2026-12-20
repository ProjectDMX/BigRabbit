"""Ready-input scoring, independent of the serving/transport implementation.

Known built-in heads can share matrix execution. PreparedProbe programs opt in
to ready-input scheduling but retain their own scoring computation. Ordinary
Probe callbacks are never inspected or rewritten.
"""
from collections import OrderedDict
from dataclasses import dataclass
from itertools import count

import torch

from .probes import LinearProbe, MLPProbe, PreparedProbe
from .input_binding import BoundInputProbe


_CALLBACK_OVERRIDES = frozenset(("on_slice", "finalize", "finalize_at", "_score",
                               "prepare_input", "finalize_input", "finalize_input_at"))
_BINDING_OVERRIDES = _CALLBACK_OVERRIDES | {"_program_input", "score_input"}


def scoring_type(probe):
    """Only the exact repository-owned input adapter preserves program type.

    Keep the adapter as the execution/cache owner. Unwrapping its identity would
    lose registry retirement and sharing boundaries between distinct bindings.
    """
    return type(probe.program) if type(probe) is BoundInputProbe else type(probe)


def prepared_program(probe):
    return issubclass(scoring_type(probe), PreparedProbe)


@dataclass
class ReadyInput:
    probe: object
    tensor: torch.Tensor
    identity: object


class BatchedScorer:
    def __init__(self, cache_size=64, *, batching=True):
        if type(batching) is not bool:
            raise ValueError("batching must be boolean")
        self.batching = batching
        self.activity = None
        self._ids = count(1)
        self._transitions = {}
        self._weights = OrderedDict()
        self._cache_size = cache_size
        self.stats = dict(linear_batches=0, mlp_batches=0, scalar_calls=0,
                          prepared_calls=0,
                          multi_row_batches=0, cross_probe_batches=0,
                          scored_inputs=0, weight_builds=0, fallback_groups=0,
                          small_batch_bypasses=0, max_rows=0, max_heads=0)

    @staticmethod
    def supports(probe):
        # In particular, never bypass a user subclass overriding on_slice,
        # finalize, pooling or _score, even if it inherits LinearProbe.
        if type(probe) is BoundInputProbe:
            if not _BINDING_OVERRIDES.isdisjoint(vars(probe)):
                return False
            probe = probe.program
        if isinstance(probe, PreparedProbe):
            positional = getattr(probe, "requires_position", False)
            return (type(probe).on_slice is PreparedProbe.on_slice
                    and type(probe).finalize is PreparedProbe.finalize
                    and "on_slice" not in vars(probe) and "finalize" not in vars(probe)
                    and not (probe.finalizes_on_input and (probe.streaming or positional))
                    and (not positional or (
                        type(probe).finalize_at is PreparedProbe.finalize_at
                        and "finalize_at" not in vars(probe)
                        and type(probe).finalize_input_at is not PreparedProbe.finalize_input_at)))
        return (type(probe) in (LinearProbe, MLPProbe) and probe.pooling in (
            "last", "stream", "final", "mean", "at_index")
                and _CALLBACK_OVERRIDES.isdisjoint(vars(probe)))

    def clear_cached_parameters(self):
        """A retired monitor must not be kept alive by cached weight stacks."""
        self._weights.clear()
        self._transitions.clear()

    def retire_parameters(self, program_ids):
        """Evict stacks containing retired programs, preserving live-only stacks."""
        self._weights = OrderedDict((key, value) for key, value in self._weights.items()
                                    if not any(part[0] in program_ids for part in key))
        self._transitions.clear()

    def begin_dispatch(self):
        # Integer history IDs live in request state. Only transitions made in
        # this dispatch need interning; no history graph or tensors are retained.
        self._transitions.clear()

    def source_id(self):
        return next(self._ids)

    def prepare(self, probe, sl, state, source_id):
        if prepared_program(probe):
            return self._prepared(probe, self._prepare_call(probe, "prepare_input", sl, state))
        predecessor = state.get("_batch_source")
        before_count = state.get("cnt", 0)
        if probe.pooling == "mean" and state.get("cnt", 0) and predecessor is None:
            # An earlier scalar callback may have accumulated an untracked
            # prefix. Such histories must not all look like the empty prefix.
            predecessor = ("private", next(self._ids))
        h = probe.prepare_input(sl, state)
        if sl.tensor.numel():
            if probe.pooling == "final" and state.get("max_et") == sl.end_token:
                state["_batch_source"] = ("row", source_id)
            elif probe.pooling == "mean" and state.get("cnt", 0) != before_count:
                transition = (predecessor, source_id)
                if transition not in self._transitions:
                    self._transitions[transition] = ("mean", next(self._ids))
                state["_batch_source"] = self._transitions[transition]
            elif probe.pooling == "at_index":
                keys = state.setdefault("_batch_candidates", {})
                for pos in state.get("cand", {}):
                    if sl.start_token <= pos < sl.end_token:
                        keys[pos] = ("row", source_id, pos)
                for pos in tuple(keys):
                    if pos not in state.get("cand", {}):
                        del keys[pos]
        return None if h is None else ReadyInput(probe, h, ("row", source_id))

    def row_input(self, probe, tensor, identity):
        """A ready input for one already clipped response row.

        Same identity rules as prepare(): a known head's row keeps its source
        identity so matching histories may share execution; a prepared
        program's input stays private.
        """
        if prepared_program(probe):
            return ReadyInput(probe, tensor, ("prepared", next(self._ids)))
        return ReadyInput(probe, tensor, ("row", identity))

    def finalize(self, probe, req_id, state):
        if prepared_program(probe):
            return self._prepared(probe, self._prepare_call(probe, "finalize_input", req_id, state))
        h = probe.finalize_input(req_id, state)
        if h is None:
            return None
        key = state.get("_batch_source")
        if probe.pooling == "at_index":
            cand = state.get("cand", {})
            target = state.get("_response_origin", min(cand)) + probe.token_index
            key = state.get("_batch_candidates", {}).get(target)
        # State accumulated on the scalar path has no proven shared ancestry.
        # Give it an independent identity rather than assuming matching shapes
        # imply matching histories.
        if key is None:
            key = ("private", next(self._ids))
        return ReadyInput(probe, h, key)

    def finalize_at(self, probe, req_id, state, position):
        return self._prepared(probe, self._prepare_call(
            probe, "finalize_input_at", req_id, state, position))

    def _prepare_call(self, probe, method, *args):
        if self.activity is not None:
            return self.activity.call(probe, method, *args)
        return getattr(probe, method)(*args)

    def _prepared(self, probe, tensor):
        if tensor is None:
            return None
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("prepared probe must return a tensor or None")
        # Preparation is opaque. Equal shape/source does not prove equal
        # histories or features, so never share its storage across programs.
        return ReadyInput(probe, tensor, ("prepared", next(self._ids)))

    def _linear_parameters(self, probes):
        try:
            signature = tuple((id(p), id(p.weight), p.weight._version,
                               tuple(p.weight.shape), p.weight.device, p.weight.dtype,
                               p.bias) for p in probes)
        except RuntimeError:
            # Tensors created in inference_mode have no version counter. They
            # can still be batched, but an unversioned cache would go stale.
            self.stats["weight_builds"] += 1
            return (torch.stack([p.weight for p in probes], dim=1),
                    probes[0].weight.new_tensor([p.bias for p in probes]))
        cached = self._weights.get(signature)
        if cached is not None:
            self._weights.move_to_end(signature)
            return cached[1:]
        w = torch.stack([p.weight for p in probes], dim=1)
        b = w.new_tensor([p.bias for p in probes])
        # Retain original weights so allocator pointer/ID reuse cannot make an
        # unrelated model look like this cached parameter set.
        self._weights[signature] = (tuple(p.weight for p in probes), w, b)
        self.stats["weight_builds"] += 1
        while len(self._weights) > self._cache_size:
            self._weights.popitem(last=False)
        return w, b

    def score(self, ready):
        """Return scores/None/exceptions in original order, without retaining X.

        First group rows for one probe, then combine linear heads ONLY when
        their ordered input identities match. A partial overlap produces
        separate executions; no unselected pair is scored speculatively.
        """
        results = [None] * len(ready)
        if not self.batching:
            # The same prepared inputs, queue and delivery path, with exactly
            # one execution per selected input. Do not re-run preparation or
            # bypass the scoring buffer to implement the compute ablation.
            with torch.no_grad():
                for i, item in enumerate(ready):
                    prepared = prepared_program(item.probe)
                    try:
                        results[i] = (item.probe.score_input(item.tensor) if prepared
                                      else item.probe._score(item.tensor))
                    except Exception as exc:
                        results[i] = exc
                    self.stats["prepared_calls" if prepared else "scalar_calls"] += 1
                    self.stats["scored_inputs"] += 1
            return results
        by_probe = {}
        for i, item in enumerate(ready):
            shape = (tuple(item.tensor.shape), item.tensor.device, item.tensor.dtype)
            by_probe.setdefault((id(item.probe), shape), []).append((i, item))
        groups = {}
        for rows in by_probe.values():
            p = rows[0][1].probe
            if scoring_type(p) is LinearProbe and p.weight is None:
                continue
            if scoring_type(p) is MLPProbe and p.weights is None:
                continue
            first = rows[0][1].tensor
            kind = "linear" if scoring_type(p) is LinearProbe else id(p)
            key = (kind, tuple(x.identity for _, x in rows), tuple(first.shape),
                   first.device, first.dtype, str(getattr(p, "deadline_class", "")))
            groups.setdefault(key, []).append(rows)
        return self._score_groups(groups.values(), results)

    def score_prebatched(self, ready, rows):
        """Consume one probe-major scheduler batch without regrouping it.

        Validate the claimed rectangle against actual inputs. Unsupported or
        incompatible layouts use the ordinary grouping path. This entry point
        does not trust equal tensor shapes as evidence of shared histories.
        Validation, including tensor metadata, is part of execution cost.
        """
        if not ready:
            return []
        if not isinstance(rows, int) or rows < 1 or len(ready) % rows:
            raise ValueError("invalid prebatched row count")
        if not self.batching:
            return self.score(ready)
        first = ready[0].tensor
        shape, device, dtype = first.shape, first.device, first.dtype
        identities = tuple(item.identity for item in ready[:rows])
        deadline = str(getattr(ready[0].probe, "deadline_class", ""))
        columns, seen = [], set()
        for offset in range(0, len(ready), rows):
            column = ready[offset:offset+rows]
            probe = column[0].probe
            if (id(probe) in seen or not self.supports(probe) or
                    (len(ready) > rows and scoring_type(probe) is not LinearProbe) or
                    str(getattr(probe, "deadline_class", "")) != deadline):
                return self.score(ready)
            if ((scoring_type(probe) is LinearProbe and probe.weight is None) or
                    (scoring_type(probe) is MLPProbe and probe.weights is None)):
                return self.score(ready)
            for r, item in enumerate(column):
                tensor = item.tensor
                if (item.probe is not probe or item.identity != identities[r] or
                        tensor.shape != shape or tensor.device != device or tensor.dtype != dtype):
                    return self.score(ready)
            seen.add(id(probe))
            columns.append(list(enumerate(column, offset)))
        return self._score_groups((columns,), [None]*len(ready))

    def _score_groups(self, groups, results):
        with torch.no_grad():
            for columns in groups:
                n, k = len(columns[0]), len(columns)
                if prepared_program(columns[0][0][1].probe):
                    # A prepared program may supply a vectorized `score_inputs`
                    # over stacked rows; otherwise invoke each input once.
                    # Never retry a successful input when another one fails.
                    for column in columns:
                        batched = getattr(column[0][1].probe, "score_inputs", None)
                        if batched is not None and len(column) > 1:
                            try:
                                values = list(batched(torch.stack([item.tensor for _, item in column])))
                                if len(values) != len(column):
                                    raise ValueError("score_inputs returned a different count")
                            except Exception:
                                self.stats["fallback_groups"] += 1
                            else:
                                for (index, _), value in zip(column, values):
                                    results[index] = value
                                self.stats["prepared_calls"] += 1
                                self.stats["scored_inputs"] += len(column)
                                self.stats["multi_row_batches"] += 1
                                self.stats["max_rows"] = max(len(column), self.stats["max_rows"])
                                continue
                        for index, item in column:
                            try:
                                results[index] = item.probe.score_input(item.tensor)
                            except Exception as exc:
                                results[index] = exc
                            self.stats["prepared_calls"] += 1
                            self.stats["scored_inputs"] += 1
                    continue
                try:
                    if n == k == 1:
                        index, item = columns[0][0]
                        results[index] = item.probe._score(item.tensor)
                        self.stats["scalar_calls"] += 1
                        self.stats["scored_inputs"] += 1
                        continue
                    x = torch.stack([item.tensor for _, item in columns[0]]).float()
                    probes = [rows[0][1].probe for rows in columns]
                    if scoring_type(probes[0]) is LinearProbe:
                        w, b = self._linear_parameters(probes)
                        y = x @ w + b
                        prob_cols = [j for j, p in enumerate(probes) if p.score_space != "logit"]
                        if prob_cols:
                            y[:, prob_cols] = torch.sigmoid(y[:, prob_cols])
                        self.stats["linear_batches"] += 1
                    else:
                        p = probes[0]
                        if p.mean is not None and p.scale is not None:
                            x = (x - p.mean) / p.scale
                        for j, (w, b) in enumerate(zip(p.weights, p.biases)):
                            x = x @ w.T + b
                            if j < len(p.weights) - 1:
                                x = torch.relu(x)
                        y = x.reshape(n, 1)
                        if p.score_space != "logit":
                            y = torch.sigmoid(y)
                        self.stats["mlp_batches"] += 1
                    values = y.tolist()
                    for col, rows in enumerate(columns):
                        for row, (index, _) in enumerate(rows):
                            results[index] = values[row][col]
                    self.stats["multi_row_batches"] += int(n > 1)
                    self.stats["cross_probe_batches"] += int(k > 1)
                    self.stats["scored_inputs"] += n * k
                    self.stats["max_rows"] = max(n, self.stats["max_rows"])
                    self.stats["max_heads"] = max(k, self.stats["max_heads"])
                except Exception:
                    # A malformed head must not suppress another head's result.
                    # Pooling has already run; retry scoring, not accumulation.
                    self.stats["fallback_groups"] += 1
                    for rows in columns:
                        for index, item in rows:
                            try:
                                results[index] = item.probe._score(item.tensor)
                            except Exception as exc:
                                results[index] = exc
        return results
