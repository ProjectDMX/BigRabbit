"""Scoring programs: the probe interface and the shared probe families.

A Probe is a detector that consumes a per-request activation slice (handed to us
by DMI's SubmitFn callback) and produces a score.

Probes read hidden states. Each probe subscribes to a
specific (act_name, layer_no); the callback routes only matching slices to it.

Two flavors:
  - streaming: emits a score per slice (e.g. per-token entity probe)
  - pooled:    accumulates over the response, emits a final score at finalize()

Per-request state is owned by the callback (see callback.py) and passed in, so
Probe instances stay stateless and shareable across requests/threads.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Optional

import torch


@dataclass
class Slice:
    """One per-request activation slice delivered by DMI's SubmitFn.

    Mirrors the SubmitFn signature (native/csrc/ring/p2p_thread.h:25-33).
    `tensor` is a CPU, contiguous torch.Tensor, already sliced for this request,
    shape [num_tokens, hidden_dim] (num_tokens = end_token - start_token).
    """
    model_id: str
    shard_rank: int
    req_id: str
    act_name: str
    layer_no: int
    start_token: int
    end_token: int
    tensor: torch.Tensor
    prompt_length: Optional[int] = None
    capture_lease: object = None
    capture_ts_us: int = 0

    @property
    def phase(self):
        if self.prompt_length is None:
            return "unknown"
        if self.end_token <= self.prompt_length:
            return "prefill"
        if self.start_token >= self.prompt_length:
            return "decode"
        return "mixed"

    def at_positions(self, start, end):
        """A view of a contained absolute interval; ownership stays unchanged."""
        if not self.start_token <= start < end <= self.end_token:
            raise ValueError("requested positions lie outside the observation")
        if type(self) is Slice:
            return Slice(self.model_id, self.shard_rank, self.req_id,
                         self.act_name, self.layer_no, start, end,
                         self.tensor[start - self.start_token:end - self.start_token],
                         self.prompt_length, self.capture_lease, self.capture_ts_us)
        return replace(self, start_token=start, end_token=end,
                       tensor=self.tensor[start - self.start_token:end - self.start_token])

    def at_hook(self, act_name, layer_no):
        """Independent metadata view, sharing the original tensor and lease.

        Avoid general dataclass field discovery on the stock hot path. Subclasses
        keep replace semantics, including additional fields and post-init logic.
        Even an unchanged hook gets a new object: a program may mutate metadata.
        """
        if type(self) is Slice:
            return Slice(self.model_id, self.shard_rank, self.req_id,
                         act_name, layer_no, self.start_token, self.end_token,
                         self.tensor, self.prompt_length, self.capture_lease,
                         self.capture_ts_us)
        return replace(self, act_name=act_name, layer_no=layer_no)

    def response_only(self):
        """Clip at the known prompt boundary; None means no response rows.

        The legacy width fallback is used only for old producers that supply
        no request context. The serving adapter supplies an explicit boundary.
        """
        if self.prompt_length is None:
            return self if self.tensor.shape[0] == 1 else None
        start = max(self.start_token, self.prompt_length)
        if start >= self.end_token:
            return None
        return self if start == self.start_token else self.at_positions(start, self.end_token)


@dataclass
class HookBatch:
    """One (step x hook) unit delivered by DMI's batch-submit path.

    Mirrors the HookBatch schema (native/csrc/ring/batch_queue.h): the WHOLE
    reshaped [total_tokens, ...] hook tensor the producer wrote, plus a layout
    table, handed across the boundary ONCE per hook per step instead of once per
    request. `tensor` is a CPU view of the p2p pool buffer.

    COPY-OUT CONTRACT: `tensor` aliases a pooled transport buffer, which is
    reused only after its last view is gone. A view is safe to read while it is
    held, but it keeps the whole step's buffer and shares its memory with other
    readers. A consumer may hold views while it finishes a step. A probe that
    RETAINS any row in its state (keep-last hidden, at_index candidates) MUST
    `.clone()` that row -- see Probe.on_slice's copy-out contract.

    `segments` is an int32 [N,4] CPU tensor, one row per request in `req_ids`
    order: (dim0_offset, db_start, db_end, orig_position). Request j's activation
    view is `tensor[dim0 : dim0 + (db_end - db_start)]` -- uniform across hook
    kinds (FINAL_LOGITS carries db_end-db_start==1 and dim0 = orig_position, so
    the same formula selects its single logit row).
    """
    model_id: str
    shard_rank: int
    act_name: str
    layer_no: int
    node_id: int
    step_seq: int
    last_in_step: bool
    tensor: torch.Tensor
    req_ids: list
    segments: torch.Tensor
    capture_lease: object = None
    capture_ts_us: int = 0


class Probe(ABC):
    """Base class for a pluggable detector.

    Subclasses set `name`, `act_name`, `layer_no`, `streaming` and implement
    `on_slice` (and optionally `finalize`).
    """

    name: str = "probe"
    act_name: str = ""          # activation to subscribe to (e.g. "blocks.ln2")
    layer_no: int = -1          # layer to subscribe to (-1 = any layer)
    streaming: bool = False     # True: score per slice; False: pooled, score at finalize
    # An ordinary callback may finish once its declared inputs arrive, e.g. a
    # prompt-final monitor. Its first score is terminal for that monitor/request,
    # not for generation. Missing inputs must still produce a completion absence.
    finalizes_on_input: bool = False
    # WHEN this probe's verdict is due (PolicySpec.deadline_class value, stamped
    # by policy_bank.load). "" = unknown/ad-hoc probe -- never None, so
    # getattr(probe, "deadline_class", "") consumers can't be handed a None.
    deadline_class: str = ""

    def matches(self, act_name: str, layer_no: int) -> bool:
        """Whether this probe should receive a slice with the given (act, layer)."""
        return act_name == self.act_name and (self.layer_no < 0 or layer_no == self.layer_no)

    @abstractmethod
    def on_slice(self, s: Slice, state: dict) -> Optional[float]:
        """Process one slice.

        Return a float score now (streaming probes), or None to accumulate into
        `state` (pooled probes). `state` is a per-(request, probe) dict the
        callback persists across slices and clears on finalize.

        COPY-OUT CONTRACT: `s.tensor` may be a VIEW of a pooled transport buffer
        that other probes read too, and that stays in use while any view of it
        exists. Do not modify it. If you store any row of it into `state`, you
        MUST `.clone()` that row, or it keeps the whole step's buffer for as long
        as the state lives -- note `.float()` on an
        already-float32 tensor is a no-op that returns the SAME storage (still a
        view), and `s.tensor[-1]` / `s.tensor[0]` are index views. Reductions
        (`.sum`/`.mean`) allocate new tensors and are safe. Streaming probes that
        return a score immediately retain nothing. (The per-slice path can clone
        each slice in DMI, see clone_slices; the batch-submit path never does.
        Cloning one hidden row is cheap and correct on both paths.)
        """
        ...

    def iter_slices(self, b: "HookBatch"):
        """Yield the per-request Slice views of a HookBatch, in req_ids order.
        Request j's view is
        `tensor[dim0 : dim0 + (db_end - db_start)]`, uniform across hook kinds.
        Views alias the pool buffer -- the copy-out contract (on_slice) applies
        to anything a probe keeps. The worker may batch known heads after
        preparing their inputs; this iterator remains the ordinary-program
        fallback and does not change the transport protocol."""
        seg = b.segments
        for j, rid in enumerate(b.req_ids):
            dim0 = int(seg[j, 0]); db_s = int(seg[j, 1]); db_e = int(seg[j, 2])
            n = db_e - db_s
            if n <= 0:
                continue
            view = b.tensor[dim0:dim0 + n]
            yield Slice(b.model_id, b.shard_rank, rid, b.act_name, b.layer_no,
                        db_s, db_e, view)

    def finalize(self, req_id: str, state: dict) -> Optional[float]:
        """Called when a request ends. Pooled probes emit their final score here.

        Default: no-op (streaming probes already emitted per slice).
        """
        return None


class PreparedProbe(Probe):
    """Opt in to scheduling without exposing the scoring program's internals.

    Preparation updates per-request state and returns None until a complete
    scoring input exists. A returned tensor may have any shape. ``score_input``
    consumes only that tensor, not mutable request state, and must not mutate
    the input. Execution can be delayed or reordered across independent ready
    inputs; state updates retain their original order. The usual copy-out
    contract applies to tensors retained during preparation.

    Inherit the on_slice/finalize wrappers unchanged to enable scheduling.
    Overriding either preserves ordinary callback execution instead. There is
    no automatic vectorization or cross-probe fusion for this interface.
    Programs requiring an externally resolved position implement
    finalize_input_at and retain the inherited finalize_at wrapper as well.
    With finalizes_on_input=True, the first ready input is terminal: the worker
    stops feeding that request/monitor and drains its queued score at completion.
    Preparation must also suppress duplicate readiness for standalone callers.
    """

    # Opt-in for an independent multi-hook observation: worker-owned state is
    # shared across hook fragments at the same request/position, then discarded
    # when preparation returns a ready tensor. No state crosses token positions.
    # The program must clone retained rows and return exactly one input per join.
    joins_independent_inputs: bool = False

    @abstractmethod
    def prepare_input(self, s: Slice, state: dict) -> Optional[torch.Tensor]:
        ...

    def finalize_input(self, req_id: str, state: dict) -> Optional[torch.Tensor]:
        return None

    def finalize_input_at(self, req_id: str, state: dict,
                          position: int) -> Optional[torch.Tensor]:
        """Optional completion input at an externally resolved token position."""
        raise NotImplementedError("this program does not support positional completion")

    @abstractmethod
    def score_input(self, tensor: torch.Tensor) -> Optional[float]:
        ...

    def on_slice(self, s, state):
        tensor = self.prepare_input(s, state)
        return None if tensor is None else self.score_input(tensor)

    def finalize(self, req_id, state):
        tensor = self.finalize_input(req_id, state)
        return None if tensor is None else self.score_input(tensor)

    def finalize_at(self, req_id, state, position):
        tensor = self.finalize_input_at(req_id, state, position)
        return None if tensor is None else self.score_input(tensor)


# --------------------------------------------------------------------------- #
# Skeleton probes                                                             #
# --------------------------------------------------------------------------- #

class MeanActivationProbe(Probe):
    """Placeholder probe: score = mean |activation| of the last token.

    Not a real detector — exists to smoke-test the end-to-end pipeline
    (capture → callback → score → dashboard) before wiring trained probes.
    """

    def __init__(self, act_name: str, layer_no: int, name: Optional[str] = None):
        self.name = name or f"mean_act@L{layer_no}"
        self.act_name = act_name
        self.layer_no = layer_no
        self.streaming = True

    def on_slice(self, s: Slice, state: dict) -> Optional[float]:
        if s.tensor.numel() == 0:
            return None
        last = s.tensor[-1]  # [hidden_dim], current token's hidden state
        return last.float().abs().mean().item()


class _PooledHiddenProbe(Probe):
    """Shared pooling/finalize for hidden-state probes that score a single
    hidden vector. A subclass only implements `_score(h) -> float | None`; the
    `pooling` strategy (which token's hidden to score, and when) is identical
    across the family, so LinearProbe / MLPProbe / future probes reuse it.

    `pooling`:
      - "last":   score every slice's last token now (streaming).
      - "stream": score the last response row in each slice; prefill skipped.
      - "final":  keep the hidden at the HIGHEST token position seen, score once
                  at finalize (= the response's final token).
      - "mean":   running mean over response rows, score at finalize.
      - "at_index": score the hidden at a fixed RESPONSE-RELATIVE token position
                  (`self.token_index`; position 0 = first response token), the
                  position the probe was trained on (e.g. LLMsKnow's swept best
                  token_pos). The serving adapter supplies the prompt length,
                  so sparse capture does not move the response origin.

    Producers without prompt_length retain the legacy single-row decode
    convention. They cannot distinguish one-row prefill or resolve a response
    index after missing its prefix. New serving integrations supply context.
    """

    token_index: int = -1   # target position for pooling="at_index"

    def _score(self, h: torch.Tensor) -> Optional[float]:
        raise NotImplementedError

    def on_slice(self, s: Slice, state: dict) -> Optional[float]:
        h = self.prepare_input(s, state)
        return None if h is None else self._score(h)

    def prepare_input(self, s: Slice, state: dict) -> Optional[torch.Tensor]:
        """Update pooling state and return a vector only when ready to score.

        The scalar and batched execution paths use the same pooling semantics.
        Retained vectors obey the copy-out contract; immediate vectors are views
        whose lifetime ends with the current dispatch.
        """
        if s.tensor.numel() == 0:
            return None
        if self.pooling == "last":
            return s.tensor[-1]
        if self.pooling == "stream":
            # Sparse prompt-tail capture can also contain just one row.
            s = s.response_only()
            if s is None:
                return None
            return s.tensor[-1]
        if self.pooling == "final":
            # keep the hidden at the HIGHEST token position seen, scored once at
            # finalize (= the response's final token, the position the probe was
            # trained on). Tracking max end_token (not "last slice processed")
            # makes this independent of ring/queue arrival order, so a prefill
            # slice can't clobber the final decode token.
            if s.end_token >= state.get("max_et", -1):
                state["max_et"] = s.end_token
                # COPY-OUT even for FP32 input. Fuse conversion and ownership
                # into one copy; float().clone() allocates twice for BF16.
                state["last_h"] = s.tensor[-1].to(dtype=torch.float32, copy=True)
            return None
        if self.pooling == "at_index":
            if s.prompt_length is not None:
                state["_response_origin"] = s.prompt_length
                target = s.prompt_length + self.token_index
                if s.start_token <= target < s.end_token:
                    state["cand"] = {target: s.tensor[target - s.start_token].to(dtype=torch.float32, copy=True)}
                return None
            # hidden at RESPONSE-relative position `token_index`. Live decode
            # delivers each response token as a SINGLE-token slice; the (multi-
            # token) prefill/prompt slice is skipped so token_index counts from
            # the response start, not absolute sequence position (counting from
            # start_token would be wrong: it is absolute = prompt_len+k).
            # Response origin = the lowest start_token seen; keep only the lowest
            # (token_index+1) positions so the target survives regardless of
            # arrival order, with O(token_index) memory.
            if s.tensor.shape[0] != 1:
                return None
            cand = state.setdefault("cand", {})
            position = int(s.start_token)
            if cand and len(cand) >= self.token_index + 1 and position > max(cand):
                # Only the lowest positions can contribute to this input.
                # Avoid copying a candidate we would immediately discard.
                return None
            # Retained across calls: do not alias reusable transport storage.
            cand[position] = s.tensor[0].to(dtype=torch.float32, copy=True)
            if len(cand) > self.token_index + 1:
                del cand[max(cand)]
            return None
        # Clip by position, not slice width: chunking and masking can change
        # the number of rows without changing which tokens belong to the prompt.
        s = s.response_only()
        if s is None:
            return None
        running = state.get("sum")
        cnt = state.get("cnt", 0)
        slice_sum = s.tensor.float().sum(dim=0)
        state["sum"] = slice_sum if running is None else running + slice_sum
        state["cnt"] = cnt + s.tensor.shape[0]
        return None

    def finalize(self, req_id: str, state: dict) -> Optional[float]:
        h = self.finalize_input(req_id, state)
        return None if h is None else self._score(h)

    def finalize_input(self, req_id: str, state: dict) -> Optional[torch.Tensor]:
        """Return the final feature vector without applying its prediction head."""
        if self.pooling == "final":
            return state.get("last_h")
        if self.pooling == "at_index":
            cand = state.get("cand")
            if not cand:
                return None
            target = state.get("_response_origin", min(cand)) + self.token_index
            return cand.get(target)
        if self.pooling != "mean":
            return None
        running = state.get("sum")
        cnt = state.get("cnt", 0)
        if running is None or cnt == 0:
            return None
        return running / cnt


class LinearProbe(_PooledHiddenProbe):
    """Linear hidden-state probe: score = sigmoid(w . h + b).

    Covers the linear probe family (SEPs, SAPLMA-linear, Geometry-of-Truth, entity
    probe) once real weights are loaded. `streaming=True` for "last"/"stream",
    `False` for the pooled "final"/"mean".
    """

    def __init__(
        self,
        act_name: str,
        layer_no: int,
        weight: Optional[torch.Tensor] = None,   # [hidden_dim]
        bias: float = 0.0,
        pooling: str = "last",
        name: Optional[str] = None,
        token_index: int = -1,                   # target pos for pooling="at_index"
        score_space: str = "prob",               # "prob" | "logit"; fp32 sigmoid
                                                 # saturates past |logit|~17, tying
                                                 # extreme scores — rank in logit space
    ):
        # default name includes layer+pooling so two LinearProbes don't collide
        # on the (req_id, name) state key; override `name` to disambiguate further.
        self.name = name or f"linear@L{layer_no}.{pooling}"
        self.act_name = act_name
        self.layer_no = layer_no
        self.weight = weight.float() if weight is not None else None
        self.bias = float(bias)
        self.pooling = pooling
        self.token_index = int(token_index)
        self.streaming = pooling in ("last", "stream")
        self.score_space = validate_score_space(score_space)

    def _score(self, h: torch.Tensor) -> Optional[float]:
        if self.weight is None:
            return None  # weights not loaded — skip
        logit = torch.dot(h.float(), self.weight) + self.bias
        if self.score_space == "logit":
            return logit.item()
        return torch.sigmoid(logit).item()


class MLPProbe(_PooledHiddenProbe):
    """MLP hidden-state probe: score = sigmoid(MLP(standardize(h))).

    Covers SAPLMA-style detectors: a small fully-connected net (default
    [2048,1024,512] -> 1, ReLU) on one layer's last/final-token residual stream,
    with the training StandardScaler kept explicit (`mean`/`scale`) so the saved
    weights stay the raw classifier. Same pooling semantics as LinearProbe, so
    the ProbeWorker serves it with no changes. Dropout is train-only and omitted
    at inference.
    """

    def __init__(
        self,
        act_name: str,
        layer_no: int,
        weights: Optional[list] = None,   # list of [out, in] torch.Tensor
        biases: Optional[list] = None,    # list of [out] torch.Tensor
        mean: Optional[torch.Tensor] = None,   # StandardScaler mean [hidden_dim]
        scale: Optional[torch.Tensor] = None,  # StandardScaler scale [hidden_dim]
        pooling: str = "final",
        name: Optional[str] = None,
        score_space: str = "prob",             # "prob" | "logit"; see LinearProbe
    ):
        self.score_space = validate_score_space(score_space)
        self.name = name or f"mlp@L{layer_no}.{pooling}"
        self.act_name = act_name
        self.layer_no = layer_no
        self.weights = [w.float() for w in weights] if weights else None
        self.biases = [b.float() for b in biases] if biases else None
        self.mean = mean.float() if mean is not None else None
        self.scale = scale.float() if scale is not None else None
        self.pooling = pooling
        self.streaming = pooling in ("last", "stream")

    def _score(self, h: torch.Tensor) -> Optional[float]:
        if self.weights is None:
            return None  # weights not loaded — skip
        x = h.float()
        if self.mean is not None and self.scale is not None:
            x = (x - self.mean) / self.scale
        n = len(self.weights)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = w @ x + b                       # w: [out, in]
            if i < n - 1:
                x = torch.relu(x)
        if self.score_space == "logit":
            return x.squeeze().item()
        return torch.sigmoid(x.squeeze()).item()


class TrajectoryProbe(PreparedProbe):
    """Internal-Monologue-style probe (Chrabaszcz et al. 2026): run a linear
    truthfulness probe at EACH of a band of layers on EVERY answer token, then
    classify the per-token PROBE TRAJECTORIES (their volatility / trend /
    steady-state), not a single hidden vector. One verdict per request.

    Subscribes to multiple layers; accumulates each layer's per-token probe score
    keyed by token position; at finalize builds 4 features per layer
    (mean, std=volatility, slope=trend, last=steady-state), concatenates them in
    `layers` order, and scores a logistic meta-classifier sigmoid(w.f + b).
    """

    streaming = False
    accumulates_batches = True

    def __init__(self, act_name, layers, dir_w, dir_b, clf_w, clf_b,
                 name: Optional[str] = None, score_space: str = "prob"):
        # dir_w: [n_layers, H] per-layer probe directions; dir_b: [n_layers]
        # clf_w: [4*n_layers] meta-classifier; clf_b: scalar
        # score_space affects ONLY the meta-classifier output; the per-token
        # trajectory scores stay sigmoid (the clf features were trained on them)
        self._trajectories = None               # slot-indexed batched accumulation
        self.score_space = validate_score_space(score_space)
        self.name = name or "monologue"
        self.act_name = act_name
        self.layers = list(layers)
        self.layer_no = -1                      # multi-layer; matches() overridden
        self._lset = set(self.layers)
        self.dir_w = dir_w.float() if dir_w is not None else None
        self.dir_b = dir_b.float() if dir_b is not None else None
        self.clf_w = clf_w.float() if clf_w is not None else None
        self.clf_b = float(clf_b)

    def matches(self, act_name: str, layer_no: int) -> bool:
        return act_name == self.act_name and layer_no in self._lset

    def prepare_input(self, s: Slice, state: dict) -> Optional[torch.Tensor]:
        if self.dir_w is None or s.tensor.numel() == 0:
            return None
        li = self.layers.index(s.layer_no)
        w, b = self.dir_w[li], self.dir_b[li]
        traj = state.setdefault("traj", {}).setdefault(s.layer_no, {})
        H = s.tensor.float()
        if len(H) == 1:
            traj[int(s.start_token)] = torch.sigmoid(torch.dot(H[0], w) + b).item()
        else:
            scores = torch.sigmoid(torch.mv(H, w) + b).tolist()
            traj.update((int(s.start_token)+i, score) for i, score in enumerate(scores))
        return None

    @staticmethod
    def _feats(scores) -> list:
        """[mean, std (volatility), slope (trend), last (steady-state)]."""
        return TrajectoryProbe._tensor_feats(torch.tensor(scores, dtype=torch.float32))

    @staticmethod
    def _tensor_feats(t) -> list:
        n = len(t)
        if n == 0:
            return [0.0, 0.0, 0.0, 0.0]
        mean = t.mean().item()
        std = t.std(unbiased=False).item() if n > 1 else 0.0
        if n > 1:
            x = torch.arange(n, dtype=torch.float32)
            xc = x - x.mean()
            slope = (torch.dot(xc, t - t.mean()) / (xc.pow(2).sum() + 1e-8)).item()
        else:
            slope = 0.0
        return [mean, std, slope, t[-1].item()]

    def accumulate_batch(self, act_name: str, layer_no: int, tensor, items) -> None:
        """Score one HookBatch's rows for every selected request with one mv.

        `items` are (slot, row_lo, row_hi, pos_lo, state) tuples, rows already
        clipped to the response and `pos_lo` response-relative. Per-token
        trajectory scores land in slot columns with one index_put_.
        """
        if self.dir_w is None or not items:
            return
        from .accumulators import SlotTrajectories, expand_items
        li = self.layers.index(layer_no)
        cols = self._trajectories
        if cols is None:
            cols = self._trajectories = SlotTrajectories(len(self.layers))
        for slot, _, _, _, state in items:
            if state.get("_slot") is None:
                if "traj" in state:
                    raise RuntimeError("request mixes scalar and batched accumulation")
                cols.open(slot)
                state["_slot"] = slot
            elif state["_slot"] != slot:
                raise RuntimeError("request slot changed during accumulation")
        w, b = self.dir_w[li], self.dir_b[li]
        if len(items) == 1:
            slot, lo, hi, pos, _ = items[0]
            H = tensor[lo:hi].float()
            scores = (torch.sigmoid(torch.dot(H[0], w) + b).reshape(1) if hi - lo == 1
                      else torch.sigmoid(torch.mv(H, w) + b))
            cols.put_run(li, slot, pos, scores)
            return
        rows, slots, positions, max_position = expand_items(items)
        H = tensor.index_select(0, rows).float()
        scores = torch.sigmoid(torch.mv(H, w) + b)
        cols.put(li, slots, positions, scores, max_position)

    def finalize_input(self, req_id: str, state: dict) -> Optional[torch.Tensor]:
        if self.clf_w is None:
            return None
        slot = state.get("_slot")
        if slot is not None:
            if "traj" in state:
                raise RuntimeError("request mixes scalar and batched accumulation")
            parts = []
            for li in range(len(self.layers)):
                scores = self._trajectories.read(li, slot)
                if scores.numel():
                    parts.append(torch.stack((torch.full_like(scores, float(li)), scores), dim=1))
            if not parts:
                return torch.empty((0, 2), dtype=torch.float32)
            return torch.cat(parts)
        traj = state.get("traj", {})
        # Compact scalar trajectories, not retained H-dimensional activations.
        # Layer indices preserve ragged histories; rows within each layer keep
        # position order, including the original last-write-wins semantics.
        rows = [(li, traj[layer][pos]) for li, layer in enumerate(self.layers)
                for pos in sorted(traj.get(layer, {}))]
        return torch.tensor(rows, dtype=torch.float32).reshape(-1, 2)

    def score_input(self, trajectories: torch.Tensor) -> Optional[float]:
        feat = []
        for li in range(len(self.layers)):
            seq = trajectories[trajectories[:, 0] == li, 1]
            feat.extend(self._tensor_feats(seq))
        f = torch.tensor(feat, dtype=torch.float32)
        logit = torch.dot(f, self.clf_w) + self.clf_b
        if self.score_space == "logit":
            return logit.item()
        return torch.sigmoid(logit).item()


def validate_score_space(value):
    if not isinstance(value, str) or value not in ("prob", "logit"):
        raise ValueError("score_space must be 'prob' or 'logit'")
    return value


def artifact_score_space(artifact):
    """Honor scalar NPZ metadata; pre-metadata classifier artifacts used probability.

    Missing metadata preserves that legacy convention. Malformed or unknown
    metadata must not silently select sigmoid. This helper does not apply to
    distance/rule monitors with their own units.
    """
    if "score_space" not in artifact:
        return "prob"
    value = artifact["score_space"]
    if hasattr(value, "ndim"):
        if value.ndim != 0:
            raise ValueError("score_space metadata must be scalar")
        value = value.item()
    return validate_score_space(value)
