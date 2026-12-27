"""Native MTP drafting: the checkpoint's MTP layer drafts from the target's last real streams
and keeps its own attention history in the target's pages.

MTP row ``t`` pairs the target's final streams ``R[t]`` (its ``layer_group_features``: Qwen's
residual streams, GLM-5.3's head input) with token ``t+1`` at logical position ``t``. Its
history row and index keys are stored one slot ahead, in target slot ``t+1``, so a page only
holds rows that depend on its own tokens. Once a request has consumed ``c`` tokens, rows
``[0, c-1)`` are history and ``R[c-1]`` waits in the request's tail state. Prefill and AR
forwards add their rows right after they run; a round drafts from ``(R[c-1], x[c])`` and its
commit adds the rows the target retained, from the verify forward's real streams.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import torch

from bigrabbit.core import Batch, get_global_ctx
from bigrabbit.distributed import DistributedCommunicator
from bigrabbit.kernel.triton.speculative_metadata import (
    greedy_draft_kernel, mtp_commit_streams_kernel, mtp_commit_tail_kernel, store_tokens_kernel)

from . import DraftResult, empty_draft, proposal_confidence, store_drafts

# Rows per history write: its fusion and projection transients stay bounded on long prompts.
_HISTORY_ROWS = 1024


def _upload(values, device, dtype=torch.int64) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def _slot(req) -> int:
    return req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx


class _IntRegions:
    """Named int32 regions of one device buffer, filled from host lists in one copy; graphs
    that read them are captured against the full-capacity views."""

    def __init__(self, sizes: dict[str, int], device) -> None:
        self.offsets, total = {}, 0
        for name, size in sizes.items():
            self.offsets[name] = (total, size)
            total += size
        self.device = torch.zeros(total, dtype=torch.int32, device=device)

    def view(self, name: str, n: int | None = None) -> torch.Tensor:
        offset, size = self.offsets[name]
        return self.device[offset:offset + (size if n is None else n)]

    def fill(self, **fields) -> None:
        """Each region's prefix from its host list, then one upload. The pinned source is a
        fresh allocation: the caching host allocator keeps it until the copy has completed,
        so back-to-back fills never overwrite an upload in flight."""
        end = max(self.offsets[name][0] + len(values) for name, values in fields.items())
        host = torch.zeros(end, dtype=torch.int32, pin_memory=True)
        for name, values in fields.items():
            offset, size = self.offsets[name]
            assert len(values) <= size, (name, len(values), size)
            host[offset:offset + len(values)] = torch.tensor(values, dtype=torch.int32)
        self.device[:end].copy_(host, non_blocking=True)


class MTPRuntime:
    """The engine's MTP layer and the history it writes into the target's pages."""

    # Its input features are the target's layer-group state, already counted by the model.
    feature_bytes_per_token = 0

    def __init__(self, engine, mtp) -> None:
        self.engine, self.mtp = engine, mtp
        self.comm = DistributedCommunicator() if engine.config.tp_info.size > 1 else None
        self.history_rows = 0
        weights = [*mtp.state_dict().values(), *(mtp.layer.mlp.experts.expert_banks or {}).values()]
        self.weight_bytes = sum(t.numel() * t.element_size() for t in weights)
        # What the weights actually are, reported apart from the target's formats.
        self.weight_dtype = ",".join(sorted({str(t.dtype).removeprefix("torch.") for t in weights}))
        self.weight_residency = ",".join(sorted({t.device.type for t in weights}))
        config = engine.config
        # Head rows a draft scores: an explicit count, else the component's default prefix when
        # it is shorter than the head and the head is whole on this rank.
        self.draft_rows = config.speculative_draft_vocab
        if (self.draft_rows is None and config.tp_info.size == 1
                and config.model_config.vocab_size > mtp.draft_vocab):
            self.draft_rows = mtp.draft_vocab
        self.inputs: dict[str, torch.Tensor] = {}  # a draft step's static inputs, see stage()
        self.ints: _IntRegions | None = None  # the host-built part of those inputs
        self.draft = None  # the attention's addressing of the draft rows
        self.graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self.round_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        # Small prefill history writes: static inputs and one graph per row count.
        self.commit: dict[str, torch.Tensor] = {}
        self.commit_ints: _IntRegions | None = None
        self.commit_history = None  # the attention's addressing of those rows
        self.commit_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.commit_reqs = 0  # requests the commit inputs hold

    def _tail(self) -> torch.Tensor:
        return get_global_ctx().linear_state_pool.slot_state(self.mtp.tail_state)

    def _history(self, rows: int, reqs: int):
        """The attention's addressing of a history write of up to ``rows`` MTP rows over
        ``reqs`` requests, stored one slot ahead."""
        return self.engine.attn_backend.create_mtp_history(self.mtp.layer_id, rows, reqs, shift=1)

    def _plan(self, addressing, reqs, firsts, ends) -> dict[str, list[int]]:
        """``addressing``'s write plan of MTP rows ``[first, end)`` per request."""
        return addressing.plan([req.table_idx for req in reqs], [_slot(req) for req in reqs],
                               firsts, ends)

    def advance(self, batch: Batch, features: torch.Tensor) -> None:
        """After a target prefill or AR forward of ``batch`` (its final streams ``features``):
        the rows it made history. A prefill's state captures inside the forward (page-aligned
        prefix snapshots) get the MTP state there too."""
        if batch.is_decode_only:
            self.advance_decode(batch, features)
            self.history_rows += batch.size
            return
        reqs = batch.reqs
        prefill = batch.fla_metadata.prefill if batch.fla_metadata is not None else None
        if prefill is not None:  # a capture at the forward's start: the state before its rows
            self.engine.attn_backend.keep_start(prefill, self.mtp.layer_id)
            prefill.keep_start(self._tail())
        captures = [[(c.pos, c.slot) for c in r.state_captures if c.slot is not None
                     and c.pos is not None and r.cached_len < c.pos < r.device_len]
                    for r in reqs]
        embeddings = None
        if batch.mm_embeds is not None:
            from bigrabbit.models.blocks import embed_input_tokens

            embeddings = embed_input_tokens(self.engine.model.model.embed_tokens, batch.input_ids, batch)
        self.extend(reqs, [r.cached_len for r in reqs], [r.extend_len for r in reqs],
                    features, batch.input_ids, captures, embeddings)
        batch.draft_features = None

    def advance_decode(self, batch: Batch, features: torch.Tensor) -> None:
        """Use the target forward's device metadata; this becomes its final graph nodes."""
        slots = batch.linear_table_idx.long()
        tail = self._tail()
        positions, write = self.engine.attn_backend.mtp_decode_writer(self.mtp.layer_id, batch)
        self.mtp.write_history(tail.index_select(0, slots),
                               self.engine.model.model.embed_tokens.forward(batch.input_ids),
                               positions, write)
        tail.index_copy_(0, slots, features)
        batch.draft_features = None

    def create_commit_buffers(self, requests, rows):
        pool, tail = get_global_ctx().linear_state_pool, self._tail()
        return dict(features=tail.new_empty((rows, tail.shape[1])), streams=tail.new_empty((rows, tail.shape[1])),
                    tokens=torch.zeros(rows, dtype=torch.int32, device=tail.device),
                    original={spec.name: pool.slot_states[spec.name].new_empty(
                        (pool.slot_states[spec.name].shape[0], requests, *spec.shape))
                              for spec in pool._slot_specs if spec.draft})

    def bind_commit_history(self, verify, tables, slots, buffers):
        history = _RoundHistory(self).bind(verify, tables, slots, buffers)
        verify.draft_features, verify.input_ids = history.features, history.tokens
        return history

    def extend(self, reqs, starts, counts, streams, input_ids, captures=None, embeddings=None) -> None:
        """Forward rows ``[start, start+count)`` of each request (``streams`` and ``input_ids``
        list every request's forward rows in order, ``count`` of them used) became target
        history: write MTP rows ``[start-1, start+count-1)``, then keep the last row's streams
        as the request's tail. ``captures`` per request: (position, slot) snapshots to fill."""
        tail = self._tail()
        captures = captures or [[] for _ in reqs]
        pieces, sources, slots, offset = [], [], [], 0
        for req, start, count, width, caps in zip(reqs, starts, counts,
                                                  (r.extend_len for r in reqs), captures,
                                                  strict=True):
            if count:
                pieces.append((req, start, count, offset, caps))
                sources.append(offset + count - 1)
                slots.append(_slot(req))
                for position, slot in caps:
                    sources.append(offset + position - 1 - start)
                    slots.append(slot)
            offset += width
        # Writes of at most _HISTORY_ROWS rows; a long prefill spans several.
        rows, budget = [], _HISTORY_ROWS
        for req, start, count, offset, caps in pieces:
            first = max(start - 1, 0)
            while first < start + count - 1:
                end = min(start + count - 1, first + budget)
                rows.append((req, first, end, start, offset, caps))
                budget -= end - first
                first = end
                if budget == 0:
                    self._write(rows, streams, input_ids, tail, embeddings)
                    rows, budget = [], _HISTORY_ROWS
        if rows:
            self._write(rows, streams, input_ids, tail, embeddings)
        if slots:
            index = _upload(slots + sources, streams.device)  # index_copy_ wants int64
            tail.index_copy_(0, index[:len(slots)], streams.index_select(0, index[len(slots):]))

    def _write(self, rows, streams, input_ids, tail, embeddings) -> None:
        """MTP rows ``t`` in ``[first, end)``: streams ``R[t]`` (the tail state for ``t =
        start-1``, else forward row ``offset+t-start``) and token ``t+1``. A capture at
        position ``p`` keeps the open group after row ``p-2``. Small prefill writes replay a
        captured write from the static commit inputs; prefill-sized writes and snapshots run
        eagerly."""
        sources, tokens, from_tail, tails, snapshot_rows, snapshot_slots = [], [], [], [], [], []
        for req, first, end, start, offset, caps in rows:
            if first < start:
                from_tail.append(len(sources))
                tails.append(_slot(req))
            for position, slot in caps:
                if first <= position - 2 < end:
                    snapshot_rows.append(len(sources) + position - 2 - first)
                    snapshot_slots.append(slot)
            sources += range(offset + first - start, offset + end - start)
            tokens += range(offset + first + 1 - start, offset + end + 1 - start)
        reqs, firsts, ends = zip(*((r, f, e) for r, f, e, *_ in rows))
        n = len(sources)
        fits = embeddings is None and not snapshot_rows and len(reqs) <= self.commit_reqs
        graph = self.commit_graphs.get(n) if fits else None
        embed = self.engine.model.model.embed_tokens
        if graph is None:
            device = streams.device
            x = streams[_upload(sources, device).clamp_min(0)]
            if from_tail:
                x[_upload(from_tail, device)] = tail[_upload(tails, device)]
            history = self._history(n, len(reqs))
            ints = _IntRegions(history.regions, device)
            ints.fill(**self._plan(history, reqs, firsts, ends))
            snapshots = ((_upload(snapshot_rows, device), _upload(snapshot_slots, device))
                         if snapshot_rows else None)
            positions, write = history.writer(ints.view, n, snapshots)
            selected = _upload(tokens, device)
            next_embed = embed.forward(input_ids[selected]) if embeddings is None else embeddings[selected]
            self.mtp.write_history(x, next_embed, positions, write)
        else:
            ints, c = self.commit_ints, self.commit
            ints.fill(**self._plan(self.commit_history, reqs, firsts, ends),
                      sources=[max(s, 0) for s in sources], from_tail=from_tail, tails=tails,
                      tokens=tokens)
            torch.index_select(streams, 0, ints.view("sources", n), out=c["streams"][:n])
            if from_tail:
                c["streams"][:n][ints.view("from_tail", len(from_tail))] = tail[ints.view("tails", len(tails))]
            torch.index_select(input_ids, 0, ints.view("tokens", n), out=c["tokens"][:n])
            graph.replay()
        self.history_rows += n

    def _commit_write(self, rows: int) -> None:
        """The captured history write over the first ``rows`` commit inputs."""
        c = self.commit
        positions, write = self.commit_history.writer(self.commit_ints.view, rows)
        self.mtp.write_history(
            c["streams"][:rows], self.engine.model.model.embed_tokens.forward(c["tokens"][:rows]),
            positions, write)

    def _init_inputs(self) -> None:
        """Prepare one row per request before a draft can run on borrowed prefill memory."""
        if self.ints is not None:  # FP8 selection may have prepared the inputs before capture.
            return
        capacity = self.engine.config.max_running_req
        device, tail = self.engine.device, self._tail()
        self.draft = self.engine.attn_backend.create_mtp_draft(self.mtp.layer_id, capacity, shift=1)
        self.ints = _IntRegions(dict(
            self.draft.regions, first_positions=capacity, last_positions=capacity,
            token_flat=capacity, tails=capacity), device)
        inputs = {name: self.ints.view(name) for name in ("first_positions", "last_positions")}
        for name in ("tokens", "step_positions"):
            inputs[name] = torch.zeros(capacity, dtype=torch.int32, device=device)
        inputs["streams"] = torch.zeros((capacity, tail.shape[1]), dtype=tail.dtype, device=device)
        steps = self.engine.config.speculative_num_steps
        inputs["round_tokens"] = torch.zeros(capacity, steps, dtype=torch.int32, device=device)
        inputs["round_confidence"] = torch.zeros(capacity, steps, dtype=torch.float32, device=device)
        self.inputs = inputs

    def stage(self, reqs, firsts, counts, token_positions, token_pool, firsts_device=None) -> None:
        """A round's draft rows, one per request: MTP row ``first`` from the request's tail
        streams and the token at ``token_positions`` of ``token_pool`` (None at capture: the
        staged tokens stay), into the static inputs every draft step reads. A row drafts
        ``count`` tokens; the batch runs its longest count, so a shorter row's later steps hold
        its last position instead of running on past the rope table."""
        n, width = len(reqs), self.engine.page_table.shape[1]
        ints, inputs = self.ints, self.inputs
        ints.fill(**self._plan(self.draft, reqs, firsts, [first + 1 for first in firsts]),
                  first_positions=firsts, last_positions=[f + c - 1 for f, c in zip(firsts, counts)],
                  token_flat=[req.table_idx * width + p for req, p in zip(reqs, token_positions)],
                  tails=[_slot(req) for req in reqs])
        if firsts_device is not None:
            counts_device = ints.view("last_positions", n) - ints.view("first_positions", n) + 1
            ints.view("first_positions", n).copy_(firsts_device)
            ints.view("firsts", n).copy_(firsts_device)
            ints.view("seq_lens", n).copy_(firsts_device + 1)
            ints.view("last_positions", n).copy_(firsts_device + counts_device - 1)
            ints.view("token_flat", n).copy_(ints.view("table_idx", n) * width + firsts_device + 1)
        self.draft.stage(ints.view, n)
        if token_pool is not None:
            torch.index_select(token_pool.view(-1), 0, ints.view("token_flat", n), out=inputs["tokens"][:n])
        torch.index_select(self._tail(), 0, ints.view("tails", n), out=inputs["streams"][:n])

    def _step(self, rows: int, first: bool) -> torch.Tensor:
        """One draft step over the staged rows: the head's logits; the next streams replace
        the staged ones. The first step also stores its rows' history."""
        inputs = self.inputs
        hidden, streams = self.mtp.forward(
            inputs["streams"][:rows], self.engine.model.model.embed_tokens.forward(inputs["tokens"][:rows]),
            self.draft.rotary_positions(self.ints.view, rows, inputs["step_positions"][:rows], first),
            self.draft.attend(self.ints.view, rows, first), first)
        inputs["streams"][:rows].copy_(streams)
        return self.engine.model.lm_head.forward_selected(hidden, rows=self.draft_rows)

    def draft_step(self, batch: Batch, rows: int, step: int) -> torch.Tensor:
        """Draft step ``step`` (0-based) of the staged rows: replayed when captured, else
        eager. Returns the head's logits per row."""
        inputs = self.inputs
        torch.add(inputs["first_positions"][:rows], step, out=inputs["step_positions"][:rows])
        inputs["step_positions"][:rows].clamp_(max=inputs["last_positions"][:rows])
        graph = self.graphs.get((rows, step == 0))
        runner = self.engine.graph_runner
        if graph is not None:
            graph.replay()
            key = ("draft", rows, rows, rows)
            runner.replay_counts[key] = runner.replay_counts.get(key, 0) + 1
            return self.inputs["logits"][:rows]
        runner.eager_counts["draft"] += 1
        # The resident experts read the batch kind: a draft step is part of this decode.
        with get_global_ctx().forward_batch(batch):
            return self._step(rows, step == 0)

    def _greedy_round(self, rows, steps):
        inputs = self.inputs
        for step in range(steps):
            torch.add(inputs["first_positions"][:rows], step, out=inputs["step_positions"][:rows])
            inputs["step_positions"][:rows].clamp_(max=inputs["last_positions"][:rows])
            logits = self._step(rows, step == 0)
            greedy_draft_kernel[(rows,)](
                logits, inputs["tokens"], inputs["round_tokens"][:, step], inputs["round_confidence"][:, step],
                logits.shape[1], logits.stride(0), inputs["round_tokens"].stride(0), BLOCK=8192, num_warps=16)
            if self.comm is not None:
                self.comm.broadcast(inputs["tokens"][:rows])
                inputs["round_tokens"][:rows, step].copy_(inputs["tokens"][:rows])

    def greedy_round(self, batch, rows, steps):
        configured = self.engine.config.speculative_num_steps
        graph = self.round_graphs.get(rows) if steps == configured else None
        runner = self.engine.graph_runner
        if graph is not None:
            graph.replay()
            key = ("draft", rows, rows * steps, rows * steps)
            runner.replay_counts[key] = runner.replay_counts.get(key, 0) + 1
        else:
            with get_global_ctx().forward_batch(batch):
                self._greedy_round(rows, steps)
            runner.eager_counts["draft"] += 1
        return self.inputs["round_tokens"][:rows, :steps], self.inputs["round_confidence"][:rows, :steps]

    def run_fp8_rows(self, requests: list[int]) -> int:
        """At each count in ``requests``, over the dummy request (its rows write only the dummy
        page and the padding state slot): one eager first draft step in a decode batch, and
        the history write of a prefill adding one token per request in a prefill batch. Inside
        the FP8 kernel pick's recording, this layer's projections show the shapes and row
        counts they run in each phase. Returns the number of forwards."""
        dummy = self.engine.dummy_req
        n = max(requests)
        self._init_inputs()
        self.stage([dummy] * n, [0] * n, [1] * n, [0] * n, None)
        for rows in requests:
            batch = Batch([dummy] * rows, decode_size=rows)
            batch.padded_reqs = batch.reqs
            with get_global_ctx().forward_batch(batch):
                self._step(rows, True)
            batch = Batch([dummy] * rows)
            batch.padded_reqs = batch.reqs
            with get_global_ctx().forward_batch(batch):
                self.extend(batch.reqs, [1] * rows, [1] * rows,
                            self.inputs["streams"][:rows], self.inputs["tokens"][:rows])
        return 2 * len(requests)

    def capture_graphs(self, runner) -> None:
        """Draft-step and greedy-round graphs, plus small prefill history writes, over the dummy request:
        its rows write only the dummy page and the padding state slot."""
        before = torch.cuda.memory_reserved(self.engine.device)
        self._init_inputs()
        if runner.speculative is None:
            return
        sizes = runner.speculative.batch_sizes
        dummy = runner.dummy_req
        self.stage([dummy] * sizes[-1], [0] * sizes[-1], [1] * sizes[-1], [0] * sizes[-1], None)
        steps = self.engine.config.speculative_num_steps
        for rows in reversed(sizes):
            batch = Batch([dummy] * rows, decode_size=rows)
            batch.padded_reqs = batch.reqs
            for first in (True, False):
                with get_global_ctx().forward_batch(batch):
                    logits = self._step(rows, first)
                    if "logits" not in self.inputs:
                        self.inputs["logits"] = logits.new_empty(sizes[-1], logits.shape[1])
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=runner.pool, stream=runner.stream):
                        self.inputs["logits"][:rows].copy_(self._step(rows, first))
                self.graphs[rows, first] = graph
            with get_global_ctx().forward_batch(batch):
                self._greedy_round(rows, steps)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=runner.pool, stream=runner.stream):
                    self._greedy_round(rows, steps)
            self.round_graphs[rows] = graph
        # Bound small prefill writes by the SD workspace. AR history is inside the target graph.
        # The capture gives all
        # rows to the dummy request, so they must fit its page-table row; larger writes (only
        # with tiny contexts) stay eager.
        max_reqs = self.commit_reqs = sizes[-1]
        max_rows = min(runner.speculative.max_tokens, self.engine.page_table.shape[1] - 1)
        device = self.engine.device
        tail = self._tail()
        self.commit_history = self._history(max_rows, max_reqs)
        self.commit_ints = _IntRegions(dict(
            self.commit_history.regions, sources=max_rows, tokens=max_rows, from_tail=max_reqs,
            tails=max_reqs), device)
        self.commit = dict(
            streams=torch.zeros((max_rows, tail.shape[1]), dtype=tail.dtype, device=device),
            tokens=torch.zeros(max_rows, dtype=torch.int32, device=device))
        batch = Batch([dummy])
        batch.padded_reqs = batch.reqs
        for rows in range(1, max_rows + 1):
            self.commit_ints.fill(**self._plan(self.commit_history, [dummy], [0], [rows]))
            with get_global_ctx().forward_batch(batch):
                self._commit_write(rows)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=runner.pool, stream=runner.stream):
                    self._commit_write(rows)
            self.commit_graphs[rows] = graph
        runner.speculative_reserved_bytes += max(
            0, torch.cuda.memory_reserved(self.engine.device) - before)

    def destroy_graphs(self) -> None:
        # A rebuild may resize the page table the staged addressing mirrors.
        self.graphs.clear()
        self.round_graphs.clear()
        self.inputs.clear()
        self.ints = self.draft = None
        self.commit_graphs.clear()
        self.commit.clear()
        self.commit_ints = self.commit_history = None


class _RoundHistory:
    """One round's MTP history, advanced at the retained length from the verify's streams."""

    def __init__(self, runtime: MTPRuntime) -> None:
        self.runtime = runtime
        self.verify: Batch | None = None  # set once the round's verify batch exists
        self.original = None

    def bind(self, verify, tables, slots, buffers):
        # Both eager and captured commits have their own request map. The target's
        # attention metadata can point into graph buffers reused by the next round.
        verify.attn_metadata = replace(verify.attn_metadata, token_to_req=verify.query_requests_device,
                                       cu_seqlens=verify.query_indptr_device, table_idx=tables)
        self.verify, self.slots = verify, slots
        rows, requests = verify.positions.numel(), verify.size
        self.features, self.streams, self.tokens = (buffers[name][:rows] for name in ("features", "streams", "tokens"))
        self.original = {name: values[:, :requests] for name, values in buffers["original"].items()}
        return self

    def commit_device(self, retained, mask=None):
        runtime, verify = self.runtime, self.verify
        pool = get_global_ctx().linear_state_pool
        if self.original is None:
            slots = _upload([_slot(req) for req in verify.reqs], runtime.engine.device)
            tables = verify.attn_metadata.table_idx.to(torch.int64, copy=True)
            self.verify = verify = copy(verify)
            buffers = runtime.create_commit_buffers(verify.size, verify.positions.numel())
            self.bind(verify, tables, slots, buffers)
        slots, md = self.slots, verify.attn_metadata
        if mask is None:
            # A host stop may retain fewer rows after the next target graph reuses its outputs.
            if verify.draft_features is not self.features:
                self.features.copy_(verify.draft_features[:self.features.shape[0]])
            if verify.input_ids is not self.tokens:
                self.tokens.copy_(verify.input_ids)
            for name, saved in self.original.items():
                torch.index_select(pool.slot_states[name], 1, slots, out=saved)
            mtp_commit_streams_kernel[(self.features.shape[0],)](
                self.features, runtime._tail(), self.streams, md.token_to_req, md.cu_seqlens, slots,
                self.features.shape[1], 2048)
        else:
            for name, saved in self.original.items():
                state = pool.slot_states[name]
                keep = mask.reshape(1, -1, *([1] * (state.ndim - 2)))
                state.index_copy_(1, slots, torch.where(keep, saved, state.index_select(1, slots)))
        retained = retained if mask is None else torch.where(mask, retained, 0)
        positions, write = runtime.engine.attn_backend.mtp_verify_writer(
            runtime.mtp.layer_id, verify, retained, slots, runtime.engine.dummy_location)
        runtime.mtp.write_history(self.streams, runtime.engine.model.model.embed_tokens.forward(self.tokens),
                                  positions, write)
        mtp_commit_tail_kernel[(verify.size,)](self.features, runtime._tail(), md.cu_seqlens, slots, retained,
                                               self.features.shape[1], 2048)

    def finish(self, retained):
        self.runtime.history_rows += sum(retained)
        self.verify = self.features = self.tokens = self.streams = self.original = None

class MTPDrafter:
    """Drafts with the MTP layer: step 1 selects its history groups, later steps reuse them."""

    uses_target_state = False
    tensor_parallel = True  # every rank drafts rank 0's tokens

    def __init__(self, engine, table, generator: torch.Generator) -> None:
        self.engine, self.table, self.generator = engine, table, generator
        self.runtime: MTPRuntime = engine.mtp
        self.positions = 0
        self.comm = self.runtime.comm

    def plan(self, batch, lengths, *, window, reserve=None):
        return reserve(lengths) if reserve is not None else lengths

    def snapshot(self) -> dict:
        # The MTP layer's history is one more layer of the target's pages, priced with them.
        layers = self.engine.config.model_config.attention_group_for_layer(
            self.runtime.mtp.layer_id).layer_ids
        # No row count scores the whole head: report its size, so the range is always stated.
        vocab = self.runtime.draft_rows or self.engine.config.model_config.vocab_size
        return dict(mtp_draft_positions=self.positions, mtp_draft_vocab=vocab,
                    mtp_history_rows=self.runtime.history_rows,
                    mtp_weight_bytes=self.runtime.weight_bytes,
                    mtp_weight_dtype=self.runtime.weight_dtype,
                    mtp_weight_residency=self.runtime.weight_residency,
                    mtp_history_bytes_per_token=self.engine.kv_cache.unit_bytes()[0] // len(layers))

    def propose(self, batch, views, starts, lengths) -> DraftResult:
        engine, sampler, runtime = self.engine, self.engine.sampler, self.runtime
        if not any(lengths):
            return empty_draft(batch, engine.device, _RoundHistory(runtime))
        steps = max(lengths)
        tokens_out = torch.zeros(batch.size, steps + 1, dtype=torch.int32, device=engine.device)
        confidence = torch.zeros(batch.size, steps, dtype=torch.float32, device=engine.device)
        drafting = [i for i, n in enumerate(lengths) if n]
        reqs = [batch.reqs[i] for i in drafting]
        device = engine.device
        selected = _upload(drafting, device)
        # The seed x[c] sits at ``start - 1``: step 1 is MTP row c-1 = (R[c-1], x[c]).
        runtime.stage(reqs, [starts[i] - 2 for i in drafting], [lengths[i] for i in drafting],
                      [starts[i] - 1 for i in drafting], self.table.token_pool,
                      batch.query_starts_device[selected] - 1)
        # One sampling setup per round; each step samples every staged row and keeps the rows
        # still drafting. Under greedy sampling the token is the whole distribution, so no
        # probabilities are formed (acceptance then compares tokens).
        args = sampler.prepare(Batch(reqs))
        greedy = args.temperatures is None
        probs_out = (None if all(req.sampling_params.is_greedy for req in batch.reqs) else torch.zeros(
            batch.size, steps + 1, sampler.vocab_size, dtype=torch.float32, device=engine.device))
        if greedy:
            tokens, scores = runtime.greedy_round(batch, len(drafting), steps)
            tokens_out[selected, :steps] = tokens
            confidence[selected] = scores
            if probs_out is not None:
                probs_out[:, :steps].scatter_(2, tokens_out[:, :steps].long().unsqueeze(2), 1)
            store_drafts(self.table.token_pool, batch, tokens_out, lengths)
            self.positions += sum(lengths)
            return DraftResult(tokens_out, probs_out, lengths, confidence, _RoundHistory(runtime))
        # Upload the round's indexing once. Each step selects its device-resident column.
        indices = []
        counts = []
        for step in range(steps):
            live = [n for n, i in enumerate(drafting) if lengths[i] > step]
            out = [drafting[n] for n in live]
            indices.extend(live + out + [views[i].table_idx for i in out])
            counts.append(3 * len(live))
        staged = _upload(indices, device).split(counts)
        for step in range(steps):
            logits = runtime.draft_step(batch, len(drafting), step)
            count = counts[step] // 3
            live_rows, out_rows, table_rows = staged[step].split(count)
            probs = sampler.probabilities(logits, args)
            sampled = torch.multinomial(probs, 1, generator=self.generator).flatten().to(torch.int32)
            probs_out[out_rows, step, :probs.shape[1]] = probs[live_rows]
            if self.comm is not None:
                self.comm.broadcast(sampled)
            picked = sampled[live_rows]
            confidence[out_rows, step] = proposal_confidence(logits, sampled, probs, args.greedy)[live_rows]
            tokens_out[out_rows, step] = picked
            firsts = batch.query_starts_device[out_rows] + step
            counts_device = (torch.ones_like(firsts) if batch.query_lengths_device is None else
                             (batch.query_lengths_device[out_rows] > 0).int())
            store_tokens_kernel[(count,)](self.table.token_pool, table_rows, firsts, picked,
                                          counts_device, self.table.token_pool.shape[1], 1, 1)
            runtime.inputs["tokens"][live_rows] = picked
            self.positions += count
        return DraftResult(tokens_out, probs_out, lengths, confidence, _RoundHistory(runtime))
