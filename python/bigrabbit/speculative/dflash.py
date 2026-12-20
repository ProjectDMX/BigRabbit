"""Experimental, not supported.

Parallel DFlash proposals with the shared target verifier and token-page lifetime."""
from __future__ import annotations

import torch

from bigrabbit.core import Batch
from bigrabbit.speculative import DraftResult, empty_draft, proposal_confidence, store_drafts
from .block_cost import BlockController
from .dflash_cache import DFlashContext


class DFlashRuntime:

    def __init__(self, engine, model, layout):
        self.engine, self.model = engine, model
        self.context = DFlashContext(engine, model, layout)
        self.graphs = {}
        self.sizes = {}
        requests = engine.config.max_running_req
        maximum = requests * (engine.config.speculative_num_steps + 1)
        self.inputs, self.positions, self.locations, self.request_starts = (
            torch.zeros(maximum, dtype=torch.int32, device=engine.device) for _ in range(4))
        self.hidden = (torch.empty(maximum, model.hidden_size, dtype=engine.dtype, device=engine.device)
                       if model.is_dflash2 else None)
        self.head_rows = (torch.empty(maximum, dtype=torch.int64, device=engine.device)
                          if model.is_dflash2 else None)
        self.logits = None
        limit = engine.config.speculative_num_steps
        self.widths = sorted({1, limit, *(n for n in (2, 4, 8) if n <= limit)})

    @property
    def name(self):
        return "dflash2" if self.model.is_dflash2 else "dflash"

    @property
    def feature_bytes_per_token(self):
        return len(self.model.target_layer_ids) * self.model.hidden_size * self.engine.dtype.itemsize

    def feature_buffers(self, hidden):
        return {layer: torch.zeros_like(hidden) for layer in self.model.target_layer_ids}

    def record(self, layer, hidden, residual, features=None):
        self.context.record(layer, hidden, residual, features)

    def flush(self, batch, features=None):
        self.context.flush(batch, features)

    def capture_stores(self):
        return self.context.full_stores()

    def protect_capture(self, tokens):
        """Target graph capture writes context at locations [0, tokens): point their window
        bindings at the sentinel meanwhile; the returned function restores them."""
        pool = self.context.pool
        if pool is None:
            return lambda: None
        mapping = pool.full_to_swa_index_mapping[:tokens]
        saved = mapping.clone()
        mapping.zero_()
        return lambda: mapping.copy_(saved)

    def geometry(self):
        out = self.context.geometry()
        out["weight_bytes"] = self.model.weight_bytes
        out["dense_quant"] = self.model.dense_quant
        out["context_bytes"] = out["full_context_bytes"] + out["window_context_bytes"]
        out["reserved_bytes"] = (out["weight_bytes"] + out["context_bytes"]
                                 + out["metadata_bytes"] + out["workspace_bytes"])
        return dict(active=True, **out)

    def _forward(self, batch_size, tokens):
        embeddings = self.engine.model.model.embed_tokens.forward(self.inputs[:tokens])
        if self.model.input_embedding_scale != 1.0:
            embeddings = embeddings * self.model.input_embedding_scale
        locations = self.context.slots(self.locations[:tokens])
        hidden = self.model(
            embeddings, self.positions[:tokens],
            lambda layer, q, k, v: self.context.attend(
                layer, q, k, v, batch_size=batch_size, locations=locations),
            request_starts=self.request_starts[:tokens])
        if self.head_rows is not None:
            # Anchors condition the draft block, but their logits are never proposed.
            hidden = hidden.index_select(0, self.head_rows[:tokens - batch_size])
        if self.hidden is not None:
            self.hidden[:hidden.shape[0]].copy_(hidden)
        logits = self.engine.model.lm_head.forward_selected(hidden).float()
        if self.model.output_multiplier != 1.0:
            logits = logits * self.model.output_multiplier
        softcap = self.model.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def capture_graphs(self, runner):
        if runner.speculative is None:
            return
        before = torch.cuda.memory_reserved(self.engine.device)
        self._capture_graphs(runner)
        runner.speculative_reserved_bytes += max(0, torch.cuda.memory_reserved(self.engine.device) - before)

    def _capture_graphs(self, runner):
        self.logits = runner.speculative.buffer.logits
        for batch in reversed(self.context.batch_sizes):
            if batch not in runner.speculative.batch_sizes or batch > self.logits.shape[0]:
                continue
            self.sizes[batch] = self._dummy_sizes(batch, self.logits.shape[0])
            for tokens in reversed(self.sizes[batch]):
                output_rows = self._plan_dummy(batch, tokens)
                self.logits[:output_rows] = self._forward(batch, tokens)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=runner.pool, stream=self.engine.stream):
                    self.logits[:output_rows] = self._forward(batch, tokens)
                self.graphs[batch, tokens] = graph

    def run_fp8_rows(self, requests: list[int]) -> int:
        """The draft forwards a graph capture would run, eagerly for each count in
        ``requests``: inside the FP8 kernel pick's recording, the drafter's projections show
        the shapes and row counts they run. Returns the number of forwards."""
        forwards = 0
        for batch in requests:
            for tokens in self._dummy_sizes(batch, self.inputs.shape[0]):
                self._plan_dummy(batch, tokens)
                self._forward(batch, tokens)
                forwards += 1
        return forwards

    def _dummy_sizes(self, batch, limit):
        sizes = sorted({min(batch * (n + 1), limit) for n in self.widths})
        return [size for size in sizes if size > batch] if self.head_rows is not None else sizes

    def _plan_dummy(self, batch, tokens):
        """Plan a draft of ``tokens`` over ``batch`` dummy requests; returns its output rows."""
        self.locations.fill_(self.engine.dummy_location)
        self.inputs.fill_(self.model.mask_token_id)
        remaining, widths = tokens - batch, []
        for _ in range(batch):
            extra = min(remaining, self.engine.config.speculative_num_steps)
            widths.append(1 + extra)
            remaining -= extra
        positions = [j for width in widths for j in range(width)]
        self.positions[:tokens].copy_(torch.tensor(positions, device=self.engine.device))
        starts, head_rows, first = [], [], 0
        for width in widths:
            starts.extend([first] * width)
            head_rows.extend(range(first + 1, first + width))
            first += width
        self.request_starts[:tokens].copy_(torch.tensor(starts, device=self.engine.device))
        output_rows = tokens
        if self.head_rows is not None:
            output_rows = tokens - batch
            self.head_rows[:output_rows].copy_(torch.tensor(head_rows, device=self.engine.device))
        self.context.plan([self.engine.tables.dummy] * batch, [0] * batch, widths)
        return output_rows

    def destroy_graphs(self):
        self.graphs.clear()
        self.sizes.clear()
        self.logits = None

    def rebuild(self):
        self.context.rebuild()

    def physical_tokens(self, count, actual):
        """Positions a draft of ``actual`` tokens over ``count`` requests runs at."""
        return next((n for n in self.sizes.get(count, ()) if n >= actual), actual)

    def propose_logits(self, batch, lengths, token_table):
        count = batch.size
        rows = [r.table_idx for r in batch.reqs]
        firsts = [r.cached_len for r in batch.reqs]
        widths = [n + 1 for n in lengths]
        actual = sum(widths)
        physical = self.physical_tokens(count, actual)
        graph = self.graphs.get((count, physical))
        tables, firsts_device, counts, cu = self.context.plan(
            rows, firsts, widths, firsts_device=batch.query_starts_device, physical_rows=physical)
        requests = torch.repeat_interleave(torch.arange(count, device=self.engine.device),
                                           counts, output_size=actual)
        local = torch.arange(actual, device=self.engine.device) - cu[requests]
        positions = firsts_device[requests] + local
        self.request_starts[:physical].copy_(torch.arange(physical, device=self.engine.device))
        self.request_starts[:actual].copy_(cu[requests])
        self.positions[:physical].zero_()
        self.positions[:actual].copy_(positions)
        self.locations[:physical].fill_(self.engine.dummy_location)
        self.locations[:actual].copy_(self.engine.page_table[tables[requests].long(), positions.long()])
        self.inputs[:physical].fill_(self.model.mask_token_id)
        self.inputs[cu[:-1].long()] = token_table[tables.long(), firsts_device.long()]
        drafts = sum(lengths)
        drafted = counts - 1
        requests = torch.repeat_interleave(torch.arange(count, device=self.engine.device),
                                           drafted, output_size=drafts)
        local = torch.arange(drafts, device=self.engine.device) - (drafted.cumsum(0) - drafted)[requests]
        selected = (cu[requests] + 1 + local).long()
        output_rows = actual
        if self.head_rows is not None:
            output_rows = drafts
            self.head_rows[:physical - count].fill_(physical - 1)
            self.head_rows[:drafts].copy_(selected)
        if graph is not None:
            graph.replay()
            result = self.logits[:output_rows]
            key = ("draft", count, actual, physical)
            counters = self.engine.graph_runner.replay_counts
            counters[key] = counters.get(key, 0) + 1
        else:
            self.engine.graph_runner.eager_counts["draft"] += 1
            result = self._forward(count, actual)[:output_rows]
        anchors = self.inputs.index_select(0, cu[:-1].long())
        if self.head_rows is not None:
            return result, self.hidden[:drafts], anchors
        return result.index_select(0, selected), None, anchors


class DFlashDrafter:
    uses_target_state = False
    tensor_parallel = False  # each rank would sample its own drafts

    def __init__(self, engine, table, generator):
        self.engine, self.table, self.generator = engine, table, generator
        self.runtime = engine.dflash
        self.control = (BlockController(engine, self.runtime)
                        if engine.config.dflash_control == "adaptive" else None)
        self.positions = [0, 0]  # real and physical draft positions

    def plan(self, batch, lengths, *, window, reserve=None):
        if self.control is None:
            return reserve(lengths) if reserve is not None else lengths
        return self.control.plan(batch, lengths, window=window, reserve=reserve)

    def propose(self, batch, views, starts, lengths):
        engine, sampler = self.engine, self.engine.sampler
        if not any(lengths):
            return empty_draft(batch, engine.device)
        selected, hidden, anchors = self.runtime.propose_logits(batch, lengths, self.table.token_pool)
        real = batch.size + sum(lengths)
        self.positions[0] += real
        self.positions[1] += self.runtime.physical_tokens(batch.size, real)
        if hidden is not None:
            from torch.nn.utils.rnn import pad_sequence

            args = sampler.prepare(Batch(batch.reqs))
            temperatures = args.temperatures
            if temperatures is not None and args.greedy is not None:
                temperatures = torch.where(args.greedy, 0, temperatures)
            width = max(lengths) + 1
            if sum(lengths) == batch.size * (width - 1):
                padded_hidden = hidden.view(batch.size, width - 1, -1)
                padded_logits = selected.view(batch.size, width - 1, -1)
            else:
                padded_hidden = pad_sequence(list(hidden.split(lengths)), batch_first=True)
                padded_logits = pad_sequence(list(selected.split(lengths)), batch_first=True)
            samples, candidates, sparse_q, confidence = self.runtime.model.select(
                padded_hidden, padded_logits, anchors, temperatures, self.generator)
            tokens = torch.zeros(batch.size, width, dtype=torch.int32, device=engine.device)
            tokens[:, :-1] = samples
            live = (torch.arange(width - 1, device=engine.device)[None, :]
                    < torch.tensor(lengths, device=engine.device)[:, None])
            confidence.masked_fill_(~live, 0)
            q = None
            if sparse_q is not None:
                q = torch.zeros(batch.size, width, sampler.vocab_size, dtype=torch.float32,
                                device=engine.device)
                q[:, :-1].scatter_(2, candidates, sparse_q * live[:, :, None])
            store_drafts(self.table.token_pool, batch, tokens, lengths)
            return DraftResult(tokens, q, lengths, confidence)
        args = sampler.prepare(Batch(batch.reqs), repeats=lengths)
        probabilities = None if args.temperatures is None else sampler.probabilities(selected, args)
        samples = (selected.argmax(-1).to(torch.int32) if probabilities is None else
                   torch.multinomial(probabilities, 1, generator=self.generator).flatten().to(torch.int32))
        width = max(lengths) + 1
        tokens = torch.zeros(batch.size, width, dtype=torch.int32, device=engine.device)
        confidence = torch.zeros(batch.size, width - 1, dtype=torch.float32, device=engine.device)
        selected_confidence = proposal_confidence(selected, samples, probabilities, args.greedy)
        q = (None if all(req.sampling_params.is_greedy for req in batch.reqs) else
             torch.zeros(batch.size, width, sampler.vocab_size, dtype=torch.float32, device=engine.device))
        offset = 0
        for i, length in enumerate(lengths):
            tokens[i, :length] = samples[offset:offset + length]
            confidence[i, :length] = selected_confidence[offset:offset + length]
            if q is not None:
                if probabilities is None:
                    q[i, :length].scatter_(1, tokens[i, :length].long().unsqueeze(1), 1)
                else:
                    q[i, :length] = probabilities[offset:offset + length]
            offset += length
        store_drafts(self.table.token_pool, batch, tokens, lengths)
        return DraftResult(tokens, q, lengths, confidence)

    def snapshot(self):
        control = self.control.snapshot() if self.control is not None else {"dflash_control": "fixed"}
        return dict(drafter=self.runtime.name, dflash_dense_quant=self.runtime.model.dense_quant,
                    dflash_draft_positions=self.positions[0],
                    dflash_draft_physical_positions=self.positions[1], **control)
