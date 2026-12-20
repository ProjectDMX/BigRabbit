"""Shared capture and replay of draft and ragged verification forwards."""
from copy import copy

import torch

from bigrabbit.core import Batch, get_global_ctx
from .graph import GraphCaptureBuffer

MAX_BATCH = 32  # the largest batch SD graphs are captured for


class SpeculativeGraphs:
    def __init__(self, runner, model, config, max_seq_len: int, vocab_size: int):
        self.runner = runner
        self.model = model
        self.top_k = config.speculative_draft_experts
        self.graphs = {}
        # Full-window verify rows over the decode layer ranges, for rounds beside a wave.
        self.verify_sizes: dict[int, list[int]] = {}  # captured verify token counts per batch size
        # Every running batch size a round may hold gets SD graphs; AR keeps its own sparser set.
        self.batch_sizes = list(range(1, min(runner.graph_bs_limit, config.max_running_req,
                                             MAX_BATCH) + 1))
        self.attention = runner.attn_backend.create_speculative_graphs(max_seq_len, self.batch_sizes[-1])
        ctx = get_global_ctx()
        kv = ctx.kv_cache
        stores = []
        for layer in range(kv.num_layers):
            try:
                stores.append((kv.k_cache(layer), kv.v_cache(layer)))
            except KeyError:  # linear-attention layer without paged KV
                continue
        usable_tokens = stores[0][0].flatten(0, 1).shape[0] - 1
        if ctx.draft_context is not None:
            stores.extend(ctx.draft_context.capture_stores())
        max_bs = self.batch_sizes[-1]
        max_tokens = min(max_bs * (config.speculative_num_steps + 1), usable_tokens)
        self.max_tokens = max_tokens
        self.query_width = config.speculative_num_steps + 1
        self.real_tokens = torch.empty((), dtype=torch.int32, device=runner.device)
        self.dummy_slot = ctx.page_table[runner.dummy_req.table_idx, 0]
        self.buffer = GraphCaptureBuffer.init(max_tokens, vocab_size, runner.device, mrope=runner.mrope)
        state_pool = ctx.linear_state_pool
        self.state = (state_pool.create_speculative_graphs(max_bs, self.query_width, runner.device)
                      if state_pool is not None else None)
        # Single-token pages use consecutive slots and can overwrite existing prefixes
        # on rebuild. With larger pages every query uses the same pinned dummy page;
        # the following pages may have no device backing at all.
        touched = max_tokens if ctx.page_size == 1 else min(max_tokens, self.query_width)
        scratch = [storage.flatten(0, 1)[:touched] for pair in stores for storage in pair]
        saved = [tensor.clone() for tensor in scratch]
        restore_windows = (ctx.draft_context.protect_capture(touched)
                           if ctx.draft_context is not None else lambda: None)
        draft_steps = (ctx.draft_context.widths if ctx.draft_context is not None
                       else [config.speculative_num_steps])
        try:
            for bs in reversed(self.batch_sizes):
                if bs > max_tokens:
                    continue
                if config.speculative_drafter == "self":
                    self._capture("draft", [1] * bs)
                sizes = sorted({min(bs * (steps + 1), max_tokens) for steps in draft_steps})
                self.verify_sizes[bs] = sizes
                # Shorter draft blocks must also reduce target work; share the largest pool.
                for limit in reversed(sizes):
                    remaining = limit - bs
                    lengths = []
                    for _ in range(bs):
                        extra = min(remaining, config.speculative_num_steps)
                        lengths.append(1 + extra)
                        remaining -= extra
                    self._capture("verify", lengths)
        finally:
            for tensor, original in zip(scratch, saved, strict=True):
                tensor.copy_(original)
            restore_windows()
            runner._reset_moe_offload_cache()
            torch.cuda.synchronize(runner.device)

    def _capture(self, phase, lengths):
        batch = self._prepare_capture(phase, lengths)
        tokens = sum(lengths)
        self.graphs[(phase, len(lengths), tokens)] = self.runner.capture_forward(
            batch, self.buffer.logits[:tokens])

    def _prepare_capture(self, phase, lengths):
        runner = self.runner
        tokens, bs = sum(lengths), len(lengths)
        table = torch.zeros(bs, max(lengths), dtype=torch.int32, device=runner.device)
        reqs = []
        offset = 0
        self.buffer.input_ids[:tokens].zero_()
        # Single-token pages: requests take consecutive slots. Larger pages: every request
        # writes the dummy page, at its in-page positions.
        dummy = int(self.dummy_slot) if get_global_ctx().page_size > 1 else None
        for index, length in enumerate(lengths):
            req = copy(runner.dummy_req)
            req.table_idx, req.cached_len, req.device_len = index, 0, length
            reqs.append(req)
            first = offset if dummy is None else dummy
            table[index, :length] = torch.arange(first, first + length, device=runner.device)
            self.buffer.out_loc[offset : offset + length] = table[index, :length]
            self.buffer.positions[offset : offset + length] = torch.arange(length, device=runner.device)
            offset += length
        batch = Batch(reqs, decode_size=bs if phase == "draft" else 0,
                      draft_experts=self.top_k if phase == "draft" else None,
                      is_speculative_verify=phase == "verify")
        self.real_tokens.fill_(tokens)
        batch.num_token_non_padded = self.real_tokens
        batch.padded_reqs = reqs
        batch.input_ids = self.buffer.input_ids[:tokens]
        batch.positions = self.buffer.positions[:tokens]
        if self.buffer.mrope_positions is not None:
            batch.mrope_positions = self.buffer.mrope_positions[:, :tokens]
            batch.mrope_positions.copy_(batch.positions)
        batch.out_loc = self.buffer.out_loc[:tokens]
        batch.query_starts_device = torch.zeros(bs, dtype=torch.int32, device=runner.device)
        batch.query_lengths_device = torch.tensor(lengths, dtype=torch.int32, device=runner.device)
        batch.query_indptr_device = torch.tensor([0, *lengths], dtype=torch.int32, device=runner.device).cumsum(0, dtype=torch.int32)
        batch.query_requests_device = torch.repeat_interleave(
            torch.arange(bs, dtype=torch.int64, device=runner.device), batch.query_lengths_device,
            output_size=tokens)
        if self.state is not None:
            self.state.prepare_capture(batch, lengths, tokens)
        self.attention.prepare_capture(batch, table)
        return batch

    def verify_tokens(self, batch_size, tokens):
        """Physical size a verify batch of ``tokens`` queries replays at, shared by replay and
        DFlash's block controller: the smallest captured shape that holds it, else eager ``tokens``."""
        return next((size for size in self.verify_sizes.get(batch_size, ()) if size >= tokens),
                    tokens)

    def covers_verify(self, batch_size: int, tokens: int) -> bool:
        sizes = self.verify_sizes.get(batch_size)
        return bool(sizes and tokens <= sizes[-1])

    def _key(self, batch):
        tokens = batch.positions.numel()
        if batch.is_speculative_verify:
            tokens = self.verify_tokens(batch.size, tokens)
        return ("verify" if batch.is_speculative_verify else "draft", batch.size, tokens)

    def can_replay(self, batch) -> bool:
        if batch.draft_experts is not None and (
                batch.draft_experts != self.top_k
                or not self.runner.moe_offload_cache.captured_drafts_safe):
            return False
        return self._key(batch) in self.graphs

    def replay(self, batch):
        key = self._key(batch)
        self._stage(batch, key[2])
        capture = self.graphs[key]
        capture.replay(batch, self.model)
        return self.buffer.logits[:batch.positions.numel()]

    def _stage(self, batch, physical):
        """Copy a real batch into the captured inputs, padding to ``physical`` rows."""
        real = batch.positions.numel()
        if batch.num_token_non_padded is None:
            self.real_tokens.fill_(real)
        else:
            self.real_tokens.copy_(batch.num_token_non_padded)
        if real < physical:
            self.buffer.input_ids[real:physical].zero_()
            self.buffer.positions[real:physical].zero_()
            if self.buffer.mrope_positions is not None:
                self.buffer.mrope_positions[:, real:physical].zero_()
            self.buffer.out_loc[real:physical] = self.dummy_slot
        self.buffer.copy_from(batch)
        if batch.draft_experts is not None:
            self.runner.moe_offload_cache.wait_resident_copies()
        if self.state is not None:
            self.state.prepare_replay(batch, physical)
        self.attention.prepare_replay(batch)
