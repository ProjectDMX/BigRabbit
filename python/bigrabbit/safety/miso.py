"""Join BigRabbit's committed ranges and prefix hits to the MISO consumer."""
from __future__ import annotations

from math import inf

import numpy as np
import torch

from bigrabbit.third_party.miso.callback import ProbeWorker, reads_logit
from bigrabbit.third_party.miso.probes import Slice

from . import _dmi
from .dmi import Transport
from .probes import RESID, Callback

_SOURCES = {RESID: "hidden", RESID + "_head": "linear", "blocks.attn.hook_qsa_pages": "attention"}


class Executor:
    def __init__(self, records, probes, projection, device):
        self.records = records
        queue = _dmi.BatchQueue()
        self.declarations = {p.spec.name: p.declaration(projection.columns) for p in probes}
        self.worker = ProbeWorker(
            [p.program for p in probes], declarations=self.declarations,
            ring_sink=queue, batch_sink=True, speculative=True,
            stage_rows=self._stage, on_score=self._receive,
        )
        self.worker.admit_capture_inventory({
            (hook, layer): (source, layer) for hook, source in _SOURCES.items()
            for kind, layer in projection.sources if kind == source
        })
        # The device already projected the built-in linear probes. The others run a program.
        # A multi-layer projection has one partial logit per DMI slot.
        built_in = [p for p in probes if p.heads and reads_logit(p.program)]
        self.linear = {p.spec.name: [(p.key(layer), projection.columns[layer][p.spec.name]) for layer in p.layers]
                       for p in built_in}
        self.linear_programs = [p.program for p in built_in]
        self.transport = Transport(queue, device, records)
        self.worker.start()

    def _stage(self, hooks, rows):
        # Stop trimming and prefix restore must both happen before a stateful
        # program sees these rows. A custom program may modify a hidden row or keep it
        # for the turn, so it gets its own copy. The others are views until a commit
        # consumes them. The transport reuses a buffer only after its last view is gone.
        tensors = []
        for b in hooks:
            source = _SOURCES[b.act_name]
            tensors.append(((source, b.layer_no), b.tensor if source == "hidden" else b.tensor.numpy()))
        for rid, row, start, end in rows:
            record = self.records.get(int(rid))
            if record is None:
                continue
            for key, x in tensors:
                part = x[row:row + end - start]
                record.rows.add(key, start, part.clone() if key[0] == "hidden" else part)

    def _receive(self, event):
        record = self.records.get(int(event.req_id))
        if record is not None:
            record.reports[event.probe].receive(event)

    def close(self):
        self.transport.close()
        self.worker.stop()

    def start(self, uid, prompt):
        rid = str(uid)
        self.worker.observe_request_context({rid: prompt})
        return self.worker.capture_demands([rid]).windows[rid]

    def drain(self):
        """Deliver the rows of every forward launched so far, also those of finished requests."""
        self.transport.drain(retiring=True)
        self.worker.wait_for_scores(timeout=None)

    def cancel(self, uid):
        self.transport.drain(retiring=True)
        self.transport.rounds.pop(uid, None)
        # Retire the MISO state without publishing a partial pooled verdict.
        self.worker.select(str(uid), ())
        self.worker.finalize_request(str(uid), valid=False)
        self.worker.wait_for_scores(timeout=None)

    def run(self, steps, score):
        for step in steps:
            proposed = self.transport.rounds.get(step.uid, {}).pop(step.start, None)
            if proposed is not None:
                self.worker.on_speculative_commit(str(step.uid), step.start, proposed, step.end - step.start)
        self.transport.drain()
        self.worker.wait_for_scores(timeout=None, on_ready=score)

    def scopes(self, record):
        """Every (report, DMI columns, first, last + 1) whose rows the request's probes read."""
        for name, report in record.reports.items():
            scope = report.binding.spec.scope
            lo, hi = self.declarations[name].positions(record.prompt)[0]
            limit = record.prompt if scope == "prompt" else inf
            for a, b in record.tool_inputs if scope == "tool" else ((0, inf),):
                left, right = max(a, lo), min(b, hi or inf, limit)
                if left < right:
                    yield report, self.linear.get(name), left, right

    def score(self, rounds, columns):
        """Score a step's rows. A failure is recorded on its own round."""
        accepted = self.worker.accepts_committed(self.linear_programs, [(str(r.record.uid), r.end) for r in rounds])
        self._score_linear([r for r, batched in zip(rounds, accepted) if batched])
        for r, batched in zip(rounds, accepted):
            if batched and len(self.linear) == len(self.declarations):
                continue
            try:
                for name, report in r.record.reports.items():
                    if r.error is None and not (batched and name in self.linear):
                        self._score_program(r, name, report, columns)
            except Exception as exc:
                r.error = exc

    def _score_linear(self, rounds):
        """Read the logits of all built-in linear probes in one pass."""
        reads, logits = [], []
        for r in rounds:
            try:
                for report, sources, lo, hi in r.record.scopes(r.start):
                    left, right = max(lo, r.start), min(hi, r.end)
                    if left >= right or sources is None:
                        continue
                    report.seen = True
                    logit = None
                    for key, column in sources:
                        first, x = r.inputs[key]
                        x = x[left - first:right - first, column]
                        logit = x if logit is None else logit + x
                    if len(logit) != right - left:
                        raise ValueError(f"missing or invalid score from {report.binding.spec.name}")
                    reads.append((r, report, left, right))
                    logits.append(logit)
            except Exception as exc:
                r.error = exc
        if not reads:
            return
        logits = np.concatenate(logits)
        finite = np.isfinite(logits)
        clean = finite.all()
        values, at = logits.tolist(), 0
        for r, report, left, right in reads:
            stop = at + right - left
            if r.error is None and not clean and not finite[at:stop].all():
                r.error = ValueError(f"invalid score from {report.binding.spec.name}")
            if r.error is None:
                report.scores.extend(zip(range(left, right), values[at:stop]))
            at = stop

    def _score_program(self, r, name, report, columns):
        rid, prompt = str(r.record.uid), r.record.prompt
        binding = report.binding
        program = binding.program
        for scoped, _, lo, hi in r.record.scopes(r.start):
            left, right = max(lo, r.start), min(hi, r.end)
            if scoped is not report or left >= right:
                continue
            report.seen = True
            before = len(report.scores)
            for s in _inputs(rid, prompt, binding, left, right, r.inputs, columns):
                column = self.worker.score_committed(program, s)
                if column is not None:
                    values = column.numpy()
                    if not np.isfinite(values).all():
                        raise ValueError(f"invalid score from {name}")
                    report.scores.extend(zip(range(left, right), values.tolist()))
            if report.error:
                raise ValueError(report.error)
            expected = before + right - left
            if (program.streaming or program.finalizes_on_input) and len(report.scores) != expected:
                raise ValueError(f"missing or invalid score from {name}")

    def finalize(self, record):
        # The next forward can still deliver rows of this request. MISO holds nothing for a
        # finalized request, and _stage drops them, so its last commit need not wait for them.
        # Whoever reuses a request ID has to drain first.
        self.transport.rounds.pop(record.uid, None)
        self.worker.finalize_request(str(record.uid))
        for report in record.reports.values():
            if report.error:
                raise ValueError(report.error)


def _inputs(rid, prompt, binding, left, right, inputs, columns):
    rows = {}
    for layer in binding.layers:
        first, tensor = inputs[binding.key(layer)]
        rows[layer] = tensor[left - first:right - first]
    if binding.heads:
        # A multi-layer projection has one partial logit per DMI slot.
        values = sum(x[:, columns[layer][binding.spec.name]] for layer, x in rows.items())
        rows = {binding.layers[-1]: torch.from_numpy(values)[:, None]}
    # Public Python callbacks consume rows in position, layer order.
    stride = 1 if isinstance(binding.program, Callback) else right - left
    for pos in range(left, right, stride):
        for layer, tensor in rows.items():
            yield Slice("bigrabbit", 0, rid, RESID, layer, pos, pos + stride,
                        tensor[pos - left:pos - left + stride], prompt)
