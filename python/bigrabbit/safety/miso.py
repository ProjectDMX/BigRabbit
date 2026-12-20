"""Join BigRabbit's committed ranges and prefix hits to the MISO consumer."""
from __future__ import annotations

import numpy as np
from bigrabbit.third_party.miso.callback import ProbeWorker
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
            stage_slice=self._stage, on_score=self._receive,
        )
        self.worker.admit_capture_inventory({
            (hook, layer): (source, layer) for hook, source in _SOURCES.items()
            for kind, layer in projection.sources if kind == source
        })
        self.transport = Transport(queue, device, records)
        self.worker.start()

    def _stage(self, s):
        record = self.records.get(int(s.req_id))
        if record is not None:
            # A DMI view expires on return. Stop trimming and prefix restore
            # must both happen before a stateful program sees these rows.
            key = _SOURCES[s.act_name], s.layer_no
            record.rows.add(key, s.start_token, s.tensor.clone())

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
        self.transport.drain(retiring=any(step.finished for step in steps))
        self.worker.wait_for_scores(timeout=None, on_ready=score)

    def score(self, record, start, end, inputs, columns):
        rid = str(record.uid)
        for name, report in record.reports.items():
            binding = report.binding
            scope = binding.spec.scope
            spans = record.tool_inputs if scope == "tool" else ((start, end),)
            lo, hi = self.declarations[name].positions(record.prompt)[0]
            for a, b in spans:
                left = max(a, start, lo)
                right = min(b, end, hi or end, record.prompt if scope == "prompt" else end)
                if left >= right:
                    continue
                report.seen = True
                before = len(report.scores)
                program = binding.program
                for s in _inputs(rid, record.prompt, binding, left, right, inputs, columns):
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
        rows = {binding.layers[-1]: values[:, None]}
    # Public Python callbacks consume rows in position, layer order.
    stride = 1 if isinstance(binding.program, Callback) else right - left
    for pos in range(left, right, stride):
        for layer, tensor in rows.items():
            yield Slice("bigrabbit", 0, rid, RESID, layer, pos, pos + stride,
                        tensor[pos - left:pos - left + stride], prompt)
