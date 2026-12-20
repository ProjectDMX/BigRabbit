"""Per-request scoring and reports over the worker's committed token ranges."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
from queue import SimpleQueue
from threading import Lock, Thread

import torch
from bigrabbit.third_party.safeserve import OutputGate
from bigrabbit.tokenizer.roles import InvalidSegment

from .observations import Prefix, Rows
from .policy import Evidence
from .probes import Report
from .projection import Projection
from .roles import bind_roles
from .safeserve import Halt


def _report_line(report):
    # The C JSON encoder can hold the GIL for an entire multi-MB attention trace.
    # Encode a few rows at a time, then append only a complete, validated line.
    def encode(value):
        return json.dumps(value, allow_nan=False, separators=(",", ":"))

    rows = report.get("attention", ())
    batch = 16
    if len(rows) <= batch:
        return encode(report) + "\n"
    parts = [encode({k: v for k, v in report.items() if k != "attention"})[:-1], ',"attention":[']
    for i in range(0, len(rows), batch):
        if i:
            parts.append(",")
        parts.append(encode(rows[i:i + batch])[1:-1])
    parts.append("]}\n")
    return "".join(parts)


class Monitor:
    prefix = Prefix

    def __init__(self, config, *, reasoning_parser="auto"):
        self.config = config
        self.reasoning_parser = reasoning_parser
        self.attention_layers = config.attention_layers
        self.full_prompt = config.full_prompt
        self.roles = None
        self.records = {}
        self.executor = None  # started by bind
        self._reports = SimpleQueue()
        self._writer = None
        self._writer_lock = Lock()
        self._closed = False
        self._report_error = None

    def bind(self, device):
        from .miso import Executor

        config = self.config
        self.projection = Projection(config.probes, device)
        config.report.parent.mkdir(exist_ok=True, parents=True)
        config.report.open("a").close()
        self.executor = Executor(self.records, config.probes, self.projection, device)
        return self.projection.layers

    def bind_tokenizer(self, tokenizer, parser):
        self.roles = bind_roles(self.config, tokenizer, parser, self.reasoning_parser)

    def input(self, batch, layer, hidden, ends):
        self.projection.capture(self.executor.transport, batch, layer, hidden, ends)

    def attention(self, batch, layer, rows, terminal):
        self.executor.transport.capture(batch, layer, rows, terminal, attention=True)

    def prepare_replay(self, batch, hooks):
        self.executor.transport.prepare(batch, hooks)

    def _enqueue(self, report):
        with self._writer_lock:
            if self._closed:
                raise RuntimeError("Safety monitor is closed")
            if self._writer is None:
                self._writer = Thread(target=self._write_reports, name="safety-report", daemon=True)
                self._writer.start()
            self._reports.put(report)

    def _write_reports(self):
        for report in iter(self._reports.get, None):
            try:
                with self.config.report.open("a", encoding="utf-8") as out:
                    out.write(_report_line(report))
            except Exception as exc:
                # Keep draining later requests even if one report cannot be written.
                logging.getLogger(__name__).exception("Failed to write safety report for %s", report["request_id"])
                if self._report_error is None:
                    self._report_error = exc.with_traceback(None)
            # Do not retain a long turn while waiting for the next request.
            del report

    def close(self):
        try:
            if self.executor is not None:
                self.executor.close()
        finally:
            with self._writer_lock:
                self._closed = True
                if self._writer is not None:
                    self._reports.put(None)
            if self._writer is not None:
                self._writer.join()
        if self._report_error is not None:
            raise RuntimeError(f"Failed to write safety report to {self.config.report}") from self._report_error

    def start(self, uid, tokens, prompt_roles, tool_spans, tools, rejected_calls, images):
        spans = self.roles.inputs(tokens, tool_spans) if self.roles is not None else []
        self.records[uid] = Record(self, uid, tokens, prompt_roles, spans, tools, rejected_calls, images)

    def finish(self, uid, status, error):
        record = self.records.pop(uid, None)
        if record is not None:
            record.finish(status, error)
            self.executor.cancel(uid)

    def commit(self, steps):
        errors, decisions, prefixes = {}, {}, {}

        # Inference mode is thread-local. This callback runs on MISO's consumer.
        @torch.inference_mode()
        def score():
            for step in steps:
                record = self.records[step.uid]
                try:
                    prefixes[step.uid] = record.commit(step)
                    if record.gate is not None or record.assessment:
                        decisions[step.uid] = record.publish, record.assessment
                except Halt as exc:
                    errors[step.uid] = str(exc), "safety_halted"
                except Exception as exc:
                    errors[step.uid] = str(exc), "monitoring_failed"

        self.executor.run(steps, score)
        for step in steps:
            if step.finished or step.uid in errors:
                del self.records[step.uid]
                if step.uid in errors:
                    self.executor.cancel(step.uid)
        return errors, decisions, prefixes


class Record:
    def __init__(self, monitor, uid, tokens, prompt_roles, tool_inputs, tools, rejected_calls, images):
        prompt = len(tokens)
        self.monitor = monitor
        self.uid = uid
        self.prompt = prompt
        self.completion = 0
        self.rows = Rows(monitor.projection, monitor.executor.start(uid, prompt))
        self.reports = {p.spec.name: Report(p) for p in monitor.config.probes}
        self.attention = []
        self.tool_inputs = tool_inputs
        self.tools = tools
        self.rejected_calls = rejected_calls or {}
        self.verdicts = {}
        self.assessment = None
        self.gate = None
        self.turn = None
        if monitor.config.policies.active:
            active = monitor.config.mode == "active"
            if active:
                self.gate = OutputGate(mode="turn")
            self.prompt_roles = prompt_roles
            self.tracker = monitor.roles.tracker(tokens)
            self.images = monitor.roles.image_spans(tokens, images) if images else []

    def publish(self, frame, finished):
        if self.gate is None:
            return (frame,)
        self.gate.push_frame(frame)
        return self.gate.close(True).frames if finished else ()

    def commit(self, step):
        previous = self.completion
        try:
            data = self._advance(step.tokens, step.start, step.end, step.finished, step.prefix)
            if step.finished:
                self.monitor.executor.finalize(self)
                self.finish("complete")
            return data
        except Exception as exc:
            self.discard_step(previous, step.start)
            halted = isinstance(exc, (Halt, InvalidSegment))
            error = f"safety_halted: {exc}" if halted else f"safety monitoring failed: {exc}"
            self.finish("error", error)
            raise (Halt if halted else ValueError)(error) from exc

    def _advance(self, tokens, start, end, finished, prefix):
        config = self.monitor.config
        projection = self.monitor.projection
        inputs, data = self.rows.inputs(projection, start, end, finished, prefix)
        if config.attention_layers:
            self.attention.extend(self.rows.attention(
                config.attention_layers, max(start, self.prompt - 1), end))
        self.monitor.executor.score(self, start, end, inputs, projection.columns)
        if config.policies.active:
            self._evaluate(tokens, finished)
        self.completion = len(tokens) - self.prompt
        return data

    def _evaluate(self, tokens, finished):
        policies = self.monitor.config.policies
        if self.turn is None:
            self.turn = policies.turn(Evidence(
                self.prompt, self.tool_inputs, [],
                {name: r.scores for name, r in self.reports.items()},
                {name: r.binding.spec.threshold for name, r in self.reports.items()}, self.attention,
                images=self.images, prompt_roles=self.prompt_roles),
                self.monitor.roles.tokenizer, active=self.gate is not None)
            # A replacement can use another tool. Recheck every output, not only same-name calls.
            for name, denied in self.rejected_calls.items():
                self.turn.reject(name, denied)
        evidence = self.turn.evidence
        roles = self.monitor.roles
        for segment, call in roles.segments(tokens, self.tracker, finished, self.tools, strict=self.gate is not None):
            self.turn.evaluate(segment, tokens, call, roles.tokenizer.decode)
            evidence.outputs.append(segment)
        if finished:
            self.verdicts = self.turn.verdicts
            self.assessment = policies.assessment(self.turn)

    def finish(self, status, error=None):
        if self.gate is not None and status != "complete":
            self.gate.close(False)
        results = {name: report.result() for name, report in self.reports.items()}
        # Score tuples are immutable, but their lists can still receive callbacks.
        # Custom policies can retain nested report fields. Only the record and its
        # turn own the sparse rows, so transfer those without copying every page.
        for result in results.values():
            result["scores"] = result["scores"].copy()
        report = dict(request_id=self.uid, status=status, error=error, prompt_tokens=self.prompt,
                      completion_tokens=self.completion, probes=results, attention=self.attention,
                      policies=deepcopy(self.verdicts))
        self.attention = []
        self.turn = None
        self.monitor._enqueue(report)

    def discard_step(self, previous, start):
        """An invalid score suppresses this step's tokens, even if other probes succeeded."""
        self.completion = previous
        del self.attention[previous:]
        self.verdicts = {}
        for report in self.reports.values():
            report.pooled = None
            while report.scores and report.scores[-1][0] >= start:
                report.scores.pop()
