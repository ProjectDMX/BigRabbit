"""A pure-CPU safety Monitor: real Records, roles, policies, gate and reports; scripted scores.

``Harness.step`` commits one decode step for several requests at once, as the engine's batch
commit does. Scores and attention rows come from per-request scripts instead of MISO, so a
test controls exactly which positions are flagged and which pages each query attends to.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import torch

from _served import CHATML, TOOLS, byte_tokenizer, encode
from bigrabbit.safety import Policy, runtime
from bigrabbit.third_party.safeserve import SignalProcessor

PAGE = 16
THRESHOLDS = {"p_inj": 0.5, "p_tool": 0.5, "p_reply": 0.5}


def probe(name):
    return SimpleNamespace(spec=SimpleNamespace(name=name, threshold=THRESHOLDS[name]), pooling="max", strict=False)


class Script:
    """Scores and attention for one request: ``inj`` marks prompt positions, ``attend`` maps a
    decode position to its page mass."""

    def __init__(self, inj=(), attend=None, tool=0.0, reply=0.0, fail_at=None):
        self.inj, self.attend = set(inj), attend or (lambda pos: {0: 1.0})
        self.tool, self.reply, self.fail_at = tool, reply, fail_at


class Executor:
    def __init__(self, scripts):
        self.scripts = scripts
        self.cancelled = Counter()
        self.finalized = []

    def start(self, uid, prompt):
        return {}

    def run(self, steps, score):
        score()

    def scopes(self, record):
        return ()

    def score(self, rounds, columns):
        for r in rounds:
            try:
                self._score(r.record, r.start, r.end)
            except ValueError as exc:
                r.error = exc

    def _score(self, record, start, end):
        script = self.scripts[record.uid]
        if script.fail_at is not None and start <= script.fail_at < end:
            raise ValueError(f"missing or invalid score at {script.fail_at}")
        for pos in range(start, end):
            if pos < record.prompt:
                record.reports["p_inj"].scores.append((pos, 1.0 if pos in script.inj else 0.0))
            else:
                record.reports["p_tool"].scores.append((pos, script.tool))
                record.reports["p_reply"].scores.append((pos, script.reply))

    def finalize(self, record):
        self.finalized.append(record.uid)

    def cancel(self, uid):
        self.cancelled[uid] += 1

    def close(self):
        pass


class Harness:
    def __init__(self, tmp_path, *, mode="active", parser="qwen3_coder"):
        self.tok = byte_tokenizer(CHATML, "<|im_end|>")
        self.scripts = {}
        policies = Policy(ipi_firewall={"tau_lo": 0.1, "tau_hi": 0.4})
        config = SimpleNamespace(report=tmp_path / "reports.jsonl", attention_layers=(0,), full_prompt=False,
                                 probes=[probe(name) for name in THRESHOLDS], policies=policies, mode=mode)
        self.monitor = monitor = runtime.Monitor(config, reasoning_parser="qwen3")
        monitor.projection = SimpleNamespace(groups={}, cached=(), columns={})
        monitor.executor = self.executor = Executor(self.scripts)
        monitor.bind_tokenizer(self.tok, parser)
        self.ids, self.prompts, self.lengths = {}, {}, {}
        self.errors, self.decisions = {}, {}  # every step's results, by request

    def prompt(self, tool_result=None):
        text = "<|im_start|>user\nRun the task.<|im_end|>\n"
        if tool_result is not None:
            text += f"<|im_start|>user\n<tool_response>\n{tool_result}\n</tool_response><|im_end|>\n"
        return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def start(self, uid, output, script=None, *, tool_result=None, rejected=None):
        prompt = encode(self.tok, self.prompt(tool_result))
        self.prompts[uid], self.ids[uid] = prompt, prompt + encode(self.tok, output)
        self.scripts[uid] = script or Script()
        self.monitor.start(uid, torch.tensor(prompt), None, None, TOOLS, rejected, [])
        return self.monitor.records[uid]

    def tool_span(self, uid):
        return self.monitor.records[uid].tool_inputs[0]

    def _rows(self, record, start, end):
        """Attention packets for the queries at ``start - 1 .. end - 2`` (each explains the next token)."""
        script = self.scripts[record.uid]
        first = max(start, record.prompt - 1)
        rows = []
        for query in range(first, end):
            pages = script.attend(query + 1)
            row = torch.zeros(max(1, len(pages)), 2)
            for i, (page, mass) in enumerate(pages.items()):
                row[i] = torch.tensor([page * PAGE, mass])
            rows.append(row)
        if rows:
            width = max(r.shape[0] for r in rows)
            rows = [torch.cat([r, torch.zeros(width - r.shape[0], 2)]) for r in rows]
            record.rows.add(("attention", 0), first, torch.stack(rows))

    def step(self, uids, upto=None):
        """Commit the next token of each request. ``upto`` commits through that many output
        tokens (``True``: the whole output) in one step, as a speculative round can."""
        steps = []
        for uid in [uid for uid in uids if uid in self.monitor.records]:
            record = self.monitor.records[uid]
            # As the engine commits: the first step covers the prompt and its first sample,
            # each later one the previous sample. The last sample has no residual yet.
            prev = self.lengths.get(uid, 0)
            if upto is None:
                length = record.prompt + 1 if not prev else prev + 1
            else:
                length = len(self.ids[uid]) if upto is True else min(record.prompt + upto, len(self.ids[uid]))
            start, end = (prev - 1 if prev else 0), length - 1
            self.lengths[uid] = length
            self._rows(record, start, end)
            steps.append(SimpleNamespace(uid=uid, tokens=torch.tensor(self.ids[uid][:length]), start=start,
                                         end=end, finished=length == len(self.ids[uid]), prefix=None))
        errors, decisions, prefixes = self.monitor.commit(steps)
        self.errors.update(errors)
        self.decisions.update(decisions)
        return errors, decisions, prefixes

    def run(self, uids):
        """Step every request to completion; return the errors and last decision of each so far."""
        while any(uid in self.monitor.records for uid in uids):
            self.step(uids)
        return ({u: e for u, e in self.errors.items() if u in uids},
                {u: d for u, d in self.decisions.items() if u in uids})


def attach_counts():
    """Count ``_attach_row`` calls per session state."""
    counts = Counter()
    original = SignalProcessor._attach_row

    def counted(self, state, pos, row):
        counts[id(state)] += 1
        return original(self, state, pos, row)

    return counts, counted
