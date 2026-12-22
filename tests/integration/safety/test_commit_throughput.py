"""High-batch commits: the batched path against the per-token arithmetic it replaced.

The Monitor, MISO worker, bundled Q4_K_XL guard, policies and report writer are real. Only the
CUDA ring is scripted, so every logit and attention row that a request should see is known.
"""
import json
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from statistics import median
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from _served import CHATML, byte_tokenizer, encode
from bigrabbit.safety import Probe, runtime
from bigrabbit.safety.config import load_config
from bigrabbit.core import SamplingParams
from bigrabbit.engine.observations import Observations
from bigrabbit.engine.results import Results
from bigrabbit.llm.llm import LLM, RequestAllFinished
from bigrabbit.safety.observations import AttentionFold, PageMass, Round

GUARD = Path(__file__).resolve().parents[3] / "guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl"
HEAD, RESID, QSA = "blocks.hook_resid_pre_head", "blocks.hook_resid_pre", "blocks.attn.hook_qsa_pages"
ATTENTION, GROUPS, VERIFY, CUSTOM = (15, 19, 23), 513, 5, 7
POISON = 1e6  # the logits of rejected drafts


class Queue:
    """The interface of DMI's BatchQueue that MISO's consumer drains."""

    def __init__(self):
        self.items, self.ready, self.woken, self.dropped = deque(), threading.Condition(), False, []

    @property
    def qsize(self):
        return len(self.items)

    def push(self, items):
        with self.ready:
            self.items.extend(items)
            self.ready.notify()

    def wake(self):
        with self.ready:
            self.woken = True
            self.ready.notify()

    stop = wake

    def drain_batches(self, limit, wait_ms):
        with self.ready:
            if not self.items and not self.woken:
                self.ready.wait(wait_ms / 1000)
            self.woken = False
            return [self.items.popleft() for _ in range(min(limit, len(self.items)))]

    def drop(self, uid, hook, layer):
        self.dropped.append(("batch_queue", hook, layer, 0, 0, 1, 4, 0, [str(uid)], 2))

    def drain_drop_notices(self, limit):
        notices, self.dropped = self.dropped, []
        return dict(notices=notices, overflow=0, sticky=False)

    def __getattr__(self, name):
        raise AttributeError(name)


class Transport:
    def __init__(self, sink, device, records):
        self.sink, self.rounds, self.next, self.running = sink, defaultdict(dict), [], []

    def drain(self, *, retiring=False):
        batches, self.next = self.next, []
        if retiring:  # waits for the forward that is still running
            batches, self.running = batches + self.running, []
        self.sink.push(batches)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def scripted_ring(monkeypatch):
    """The native ring needs CUDA, and hosted runners do not even build its extension."""
    native, dmi = ModuleType("bigrabbit.safety._dmi"), ModuleType("bigrabbit.safety.dmi")
    native.BatchQueue, native.max_heads, native.arena_size = Queue, 16, lambda heads, width: heads * (width + 1)
    dmi.Transport = Transport
    package = sys.modules["bigrabbit.safety"]
    for name, module in (("_dmi", native), ("dmi", dmi)):
        monkeypatch.setitem(sys.modules, f"bigrabbit.safety.{name}", module)
        monkeypatch.setattr(package, name, module, raising=False)
    original = sys.modules.pop("bigrabbit.safety.miso", None)
    yield
    sys.modules.pop("bigrabbit.safety.miso", None)
    if original is not None:
        sys.modules["bigrabbit.safety.miso"] = package.miso = original


class RowSum(Probe):
    """Keeps and overwrites its input: its rows must belong to this request alone."""

    def __init__(self, weights, hidden_size):
        pass

    def on_slice(self, s, state):
        kept = state.setdefault("rows", [])
        total = float(s.tensor.sum()) + sum(float(row.sum()) for row in kept)
        s.tensor.zero_()
        kept.append(s.tensor)
        return total


class Request:
    """Every value the model would produce for one request, fixed by its uid."""

    def __init__(self, uid, tok, projection, tool):
        text = "<|im_start|>user\n" + "x" * 1200 + "<|im_end|>\n"
        if tool:
            text += "<|im_start|>user\n<tool_response>\n" + "y" * 200 + "\n</tool_response><|im_end|>\n"
        prompt = encode(tok, text + "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        reply = encode(tok, "A reply that goes on. " * 40)[:60 + uid % 3] + encode(tok, "<|im_end|>")
        self.uid, self.prompt = uid, len(prompt)
        self.tokens = torch.tensor(prompt + reply)
        self.rng = rng = np.random.default_rng(uid)
        n = len(self.tokens)
        self.logits = {layer: rng.normal(size=(n, sum(k for _, k in groups))).astype(np.float32)
                       for layer, groups in projection.groups.items()}
        self.hidden = rng.normal(size=(n, 2048)).astype(np.float32)
        self.attended = {}
        self.pages = None
        if tool and uid % 2:  # flagged tool output that the whole reply reads
            self.logits[16][:, projection.columns[16]["p_inj"]] += 200
            first = text.index("y" * 200) // 16 + 1
            self.pages = range(first, first + 8)

    def attention(self, layer, query):
        """One query's visited four-token groups, padded with -1 as the kernel does."""
        if (layer, query) not in self.attended:
            row = np.zeros((GROUPS, 2), np.float32)
            row[:, 0] = -1
            count = min(query // 4 + 1, GROUPS)
            mass = self.rng.random(count).astype(np.float32)
            if self.pages:
                mass[[g for page in self.pages for g in range(page * 4, page * 4 + 4)]] += 40
            row[:count, 0], row[:count, 1] = np.arange(count) * 4, mass / mass.sum()
            self.attended[layer, query] = row
        return self.attended[layer, query]


class Serving:
    """Commits steps of several requests, as the engine's verify rounds do."""

    def __init__(self, tmp_path, uids, *, tool=False, custom=False, drafts_first=False):
        tmp_path.mkdir(exist_ok=True)
        plan = json.loads((GUARD / "plan.json").read_text())
        for probe in plan["probes"]:
            probe["weights"] = str(GUARD / probe["weights"])
        if custom:
            np.savez(tmp_path / "sum.npz", layer=CUSTOM)
            plan["probes"].append(dict(name="p_sum", kind=f"{__name__}:RowSum", scope="generated",
                                       weights=str(tmp_path / "sum.npz"), threshold=1e9))
        self.path = tmp_path / "requests.jsonl"
        plan["report"] = str(self.path)
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        config = load_config(tmp_path / "plan.json", hidden_size=2048, num_layers=40, attention_layers=ATTENTION)
        self.monitor = monitor = runtime.Monitor(config, reasoning_parser="qwen3")
        monitor.bind(torch.device("cpu"))
        tok = byte_tokenizer(CHATML, "<|im_end|>")
        monitor.bind_tokenizer(tok, "qwen3_coder")
        self.custom, self.drafts_first = custom, drafts_first
        self.requests = {uid: Request(uid, tok, monitor.projection, tool) for uid in uids}
        self.length, self.errors, self.decisions, self.break_row = {}, {}, {}, None
        self.retired = []
        self.start(uids)

    def start(self, uids):
        for uid in uids:
            r = self.requests[uid]
            self.monitor.start(uid, r.tokens[:r.prompt], None, None, None, None, [])
            self._commit([(r, 0, r.prompt, r.prompt, r.prompt + 1)], terminal=True)

    def _batches(self, spans, terminal):
        """``spans`` lists (request, first row, retained end, computed end, tokens)."""
        def pack(hook, layer, width, read, last_row):
            rows, segments = [], []
            for i, (r, start, kept, stop, _) in enumerate(spans):
                first = stop - 1 if last_row else start
                segments.append([len(rows), first, stop, i])
                for pos in range(first, stop):
                    row = read(r, min(pos, len(r.tokens) - 1)).copy()
                    if pos >= kept:
                        row[...] = POISON
                    if self.break_row is not None:
                        self.break_row(r, hook, layer, pos, row)
                    rows.append(row)
            ids = [str(r.uid) for r, *_ in spans]
            tensor = torch.from_numpy(np.stack(rows))
            return ("bigrabbit", 0, hook, layer, 0, 0, False, tensor, ids, torch.tensor(segments, dtype=torch.int32))

        projection = self.monitor.projection
        for layer in ATTENTION:
            yield pack(QSA, layer, GROUPS, lambda r, pos, layer=layer: r.attention(layer, pos), terminal)
        for layer in projection.groups:
            if not terminal or ("linear", layer) in projection.cached:
                yield pack(HEAD, layer, 1, lambda r, pos, layer=layer: r.logits[layer][pos], False)
        if self.custom and not terminal:
            yield pack(RESID, CUSTOM, 2048, lambda r, pos: r.hidden[pos], False)

    def _late(self):
        late = [(r, len(r.tokens) - 1, 0, len(r.tokens) - 1 + VERIFY, None) for r in self.retired]
        self.retired = []
        return late

    def _commit(self, spans, terminal=False):
        transport = self.monitor.executor.transport
        # The round after a request's last one was already running when it finished.
        late = self._late()
        transport.next = list(self._batches(spans + late, terminal))
        steps = []
        for r, start, kept, stop, length in spans:
            if not terminal:
                transport.rounds[r.uid][start] = stop - start
            steps.append(SimpleNamespace(uid=r.uid, tokens=r.tokens[:length], start=start, end=kept,
                                         finished=length == len(r.tokens), prefix=None))
            self.length[r.uid] = length
        if self.drafts_first and not terminal:
            # Overlapped serving delivers a round before the scheduler has its outcome.
            transport.drain()
            worker = self.monitor.executor.worker
            deadline = time.monotonic() + 10
            while worker.speculative_stats()["held_requests"] < len(spans) or worker._ring_sink.qsize:
                assert time.monotonic() < deadline
                time.sleep(0.001)
        started = time.perf_counter()
        errors, decisions, _ = self.monitor.commit(steps)
        elapsed = time.perf_counter() - started
        self.retired = [self.requests[step.uid] for step in steps if step.finished]
        self.errors.update(errors)
        self.decisions.update({uid: assessment for uid, (_, assessment) in decisions.items() if assessment})
        return elapsed

    def step(self, keep):
        """One verify round for every live request. ``keep(uid)`` of its rows are accepted."""
        spans = []
        for uid in self.monitor.records:
            r = self.requests[uid]
            start = self.length[uid] - 1
            kept = min(keep(uid), len(r.tokens) - 1 - start)
            spans.append((r, start, start + kept, min(start + VERIFY, len(r.tokens)), start + kept + 1))
        return self._commit(spans)

    def finish(self, keep):
        while self.monitor.records:
            self.step(keep)
        worker = self.monitor.executor.worker
        self._commit([])  # delivers the last request's extra round
        stats = worker.speculative_stats()
        assert not stats["held_requests"] and not stats["tracked_requests"] and not worker._tracked_request_ids()
        self.monitor.close()
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        assert len(rows) == len(self.requests)
        return {row["request_id"]: row for row in rows}


def per_token(layers, first, position):
    """The page masses of one position as the per-token loop computed them."""
    indices, mass = np.concatenate([block[position - first] for block in layers]).T
    valid = mass != 0
    pages, inverse = np.unique(indices[valid].astype(np.int64) // 16, return_inverse=True)
    weights = np.bincount(inverse, weights=mass[valid]) / len(layers)
    return dict(zip(pages.tolist(), weights.tolist()))


def check_report(serving, row):
    """The scores and masses are exactly the scripted ones, and none is from a rejected draft."""
    r = serving.requests[row["request_id"]]
    n = len(r.tokens)
    assert row["status"] == "complete" and row["completion_tokens"] == n - r.prompt
    projection = serving.monitor.projection
    for binding in serving.monitor.config.probes:
        name = binding.spec.name
        if not binding.heads:
            continue
        spans = [(r.prompt, n - 1)]
        if binding.spec.scope == "tool":
            spans = serving.monitor.roles.inputs(r.tokens[:r.prompt], None)
        logits = sum(r.logits[layer][:, projection.columns[layer][name]] for layer in binding.layers)
        want = [[pos, float(logits[pos])] for a, b in spans for pos in range(a, b)]
        assert row["probes"][name]["scores"] == want
    assert [pos for pos, _ in row["attention"]] == list(range(r.prompt, n))
    for pos, pages in row["attention"]:
        want = per_token([[r.attention(layer, pos - 1)] for layer in ATTENTION], pos, pos)
        assert {int(page): mass for page, mass in pages.items()} == want


def comparable(row):
    return {k: v for k, v in row.items() if k not in ("policy_eval_ms", "max_commit_gap_s")}


def mixed(uid):
    return 1 + uid % VERIFY


@pytest.mark.parametrize("drafts_first", [False, True])
@pytest.mark.parametrize("tool", [False, True])
def test_batch_matches_reference_and_solo(tmp_path, tool, drafts_first):
    uids = range(10)
    batch = Serving(tmp_path / "batch", uids, tool=tool, drafts_first=drafts_first)
    rows = batch.finish(mixed)
    assert not batch.errors and set(batch.decisions) == set(uids)
    for uid in uids:
        check_report(batch, rows[uid])
        assert rows[uid]["policies"]["ipi_firewall"]["flagged"] is bool(tool and uid % 2)
        solo = Serving(tmp_path / f"solo{uid}", [uid], tool=tool)
        assert comparable(solo.finish(mixed)[uid]) == comparable(rows[uid])
        assert solo.decisions[uid] == batch.decisions[uid]


def test_failures_stay_with_their_request(tmp_path):
    clean = Serving(tmp_path / "clean", range(8))
    expected = clean.finish(mixed)
    serving = Serving(tmp_path / "broken", range(8))
    serving.step(mixed)

    def break_row(r, hook, layer, pos, row):
        if pos != serving.length[r.uid] - 1:
            return
        if r.uid == 1 and hook == HEAD and layer == 26:
            row[:] = np.nan
        if r.uid == 3 and hook == QSA and layer == 19:
            row[0, 1] += 0.5
        if r.uid == 5 and hook == QSA and layer == 23:
            row[0, 0] = 4 * len(r.tokens)

    serving.break_row = break_row
    # A request MISO marks as incomplete must not be scored from the rows that did arrive.
    serving.monitor.executor.worker.taint_layers(RESID, [26], ["6"])
    serving.step(mixed)
    serving.break_row = None
    rows = serving.finish(mixed)
    assert {uid: code for uid, (_, code) in serving.errors.items()} == dict.fromkeys((1, 3, 5, 6), "monitoring_failed")
    assert "invalid score from" in serving.errors[1][0]
    for uid in (3, 5):
        position = serving.requests[uid].prompt + 1 + mixed(uid)
        assert f"incomplete attention at position {position}" in serving.errors[uid][0]
    for uid in (0, 2, 4, 7):
        check_report(serving, rows[uid])
        assert comparable(rows[uid]) == comparable(expected[uid])
    for uid in (1, 3, 5, 6):
        # The failed step contributes nothing. The one before it survives.
        assert rows[uid]["status"] == "error" and rows[uid]["completion_tokens"] == 1 + mixed(uid)
        assert len(rows[uid]["attention"]) == 1 + mixed(uid)


def spoil(fault, row):
    """One query's delivered attention, damaged at the observation boundary."""
    if fault == "zero":
        row[:, 1] = 0
    elif fault == "nan":
        row[0, 1] = np.nan
    elif fault == "outside":
        row[0, 0] = 1e6
    else:
        row[:, 1] /= 2


@pytest.mark.parametrize("fault, count, bad", [
    ("zero", 1, 1), ("zero", 6, 2), ("nan", 6, 2), ("outside", 6, 2), ("partial", 6, 2),
    # Five rows each: 25 requests fill one pass of the fold.
    ("zero", 30, 30), ("nan", 30, 30), ("zero", 30, 26),
])
def test_invalid_attention_fails_only_its_requests(tmp_path, fault, count, bad):
    def keep(uid):
        return VERIFY

    expected = Serving(tmp_path / "clean", range(count)).finish(keep) if bad < count else {}
    serving = Serving(tmp_path / "broken", range(count))
    serving.step(keep)
    held = {uid: (len(r.attention), {name: len(p.scores) for name, p in r.reports.items()})
            for uid, r in serving.monitor.records.items()}
    records = dict(serving.monitor.records)
    serving.break_row = lambda r, hook, layer, pos, row: spoil(fault, row) if hook == QSA and r.uid < bad else None
    serving.step(keep)
    assert sorted(serving.monitor.records) == list(range(bad, count))
    # The next requests on this monitor: one that fails with its prompt, and one that does not.
    first, second = count, count + 1
    for uid in (first, second):
        serving.requests[uid] = Request(uid, serving.monitor.roles.tokenizer, serving.monitor.projection, False)
    serving.break_row = lambda r, hook, layer, pos, row: spoil(fault, row) if hook == QSA and r.uid == first else None
    serving.start([first])
    serving.break_row = None
    serving.start([second])
    rows = serving.finish(keep)

    failed = [*range(bad), first]
    assert sorted(serving.errors) == failed
    for uid in failed:
        done = 1 + VERIFY if uid < bad else 0
        position = serving.requests[uid].prompt + done
        message = f"safety monitoring failed: incomplete attention at position {position}"
        assert serving.errors[uid] == (message, "monitoring_failed")
        assert rows[uid]["status"] == "error" and rows[uid]["error"] == message
        assert rows[uid]["completion_tokens"] == len(rows[uid]["attention"]) == done
    for uid in range(bad):  # the failed step was rolled back
        kept = {name: len(p.scores) for name, p in records[uid].reports.items()}
        assert (len(rows[uid]["attention"]), kept) == held[uid]
    for uid in (*range(bad, count), second):
        check_report(serving, rows[uid])
    for uid in range(bad, count):
        assert comparable(rows[uid]) == comparable(expected[uid])


@pytest.mark.parametrize("drafts_first", [False, True])
def test_custom_probe_keeps_the_per_request_path(tmp_path, drafts_first):
    serving = Serving(tmp_path, range(6), custom=True, drafts_first=drafts_first)
    rows = serving.finish(mixed)
    assert not serving.errors
    for uid, r in serving.requests.items():
        check_report(serving, rows[uid])
        scores = rows[uid]["probes"]["p_sum"]["scores"]
        assert scores == [[pos, float(torch.from_numpy(r.hidden[pos]).sum())]
                          for pos in range(r.prompt, len(r.tokens) - 1)]


def test_offline_calls_can_reuse_request_ids(tmp_path):
    """Both requests stop on the host while the device already verifies their next round."""
    serving = Serving(tmp_path, [])
    tok = serving.monitor.roles.tokenizer
    serving.requests = {uid: Request(uid, tok, serving.monitor.projection, False) for uid in range(2)}
    transport = serving.monitor.executor.transport

    class Offline(LLM):
        def __init__(self):
            self.config = SimpleNamespace(model_config=SimpleNamespace(vocab_size=1 << 20))
            self.tokenizer = tok
            observations = Observations(serving.monitor, SimpleNamespace(size=1, is_primary=lambda: True))
            cache = SimpleNamespace(drain=lambda: None)
            batches = SimpleNamespace(cache=cache, speculative=SimpleNamespace(windows=None))
            self.flow = SimpleNamespace(cache=cache, results=Results(batches, observations))

        def run_forever(self):
            serving.start([msg.uid for msg in self.pending_requests])
            # Rows that nothing waited for arrive now, under IDs that are in use again.
            late, transport.running = transport.running, []
            transport.sink.push(late)
            while serving.monitor.records:
                serving.step(mixed)
            transport.running = list(serving._batches(serving._late(), False))
            raise RequestAllFinished

    llm = Offline()
    prompts = [r.tokens[:r.prompt].tolist() for r in serving.requests.values()]
    for _ in range(3):
        llm.generate(prompts, SamplingParams())
        assert not serving.errors
        assert not serving.monitor.executor.worker.speculative_stats()["held_requests"]
    serving.monitor.close()
    rows = [json.loads(line) for line in serving.path.read_text().splitlines()]
    assert sorted(row["request_id"] for row in rows) == [0, 0, 0, 1, 1, 1]
    for row in rows:
        check_report(serving, row)


def test_late_drop_notice_does_not_reach_the_next_request_of_its_id(tmp_path):
    serving = Serving(tmp_path, [0])
    worker = serving.monitor.executor.worker
    while serving.monitor.records:
        serving.step(mixed)
    # DMI sheds a batch of the forward that was still running when the request finished.
    worker._ring_sink.drop(0, RESID, 26)
    serving.monitor.drain()
    assert worker.cpp_drop_notices == 1 and not worker._tainted_keys
    serving.retired = []
    serving.start([0])
    while serving.monitor.records:
        serving.step(mixed)
    assert not serving.errors
    # The same loss still fails a request that is running.
    serving.retired = []
    serving.start([0])
    worker._ring_sink.drop(0, RESID, 26)
    serving.step(mixed)
    assert serving.errors[0][1] == "monitoring_failed"
    assert not worker._tainted_keys
    serving.monitor.close()
    rows = [json.loads(line) for line in serving.path.read_text().splitlines()]
    assert [row["status"] for row in rows] == ["complete", "complete", "error"]
    for row in rows[:2]:
        check_report(serving, row)


def test_attention_fold_does_not_depend_on_the_batch():
    """Rows whose mass is as close to the tolerance as float32 terms can bring it."""
    rng = np.random.default_rng(0)

    def round_of(mass):
        blocks = [np.stack([np.arange(len(x), dtype=np.float32) * 4, x], axis=-1)[None] for x in mass]
        return Round(None, 4000, 4001, blocks=blocks, query=4000)

    limit, verdicts = 3 + 1e-3 + 3e-5, []
    for _ in range(64):
        mass = np.exp(4 * rng.standard_normal((3, 100)))
        mass = (mass * 3 / mass.sum()).astype(np.float32)
        for i in range(4):
            mass[2, -1 - i] = 0
            mass[2, -1 - i] = limit - mass.sum(dtype=np.float64)
        alone, batched = round_of(mass), round_of(mass)
        AttentionFold()([alone])
        AttentionFold()([batched, round_of(np.full((3, GROUPS), 1 / GROUPS, np.float32))])
        assert (alone.error is None) == (batched.error is None)
        for (_, a), (_, b) in zip(alone.attention, batched.attention, strict=True):
            assert a.dict() == b.dict()
        verdicts.append(alone.error is None)
    assert 0 < sum(verdicts) < len(verdicts)


def test_attention_fold_accepts_mixed_widths():
    rng = np.random.default_rng(0)
    rounds = []
    for i, width in enumerate((8, 3, 8, 5, 3)):
        blocks = []
        for _ in range(2):
            mass = rng.random((3, width)).astype(np.float32)
            index = rng.permutation(width).astype(np.float32) * 4
            blocks.append(np.stack([np.tile(index, (3, 1)), mass / mass.sum(1, keepdims=True)], axis=-1))
        rounds.append(Round(None, 40 + i, 43 + i, blocks=blocks, query=40 + i))
    AttentionFold()(rounds)
    for r in rounds:
        assert [pos for pos, _ in r.attention] == [r.query + 1, r.query + 2, r.query + 3]
        for pos, pages in r.attention:
            assert pages.dict() == pytest.approx(per_token(r.blocks, r.query + 1, pos), abs=1e-12)


def test_pure_chat_builds_no_page_dictionaries(tmp_path, monkeypatch):
    built = []
    build = PageMass.dict
    monkeypatch.setattr(PageMass, "dict", lambda self: (built.append(threading.current_thread().name), build(self))[1])
    serving = Serving(tmp_path, range(24))
    rows = serving.finish(lambda uid: 3)
    # Only the background writer needs them, to encode the report.
    assert set(built) == {"safety-report"}
    for row in rows.values():
        check_report(serving, row)


def test_commit_time_does_not_regress(tmp_path, record_property):
    """Batch 24, 3 of 5 rows kept. The per-token loop runs beside each commit on the same busy
    machine, so the limit follows its speed. On a loaded 32-thread host the unbatched commit
    took 3.9 to 4.9 of these units (18 ms) and the batched one takes 0.7 to 0.9 (3 ms)."""
    serving = Serving(tmp_path, range(24))
    commits, loops = [], []
    for _ in range(16):
        first = {uid: serving.length[uid] for uid in serving.requests}
        commits.append(serving.step(lambda uid: 3))
        blocks = {uid: [np.stack([r.attention(layer, first[uid] - 1 + i) for i in range(3)]) for layer in ATTENTION]
                  for uid, r in serving.requests.items()}
        started = time.perf_counter()
        for uid in blocks:
            for i in range(3):
                per_token(blocks[uid], first[uid], first[uid] + i)
        loops.append(time.perf_counter() - started)
    timing = dict(serving.monitor.timing)
    serving.finish(lambda uid: 3)
    ratio = median(commits) / median(loops)
    record_property("commit_ms", 1000 * median(commits))
    print(f"commit {1000 * median(commits):.2f} ms, per-token loop {1000 * median(loops):.2f} ms, ratio {ratio:.2f}")
    assert timing["commits_total"] == 24 + 16
    phases = sum(timing[f"{phase}_ms_total"] for phase in runtime.PHASES)
    assert 0 < phases <= timing["commit_ms_total"]
    assert ratio < 1.5, f"batch-24 commit takes {ratio:.2f}x the per-token attention loop"
