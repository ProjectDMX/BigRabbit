"""Source-blind checks for concurrency control: --concurrency-control, --prefill-ahead, wide admission, CUDA graphs.

Each server case starts `br serve` from a source tree, drives /v1/completions, reads /v1/stats, /v1/requests,
/v1/cache/status and the startup log, stops the server and writes <out>/<case>.json with every check. `cli` only
runs the argument parser. Cases that compare against another run read that run's JSON from the same <out>
directory, so run `main` (on a main tree) before `off`; `off` before `aimd` and `learn_lrfu`; `learn` before
`learn_restart32`, `learn_hybrid12`, `learn_rows1` and `learn_sd12` (they reuse the bandwidth profile `learn`
measured; `learn_cpu16` needs none; `learn_lrfu` reads it, without gpu_copy_gbs, from a read-only mount); each
`ahead_*off` before its `*on`; `off_ctx4k` before `aimd_ctx4k`; `host_*_ref` before `host_*_on`; `round_big`
before `round_small_*`. Needs a GPU and the weights; nothing is skipped silently.

  python benchmarks/serving/concurrency_control_http.py --case off --tree TREE --model GGUF --out DIR [--cores CPU_LIST]
"""
import argparse
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = ["--kv-dtype", "int8", "--moe-cpu-threads", "7", "--speculative-num-steps", "0", "--moe-backend", "offload"]
OFF = ["--concurrency-control", "off", "--prefill-ahead", "off"]
LEARN = ["--concurrency-control", "learn"]
LRU = ["--moe-cache-policy", "lru"]
REASON_SD = "speculative decoding is on"
MEASURED = re.compile(r"measured '[^']+' experts at TP")
TRY_KEYS = {"phase", "origin", "tried", "before", "tokens_per_s", "after", "won"}
EVENT_KEYS = {"event", "target", "next"}
LEARN_KEYS = ("phase", "k_b", "k_a", "first_round", "rounds", "target", "paused", "reverts", "reason",
              "beyond_tolerance", "deviations", "last_round", "prices", "alpha", "beta", "samples", "base",
              "ms_per_token", "banned", "noise")
CLI = "import sys; from bigrabbit.cli import main; sys.argv = ['br'] + sys.argv[1:]; main()"
# Strategies with only the required part of the contract's interface: at most 4 requests decode together; after
# 20 decisions Quit sets `failure`, Raise raises, NoDecision returns None and Negative admits -1; StepRaise raises
# in its 10th on_step, ConfigRaise in from_config, Slots (no instance attributes) in every decide, FailureRaise when
# its failure attribute is read after 20 decisions; Tail is Fixed under another name. Gate lets the eviction case
# trigger one park or one pause.
FIXED = """import os

from bigrabbit.scheduler.llm.control_port import Decision


class Fixed:
    name = "bbfixed"

    def __init__(self):
        self.decisions = self.steps = 0

    @classmethod
    def from_config(cls, config, runtime):
        return cls()

    def on_step(self, step):
        self.steps += 1

    def decide(self, queue, ledger):
        self.decisions += 1
        return Decision(admit_new=max(0, 4 - len(queue.running)))

    def report(self):
        return {"decisions": self.decisions, "steps": self.steps}


class Quit(Fixed):
    name = "bbquit"

    def decide(self, queue, ledger):
        if self.decisions >= 20:
            self.failure = "bbquit gives up"
        return super().decide(queue, ledger)


class Tail(Fixed):
    name = "bbtail"


class Raise(Fixed):
    name = "bbraise"

    def decide(self, queue, ledger):
        if self.decisions >= 20:
            raise RuntimeError("bbraise failed")
        return super().decide(queue, ledger)


class NoDecision(Fixed):
    name = "bbnone"

    def decide(self, queue, ledger):
        decision = super().decide(queue, ledger)
        return None if self.decisions > 20 else decision


class Negative(Fixed):
    name = "bbneg"

    def decide(self, queue, ledger):
        decision = super().decide(queue, ledger)
        return Decision(admit_new=-1) if self.decisions > 20 else decision


class Slots:
    __slots__ = ()
    name = "bbslots"

    @classmethod
    def from_config(cls, config, runtime):
        return cls()

    def on_step(self, step):
        pass

    def decide(self, queue, ledger):
        raise RuntimeError("bbslots failed")

    def report(self):
        return {}


class Gate(Fixed):
    # The test drives it with three files: without $BB_GATE nothing is admitted and one park is asked for; with
    # $BB_HOLD nothing is admitted, parked or restored; with $BB_PAUSE the newest running request is paused, once.
    name = "bbgate"
    paused = False

    def decide(self, queue, ledger):
        self.decisions += 1
        if os.path.exists(os.environ["BB_PAUSE"]) and not self.paused and queue.running:
            self.paused = True
            return Decision(pause=[queue.running[-1][0]])
        if os.path.exists(os.environ["BB_HOLD"]):
            return Decision(admit_new=0, resume=[])
        if os.path.exists(os.environ["BB_GATE"]):
            return Decision()
        # resume=[]: a parked prompt is a paused request, which the engine would otherwise restore by arrival.
        return Decision(admit_new=0, prefill_park=1, resume=[])


class FailureRaise(Fixed):
    name = "bbfailprop"

    @property
    def failure(self):
        if self.decisions > 20:
            raise RuntimeError("bbfailprop failed")
        return None


class StepRaise(Fixed):
    name = "bbstep"

    def on_step(self, step):
        super().on_step(step)
        if self.steps >= 10:
            raise RuntimeError("bbstep failed")


class ConfigRaise(Fixed):
    name = "bbconfig"

    @classmethod
    def from_config(cls, config, runtime):
        raise RuntimeError("bbconfig failed")
"""
# Both ways the contract allows: entries in the TARGETS dict literal, and an assignment at the end of the module.
ENTRIES = ("**{c.name: c for c in (_bb.Fixed, _bb.Quit, _bb.Raise, _bb.NoDecision, _bb.Negative, _bb.StepRaise, "
           "_bb.ConfigRaise, _bb.Slots, _bb.FailureRaise, _bb.Gate)}, ")
TAIL = "\nTARGETS[_bb.Tail.name] = _bb.Tail\n"

TOPICS = ["the water cycle", "binary search", "photosynthesis", "TCP congestion control", "the French Revolution",
          "prime numbers", "how a transistor works", "black holes", "plate tectonics", "public-key cryptography",
          "the immune system", "compound interest"]
SERIAL = [f"Explain {t} in three sentences." for t in TOPICS[:6]]
BURST = [f"Question {i}: explain {t} to a curious child." for i, t in enumerate(TOPICS)]
PASSAGE = ("The committee reviewed the quarterly logistics report line by line, noting every delayed shipment, "
           "every rerouted truck and every warehouse that ran short of pallets during the storm. ")


def long_prompt(i, repeats):
    return f"Record {i} ({TOPICS[i % len(TOPICS)]}). " + PASSAGE * repeats + f"\nSummarise record {i} in detail:"


def flag(args, name, value):
    i = args.index(name)
    return args[:i + 1] + [value] + args[i + 2:]


def now():
    return time.strftime("%F %T %Z")


def wait_gpu_free(timeout=180):
    """Before a server starts: the previous one's GPU memory can take a while to come back after it exits."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()
        except OSError:
            return
        if not used or int(used[0]) < 1024:
            return
        time.sleep(5)


def serve_command(args, entrypoint, serve_args):
    prefix = ["taskset", "-c", args.cores] if args.cores else []
    return [*prefix, "python", "-c", entrypoint, "serve", "--model-path", args.model,
            "--host", "127.0.0.1", "--port", str(args.port), *serve_args]


class Server:
    def __init__(self, args, case, serve_args, cache, env_extra):
        self.base = f"http://127.0.0.1:{args.port}"
        self.case, self.times, self.cache, self.env_extra = case, args.times, cache, env_extra
        self.log_path = Path(args.out) / f"{case}.log"
        env = dict(os.environ, PYTHONPATH=str(Path(args.tree) / "python"), PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", XDG_CACHE_HOME=str(cache / "xdg"), HOME=str(cache / "home"), **env_extra)
        (cache / "home").mkdir(parents=True, exist_ok=True)
        command = serve_command(args, CLI, serve_args)
        wait_gpu_free()
        self.started = self.stamp("server start")
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(command, env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd="/tmp",
                                     start_new_session=True)
        try:
            self.wait_ready(args.ready_timeout)
        except BaseException:
            self.stop()
            raise

    def wait_ready(self, timeout):
        begin = time.time()
        while time.time() < begin + timeout:
            assert self.proc.poll() is None, f"server exited {self.proc.returncode}, see {self.log_path}"
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=5) as response:
                    if response.status == 200 and "API server is ready to serve" in self.text():
                        self.ready_s = round(time.time() - begin, 1)
                        return
            except OSError:
                pass
            time.sleep(5)
        raise TimeoutError(f"not ready in {timeout} s")

    def stamp(self, what):
        line = f"{what} {self.case} {now()}"
        with open(self.times, "a") as f:
            f.write(line + "\n")
        return line

    def text(self):
        return self.log_path.read_text(errors="replace")

    def get(self, path, body=None, timeout=60):
        data = None if body is None else json.dumps(body).encode()
        call = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(call, timeout=timeout) as response:
            return json.loads(response.read())

    def stop(self):
        if self.log.closed:
            return
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()
        self.stopped = self.stamp("server stop")

    def startup_limits(self):
        match = re.search(r"Shared cache addresses [^{]*(\{'context_tokens'.*\})\s*$", self.text(), re.M)
        assert match, "startup log has no runtime limits line"
        return ast.literal_eval(match.group(1))

    def shared_cache_gib(self):
        match = re.search(r"Shared cache addresses ([0-9.]+) GiB", self.text())
        return match and float(match.group(1))

    def graph_sizes(self):
        """Every list the startup log names in `Start capturing CUDA graphs with sizes: [...]`."""
        return [ast.literal_eval(m) for m in re.findall(r"Start capturing CUDA graphs with sizes: (\[[^\]]*\])",
                                                         self.text())]

    def complete(self, prompt, max_tokens, timeout=1800):
        """One greedy completion; returns (status, texts, seconds). A non-200 reply is kept, not raised."""
        start = time.time()
        body = dict(model="m", prompt=prompt, max_tokens=max_tokens, temperature=0, ignore_eos=True)
        try:
            reply = self.get("/v1/completions", body, timeout=timeout)
            return 200, [c["text"] for c in sorted(reply["choices"], key=lambda c: c["index"])], time.time() - start
        except urllib.error.HTTPError as error:
            return error.code, [error.read().decode(errors="replace")[:300]], time.time() - start

    def concurrent(self, prompts, max_tokens, poll=None, stagger=0.0):
        """Send every prompt as its own request at once; optionally call poll() every 2 s until all finish."""
        results = [None] * len(prompts)

        def one(i):
            results[i] = self.complete(prompts[i], max_tokens)

        start = time.time()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for thread in threads:
            thread.start()
            time.sleep(stagger)
        while poll is not None and any(t.is_alive() for t in threads):
            poll()
            time.sleep(2)
        for thread in threads:
            thread.join()
        return results, time.time() - start

    def stream(self, prompt, max_tokens, timeout=900):
        """One greedy streamed completion: (status, time sent, [arrival time of each text chunk], text)."""
        body = dict(model="m", prompt=prompt, max_tokens=max_tokens, temperature=0, ignore_eos=True, stream=True)
        call = urllib.request.Request(self.base + "/v1/completions", data=json.dumps(body).encode(),
                                      headers={"Content-Type": "application/json"})
        sent, times, text = time.time(), [], []
        try:
            with urllib.request.urlopen(call, timeout=timeout) as response:
                for line in response:
                    if line.startswith(b"data:") and not line.startswith(b"data: [DONE]"):
                        piece = "".join(c.get("text") or "" for c in json.loads(line[5:])["choices"])
                        if piece:
                            times.append(time.time())
                            text.append(piece)
            return 200, sent, times, "".join(text)
        except urllib.error.HTTPError as error:
            return error.code, sent, times, error.read().decode(errors="replace")[:300]

    def closed_loop(self, clients, seconds, max_tokens, poll):
        """`clients` users each send a new request as soon as their last one is answered, for `seconds`;
        so running + queued + paused never exceeds `clients`. poll() runs every 2 s until all are answered."""
        stop, results = time.time() + seconds, []

        def user(c):
            i = 0
            while time.time() < stop:
                results.append(self.complete(long_prompt(c * 1000 + i, 2), max_tokens))
                i += 1

        threads = [threading.Thread(target=user, args=(c,)) for c in range(clients)]
        for thread in threads:
            thread.start()
        while any(t.is_alive() for t in threads):
            poll()
            time.sleep(2)
        return results


class Report:
    def __init__(self, case, args):
        self.data = dict(case=case, tree=args.tree, checks=[], facts={})

    def check(self, name, ok, detail=None):
        self.data["checks"].append(dict(name=name, ok=bool(ok), detail=detail))
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f": {detail}"), flush=True)
        return bool(ok)

    def fact(self, **values):
        self.data["facts"].update(values)


def concurrency(stats):
    return (stats.get("scheduling") or {}).get("concurrency")


def expected_graph_sizes(rows, max_bs=None):
    """The contract's list: 1-32, every 4th above, plus the largest (rows, or --cuda-graph-max-bs when smaller)."""
    top = rows if max_bs is None else min(rows, max_bs)
    sizes = list(range(1, min(32, top) + 1)) + list(range(36, top + 1, 4))
    return sizes if top in sizes else sizes + [top]


def wide_rows(limits, off_limits):
    """The same configuration's `off` startup count of 8K-token requests (a shorter context: requests of that
    length), at least the default plan's count and at most 160: what wide admission gives when that start found
    the same free GPU memory."""
    context = min(8192, off_limits["context_tokens"])
    resource = off_limits["running_requests_at_context"][str(context)]
    return max(limits["default_running_requests"], min(160, resource))


def stats_graph_sizes(stats):
    return ((stats.get("execution") or {}).get("effective") or {}).get("cuda_graph", {}).get("batch_sizes") or []


def counters(stats):
    keys = ("completed", "successful", "rejected", "failed", "cancelled", "prompt_tokens_total",
            "completion_tokens_total")
    return {k: stats["requests"][k] for k in keys}


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def find_key(tree, key):
    """Every value stored under `key` anywhere in a JSON tree."""
    if isinstance(tree, dict):
        return [v for k, v in tree.items() if k == key] + [x for v in tree.values() for x in find_key(v, key)]
    if isinstance(tree, list):
        return [x for v in tree for x in find_key(v, key)]
    return []


def drop_key(tree, key):
    if isinstance(tree, dict):
        return {k: drop_key(v, key) for k, v in tree.items() if k != key}
    if isinstance(tree, list):
        return [drop_key(v, key) for v in tree]
    return tree


def load_case(args, case):
    path = Path(args.out) / f"{case}.json"
    assert path.exists(), f"run case {case} first"
    return json.loads(path.read_text())


def check_graphs(report, server, stats, rows, label, max_bs=None):
    """The CUDA graph sizes in the startup log and in /v1/stats against the contract's list for `rows`."""
    logged = server.graph_sizes()
    want = expected_graph_sizes(rows, max_bs)
    report.fact(graph_sizes_log=logged, graph_sizes_stats=stats_graph_sizes(stats))
    report.check(f"{label}: startup log CUDA graph sizes", bool(logged) and logged[0] == want,
                 dict(logged=logged[0] if logged else None, expected=want))
    report.check(f"{label}: /v1/stats CUDA graph sizes", stats_graph_sizes(stats) == want,
                 dict(stats=stats_graph_sizes(stats), expected=want))
    return want


def check_rows(report, server, stats, expected, label, max_bs=None):
    """Startup rows and the CUDA graph sizes against the contract's list."""
    limits = server.startup_limits()
    report.fact(limits=limits, shared_cache_gib=server.shared_cache_gib())
    report.check(f"{label}: startup max_running_requests", limits["max_running_requests"] == expected,
                 dict(max_running_requests=limits["max_running_requests"], expected=expected))
    return limits, check_graphs(report, server, stats, expected, label, max_bs)


def check_wide(report, server, stats, label, args, max_bs=None, off_case="off"):
    """Wide rows are the default plan's count in this startup. An off start of the same configuration reports that
    count only when it finds the same free GPU memory, so the rows may differ from its count by one; the graph
    sizes follow the server's own rows."""
    limits = server.startup_limits()
    off = load_case(args, off_case)["facts"]
    rows, count = limits["max_running_requests"], wide_rows(limits, off["limits"])
    report.fact(limits=limits, off_limits=off["limits"])
    report.check(f"{label}: startup max_running_requests within one of the off start's count", abs(rows - count) <= 1,
                 dict(max_running_requests=rows, off_count=count,
                      shared_cache_gib=dict(this=server.shared_cache_gib(), off=off.get("shared_cache_gib"))))
    sizes = check_graphs(report, server, stats, rows, label, max_bs)
    report.check(f"{label}: default <= wide rows <= 160",
                 limits["default_running_requests"] <= limits["max_running_requests"] <= 160,
                 {k: limits[k] for k in ("default_running_requests", "max_running_requests")})
    return limits, sizes


def check_measured(report, server, expected, label):
    lines = [m.group(0) for m in MEASURED.finditer(server.text())]
    report.fact(measured_lines=lines, ready_s=server.ready_s)
    report.check(f"{label}: {'measures' if expected else 'does not measure'} a bandwidth profile at startup",
                 bool(lines) == expected, lines or None)


def check_no_errors(report, results, stats, label):
    bad = [(i, r[0], r[1][0][:120]) for i, r in enumerate(results) if r[0] != 200]
    report.check(f"{label}: every request answered 200", not bad, bad[:5] or None)
    short = [i for i, r in enumerate(results) if r[0] == 200 and not all(t.strip() for t in r[1])]
    report.check(f"{label}: no empty output", not short, short[:5] or None)
    req = stats["requests"]
    report.check(f"{label}: no rejected/failed/cancelled",
                 req["rejected"] == req["failed"] == req["cancelled"] == 0,
                 {k: req[k] for k in ("rejected", "failed", "cancelled")})


def check_switched(report, stats, reason, label):
    cc = concurrency(stats) or {}
    expected = [{"from": "learn", "to": "aimd", "reason": reason}]
    report.check(f"{label}: switched reason", cc.get("switched") == expected,
                 dict(got=cc.get("switched"), expected=expected))
    report.check(f"{label}: AIMD runs after the switch", isinstance(cc.get("aimd"), dict), sorted(cc))


def check_prefill_ahead_report(report, ahead, label):
    problems = [k for k in ("asks", "prefetched", "prefetch_restored", "prefetch_lost", "parked")
                if not is_int((ahead or {}).get(k))]
    if ahead is None or "last_park_s" not in ahead or not (ahead["last_park_s"] is None or is_num(ahead["last_park_s"])):
        problems.append(f"last_park_s={None if ahead is None else ahead.get('last_park_s')!r}")
    report.check(f"{label}: prefill_ahead report fields and types", not problems, problems or None)


def check_strategy_parks(report, stats, label, trace, rows):
    """With a strategy, prompts queued past its target are prefilled and parked while their prefill fits; a target
    at the request rows leaves no row to park in, so then the counts are only recorded."""
    ahead = (concurrency(stats) or {}).get("prefill_ahead") or {}
    check_prefill_ahead_report(report, ahead, label)
    if any(t["queued"] > 0 and t["target"] and t["target"] < rows for t in trace):
        report.check(f"{label}: prompts queued past the target were parked", ahead.get("prefetched", 0) > 0, ahead)
    else:
        report.fact(**{f"{label}: target at the rows, parking not required": ahead})
    report.check(f"{label}: none lost, nothing parked at the end",
                 ahead.get("prefetch_lost") == 0 and ahead.get("parked") == 0, ahead)


def sampler(server, key, trace):
    """poll(): append running, queued, the strategy's report fields, expert_lent_slots, host tier use and the
    prefill-ahead and prefill-token counters to `trace`."""
    def poll():
        stats = server.get("/v1/stats")
        cache = server.get("/v1/cache/status").get("prefix_cache") or {}
        lent = (cache.get("runtime") or {}).get("expert_lent_slots")
        mine = poll.last = (concurrency(stats) or {}).get(key) or {}
        ahead = (concurrency(stats) or {}).get("prefill_ahead") or {}
        trace.append(dict(t=round(time.time(), 1), running=stats["requests"]["running"],
                          queued=stats["requests"]["queued"], lent=lent, host_used=cache.get("host_used_bytes"),
                          host_budget=cache.get("host_budget_bytes"), prefetched=ahead.get("prefetched"),
                          prefill_tokens=stats["requests"].get("prefill_tokens_total"),
                          **{k: mine.get(k) for k in ("target", "origin", "phase", "rounds", "paused", "k_b", "k_a",
                                                     "first_round", "banned")}))
    return poll


def marking(poll, seconds, marks, name):
    """Wrap a sampler: remember which history entries exist when the load starts and when it stops sending."""
    stop = time.time() + seconds

    def marked():
        poll()
        keys = {entry_key(e) for e in poll.last.get("history") or []}
        marks.setdefault(f"{name}_start", keys)
        if time.time() >= stop:
            marks.setdefault(f"{name}_drain", keys)
    return marked


def check_lending(report, trace, label):
    """Prompts queued behind the target (running at or above it): experts borrow free memory only after the
    target was lowered and requests left without replacement. Polls are 2 s apart and a loan can show a poll after
    the departure, so a loan within 3 polls of a lowered target or a request above it counts as behind a lowered
    target. An admission takes back only what its own claim lacks, so a loan never holds one back."""
    report.check(f"{label}: /v1/cache/status reports prefix_cache.runtime.expert_lent_slots",
                 bool(trace) and all(is_int(s["lent"]) for s in trace), trace[-1] if trace else None)
    if not all(is_int(s["lent"]) for s in trace):
        return
    lowered = [bool(s["target"]) and (s["running"] > s["target"] or (n > 0 and bool(trace[n - 1]["target"])
                                                                     and s["target"] < trace[n - 1]["target"]))
               for n, s in enumerate(trace)]
    loans, allowed, bad = [], [], []
    for n, (a, b) in enumerate(zip(trace, trace[1:])):
        if not (a["queued"] > 0 and b["queued"] > 0 and a["target"] and b["lent"] > a["lent"]):
            continue
        loans.append((a, b))
        if a["running"] < a["target"]:
            continue  # prompts not yet behind the target
        (allowed if any(lowered[max(0, n - 2):n + 2]) else bad).append((n, a, b))
    report.fact(**{f"{label}: lending while queued": loans[:8]})
    report.check(f"{label}: no lending while prompts queue behind an unchanged target", not bad,
                 dict(loans_behind_lowered_target=len(allowed), violations=[(a, b) for _, a, b in bad][:3]))
    # Held back: room under the target and prompts waiting for three polls, lent slots not falling, nobody admitted
    # (running not up, queue not down).
    held = [n for n in range(len(trace) - 2)
            if all(s["queued"] > 0 and s["target"] and s["running"] < s["target"] and s["lent"] > 0
                   for s in trace[n:n + 3])
            and trace[n + 2]["lent"] >= trace[n]["lent"] and trace[n + 2]["running"] <= trace[n]["running"]
            and trace[n + 2]["queued"] >= trace[n]["queued"]]
    report.check(f"{label}: no admission held back while lent slots stay", not held,
                 [trace[n:n + 3] for n in held[:2]] or None)


def neighbours(sizes, k):
    return max([s for s in sizes if s < k], default=None), min([s for s in sizes if s > k], default=None)


def halves(sizes, k):
    return {k // 2, (k + 1) // 2, max([s for s in sizes if s <= k / 2], default=1)}


def check_aimd_report(report, aimd, rows, label):
    problems = [f"{k}={aimd.get(k)!r}" for k in ("target", "origin", "rounds", "halvings", "paused")
                if not is_int(aimd.get(k))]
    if aimd.get("phase") not in ("probe", "climb"):
        problems.append(f"phase={aimd.get('phase')!r}")
    history = aimd.get("history")
    if not isinstance(history, list) or len(history) > 32:
        problems.append(f"history length {None if history is None else len(history)}")
    for key in ("target", "origin"):
        if is_int(aimd.get(key)) and not 1 <= aimd[key] <= rows:
            problems.append(f"{key} {aimd[key]} outside [1, {rows}]")
    report.check(f"{label}: aimd report fields and types", not problems, problems or None)


def entry_key(entry):
    return json.dumps(entry, sort_keys=True)


def check_aimd_history(report, history, sizes, rows, start, label, bounds):
    """Entry formats and the search rules: a try between two origin rounds, won = beat their mean; probe tries
    half the origin while halves win; climb tries the next graph size, moves on a win, turns round on a loss;
    never a size above both the origin and the requests there are. bounds[n] is the most requests there were
    when entry n's size was chosen, or None while a load drained or started (then only formats are checked)."""
    problems, prev = [], None
    blocked = lambda k, o, bound: k is None or k > rows or k > max(o, bound - 2)
    for n, (e, bound) in enumerate(zip(history, bounds)):
        if set(e) == EVENT_KEYS:
            if e["event"] not in ("halve", "short") or not e["next"] < e["target"]:
                problems.append(f"event {e}")
            elif e["event"] == "halve" and e["next"] not in halves(sizes, e["target"]):
                problems.append(f"halve not to half: {e}")
            prev = None
            continue
        if set(e) != TRY_KEYS or e["phase"] not in ("probe", "climb") or not isinstance(e["won"], bool):
            problems.append(f"entry {e}")
            prev = None
            continue
        o, k = e["origin"], e["tried"]
        if not 1 <= k <= rows:
            problems.append(f"tried outside [1, {rows}]: {e}")
        if e["phase"] == "probe" and k not in halves(sizes, o):
            problems.append(f"probe did not try half the origin: {e}")
        if e["phase"] == "climb" and k not in neighbours(sizes, o):
            problems.append(f"climb did not try the next graph size: {e}")
        mean = (e["before"] + e["after"]) / 2
        if abs(e["tokens_per_s"] - mean) > 0.15 and e["won"] != (e["tokens_per_s"] > mean):
            problems.append(f"won disagrees with tokens/s vs mean {mean:.2f}: {e}")
        if bound is not None and k > max(o, bound):
            problems.append(f"tried above both origin and the {bound} requests there are: {e}")
        if n == 0 and len(history) < 32 and o != start:
            problems.append(f"first try's origin is not the starting target {start}: {e}")
        if prev is not None:
            want = prev["tried"] if prev["won"] else prev["origin"]
            if o != want:
                problems.append(f"origin {o}, expected {want} after {prev}")
            if prev["phase"] == "climb" and e["phase"] == "probe":
                problems.append(f"probe after climb without an event: {e}")
            if prev["phase"] == "probe" and not prev["won"] and e["phase"] != "climb":
                problems.append(f"no climb after a lost half: {e}")
            if prev["phase"] == "climb" == e["phase"] and bound is not None:
                step = 1 if prev["tried"] > prev["origin"] else -1
                ahead = neighbours(sizes, o)[1 if step > 0 else 0]
                behind = neighbours(sizes, o)[0 if step > 0 else 1]
                if prev["won"] and not blocked(ahead, o, bound) and (k - o) * step <= 0:
                    problems.append(f"did not keep climbing after a win: {prev} -> {e}")
                if not prev["won"] and not blocked(behind, o, bound) and (k - o) * step >= 0:
                    problems.append(f"did not turn round after a loss: {prev} -> {e}")
        prev = e
    tries = [e for e in history if set(e) == TRY_KEYS]
    report.fact(**{f"{label} history": history})
    report.check(f"{label}: history entries and search rules", not problems,
                 dict(tries=len(tries), events=len(history) - len(tries), problems=problems[:5]))
    return tries


def run_reference(server, report):
    """The workload shared by main, off and aimd runs: serial prompts, one 12-prompt list, three bursts."""
    serial = [server.complete(p, 64)[1][0] for p in SERIAL]
    status, listed, _ = server.complete(BURST, 64)
    times = []
    for _ in range(3):
        results, seconds = server.concurrent(BURST, 64)
        times.append(round(seconds, 2))
        assert all(r[0] == 200 for r in results), results
    burst_texts = [r[1][0] for r in results]
    stats = server.get("/v1/stats")
    report.fact(serial=serial, listed=listed, burst_texts=burst_texts, burst_seconds=times, counters=counters(stats))
    report.check("reference workload: list request answered 200", status == 200, status)
    return stats


def case_cli(report, args):
    env = dict(os.environ, PYTHONPATH=str(Path(args.tree) / "python"), PYTHONDONTWRITEBYTECODE="1")

    def br(*argv):
        return subprocess.run(["python", "-c", CLI, *argv], env=env, capture_output=True, text=True, timeout=600,
                              cwd="/tmp")

    shown = br("serve", "--help")
    report.check("cli: serve --help lists --concurrency-control {off,aimd,learn} and --prefill-ahead {on,off}",
                 shown.returncode == 0 and "--concurrency-control {off,aimd,learn}" in shown.stdout
                 and "--prefill-ahead {on,off}" in shown.stdout, shown.returncode)
    report.check("cli: serve --help has no --learn-calibration", "--learn-calibration" not in shown.stdout)
    gone = br("serve", "--model-path", "/nonexistent.gguf", "--learn-calibration", "prewarm")
    report.check("cli: the parser rejects --learn-calibration",
                 gone.returncode == 2 and "unrecognized arguments: --learn-calibration" in gone.stderr,
                 dict(rc=gone.returncode, stderr=gone.stderr.strip().splitlines()[-1:]))
    bad = br("serve", "--model-path", "/nonexistent.gguf", "--concurrency-control", "fast")
    report.check("cli: the parser rejects an unknown --concurrency-control",
                 bad.returncode == 2 and "invalid choice" in bad.stderr,
                 dict(rc=bad.returncode, stderr=bad.stderr.strip().splitlines()[-1:]))


def strategy_load(report, args, name, label):
    """Serve 12 prompts with the registered strategy `name` selected (prefill ahead off, so it decides alone)."""
    serve_args = BASE + ["--concurrency-control", name, "--prefill-ahead", "off"]
    server = Server(args, f"strategy_{name}", serve_args, Path(args.out) / "cache" / f"strategy_{name}", {})
    try:
        limits, seen = server.startup_limits(), []

        def poll():
            seen.append(server.get("/v1/stats")["requests"]["running"])

        results, _ = server.concurrent([long_prompt(i, 2) for i in range(12)], 128, poll=poll)
        stats = server.get("/v1/stats")
        cc = concurrency(stats) or {}
        report.fact(**{name: dict(serve_args=serve_args, limits=limits, concurrency=cc, running=seen,
                                  started=server.started)})
        check_no_errors(report, results, stats, label)
        return limits, cc, seen
    finally:
        server.stop()


# br serve after registering a strategy only in the launching process: its spawned scheduler cannot see it.
RUNTIME = """import sys
import bigrabbit.concurrency
import bb_fixed_strategy
bigrabbit.concurrency.TARGETS["bbruntime"] = bb_fixed_strategy.Fixed
from bigrabbit.cli import main
sys.argv = ["br"] + sys.argv[1:]
main()
"""


def check_runtime_registration(report, args, package):
    log = Path(args.out) / "strategy_bbruntime.log"
    command = serve_command(args, RUNTIME, [*BASE, "--concurrency-control", "bbruntime"])
    env = dict(os.environ, PYTHONPATH=str(package), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    want = "ValueError: --concurrency-control 'bbruntime' is not registered in bigrabbit.concurrency.TARGETS"
    with open(log, "w") as out:
        proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT, cwd="/tmp",
                                start_new_session=True)
        deadline = time.time() + 900
        while proc.poll() is None and time.time() < deadline and want not in log.read_text(errors="replace"):
            time.sleep(5)
        time.sleep(10)
        exited = proc.poll()
        if exited is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    text = log.read_text(errors="replace")
    report.check("strategy: a name registered only at run time fails startup with the contract's ValueError",
                 want in text and "API server is ready to serve" not in text,
                 dict(exit=exited, line=next((l for l in text.splitlines() if "bbruntime" in l), None)))


def register_strategies(args):
    """Write the test strategies beside the scratch tree's package and register them in its TARGETS."""
    package = Path(args.tree) / "python"
    (package / "bb_fixed_strategy.py").write_text(FIXED)
    registry = package / "bigrabbit" / "concurrency" / "__init__.py"
    lines = registry.read_text().splitlines(keepends=True)
    if not any(ENTRIES in line for line in lines):
        n = next(i for i, line in enumerate(lines) if line.startswith("TARGETS") and "{" in line)
        lines[n] = lines[n].replace("{", "{" + ENTRIES, 1)
        lines.insert(n, "import bb_fixed_strategy as _bb\n")
        registry.write_text("".join(lines) + TAIL)
    return package


def case_strategy(report, args):
    """Register minimal strategies the contract's way (entries in the dict TARGETS in
    bigrabbit/concurrency/__init__.py, so --tree must be a scratch copy of the tree under test), select each with
    br serve and serve a load."""
    package = register_strategies(args)
    env = dict(os.environ, PYTHONPATH=str(package), PYTHONDONTWRITEBYTECODE="1")
    shown = subprocess.run(["python", "-c", CLI, "serve", "--help"], env=env, capture_output=True, text=True,
                           timeout=600, cwd="/tmp")
    choices = re.search(r"--concurrency-control \{([^}]*)\}", shown.stdout)
    offered = set(choices.group(1).split(",")) if choices else set()
    report.check("strategy: entries in the TARGETS dict literal are --concurrency-control choices",
                 {"bbfixed", "bbquit", "bbraise", "bbnone", "bbneg", "bbstep", "bbconfig", "bbslots", "bbfailprop"}
                 <= offered,
                 choices.group(0) if choices else shown.stderr[-300:])
    report.check("strategy: an entry assigned at the end of the module is a --concurrency-control choice",
                 "bbtail" in offered, choices.group(0) if choices else shown.stderr[-300:])
    limits, cc, seen = strategy_load(report, args, "bbfixed", "strategy bbfixed")
    report.check("strategy: without wide_admission the rows are the default plan's",
                 limits["max_running_requests"] == limits["default_running_requests"], limits)
    mine = cc.get("bbfixed") or {}
    report.check("strategy: it runs and reports under its name, no switched", bool(mine) and "switched" not in cc, cc)
    report.check("strategy: decide and on_step were called (its report counts them)",
                 mine.get("decisions", 0) >= 1 and mine.get("steps", 0) >= 1, mine)
    report.check("strategy: its Decision(admit_new) holds running at 4 or below", all(r <= 4 for r in seen),
                 max(seen, default=None))
    _, cc, _ = strategy_load(report, args, "bbquit", "strategy bbquit")
    report.check("strategy: a failure set in decide hands the run to AIMD; its last report stays",
                 cc.get("switched") == [{"from": "bbquit", "to": "aimd", "reason": "bbquit gives up"}]
                 and isinstance(cc.get("aimd"), dict) and (cc.get("bbquit") or {}).get("decisions", 0) >= 20, cc)
    # "A strategy method that raises counts as its failure, with reason "<exception type>: <message>"".
    for name, method in (("bbraise", "decide"), ("bbstep", "on_step"), ("bbconfig", "from_config"),
                         ("bbslots", "decide of a strategy without instance attributes"),
                         ("bbfailprop", "reading the failure attribute")):
        _, cc, _ = strategy_load(report, args, name, f"strategy {name}")
        report.check(f"strategy: an exception in {method} hands the run to AIMD, the server keeps serving",
                     cc.get("switched") == [{"from": name, "to": "aimd", "reason": f"RuntimeError: {name} failed"}]
                     and isinstance(cc.get("aimd"), dict), cc)
    # A decide that returns something other than a Decision, or a Decision with a negative count, is a failure.
    for name, what, reason in (("bbnone", "returns None", "TypeError: decide returned"),
                               ("bbneg", "returns Decision(admit_new=-1)",
                                "ValueError: decide returned admit_new=-1")):
        _, cc, _ = strategy_load(report, args, name, f"strategy {name}")
        switched = cc.get("switched") or [{}]
        report.check(f"strategy: a decide that {what} hands the run to AIMD, the server keeps serving",
                     len(switched) == 1 and switched[0].get("from") == name and switched[0].get("to") == "aimd"
                     and bool(switched[0].get("reason")) and str(switched[0].get("reason")).startswith(reason)
                     and isinstance(cc.get("aimd"), dict), cc)
    if "bbtail" in offered:
        _, cc, _ = strategy_load(report, args, "bbtail", "strategy bbtail")
        report.check("strategy: the entry assigned at the end of the module runs and reports",
                     (cc.get("bbtail") or {}).get("decisions", 0) >= 1 and "switched" not in cc, cc)
    check_runtime_registration(report, args, package)


# Sessions of distinct lengths, so /v1/requests tells their records apart by prompt_tokens; short enough that all
# sixteen third turns fit one prefill wave (8192 tokens) even with no reuse, so every prefix match sees one state.
EVICT_SESSIONS = [long_prompt(600 + i, 4 + i) for i in range(8)]
# Rounds 2-4 each extend the previous prompt; the older rounds' prompt-end states are level 3 data.
ROUNDS = [" Continue with the losses:", " Name the depots involved:", " Give the dates:"]
TURN3 = " Then list the three most delayed shipments:"


def third_turn_reuse(records):
    """Cached input tokens of the sixteen third turns (8 output tokens each) as [(from the prompt end, from the latest
    end)] in session order: prompts grow by session, and the latest-end turn is 8 tokens longer than its pair."""
    turns = sorted((r for r in records if r["completion_tokens"] == 8), key=lambda r: r["prompt_tokens"])
    cached = next(k for k in turns[0] if "cached" in k) if turns else None
    assert len(turns) == 2 * len(EVICT_SESSIONS) and cached, f"third-turn records: {records[:2]}"
    return [(a[cached], b[cached]) for a, b in zip(turns[::2], turns[1::2])]


def evict_run(report, args, label, host_gib, event):
    """Eight four-round sessions under the bbgate strategy fill the host tier with resume points (each last round's
    prompt end and its latest end) and older rounds' prompt-end states (level 3). Then `event`: "park" sends one
    prompt with the gate shut, so it can only be parked; "pause" starts two long requests and has the strategy pause
    the newer one. Then every session's next round goes in twice at once, once from the last round's prompt and
    once from its whole output, so each prefix match sees the host as the event left it. Returns the host state
    before and after the event and what each session reused from each resume point."""
    gate, pause, hold = (Path(args.out) / f"{name}_{label}" for name in ("gate", "pause", "hold"))
    gate.touch()
    pause.unlink(missing_ok=True)
    hold.unlink(missing_ok=True)
    serve_args = BASE + ["--concurrency-control", "bbgate", "--prefix-cache-host-gib", f"{host_gib:.3f}"]
    server = Server(args, f"evict_{label}", serve_args, Path(args.out) / "cache" / f"evict_{label}",
                    dict(BB_GATE=str(gate), BB_PAUSE=str(pause), BB_HOLD=str(hold)))
    host = lambda: server.get("/v1/cache/status")["prefix_cache"]
    try:
        prompts = list(EVICT_SESSIONS)
        for prompt in prompts:
            server.complete(prompt, 8)
        for extra in ROUNDS:
            prompts = [prompt + extra for prompt in prompts]
            outputs = [server.complete(prompt, 8)[1][0] for prompt in prompts]
        before, threads = host(), []
        if event == "park":
            gate.unlink()
            threads.append(threading.Thread(target=server.stream, args=("Prompt B: name three birds.", 2000)))
        else:
            for i in range(2):
                threads.append(threading.Thread(target=server.stream, args=(long_prompt(900 + i, 2), 2000)))
        for thread in threads:
            thread.start()
            time.sleep(2)
        deadline = time.time() + 30
        while time.time() < deadline:
            ahead = (concurrency(server.get("/v1/stats")) or {}).get("prefill_ahead") or {}
            # A park counts once what it holds on the host shows.
            if event == "park" and ahead.get("prefetched", 0) >= 1 and host()["runtime"]["host_paused_bytes"] > 0:
                break
            if event == "pause":
                pause.touch()
                if host()["runtime"]["paused"] >= 1:
                    break
            time.sleep(1)
        after = host()
        event_ahead = (concurrency(server.get("/v1/stats")) or {}).get("prefill_ahead") or {}
        # The turns queue behind a hold, in session order, and go in together: a match is made when its turn is
        # admitted, and turns admitted later would see what the earlier turns' own writes evicted.
        hold.touch()
        gate.touch()
        seen = server.get("/v1/requests?since=0&limit=512")["next_cursor"]
        turns = [p + extra + TURN3 for p, out in zip(prompts, outputs) for extra in ("", out)]
        results = []
        wave = threading.Thread(target=lambda: results.extend(server.concurrent(turns, 8, stagger=0.05)[0]))
        wave.start()
        time.sleep(2)
        deadline = time.time() + 30
        while time.time() < deadline and server.get("/v1/stats")["requests"]["queued"] < len(turns):
            time.sleep(0.5)
        mark = len(server.text())
        hold.unlink()
        wave.join()
        passes = [int(n) for n in re.findall(r"Prefill batch, #new-seq: (\d+)", server.text()[mark:])]
        records = server.get(f"/v1/requests?since={seen}&limit=512")["entries"]
        reuse = third_turn_reuse(records)
        stats = server.get("/v1/stats")
        report.fact(**{f"evict {label}": dict(serve_args=serve_args, before=before, after=after, reuse=reuse,
                                              prefill_passes=passes, event_prefill_ahead=event_ahead,
                                              prefill_ahead=(concurrency(stats) or {}).get("prefill_ahead"))})
        check_no_errors(report, results, stats, f"evict {label} third turns")
        for thread in threads:
            thread.join()
        # Turns go in in session order; those of the first pass matched before any turn wrote to the host. A
        # prompt the event left queued (B, when it was not parked) may take a pass of its own before them.
        starts = [i for i in range(len(passes)) if sum(passes[i:]) >= len(turns)]
        first = passes[starts[-1]] // 2 if starts else 0
        return before, after, reuse, event_ahead, first
    finally:
        server.stop()


def case_evict(report, args):
    """One host state, three runs. A roomy control parks a prompt and measures every session's reuse from both resume
    points and what the park holds on the host. With the host at the sessions' bytes plus two and a half times that
    (a park's room counts a prefill checkpoint's state besides its live state), the park happens and may evict only
    data that is no session's resume point, so every session keeps both reuses; with half of what it holds, a
    strategy's pause has to evict, and evicts resume points least recently used first."""
    register_strategies(args)
    # The roomy control evicts nothing, so its reuse is the reference however its turns were admitted.
    before, after, full, ahead, _ = evict_run(report, args, "control", 16, "park")
    park_bytes = after["runtime"]["host_paused_bytes"]
    report.fact(sessions_bytes=before["host_used_bytes"], park_bytes=park_bytes, control_prefill_ahead=ahead)
    assert ahead.get("prefetched", 0) >= 1 and park_bytes > 0, "the roomy control parked nothing"
    gib = lambda share: (before["host_used_bytes"] + share * park_bytes) / 2 ** 30
    before, after, reuse, ahead, first = evict_run(report, args, "park", gib(2.5), "park")
    paused_bytes = [before["runtime"]["host_paused_bytes"], after["runtime"]["host_paused_bytes"]]
    parked = ahead.get("prefetched", 0) >= 1 and ahead.get("parked", 0) >= 1 and paused_bytes[1] > paused_bytes[0]
    report.check("evict: precondition, with room for it the prompt was parked (prefetched and parked rose, "
                 "host_paused_bytes grew)", parked,
                 dict(prefill_ahead=ahead, free_before=before["host_budget_bytes"] - before["host_used_bytes"],
                      park_bytes=park_bytes, host_paused_bytes=paused_bytes,
                      evicted=[before["checkpoint_evicted"], after["checkpoint_evicted"]],
                      host_checkpoints=[before["host_checkpoint_count"], after["host_checkpoint_count"]]))
    # A session measured as keeping its reuse kept it; one measured as losing it lost it to the event only if its
    # turns were in the first pass (`first` sessions), as later turns may have lost it to earlier turns' writes.
    lost = [ra < 0.9 * fa or rb < 0.9 * fb for (ra, rb), (fa, fb) in zip(reuse, full)]
    if parked and (not any(lost) or any(lost[:first])):
        report.check("evict: the park evicts neither resume point of any session (prompt end, latest end)",
                     not any(lost), dict(full=full, after_park=reuse, first_pass_sessions=first))
    else:
        report.fact(evict_park_not_covered=dict(parked=parked, full=full, after_park=reuse, first_pass_sessions=first))
    before, after, reuse, _, first = evict_run(report, args, "pause", gib(0.5), "pause")
    report.check("evict: precondition, the strategy's pause happened", after["runtime"]["paused"] >= 1,
                 after["runtime"]["paused"])
    lost = [rb < fb / 2 for (_, rb), (_, fb) in zip(reuse, full)]
    violated = any(lost[b] and not lost[a] for b in range(first) for a in range(b))
    if violated or (any(lost) and lost == sorted(lost, reverse=True) and not any(lost[first:])):
        report.check("evict: sessions a pause evicted are the least recently used", not violated,
                     dict(full=full, after_pause=reuse, first_pass_sessions=first))
    else:
        report.fact(evict_pause_not_covered=dict(full=full, after_pause=reuse, first_pass_sessions=first))


# A long shared prefix (about 5.8k tokens), other text of about the same length, and a few hundred tokens of question.
SHARED = "System: " + PASSAGE * 175
OTHER = "Memo: " + ("The board read the annual maintenance log page by page, marking every late repair, every "
                    "replaced pump and every crane that stood idle through the winter. ") * 199
QUESTION = " Question: " + " ".join(f"Which shipment {i} was the latest, and why?" for i in range(30))


def lease_sample(server, t0):
    """The counters the lease case reads; host bytes are split into paged KV components and the rest (states)."""
    cache = server.get("/v1/cache/status")["prefix_cache"]
    ahead = (concurrency(server.get("/v1/stats")) or {}).get("prefill_ahead") or {}
    split = lambda key, paged: sum(c[key] for c in cache["components"] if (c["storage_kind"] == "paged") == paged)
    runtime = cache["runtime"]
    return dict(t=round(time.time() - t0, 1), **{k: ahead.get(k, 0) for k in ("asks", "prefetched", "parked",
                                                                              "prefetch_restored", "prefetch_lost")},
                paused=runtime["paused"], recompute=runtime["recompute"], saving=runtime["saving_request_ids"],
                host_paused=runtime["host_paused_bytes"], cold=runtime.get("host_cold_bytes"),
                used=cache["host_used_bytes"], budget=cache["host_budget_bytes"],
                host_reused=cache["host_reused_tokens"], paged_used=split("host_used_bytes", True),
                paged_written=split("d2h_bytes", True), other_written=split("d2h_bytes", False))


def lease_run(report, args, label, host_gib, prompts):
    """SHARED runs to completion first, so its prefix is backed up to the host. Then, with the bbgate strategy's
    gate shut (nothing admitted, one park asked for, nothing restored), each prompt goes in alone (prompt i asks for
    64 + i tokens, which names its record) and the counters are sampled every second until it is paused on the host
    and 5 s more, or for 60 s. Then the gate opens, the parked prompts come back, and SHARED + another question
    shows the prefix's reuse."""
    gate, pause, hold = (Path(args.out) / f"{name}_{label}" for name in ("gate", "pause", "hold"))
    gate.touch()
    pause.unlink(missing_ok=True)
    hold.unlink(missing_ok=True)
    serve_args = BASE + ["--concurrency-control", "bbgate", "--prefix-cache-host-gib", f"{host_gib:.3f}"]
    server = Server(args, f"lease_{label}", serve_args, Path(args.out) / "cache" / f"lease_{label}",
                    dict(BB_GATE=str(gate), BB_PAUSE=str(pause), BB_HOLD=str(hold)))
    t0 = time.time()
    sample = lambda: lease_sample(server, t0)
    try:
        server.complete(SHARED + " Summarise it:", 8)
        backup, stable = sample(), 0
        while stable < 5:  # the backup lands after the request ends: wait for host use to settle
            time.sleep(2)
            now = sample()
            stable, backup = (stable + 1, now) if now["used"] == backup["used"] else (0, now)
        gate.unlink()
        parks, threads, streams = [], [], [None] * len(prompts)
        for i, prompt in enumerate(prompts):
            def one(i=i, prompt=prompt):
                streams[i] = server.stream(prompt, 64 + i)
            series, on_host = [sample()], None
            threads.append(threading.Thread(target=one))
            threads[-1].start()
            while series[-1]["t"] < series[0]["t"] + 60 and (on_host is None or series[-1]["t"] < on_host + 5):
                time.sleep(1)
                series.append(sample())
                # `paused` counts pauses made so far.
                if on_host is None and series[-1]["paused"] > series[0]["paused"] and not series[-1]["saving"]:
                    on_host = series[-1]["t"]
            parks.append(dict(series=series, on_host=on_host))
        gate.touch()
        server.complete(SHARED + " List the delays:", 8)
        for thread in threads:
            thread.join()
        run = dict(serve_args=serve_args, backup=backup, parks=parks, end=sample(),
                   records=server.get("/v1/requests?since=0&limit=512")["entries"],
                   first_token_s=[s and s[2] and round(s[2][0] - s[1], 1) for s in streams])
        report.fact(**{f"lease {label}": run})
        return run
    finally:
        server.stop()


def shared_reuse(run):
    record = [r for r in run["records"] if r["completion_tokens"] == 8][-1]
    return next(v for k, v in record.items() if "cached" in k)


def case_lease(report, args):
    """A park leases only what it writes past the pages its match already has on the host (user decision 12-11).
    A roomy control parks a prompt that extends SHARED (matched on the host) and one of about the same length that
    matches nothing. Sizes follow the contract: paged KV per token is what SHARED's backup took per matched token;
    states are what the unmatched park wrote of them. Then, with the host's free room after SHARED's backup
    halfway between the matched prompt's room and a full copy's, the prompt extending SHARED must be parked and
    come back by restore with SHARED's reuse intact, and the unmatched one must be refused."""
    register_strategies(args)
    control = lease_run(report, args, "control", 16, [SHARED + QUESTION, OTHER + QUESTION])
    matched, unmatched = control["parks"]
    if not report.check("lease: precondition, the roomy control parks both prompts on the host",
                        matched["on_host"] is not None and unmatched["on_host"] is not None,
                        [p["series"][-1] for p in control["parks"]]):
        return
    for name, park in (("extending SHARED", matched), ("matching nothing", unmatched)):
        counted = [s["t"] for s in park["series"] if s["prefetched"] > park["series"][0]["prefetched"]]
        report.check(f"lease: `prefetched` counts a park within 5 s of its prompt being paused on the host ({name})",
                     bool(counted) and counted[0] <= park["on_host"] + 5,
                     dict(on_host_s=park["on_host"], counted_s=counted[:1],
                          series=[(s["t"], s["prefetched"], s["parked"], s["paused"]) for s in park["series"]]))
    first, last = matched["series"][0], matched["series"][-1]
    matched_tokens = last["host_reused"] - first["host_reused"]
    per_token = control["backup"]["paged_used"] / matched_tokens
    tokens = next(r["prompt_tokens"] for r in control["records"] if r["completion_tokens"] == 64)
    states = unmatched["series"][-1]["other_written"] - unmatched["series"][0]["other_written"]
    lacking = (tokens - matched_tokens) * per_token
    room, full = lacking + states, tokens * per_token + states
    sizes = dict(prompt_tokens=tokens, matched_tokens=matched_tokens, paged_bytes_per_token=per_token,
                 states_bytes=states, room=room, full=full, backup_used=control["backup"]["used"])
    report.fact(lease_sizes=sizes)
    written = last["paged_written"] - first["paged_written"]
    report.check("lease: a park writes only the paged KV its match lacks on the host, not the matched pages again",
                 written <= lacking + 0.1 * matched_tokens * per_token,
                 dict(paged_written=written, lacking=lacking, matched=matched_tokens * per_token,
                      cold_after=last["cold"], host_paused_after=last["host_paused"], used_after=last["used"]))
    host = (control["backup"]["used"] + (room + full) / 2) / 2 ** 30
    # The unmatched run also sends a short prompt after the long one: parks are tried in arrival order, so while
    # the long one is refused the short one is not tried either.
    runs = (("matched", [SHARED + QUESTION]), ("unmatched", [OTHER + QUESTION, "Prompt C: name three rivers."]))
    for label, prompts in runs:
        run = lease_run(report, args, label, host, prompts)
        park, free = run["parks"][0], run["backup"]["budget"] - run["backup"]["used"]
        if not report.check(f"lease {label}: precondition, the host's free room after SHARED's backup lies between "
                            "the matched prompt's room and a full copy's", room < free < full,
                            dict(free=free, room=room, full=full, host_gib=round(host, 3))):
            continue
        series, end, first_token = park["series"], run["end"], run["first_token_s"][0]
        rose = lambda key: series[-1][key] > series[0][key]
        if label == "matched":
            report.check("lease: with room for what parking writes past its match but not for a full copy, a prompt "
                         "whose prefix is on the host is prefilled ahead (first token while admission is closed)",
                         first_token is not None and first_token < 10, dict(first_token_s=first_token))
            report.check("lease: that park counts in `prefetched`", rose("prefetched"), series[-1])
            report.check("lease: that parked prompt is paused on the host and comes back by restore, not recompute",
                         park["on_host"] is not None and end["prefetch_restored"] >= 1
                         and end["prefetch_lost"] == 0 and end["recompute"] == 0, dict(last=series[-1], end=end))
            report.check("lease: the shared prefix keeps its reuse", shared_reuse(run) >= 0.9 * shared_reuse(control),
                         dict(reuse=shared_reuse(run), control=shared_reuse(control)))
        else:
            short = run["parks"][1]
            report.check("lease: a short prompt queued behind the refused one is not parked either (arrival order)",
                         short["on_host"] is None
                         and short["series"][-1]["prefetched"] == short["series"][0]["prefetched"],
                         dict(first_token_s=run["first_token_s"][1], last=short["series"][-1]))
            report.check("lease: with the same room, a prompt of about the same length that matches nothing is "
                         "tried and refused (`asks` rises; no pause, no `prefetched`, first token only after "
                         "admission opens)", rose("asks") and park["on_host"] is None and not rose("prefetched")
                         and first_token is not None and first_token > 50,
                         dict(first_token_s=first_token, first=series[0], last=series[-1]))


IMAGE = ["--cache-type", "radix", "--prefix-cache-host-gib", "16", "--max-running-requests", "8"]


def image_pause_run(report, args, label, serve_args, pause_at):
    """Record each reply in the static image pause case. When `pause_at` requests are running,
    the bbgate strategy pauses the newest one."""
    sys.path.insert(0, str(Path(args.tree) / "tests" / "integration" / "static_images"))
    import client
    import runtime_cases
    gate, pause, hold = (Path(args.out) / f"{name}_image_{label}" for name in ("gate", "pause", "hold"))
    gate.touch()
    pause.unlink(missing_ok=True)
    hold.unlink(missing_ok=True)
    serve_args = serve_args + ["--mmproj", args.mmproj, "--concurrency-control", "bbgate"]
    server = Server(args, f"image_{label}", serve_args, Path(args.out) / "cache" / f"image_{label}",
                    dict(BB_GATE=str(gate), BB_PAUSE=str(pause), BB_HOLD=str(hold)))
    replies, done = {}, threading.Event()

    class Recording(client.Client):
        def post(self, api, body):
            response = super().post(api, body)
            match = re.search(r"Monitor (\d+)\.", json.dumps(body))
            if api == client.CHAT and match and response.status_code == 200:
                replies[int(match.group(1))] = response.json()["choices"][0]["message"]["content"]
            return response

    def trigger():
        while not done.is_set():
            if server.get("/v1/stats")["requests"]["running"] >= pause_at:
                pause.touch()
                return
            time.sleep(0.2)

    os.environ["BR_IMAGE_ORDER_THINKING"] = "off"
    printed, verdict = io.StringIO(), None
    try:
        if pause_at:
            threading.Thread(target=trigger, daemon=True).start()
        with contextlib.redirect_stdout(printed):
            runtime_cases.test_pause_restores_visual_request(Recording(server.base))
    except AssertionError as error:
        verdict = repr(error)[:600]
    finally:
        done.set()
        server.stop()
    run = dict(serve_args=serve_args, printed=printed.getvalue(), verdict=verdict, replies=replies)
    report.fact(**{f"image {label}": run})
    return run


def case_image_pause(report, args):
    """Pause one of eight image requests with a smaller runtime cache, then run again with the
    default cache and no pause. Check the reported colors and compare replies across runs."""
    if not args.mmproj:
        report.fact(image_not_covered="no vision projector given (--mmproj)")
        return
    register_strategies(args)
    paused = image_pause_run(report, args, "paused", BASE + IMAGE + ["--runtime-cache-gib", "10"], 6)
    plain = image_pause_run(report, args, "plain", BASE + IMAGE, 0)
    report.check("image: each reply reads its color after pause and resume", paused["verdict"] is None,
                 paused["verdict"] or paused["printed"])
    report.check("image: without a pause every reply reads its color (the case can then only miss the pause)",
                 plain["verdict"] is None or "No pause" in plain["verdict"], plain["verdict"] or plain["printed"])
    report.fact(image_identical_replies=sorted(i for i, text in paused["replies"].items()
                                               if plain["replies"].get(i) == text),
                image_replies=sorted(paused["replies"]))


def case_main(server, report, args):
    stats = server.get("/v1/stats")
    report.fact(limits=server.startup_limits(), graph_sizes_stats=stats_graph_sizes(stats))
    run_reference(server, report)


def case_off(server, report, args):
    main = load_case(args, "main")
    stats = server.get("/v1/stats")
    check_measured(report, server, False, "off")
    report.check("off: no scheduling.concurrency at ready", concurrency(stats) is None, concurrency(stats))
    check_rows(report, server, stats, main["facts"]["limits"]["max_running_requests"], "off rows = main default")
    stats = run_reference(server, report)
    facts = report.data["facts"]
    report.check("off: no scheduling.concurrency after load", concurrency(stats) is None, concurrency(stats))
    diff = [i for i, (a, b) in enumerate(zip(facts["serial"], main["facts"]["serial"])) if a != b]
    report.check("off: serial (batch 1) greedy outputs equal main", not diff, diff or None)
    # main padded a 12-request batch to its 16 graph; the contract exempts that, so these are facts.
    for key in ("listed", "burst_texts"):
        report.fact(**{f"{key}_diff_vs_main": [i for i, (a, b) in enumerate(zip(facts[key], main["facts"][key]))
                                               if a != b]})
    report.check("off: request counters equal main", facts["counters"] == main["facts"]["counters"],
                 dict(off=facts["counters"], main=main["facts"]["counters"]))


def case_off_max89(server, report, args):
    stats = server.get("/v1/stats")
    check_rows(report, server, stats, 89, "off --max-running-requests 89")
    report.check("off max89: no scheduling.concurrency", concurrency(stats) is None, concurrency(stats))
    results, _ = server.concurrent(BURST, 32)
    check_no_errors(report, results, server.get("/v1/stats"), "off max89 burst")


def case_aimd(server, report, args):
    """Default flags (aimd): ready state, a short burst as fast as off, one batch of exactly the starting target
    (nothing queued), users as many as the starting target, then users queued past the rows."""
    off = load_case(args, "off")
    stats = server.get("/v1/stats")
    check_measured(report, server, False, "aimd")
    limits, sizes = check_wide(report, server, stats, "aimd default", args)
    rows, start = limits["max_running_requests"], limits["default_running_requests"]
    cc = concurrency(stats) or {}
    aimd = cc.get("aimd") or {}
    report.fact(ready_concurrency=cc)
    report.check("aimd: aimd and prefill_ahead present, no learn or switched",
                 {"aimd", "prefill_ahead"} <= set(cc) and not ({"learn", "switched"} & set(cc)), sorted(cc))
    report.check("aimd: starts at default_running_requests, phase probe, no rounds",
                 aimd.get("target") == aimd.get("origin") == start and aimd.get("phase") == "probe"
                 and aimd.get("rounds") == 0 and aimd.get("history") == [],
                 dict({k: aimd.get(k) for k in ("target", "origin", "phase", "rounds", "history")}, start=start))
    check_aimd_report(report, aimd, rows, "aimd at ready")
    run_reference(server, report)
    mine = statistics.median(report.data["facts"]["burst_seconds"])
    base = statistics.median(off["facts"]["burst_seconds"])
    report.check("aimd: 12-request burst within 15% of off", mine <= 1.15 * base,
                 dict(aimd_median_s=mine, off_median_s=base, ratio=round(mine / base, 3)))

    # `start` requests at once decode together at exactly the target for args.aimd_batch_tokens steps.
    trace_0 = []
    results, _ = server.concurrent([long_prompt(i, 2) for i in range(start)], args.aimd_batch_tokens,
                                   poll=sampler(server, "aimd", trace_0))
    stats = server.get("/v1/stats")
    aimd = (concurrency(stats) or {}).get("aimd") or {}
    report.fact(batch=dict(requests=start, tokens=args.aimd_batch_tokens, trace=trace_0, aimd=aimd))
    check_no_errors(report, results, stats, f"aimd one batch of {start}")
    full = [s for s in trace_0 if s["running"] == start]
    before = trace_0[0]["rounds"] or 0 if trace_0 else 0
    report.check("aimd: rounds count with nothing queued (one batch of exactly the target)",
                 bool(full) and all(s["queued"] == 0 for s in full) and (aimd.get("rounds") or 0) > before,
                 dict(rounds_before=before, rounds_after=aimd.get("rounds"), polls_at_target=len(full),
                      queued_then=max([s["queued"] for s in full], default=None)))

    few, trace_a, marks = start, [], {}
    results = server.closed_loop(few, args.aimd_few_s, 256, marking(sampler(server, "aimd", trace_a),
                                                                    args.aimd_few_s, marks, "few"))
    stats = server.get("/v1/stats")
    aimd = (concurrency(stats) or {}).get("aimd") or {}
    report.fact(few=dict(clients=few, trace=trace_a, aimd=aimd))
    check_no_errors(report, results, stats, f"aimd {few} requests")
    check_aimd_report(report, aimd, rows, f"aimd after {few} requests")
    history = aimd.get("history") or []
    bounds = [few if entry_key(e) in marks.get("few_drain", ()) else None for e in history]
    check_aimd_history(report, history, sizes, rows, start, f"aimd {few} requests", bounds)
    report.check(f"aimd: target never above {few} requests unless at its origin",
                 all(s["target"] <= max(s["origin"] or 0, few) for s in trace_a),
                 max([s["target"] for s in trace_a], default=None))

    many, trace_b = rows + 16, []
    results = server.closed_loop(many, args.aimd_many_s, 256, marking(sampler(server, "aimd", trace_b),
                                                                      args.aimd_many_s, marks, "many"))
    stats = server.get("/v1/stats")
    aimd = (concurrency(stats) or {}).get("aimd") or {}
    report.fact(many=dict(clients=many, trace=trace_b, concurrency=concurrency(stats)))
    check_no_errors(report, results, stats, f"aimd {many} requests")
    check_aimd_report(report, aimd, rows, f"aimd after {many} requests")
    # Entries chosen under the first users keep that bound; the first entry new under the many users, and any that
    # finished while a load drained, may have been chosen with fewer requests there, so they get none.
    history, bounds, seen_new = aimd.get("history") or [], [], False
    for e in history:
        key = entry_key(e)
        if key in marks.get("few_drain", ()):
            bounds.append(few)
        elif key in marks.get("many_start", ()):
            bounds.append(None)
        elif not seen_new or key not in marks.get("many_drain", ()):
            seen_new = True
            bounds.append(None)
        else:
            bounds.append(many)
    check_aimd_history(report, history, sizes, rows, start, f"aimd {many} requests", bounds)
    report.check("aimd: target never above request rows",
                 all(s["target"] is not None and 1 <= s["target"] <= rows for s in trace_a + trace_b),
                 dict(max_target=max(s["target"] or 0 for s in trace_a + trace_b), rows=rows))
    report.check("aimd: halvings counts the halve events",
                 aimd.get("halvings", 0) >= sum(e.get("event") == "halve" for e in aimd.get("history") or []),
                 aimd.get("halvings"))
    check_lending(report, trace_b, f"aimd {many} requests")
    check_strategy_parks(report, stats, f"aimd {many} requests", trace_b, rows)


def capped_load(server, report, rows, label, key):
    seen = []

    def poll():
        stats = server.get("/v1/stats")
        target = ((concurrency(stats) or {}).get(key) or {}).get("target")
        seen.append((target, stats["requests"]["running"]))

    results, _ = server.concurrent([long_prompt(i, 1) for i in range(rows + 8)], 96, poll=poll)
    stats = server.get("/v1/stats")
    report.fact(capped_load=seen)
    check_no_errors(report, results, stats, f"{label} load above rows")
    report.check(f"{label}: target and running never above --max-running-requests",
                 all((t is None or t <= rows) and r <= rows for t, r in seen),
                 dict(max_target=max([t for t, _ in seen if t is not None], default=None),
                      max_running=max([r for _, r in seen], default=None), rows=rows))
    return stats


def case_aimd_max12(server, report, args):
    stats = server.get("/v1/stats")
    limits, _ = check_rows(report, server, stats, 12, "aimd --max-running-requests 12")
    aimd = (concurrency(stats) or {}).get("aimd") or {}
    report.check("aimd max12: starts at default_running_requests <= 12",
                 aimd.get("target") == limits["default_running_requests"] <= 12,
                 dict(target=aimd.get("target"), default=limits["default_running_requests"]))
    capped_load(server, report, 12, "aimd max12", "aimd")


def check_learn_report(report, learn, sizes, rows, label, expert_cache):
    problems = [f"missing {k}" for k in LEARN_KEYS if k not in learn]
    if learn.get("phase") not in ("start", "init", "follow"):
        problems.append(f"phase={learn.get('phase')!r}")
    deviations = learn.get("deviations")
    if not (isinstance(deviations, list) and len(deviations) <= 64):
        problems.append("deviations not a list of <= 64")
    for key in ("rounds", "paused", "reverts", "beyond_tolerance"):
        if not (is_int(learn.get(key)) and learn[key] >= 0):
            problems.append(f"{key}={learn.get(key)!r}")
    target = learn.get("target")
    if target is not None and not (target in sizes and target <= rows):
        problems.append(f"target {target} not a graph size within {rows} rows")
    for key in ("k_b", "k_a"):
        if learn.get(key) is not None and learn[key] not in sizes:
            problems.append(f"{key} {learn[key]} not a graph size")
    for key in ("samples", "base", "ms_per_token", "banned"):
        value = learn.get(key)
        if (value is not None or learn.get("phase") != "start") and not (
                isinstance(value, dict) and {int(k) for k in value} <= set(sizes)):
            problems.append(f"{key} keys not graph sizes: {value}")
    banned = learn.get("banned") if isinstance(learn.get("banned"), dict) else {}
    if not all(is_int(v) and 1 <= v <= 4 for v in banned.values()) or len(banned) > (learn.get("reverts") or 0):
        problems.append(f"banned {banned} with reverts {learn.get('reverts')}")
    prices = learn.get("prices")
    if expert_cache and prices is not None and not (
            isinstance(prices, dict) and is_num(prices.get("miss_ms")) and is_num(prices.get("read_ms"))
            and prices["miss_ms"] > 0 <= prices["read_ms"]):
        problems.append(f"prices={prices}")
    if not expert_cache and prices != {"miss_ms": 0, "read_ms": 0} and (prices, learn.get("phase")) != (None, "start"):
        problems.append(f"without an expert cache prices={prices}, not 0, 0")
    fit = (learn.get("alpha"), learn.get("beta"))
    if not expert_cache and fit != (1.0, 0.5) and (fit, learn.get("phase")) != ((None, None), "start"):
        problems.append(f"without an expert cache alpha, beta = {fit}, not 1.0, 0.5")
    if learn.get("alpha") is not None and not (is_num(learn["alpha"]) and 0.02 <= learn["alpha"] <= 1000):
        problems.append(f"alpha={learn['alpha']}")
    if learn.get("beta") is not None and not (is_num(learn["beta"]) and 0.05 <= learn["beta"] <= 0.999):
        problems.append(f"beta={learn['beta']}")
    if learn.get("noise") is not None and not is_num(learn["noise"]):
        problems.append(f"noise={learn['noise']}")
    bt = learn.get("beyond_tolerance")
    if is_int(bt) and (learn.get("reason") is None) != (bt == 0):
        problems.append(f"reason {learn.get('reason')!r} with beyond_tolerance {bt}")
    last = learn.get("last_round")
    if last is not None and not {"k", "measured_ms", "predicted_ms"} <= set(last):
        problems.append(f"last_round={last}")
    report.check(f"{label}: learn report fields", not problems, problems or None)


def learner_ready_checks(server, report, label, sizes, rows, expert_cache=True):
    stats = server.get("/v1/stats")
    cc = concurrency(stats) or {}
    learn = cc.get("learn") or {}
    report.fact(ready_concurrency=cc)
    report.check(f"{label}: learner runs (no switched, no aimd)", bool(learn) and not ({"switched", "aimd"} & set(cc)),
                 sorted(cc))
    check_learn_report(report, learn, sizes, rows, f"{label} at ready", expert_cache)
    report.check(f"{label}: before the first request phase start, k_b/k_a/first_round null",
                 learn.get("phase") == "start" and learn.get("k_b") is None and learn.get("k_a") is None
                 and learn.get("first_round") is None,
                 {k: learn.get(k) for k in ("phase", "k_b", "k_a", "first_round")})
    entries = server.get("/v1/requests?since=0&limit=100")["entries"]
    report.check(f"{label}: no synthetic requests in counters or /v1/requests",
                 counters(stats) == dict.fromkeys(counters(stats), 0) and not entries,
                 dict(counters=counters(stats), entries=len(entries)))


def check_miss_price(report, server, learn, args, backend, label):
    """The contract's pricing rule: miss_ms = expert bytes / the profile bandwidth of the lane that moves a miss
    (PCIe under offload; PCIe and the CPU at once under hybrid with the automatic cap). Expert bytes are the
    expert pools' slot bytes in /v1/cache/status, averaged over the layers each pool covers. The profile gives the
    PCIe bandwidth alone and overlapped with the CPU, so either reading within 5% passes."""
    pools = server.get("/v1/cache/status")["geometry"]["experts"]["format_parameters"]["pools"]
    size = sum(p["layers"] * p["slot_bytes"] for p in pools) / sum(p["layers"] for p in pools)
    kernels = next(iter(json.loads((Path(args.out) / "benchbw-learn.json").read_text())["dtype_kernels"].values()))
    lanes = [kernels[k] for k in ("pcie_gather_gbs", "pcie_gather_overlap_gbs")]
    if backend == "hybrid":
        lanes = [gbs + kernels["cpu_moe_overlap_gbs"] for gbs in lanes]
    want = [size / gbs / 1e6 for gbs in lanes]
    got = (learn.get("prices") or {}).get("miss_ms")
    report.check(f"{label}: miss_ms = pool expert bytes / the profile's {backend} bandwidth",
                 is_num(got) and any(abs(got - w) <= 0.05 * w + 0.0005 for w in want),
                 dict(miss_ms=got, expected_ms=[round(w, 4) for w in want], expert_bytes=round(size), pools=pools))


def learner_load(server, report, args, label, sizes, rows, clients, seconds, expert_cache=True,
                 backend="offload"):
    trace = []
    results = server.closed_loop(clients, seconds, 256, sampler(server, "learn", trace))
    stats = server.get("/v1/stats")
    cc = concurrency(stats) or {}
    learn = cc.get("learn") or {}
    report.fact(load=dict(clients=clients, seconds=seconds), trace=trace, final_learn=learn,
                final_requests=stats["requests"])
    check_no_errors(report, results, stats, f"{label} load")
    report.check(f"{label}: no switched and no aimd after load", not ({"switched", "aimd"} & set(cc)),
                 cc.get("switched"))
    check_learn_report(report, learn, sizes, rows, f"{label} after load", expert_cache)
    phases = [t["phase"] for t in trace]
    order = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
    report.check(f"{label}: phase goes start/init -> follow", bool(order) and order[-1] == "follow"
                 and order == sorted(order, key=["start", "init", "follow"].index) and len(set(order)) == len(order),
                 order)
    kb, ka = learn.get("k_b"), learn.get("k_a")
    if expert_cache:
        report.check(f"{label}: k_b a graph size within [2, rows]",
                     is_int(kb) and min(2, rows) <= kb <= rows and kb in sizes, dict(k_b=kb, rows=rows))
    else:
        want_kb = max(s for s in sizes if s <= rows)
        report.check(f"{label}: without an expert cache k_b is the rows (as a graph size)", kb == want_kb,
                     dict(k_b=kb, expected=want_kb))
    # With one usable graph size there is no size at most k_b / 2: k_a equals k_b.
    want_ka = max([s for s in sizes if s <= (kb or 0) / 2], default=kb)
    report.check(f"{label}: k_a = the largest graph size at most k_b / 2", is_int(kb) and ka == want_ka,
                 dict(k_b=kb, k_a=ka, expected=want_ka))
    init = [t["target"] for t in trace if t["phase"] == "init"]
    report.check(f"{label}: init rounds run at k_b then k_a", bool(init) and init[0] == kb and set(init) <= {kb, ka}
                 and init == sorted(init, key=[kb, ka].index), init[:3] + ["..."] + init[-3:])
    report.check(f"{label}: first_round set once following", is_int(learn.get("first_round")), learn.get("first_round"))
    if is_int(kb) and ka == kb:
        report.check(f"{label}: k_a = k_b skips the k_a round: first_round 1, nothing paused",
                     learn.get("first_round") == 1 and all(not t["paused"] for t in trace),
                     dict(first_round=learn.get("first_round"), max_paused=max(t["paused"] or 0 for t in trace)))
    banned = [t for t in trace if t["target"] is not None and t["target"] in {int(k) for k in t["banned"] or {}}]
    report.check(f"{label}: the target is never a banned size", not banned,
                 dict(polls_with_bans=sum(bool(t["banned"]) for t in trace), violations=banned[:3]))
    targets = [t["target"] for t in trace if t["target"] is not None]
    report.check(f"{label}: every target a captured graph size within the rows",
                 all(t in sizes and t <= rows for t in targets), sorted(set(targets)))
    measured = sorted(int(k) for k in learn.get("samples") or {})
    target = learn.get("target")
    report.check(f"{label}: target at most one graph size outside the measured range", bool(measured)
                 and target in sizes and set(measured) <= set(sizes)
                 and sizes.index(measured[0]) - 1 <= sizes.index(target) <= sizes.index(measured[-1]) + 1,
                 dict(target=target, measured=measured))
    report.check(f"{label}: alpha, beta and prices reported", all(learn.get(k) is not None for k in ("alpha", "beta",
                                                                                                    "prices")),
                 {k: learn.get(k) for k in ("alpha", "beta", "prices")})
    if expert_cache:
        check_lending(report, trace, label)
        check_miss_price(report, server, learn, args, backend, label)
    check_strategy_parks(report, stats, label, trace, rows)


def profile_files(cache):
    return sorted(p for p in cache.rglob("*.json") if "benchbw" in str(p.relative_to(cache)))


def case_learn(server, report, args):
    """No bandwidth profile anywhere: learn measures one before ready, saves it and runs the learner."""
    stats = server.get("/v1/stats")
    text = server.text()
    check_measured(report, server, True, "learn without a profile")
    first = MEASURED.search(text)
    report.check("learn: the profile is measured before the server is ready",
                 bool(first) and first.start() < text.find("API server is ready to serve"))
    saved = profile_files(server.cache)
    report.fact(profiles=[str(p) for p in saved])
    report.check("learn: the measured profile is saved with gpu_copy_gbs",
                 bool(saved) and all(find_key(json.loads(p.read_text()), "gpu_copy_gbs") for p in saved),
                 [str(p) for p in saved])
    if saved:
        shutil.copy(saved[0], Path(args.out) / "benchbw-learn.json")
    limits, sizes = check_wide(report, server, stats, "learn", args)
    rows = limits["max_running_requests"]
    learner_ready_checks(server, report, "learn", sizes, rows)
    learner_load(server, report, args, "learn", sizes, rows, rows + 16, args.learn_s)


def case_learn_restart32(server, report, args):
    """Restart on learn's cache directory with 32 rows and graphs capped at 24: the saved profile is reused and
    the learner targets only the captured sizes."""
    stats = server.get("/v1/stats")
    check_measured(report, server, False, "learn restart")
    _, sizes = check_rows(report, server, stats, 32, "learn --max-running-requests 32 --cuda-graph-max-bs 24", 24)
    learner_ready_checks(server, report, "learn restart32", sizes, 32)
    learner_load(server, report, args, "learn restart32", sizes, 32, 48, args.learn_short_s)


def case_learn_saved(server, report, args):
    """learn's own arguments, started from the profile learn measured and saved: whether measuring at startup
    changes the memory plan, on the same head."""
    stats = server.get("/v1/stats")
    check_measured(report, server, False, "learn with the profile learn saved")
    check_wide(report, server, stats, "learn saved", args)
    report.fact(learn_limits=load_case(args, "learn")["facts"]["limits"])


def case_learn_lrfu(server, report, args):
    """The learner on the default lrfu policy, from a read-only profile without gpu_copy_gbs: measured, not saved,
    served as usual."""
    stats = server.get("/v1/stats")
    path = server.env_extra["BIGRABBIT_BENCHBW_PATH"]
    report.check("learn lrfu: precondition, the profile lacks gpu_copy_gbs and is not writable",
                 not find_key(json.loads(Path(path).read_text()), "gpu_copy_gbs") and not os.access(path, os.W_OK),
                 path)
    check_measured(report, server, False, "learn lrfu with a read-only profile lacking gpu_copy_gbs")
    lines = re.findall(r"GPU copy bandwidth \S+ GB/s not saved to \S+: .*", server.text())
    report.check("learn lrfu: logs that the GPU copy bandwidth was not saved", bool(lines) and path in lines[0],
                 lines[:1] or None)
    limits, sizes = check_wide(report, server, stats, "learn lrfu", args)
    rows = limits["max_running_requests"]
    learner_ready_checks(server, report, "learn lrfu", sizes, rows)
    learner_load(server, report, args, "learn lrfu", sizes, rows, rows + 16, args.learn_short_s)


def case_learn_hybrid12(server, report, args):
    """The learner on the hybrid backend with the default lrfu policy, from a profile without gpu_copy_gbs."""
    stats = server.get("/v1/stats")
    report.fact(moe_backend=stats["execution"]["effective"]["moe_backend"])
    check_measured(report, server, False, "learn hybrid with a profile lacking gpu_copy_gbs")
    path = Path(server.env_extra["BIGRABBIT_BENCHBW_PATH"])
    report.check("learn hybrid: gpu_copy_gbs added to the profile",
                 bool(find_key(json.loads(path.read_text()), "gpu_copy_gbs")), str(path))
    _, sizes = check_rows(report, server, stats, 12, "learn hybrid --max-running-requests 12")
    learner_ready_checks(server, report, "learn hybrid12", sizes, 12)
    learner_load(server, report, args, "learn hybrid12", sizes, 12, 20, args.learn_short_s, backend="hybrid")


def case_learn_rows1(server, report, args):
    """One request row, so one graph size: k_a equals k_b and the k_a round is skipped."""
    stats = server.get("/v1/stats")
    _, sizes = check_rows(report, server, stats, 1, "learn --max-running-requests 1")
    learner_ready_checks(server, report, "learn rows1", sizes, 1)
    learner_load(server, report, args, "learn rows1", sizes, 1, 4, args.learn_rows1_s)


def case_learn_cpu16(server, report, args):
    """The learner with every expert on the CPU: no expert cache, so no profile, zero prices, k_b = rows."""
    stats = server.get("/v1/stats")
    report.fact(moe_backend=stats["execution"]["effective"]["moe_backend"])
    check_measured(report, server, False, "learn cpu")
    _, sizes = check_rows(report, server, stats, 16, "learn cpu --max-running-requests 16")
    learner_ready_checks(server, report, "learn cpu16", sizes, 16, expert_cache=False)
    learner_load(server, report, args, "learn cpu16", sizes, 16, 24, args.learn_cpu_s, expert_cache=False)


def case_learn_sd12(server, report, args):
    """Speculative decoding on hybrid with lrfu: the speculative reason comes first."""
    stats = server.get("/v1/stats")
    report.fact(speculative=stats.get("speculative", {}).get("enabled"), graph_sizes_log=server.graph_sizes(),
                limits=server.startup_limits())
    report.check("learn sd: speculative decoding is on", stats.get("speculative", {}).get("enabled") is True,
                 stats.get("speculative", {}).get("enabled"))
    report.check("learn sd: startup max_running_requests 12", server.startup_limits()["max_running_requests"] == 12)
    check_switched(report, stats, REASON_SD, "learn sd hybrid lrfu")
    results, _ = server.concurrent(BURST, 48)
    check_no_errors(report, results, server.get("/v1/stats"), "learn sd")


def ahead_load(server, report, args, label, requests, max_tokens):
    trace = []

    def poll():
        stats = server.get("/v1/stats")
        trace.append(dict(running=stats["requests"]["running"], queued=stats["requests"]["queued"],
                          ahead=(concurrency(stats) or {}).get("prefill_ahead")))

    check_measured(report, server, False, label)
    prompts = [long_prompt(i, args.repeats) for i in range(requests)]
    results, seconds = server.concurrent(prompts, max_tokens, poll=poll, stagger=0.05)
    stats = server.get("/v1/stats")
    cache = server.get("/v1/cache/status")
    evicted = find_key(cache, "checkpoint_evicted")
    report.fact(seconds=round(seconds, 1), trace=trace, texts=[r[1][0] for r in results],
                checkpoint_evicted=evicted, concurrency=concurrency(stats), counters=counters(stats))
    check_no_errors(report, results, stats, label)
    return stats, evicted


def case_ahead_off(server, report, args):
    ahead_load(server, report, args, "prefill ahead off, short outputs", args.requests, 128)


def case_ahead_long_off(server, report, args):
    ahead_load(server, report, args, "prefill ahead off, long outputs", args.long_requests, args.long_tokens)


def check_ahead_on(report, server, args, control_case, label, requests, max_tokens, must_park):
    """With off, prefill ahead parks only into the growth reservation regular admission holds for running
    requests. Long outputs reserve much growth, so parking must happen there; short outputs reserve little,
    so the contract allows nothing parked and the park counts are only recorded."""
    control = load_case(args, control_case)
    stats, evicted = ahead_load(server, report, args, label, requests, max_tokens)
    cc = concurrency(stats) or {}
    report.check(f"{label}: only prefill_ahead reported with off", sorted(cc) == ["prefill_ahead"], sorted(cc))
    ahead = cc.get("prefill_ahead") or {}
    check_prefill_ahead_report(report, ahead, label)
    trace = report.data["facts"]["trace"]
    rows = server.startup_limits()["max_running_requests"]
    held = [t for t in trace if t["queued"] > 0 and t["running"] < rows]
    report.fact(rows=rows, queued_with_free_rows=len(held))
    if must_park:
        report.check(f"{label}: precondition, requests queued while the request table has free rows", held,
                     dict(rows=rows, samples=len(held), max_running=max(t["running"] for t in trace)))
        report.check(f"{label}: prompts were parked", ahead.get("prefetched", 0) > 0, ahead)
        report.check(f"{label}: parked prompts restored", ahead.get("prefetch_restored", 0) > 0, ahead)
    else:
        report.fact(parked_counts_not_required=ahead)
    report.check(f"{label}: none lost", ahead.get("prefetch_lost") == 0, ahead)
    report.check(f"{label}: nothing parked at the end", ahead.get("parked") == 0, ahead)
    # checkpoint_evicted also counts evictions by strategy pauses, so it is recorded, not compared.
    report.fact(checkpoint_evicted_on_off=dict(on=evicted, off=control["facts"]["checkpoint_evicted"]))
    texts, ref = report.data["facts"]["texts"], control["facts"]["texts"]
    diverged = {}
    for i, (a, b) in enumerate(zip(texts, ref)):
        if a != b:
            diverged[i] = next(j for j in range(min(len(a), len(b)) + 1) if a[j:j + 1] != b[j:j + 1])
    # The contract promises equal outputs only for off + prefill ahead off vs main, so this is kept as a fact.
    report.fact(diverged_char_index=diverged)


def case_ahead_on(server, report, args):
    check_ahead_on(report, server, args, "ahead_off", "prefill ahead on, short outputs", args.requests, 128, False)


def case_ahead_long_on(server, report, args):
    check_ahead_on(report, server, args, "ahead_long_off", "prefill ahead on, long outputs", args.long_requests,
                   args.long_tokens, True)


def case_off_ctx4k(server, report, args):
    """The `off` reference for aimd_ctx4k: the same configuration with a context below 8K."""
    stats = server.get("/v1/stats")
    limits = server.startup_limits()
    report.fact(limits=limits)
    report.check("off ctx4k: precondition, context below 8K", limits["context_tokens"] < 8192, limits)
    report.check("off ctx4k: running_requests_at_context is the context's single entry",
                 list(limits["running_requests_at_context"]) == [str(limits["context_tokens"])],
                 limits["running_requests_at_context"])
    report.check("off ctx4k: no scheduling.concurrency", concurrency(stats) is None, concurrency(stats))


def case_aimd_ctx4k(server, report, args):
    """Wide admission with a context below 8K: the rows follow off's shortest reported context."""
    stats = server.get("/v1/stats")
    off = load_case(args, "off_ctx4k")["facts"]["limits"]
    if str(off["context_tokens"]) in off["running_requests_at_context"]:
        check_wide(report, server, stats, "aimd ctx4k", args, off_case="off_ctx4k")
    else:
        limits = server.startup_limits()
        report.fact(limits=limits, off_limits=off)
        report.check("aimd ctx4k: off reports a count for the context, so wide rows can follow it", False,
                     dict(off_running_requests_at_context=off["running_requests_at_context"],
                          max_running_requests=limits["max_running_requests"],
                          default_running_requests=limits["default_running_requests"]))
    results, _ = server.concurrent(BURST, 32)
    check_no_errors(report, results, server.get("/v1/stats"), "aimd ctx4k burst")


def case_aimd_paused(server, report, args):
    """Long outputs fill AIMD's starting target in a small cache while short prompts keep arriving. Requests that
    pause (AIMD's first try is half the target) must come back before any new prompt starts decoding."""
    start = server.startup_limits()["default_running_requests"]
    open_sessions(server)
    longs, shorts, trace, done = [None] * start, [], [], threading.Event()

    def long_user(i):
        longs[i] = server.stream(long_prompt(i, 2), args.paused_long_tokens)

    def short_user(c):
        i = 0
        while not done.is_set():
            shorts.append(server.stream(f"Short {c}-{i}: name one colour.", 16))
            i += 1

    users = [threading.Thread(target=long_user, args=(i,)) for i in range(start)]
    for thread in users:
        thread.start()
    time.sleep(20)
    others = [threading.Thread(target=short_user, args=(c,)) for c in range(16)]
    for thread in others:
        thread.start()
    poll = sampler(server, "aimd", trace)
    while any(t.is_alive() for t in users):
        poll()
        time.sleep(2)
    done.set()
    for thread in others:
        thread.join()
    stats, cache = server.get("/v1/stats"), server.get("/v1/cache/status")
    # A pause: a gap of over 8 s in one long stream while the other long streams sent at least 30 chunks.
    pauses = []
    for n, (_, _, times, _) in enumerate(longs):
        for a, b in zip(times, times[1:]):
            if b - a > 8 and sum(a < t < b for m, other in enumerate(longs) if m != n for t in other[2]) >= 30:
                pauses.append(dict(request=n, start=round(a, 1), seconds=round(b - a, 1)))
    # A short prompt decodes from its second chunk (prefill ahead may send the first one early).
    begun = [dict(sent=round(x[1], 1), decode=round(x[2][1], 1)) for x in shorts if len(x[2]) > 1]
    early = [dict(pause=pz, short=sh) for pz in pauses for sh in begun
             if pz["start"] < sh["decode"] < pz["start"] + pz["seconds"]]
    report.fact(pauses=pauses, shorts=len(shorts), aimd=(concurrency(stats) or {}).get("aimd"), trace=trace,
                runtime_paused={k: (cache.get("prefix_cache") or {}).get("runtime", {}).get(k)
                                for k in ("paused", "paused_ms")})
    report.check("aimd paused: precondition, long requests paused while others decoded", bool(pauses),
                 dict(pauses=len(pauses), aimd_paused=((concurrency(stats) or {}).get("aimd") or {}).get("paused")))
    report.check("aimd paused: no new prompt starts decoding while a paused request waits", not early,
                 dict(violations=len(early), first=early[:3]))
    bad = [n for n, x in enumerate(longs) if x[0] != 200 or not x[3].strip()]
    report.check("aimd paused: every long request, paused or not, completed", not bad, bad or None)
    report.check("aimd paused: short prompts answered", shorts and all(x[0] == 200 for x in shorts),
                 dict(shorts=len(shorts), bad=[x[0] for x in shorts if x[0] != 200][:5]))
    check_no_errors(report, [(x[0], [x[3]]) for x in longs + shorts], stats, "aimd paused")
    # Paused copies that do not fit evict host prefixes least recent first, resume points included: the sessions
    # that lost their prefix must be the oldest ones.
    reuse, _ = session_reuse(server)
    lost = [r < max(reuse) / 2 or r == 0 for r in reuse]
    report.fact(session_reuse=reuse, checkpoint_evicted=find_key(server.get("/v1/cache/status"), "checkpoint_evicted"))
    if any(lost) and not all(lost):
        report.check("aimd paused: sessions lost to paused copies are the least recently used",
                     lost == sorted(lost, reverse=True), dict(reuse_oldest_first=reuse))
    else:
        report.fact(lru_not_covered=f"{'all' if all(lost) else 'no'} sessions lost their prefix")


def round_load(server, report, args, label):
    """default_running_requests - 1 fillers with long outputs, then short prompts A and B together: A fills the
    starting target, B queues past it with free rows. Records B's chunks, the holders' ends and the polls."""
    limits = server.startup_limits()
    target, rows = limits["default_running_requests"], limits["max_running_requests"]
    report.check(f"{label}: precondition, the starting target leaves free rows", target < rows,
                 dict(target=target, rows=rows))
    holders, b, trace = [None] * target, [None], []

    # Long enough that B queues for tens of seconds while the holders decode (the context here is 4K).
    def hold(i, prompt):
        holders[i] = server.stream(prompt, 3000)

    threads = [threading.Thread(target=hold, args=(i, f"Filler {i}: describe a long walk through {TOPICS[i]}."))
               for i in range(target - 1)]
    for thread in threads:
        thread.start()
    time.sleep(5)
    # A arrives first and fills the target; B one second later, before AIMD's first round ends.
    threads.append(threading.Thread(target=hold, args=(target - 1, "Prompt A: describe the open sea in detail.")))
    threads.append(threading.Thread(target=lambda: b.__setitem__(0, server.stream("Prompt B: name three birds.", 16))))
    threads[-2].start()
    time.sleep(1)
    threads[-1].start()
    while any(t.is_alive() for t in threads):
        stats, cache = server.get("/v1/stats"), server.get("/v1/cache/status")["prefix_cache"]
        ahead = (concurrency(stats) or {}).get("prefill_ahead") or {}
        trace.append(dict(t=round(time.time(), 1), running=stats["requests"]["running"],
                          queued=stats["requests"]["queued"], prefetched=ahead.get("prefetched"),
                          parked=ahead.get("parked"), host_used=cache["host_used_bytes"],
                          host_paused=cache["runtime"]["host_paused_bytes"], host_budget=cache["host_budget_bytes"]))
        time.sleep(1)
    first_end = min(h[2][-1] for h in holders if h and h[2])
    waited = bool(b[0] and b[0][2]) and b[0][2][0] > first_end
    report.fact(target=target, rows=rows, trace=trace, b_first_chunk=b[0][2][0] if b[0] and b[0][2] else None,
                first_holder_end=first_end)
    check_no_errors(report, [(h[0], [h[3]]) for h in holders + b], server.get("/v1/stats"), label)
    return waited, trace


def case_round_big(server, report, args):
    """Host room for B's copy beside the holders' copies: B is parked and gets its first token early."""
    waited, trace = round_load(server, report, args, "same round, host fits B")
    # B's copy: the host's paused bytes when B is first seen parked (before AIMD pauses anything).
    copy = next((t["host_paused"] for t in trace if (t["parked"] or 0) >= 1), 0)
    report.fact(copy_bytes=copy)
    report.check("same round, host fits B: B is parked and starts before a holder ends",
                 max(t["prefetched"] or 0 for t in trace) >= 1 and not waited,
                 dict(prefetched=max(t["prefetched"] or 0 for t in trace), b_waited=waited, copy_bytes=copy))


def case_round_small(server, report, args):
    """Host room for the holders' copies and half of B's: B stays queued, neither prefilled nor parked."""
    on = "--prefill-ahead" not in report.data["facts"]["serve_args"]
    label = f"same round, host short of B, prefill ahead {'on' if on else 'off'}"
    waited, trace = round_load(server, report, args, label)
    # B may still start early by ordinary admission when the strategy raises its target; it must never be parked.
    report.fact(b_waited_for_a_holder=waited)
    report.check(f"{label}: B is neither prefilled ahead nor parked",
                 max(t["prefetched"] or 0 for t in trace) == 0 and max(t["parked"] or 0 for t in trace) == 0,
                 dict(prefetched=max(t["prefetched"] or 0 for t in trace), parked=max(t["parked"] or 0 for t in trace)))


SESSIONS = [long_prompt(500 + i, 20) for i in range(8)]


def open_sessions(server):
    """First turns of eight sessions, oldest first; their prefix ends go to the host tier once idle."""
    for prompt in SESSIONS:
        server.complete(prompt, 8)


def session_reuse(server):
    """Second turns one at a time, newest session first (a turn's own caching then pushes out the oldest, as LRU
    would anyway): the cached prompt tokens each reused, in session order."""
    reuse, results = [None] * len(SESSIONS), [None] * len(SESSIONS)
    for i in reversed(range(len(SESSIONS))):
        before = server.get("/v1/stats")["requests"]["cached_prompt_tokens_total"]
        results[i] = server.complete(SESSIONS[i] + " Now list the three most delayed shipments:", 8)
        reuse[i] = server.get("/v1/stats")["requests"]["cached_prompt_tokens_total"] - before
    return reuse, results


def host_load(server, report, args, label):
    """Eight sessions' first turns go to the host tier; then short prompts followed by long ones queue past the
    target; then the sessions' second turns. Records host use, evicted checkpoints and the sessions' reuse."""
    open_sessions(server)
    trace = []

    def poll():
        cache = server.get("/v1/cache/status")["prefix_cache"]
        ahead = (concurrency(server.get("/v1/stats")) or {}).get("prefill_ahead") or {}
        trace.append(dict(host_used=cache["host_used_bytes"], host_budget=cache["host_budget_bytes"],
                          evicted=cache["checkpoint_evicted"], parked=ahead.get("parked")))

    prompts = [f"Short {i}: list three fruits and say why each is healthy." for i in range(24)]
    prompts += [long_prompt(900 + i, 60) for i in range(24)]
    results, _ = server.concurrent(prompts, args.host_tokens, poll=poll, stagger=0.05)
    reuse, turns = session_reuse(server)
    stats, cache = server.get("/v1/stats"), server.get("/v1/cache/status")["prefix_cache"]
    report.fact(trace=trace, evicted=cache["checkpoint_evicted"], host_budget=cache["host_budget_bytes"],
                session_reuse=reuse,
                concurrency=concurrency(stats))
    check_no_errors(report, results + turns, stats, label)
    over = [t for t in trace if t["host_used"] > t["host_budget"]]
    report.check(f"{label}: host tier never above its budget", not over,
                 dict(budget=trace[0]["host_budget"] if trace else None,
                      peak=max([t["host_used"] for t in trace], default=None), over=over[:2]))


def case_host_ref(server, report, args):
    tier = "wide" if args.case == "host_wide_ref" else "small"
    host_load(server, report, args, f"prefill ahead off, {tier} host tier")


def check_host_on(server, report, args, ref_case, label, wide=False):
    """A wide host tier must take parked prompts and give them back."""
    reference = load_case(args, ref_case)["facts"]
    host_load(server, report, args, label)
    facts = report.data["facts"]
    ahead = (facts["concurrency"] or {}).get("prefill_ahead") or {}
    report.fact(prefill_ahead=ahead)
    if wide:
        report.check(f"{label}: prompts were parked and restored", ahead.get("prefetched", 0) > 0
                     and ahead.get("prefetch_restored", 0) > 0, ahead)
    else:
        # asks > prefetched does not prove a refused park; evict and round_small test refusals directly.
        report.fact(asks_and_parks=ahead)
    # Parked copies never evict a session's resume point; strategy pauses may (LRU), in both runs alike.
    on, off = sum(facts["session_reuse"]), sum(reference["session_reuse"])
    if off > 0:
        report.check(f"{label}: sessions reuse no less than with prefill ahead off", on >= off,
                     dict(on=facts["session_reuse"], off=reference["session_reuse"], parked=ahead.get("prefetched")))
    else:
        report.fact(**{f"{label}: sessions kept nothing even with prefill ahead off, so parking's effect on resume "
                       "points is not covered here": dict(on=facts["session_reuse"])})
    report.check(f"{label}: none lost, nothing parked at the end",
                 ahead.get("prefetch_lost") == 0 and ahead.get("parked") == 0, ahead)


def case_host_off_on(server, report, args):
    check_host_on(server, report, args, "host_off_ref", "off + prefill ahead, small host tier")


def case_host_aimd_on(server, report, args):
    check_host_on(server, report, args, "host_aimd_ref", "aimd + prefill ahead, small host tier")


def case_host_wide_on(server, report, args):
    check_host_on(server, report, args, "host_wide_ref", "aimd + prefill ahead, wide host tier", wide=True)


ON = ["--concurrency-control", "off", "--prefill-ahead", "on"]
HYBRID = flag(BASE, "--moe-backend", "hybrid")
CTX4K = ["--max-seq-len-override", "4096"]
HOST = ["--prefix-cache-host-gib", "2", "--runtime-cache-gib", "10"]
HOST_WIDE = ["--prefix-cache-host-gib", "16", "--runtime-cache-gib", "10"]
ROUND = CTX4K  # wide admission below 8K: rows for 4K requests, well past the default plan's starting target
# name: (case, serve args, bandwidth profile: None = none given, "copy" = learn's, "stripped" = learn's without
# gpu_copy_gbs, "readonly" = --readonly-profile). Every case gets its own cache directory, except learn_restart32,
# which reuses learn's.
CASES = {
    "cli": (case_cli, None, None),
    "strategy": (case_strategy, None, None),
    "evict": (case_evict, None, None),
    "lease": (case_lease, None, None),
    "image_pause": (case_image_pause, None, None),
    "main": (case_main, BASE, None),
    "off": (case_off, BASE + OFF, None),
    "off_max89": (case_off_max89, BASE + OFF + ["--max-running-requests", "89"], None),
    "aimd": (case_aimd, BASE, None),
    "aimd_max12": (case_aimd_max12, BASE + ["--concurrency-control", "aimd", "--max-running-requests", "12"], None),
    "learn": (case_learn, BASE + LRU + LEARN, None),
    "learn_restart32": (case_learn_restart32, BASE + LRU + LEARN + ["--max-running-requests", "32",
                                                                    "--cuda-graph-max-bs", "24"], None),
    "learn_saved": (case_learn_saved, BASE + LRU + LEARN, "copy"),
    "learn_lrfu": (case_learn_lrfu, BASE + LEARN, "readonly"),
    "learn_hybrid12": (case_learn_hybrid12, HYBRID + LEARN + ["--max-running-requests", "12"], "stripped"),
    "learn_rows1": (case_learn_rows1, BASE + LEARN + ["--max-running-requests", "1"], "copy"),
    "learn_cpu16": (case_learn_cpu16, flag(BASE, "--moe-backend", "cpu") + LEARN + ["--max-running-requests", "16"],
                    None),
    "learn_sd12": (case_learn_sd12, flag(HYBRID, "--speculative-num-steps", "2") + LEARN
                   + ["--max-running-requests", "12"], "copy"),
    "ahead_off": (case_ahead_off, BASE + OFF, None),
    "ahead_on": (case_ahead_on, BASE + ON, None),
    "ahead_long_off": (case_ahead_long_off, BASE + OFF, None),
    "ahead_long_on": (case_ahead_long_on, BASE + ON, None),
    "off_ctx4k": (case_off_ctx4k, BASE + OFF + CTX4K, None),
    "aimd_ctx4k": (case_aimd_ctx4k, BASE + CTX4K, None),
    "aimd_paused": (case_aimd_paused, BASE + ["--runtime-cache-gib", "10", "--prefix-cache-host-gib", "4"], None),
    "host_off_ref": (case_host_ref, BASE + OFF + HOST, None),
    "host_off_on": (case_host_off_on, BASE + ON + HOST, None),
    "host_aimd_ref": (case_host_ref, BASE + ["--prefill-ahead", "off"] + HOST, None),
    "host_aimd_on": (case_host_aimd_on, BASE + HOST, None),
    "host_wide_ref": (case_host_ref, BASE + ["--prefill-ahead", "off"] + HOST_WIDE, None),
    "host_wide_on": (case_host_wide_on, BASE + HOST_WIDE, None),
    "round_big": (case_round_big, BASE + ROUND + ["--prefix-cache-host-gib", "1"], None),
    "round_small_on": (case_round_small, BASE + ROUND, None),
    "round_small_off": (case_round_small, BASE + ROUND + ["--prefill-ahead", "off"], None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--tree", required=True, help="source tree with built extensions")
    parser.add_argument("--model", required=True, help="first GGUF shard of Qwen3.8-Flash-Next UD-IQ3_XXS")
    parser.add_argument("--out", required=True)
    parser.add_argument("--times", help="file to append server start/stop times to (default <out>/times.log)")
    parser.add_argument("--cores", help="pin server processes to this CPU list with taskset")
    parser.add_argument("--port", type=int, default=21991)
    parser.add_argument("--ready-timeout", type=int, default=2400)
    parser.add_argument("--aimd-batch-tokens", type=int, default=1024,
                        help="aimd: output tokens of the one batch of default_running_requests")
    parser.add_argument("--aimd-few-s", type=int, default=240,
                        help="aimd: seconds of default_running_requests closed-loop users")
    parser.add_argument("--aimd-many-s", type=int, default=300, help="aimd: seconds of rows + 16 closed-loop users")
    parser.add_argument("--learn-s", type=int, default=300, help="learn: seconds of rows + 16 closed-loop users")
    parser.add_argument("--learn-short-s", type=int, default=180,
                        help="learn_restart32, learn_lrfu, learn_hybrid12: seconds of closed-loop users")
    parser.add_argument("--learn-cpu-s", type=int, default=300, help="learn_cpu16: seconds of 24 users")
    parser.add_argument("--learn-rows1-s", type=int, default=150, help="learn_rows1: seconds of 4 users")
    parser.add_argument("--paused-long-tokens", type=int, default=2048, help="aimd_paused: long output tokens")
    parser.add_argument("--host-tokens", type=int, default=512, help="host_*: output tokens of the queued prompts")
    parser.add_argument("--mmproj", default=os.environ.get("BB_MMPROJ"),
                        help="image_pause: the vision projector GGUF matching --model")
    parser.add_argument("--readonly-profile",
                        help="required for learn_lrfu: learn's profile without gpu_copy_gbs on a read-only mount")
    parser.add_argument("--runtime-cache-gib", default="10",
                        help="ahead_* cases: small shared cache, so that memory, not request rows, holds admission")
    parser.add_argument("--requests", type=int, default=48, help="ahead_on / ahead_off: queued long prompts")
    parser.add_argument("--repeats", type=int, default=40, help="ahead_* cases: passage repeats per prompt")
    parser.add_argument("--long-requests", type=int, default=28, help="ahead_long_*: queued long prompts")
    parser.add_argument("--long-tokens", type=int, default=2048,
                        help="ahead_long_*: output tokens per request (ignore_eos), a large growth reservation")
    args = parser.parse_args()
    run, serve_args, profile = CASES[args.case]
    if profile == "readonly" and not args.readonly_profile:
        parser.error(f"--case {args.case} requires --readonly-profile")
    if not Path(args.model).exists():
        raise SystemExit(f"weights not found: {args.model}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.times = args.times or str(out / "times.log")
    report = Report(args.case, args)
    server = None
    try:
        if serve_args is None:
            run(report, args)
        else:
            if args.case.startswith("ahead_"):
                serve_args = serve_args + ["--runtime-cache-gib", args.runtime_cache_gib]
            if args.case.startswith("round_small"):
                # Host room for the holders' copies and half of B's, sized from round_big's measured copy.
                big = load_case(args, "round_big")["facts"]
                assert big["copy_bytes"] > 0, "round_big saw no parked copy to size the host tier from"
                gib = (big["target"] + 0.5) * big["copy_bytes"] / 2 ** 30
                serve_args = serve_args + ["--prefix-cache-host-gib", f"{gib:.3f}"]
            report.fact(serve_args=serve_args)
            cache = out / "cache" / ("learn" if args.case == "learn_restart32" else args.case)
            env_extra = {}
            if profile == "readonly":
                env_extra["BIGRABBIT_BENCHBW_PATH"] = os.path.abspath(args.readonly_profile)
            elif profile:
                learned = out / "benchbw-learn.json"
                assert learned.exists(), "run case learn first: it saves the profile the later learn cases use"
                tree = json.loads(learned.read_text())
                path = cache / "benchbw.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(drop_key(tree, "gpu_copy_gbs") if profile == "stripped" else tree))
                env_extra["BIGRABBIT_BENCHBW_PATH"] = str(path)
            server = Server(args, args.case, serve_args, cache, env_extra)
            run(server, report, args)
    except Exception as error:
        report.check("case ran to completion", False, repr(error))
        raise
    finally:
        if server is not None:
            server.stop()
            report.fact(server_started=server.started, server_stopped=server.stopped)
        (out / f"{args.case}.json").write_text(json.dumps(report.data, indent=1) + "\n")
        failed = [c["name"] for c in report.data["checks"] if not c["ok"]]
        print(json.dumps(dict(case=args.case, checks=len(report.data["checks"]), failed=failed)))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
