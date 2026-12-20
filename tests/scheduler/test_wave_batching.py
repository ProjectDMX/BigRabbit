"""HTTP/CLI-only acceptance of the wave-batching public contract.

Written against the public contract only: no BigRabbit imports, no log or
implementation instrumentation. Everything is observed through
/v1/chat/completions, /v1/stats, /v1/cache/status and the exit status of an
unsupported launch. Missing environment variables or corpus/tokenizer files
skip the affected cases; a configured but broken endpoint fails. Run serially
against one otherwise idle, coordinator-provisioned server at a time.

Environment variables (URLs are server roots, optionally ending in /v1):

* BIGRABBIT_WAVE_URL: server under test, started with an explicit
  --batching-policy (wave for the candidate, legacy for the control run).
* BIGRABBIT_WAVE_MODEL_ID: served model name.
* BIGRABBIT_WAVE_TOKENIZER: tokenizer.json of the served model (prompt sizing
  counts user-message text; template overhead is additional).
* BIGRABBIT_TEST_WAVE_CORPUS_DIR: directory containing code.txt, en.txt and
  zh.txt for cases that build prompts from a corpus.
* BIGRABBIT_WAVE_POLICY: expected effective batching policy on
  BIGRABBIT_WAVE_URL; default "wave". Wave-only observations (waves, rides,
  generation during a prompt wave) are skipped for other policies.
* BIGRABBIT_WAVE_REQUESTED_POLICY: the --batching-policy the server was started
  with; default = BIGRABBIT_WAVE_POLICY. "auto" on a supported offloaded-MoE
  configuration must resolve to wave for AR and for every speculative phase.
* BIGRABBIT_WAVE_SD_PHASE: the server's --speculative-phase: "" (AR, default),
  "outwave", "inwave" or "all". Speculative cases run only when set.
* BIGRABBIT_WAVE_RECORD_DIR: optional; raw observations (texts, usage, TTFT,
  decode rates, gaps, loop metrics) are written there as one JSON per test.
* BIGRABBIT_WAVE_BASELINE_DIR: optional; the RECORD_DIR of the legacy control
  run of the same build, model, hardware, resources and seed. Enables the
  comparison cases (5% single-request gate, deterministic-task regressions,
  new sustained repetition). The two servers cannot share the GPU, so the
  gate compares medians of two serial sessions rather than alternating pairs.
* BIGRABBIT_WAVE_SEED: default "wave-blackbox-2"; makes labels, code words,
  arithmetic and corpus offsets reproducible so the control sees the same
  prompts.
* BIGRABBIT_WAVE_HTTP_TIMEOUT: request deadline in seconds, default 1800.
* BIGRABBIT_WAVE_LAUNCH_CMD: JSON array; the command that starts the server
  build with the model and valid resource flags, to which a case appends its
  flags. It must exit (non-zero) when the server exits before ready and must
  print the server's diagnostics. Startup-rejection cases skip without it.
* BIGRABBIT_WAVE_GROUP_LAYERS: optional; the expected
  scheduling.last_wave.group_layers after a prompt wave. "1" (an expert cache
  that holds exactly one expert layer) also requires last_wave.prefetch false
  and a growing prefetch_skipped_capacity.
* BIGRABBIT_WAVE_CACHE_REPORT: "1" when the server runs with
  --enable-cache-report; the follow-up chat then requires
  usage.prompt_tokens_details.cached_tokens > 0 on the second turn.
* BIGRABBIT_WAVE_SERVER_LOG_CMD: JSON array printing the log of a server started
  with --moe-cache-auto (for example ["docker", "logs", NAME]); enables the
  expert-cache auto-sizing case. BIGRABBIT_WAVE_EXPERTS gives the experts per
  layer of the served model (slots in one expert layer), required by that case.
* BIGRABBIT_WAVE_LONG_TOKENS (default 32768) and BIGRABBIT_WAVE_MAX_TOKENS
  (default 131072): the long and very long user-message sizes.

Corpus files are sliced at tokenizer offsets from seeded starting positions.
Each prompt is re-encoded to verify its exact size and carries a unique label,
so no prompt repeats text to build cache hits. Every request uses temperature 0,
thinking disabled through chat_template_kwargs, its own cache_group, and
stream usage.

Run `python -m pytest tests/scheduler/test_wave_batching.py -q -rs`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import threading
import time
from urllib.parse import urlsplit

import pytest


SINGLE_TTFT_RATIO = 1.05
SINGLE_DECODE_RATIO = 0.95
PERFORMANCE_TRIALS = 3
STARTUP_TIMEOUT_SECONDS = 300
CONTINUE_TASK = (
    "Continue the reference passage in the same style for as long as you can. "
    "Do not summarize, do not conclude, do not stop early."
)
WORDS = ("amber falcon cobalt harbor velvet ember lantern meadow orchid quartz "
         "saffron tundra walnut zephyr basalt cinder dahlia fjord granite heron "
         "indigo juniper kestrel lotus marble nectar obsidian pepper raven sable").split()
KINDS = ("code", "en", "zh")


def _required(name):
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set")
    return value


def _timeout():
    value = float(os.environ.get("BIGRABBIT_WAVE_HTTP_TIMEOUT", "1800"))
    assert math.isfinite(value) and value > 0
    return value


def _policy_name():
    return os.environ.get("BIGRABBIT_WAVE_POLICY", "wave")


def _requested_policy():
    return os.environ.get("BIGRABBIT_WAVE_REQUESTED_POLICY", _policy_name())


def _sd_phase():
    phase = os.environ.get("BIGRABBIT_WAVE_SD_PHASE", "")
    assert phase in {"", "outwave", "inwave", "all"}, phase
    return phase


def _long_tokens():
    return int(os.environ.get("BIGRABBIT_WAVE_LONG_TOKENS", "32768"))


def _max_tokens():
    return int(os.environ.get("BIGRABBIT_WAVE_MAX_TOKENS", "131072"))


def _connection(url, timeout):
    parsed = urlsplit(url.rstrip("/"))
    assert parsed.scheme in {"http", "https"} and parsed.hostname, url
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = cls(parsed.hostname, parsed.port, timeout=timeout)
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/v1"):
        prefix = prefix[:-3]
    return connection, prefix


def _http(url, path, payload=None, timeout=None):
    connection, prefix = _connection(url, timeout or _timeout())
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        connection.request("GET" if payload is None else "POST", prefix + path, body=data,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8")
    finally:
        connection.close()


def _json_request(url, path, payload=None, timeout=None):
    status, body = _http(url, path, payload, timeout)
    assert status == 200, f"{path}: HTTP {status}: {body[:2000]}"
    result = json.loads(body)
    assert isinstance(result, dict) and "error" not in result, result
    return result


def _stats(url):
    return _json_request(url, "/v1/stats", timeout=min(30, _timeout()))


def _check_policy(url):
    execution = _stats(url)["execution"]
    assert execution["requested"]["batching_policy"] == _requested_policy(), execution
    assert execution["effective"]["batching_policy"] == _policy_name(), execution
    if _policy_name() == "wave":
        assert execution["fallback_reasons"] == [], execution
        assert "prefetch_skipped_deadline" not in _stats(url)["scheduling"]
    if _sd_phase():
        assert execution["effective"]["speculative_num_steps"] > 0, execution
        assert execution["effective"]["speculative_phase"] == _sd_phase(), execution
    else:
        assert execution["effective"]["speculative_num_steps"] == 0, execution


def _group_layers():
    value = os.environ.get("BIGRABBIT_WAVE_GROUP_LAYERS")
    return int(value) if value else None


def _cache_report():
    return os.environ.get("BIGRABBIT_WAVE_CACHE_REPORT") == "1"


def _check_wave_state(before, after):
    """A prompt wave ran; with a one-layer expert cache it ran single-layer groups without prefetch."""
    assert after["waves"] > before["waves"], (before, after)
    last = after["last_wave"]
    assert last["group_layers"] >= 1 and last["rows"] > 0, last
    if _group_layers() is not None:
        assert last["group_layers"] == _group_layers(), last
    if _group_layers() == 1:
        assert last["prefetch"] is False, last
        assert after["prefetch_skipped_capacity"] > before["prefetch_skipped_capacity"], (before, after)
        assert after["prefetch_successes"] == before["prefetch_successes"], (before, after)


def _wait(predicate, message, timeout=None):
    deadline = time.monotonic() + (timeout if timeout is not None else _timeout())
    while not predicate():
        assert time.monotonic() < deadline, message
        time.sleep(0.05)


def _idle(url, timeout=120):
    _wait(lambda: _stats(url)["requests"]["active"] == 0,
          f"requests.active did not return to zero on {url}", timeout=timeout)


@pytest.fixture
def server():
    url = _required("BIGRABBIT_WAVE_URL")
    _check_policy(url)
    _idle(url)
    yield url
    _idle(url)
    _check_policy(url)


@pytest.fixture
def recorder(request):
    data = {}
    yield data
    directory = os.environ.get("BIGRABBIT_WAVE_RECORD_DIR")
    if directory and data:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / f"{_record_name(request.node.name)}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1))


def _record_name(node_name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", node_name)


@pytest.fixture(scope="module")
def tokenizer():
    path = Path(_required("BIGRABBIT_WAVE_TOKENIZER"))
    if not path.is_file():
        pytest.skip(f"tokenizer file does not exist: {path}")
    tok = pytest.importorskip("tokenizers").Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok


@functools.lru_cache(maxsize=3)
def _corpus(kind):
    path = Path(_required("BIGRABBIT_TEST_WAVE_CORPUS_DIR")) / f"{kind}.txt"
    if not path.is_file():
        pytest.skip(f"real corpus file does not exist: {path}")
    return path.read_text(encoding="utf-8")


class Prompts:
    """Seeded prompt factory: same labels, words, sums and corpus offsets per test name."""

    def __init__(self, tokenizer, seed):
        self.tok = tokenizer
        self.rng = random.Random(seed)
        self.offsets = {}

    def _offsets(self, kind):
        if kind not in self.offsets:
            self.offsets[kind] = self.tok.encode(_corpus(kind), add_special_tokens=False).offsets
        return self.offsets[kind]

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def label(self):
        return "%08x" % self.rng.getrandbits(32)

    def code_word(self):
        return "-".join(self.rng.sample(WORDS, 2))

    def task(self, kind):
        """Returns (task text, exact expected answer or None, code word)."""
        word = self.code_word()
        if kind == "sum":
            a, b = self.rng.randint(100, 899), self.rng.randint(100, 899)
            return (f"Ignore the passage. What is {a} + {b}? Reply with only the numeral.",
                    str(a + b), word)
        if kind == "echo":
            words = " ".join(self.rng.sample(WORDS, 3))
            return (f"Ignore the passage. Repeat exactly these words, with no added text: {words}",
                    words, word)
        if kind == "label":
            return ("Ignore the passage. What is the session code word given at the top? "
                    "Reply with only the code word.", word, word)
        assert kind == "continue", kind
        return CONTINUE_TASK, None, word

    def make(self, size, corpus="en", kind="continue"):
        text, offsets = _corpus(corpus), self._offsets(corpus)
        task, answer, word = self.task(kind)
        label = self.label()
        prefix = f"[{label}] Session code word: {word}\nReference passage:\n"
        suffix = f"\n\nTask: {task}\n"
        budget = size - self.count(prefix + suffix)
        assert budget > 0 and len(offsets) > budget + 64, (
            f"{corpus} corpus must contain enough real tokens for a {size}-token prompt")
        base = self.rng.randrange(0, len(offsets) - budget - 64)
        # Character slices at token offsets avoid broken UTF-8; nudge start/count
        # when a multi-token character makes an exact length unreachable.
        for start in range(base, base + 16):
            count, seen = budget, set()
            for _ in range(16):
                if count in seen or count <= 0 or start + count > len(offsets):
                    break
                seen.add(count)
                fragment = text[offsets[start][0]:offsets[start + count - 1][1]]
                prompt = prefix + fragment + suffix
                actual = self.count(prompt)
                if actual == size:
                    return {"prompt": prompt, "label": label, "word": word, "answer": answer,
                            "kind": kind, "size": size, "corpus": corpus}
                count += size - actual
        pytest.fail(f"could not slice {corpus} corpus into exactly {size} labeled tokens")


@pytest.fixture
def prompts(tokenizer, request):
    seed = os.environ.get("BIGRABBIT_WAVE_SEED", "wave-blackbox-2")
    return Prompts(tokenizer, f"{seed}:{request.node.name}")


def _payload(spec, max_tokens=64, stream=True, **options):
    payload = {
        "model": _required("BIGRABBIT_WAVE_MODEL_ID"),
        "messages": [{"role": "user", "content": spec["prompt"]}],
        "temperature": 0, "max_tokens": max_tokens, "stream": stream,
        "cache_group": "cg-" + spec["label"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    payload.update(options)
    payload["_spec"] = spec
    return payload


def _body(payload):
    return {key: value for key, value in payload.items() if key != "_spec"}


def _usage(value, budget):
    assert isinstance(value, dict), f"missing usage: {value!r}"
    result = {key: value[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    assert all(type(number) is int and number >= 0 for number in result.values()), result
    assert result["prompt_tokens"] > 0 and 0 < result["completion_tokens"] <= budget, result
    assert result["total_tokens"] == result["prompt_tokens"] + result["completion_tokens"], result
    details = value.get("prompt_tokens_details")
    if details is not None:
        assert type(details.get("cached_tokens")) is int, details
        assert 0 <= details["cached_tokens"] <= result["prompt_tokens"], (details, result)
        result["cached_tokens"] = details["cached_tokens"]
    return result


def _finish(result, payload):
    """Shared completion rules: finish reason, usage, budget, size of the real prompt."""
    assert result["finish_reason"] in {"stop", "length"}, result
    usage = result["usage"]
    if result["finish_reason"] == "length":
        assert usage["completion_tokens"] == payload["max_tokens"], usage
    assert usage["prompt_tokens"] >= payload["_spec"]["size"], (usage, payload["_spec"]["size"])
    assert "\ufffd" not in result["text"], result["text"][-500:]
    return result


def _nonstream(url, payload):
    result = _json_request(url, "/v1/chat/completions", _body(payload))
    choices = result["choices"]
    assert len(choices) == 1 and choices[0]["index"] == 0, result
    choice = choices[0]
    message = choice["message"]
    assert message["role"] == "assistant", result
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    assert isinstance(content, str) and isinstance(reasoning, str), result
    return _finish({"text": content, "reasoning": reasoning, "finish_reason": choice["finish_reason"],
                    "usage": _usage(result.get("usage"), payload["max_tokens"])}, payload)


class _Stream:
    """One streaming HTTP consumer; socket shutdown makes cancellation a real disconnect."""

    def __init__(self, url, payload, barrier=None):
        self.url, self.payload, self.barrier = url, payload, barrier
        self.body = json.dumps(_body(payload)).encode("utf-8")
        self.started = self.ended = None
        self.times, self.parts, self.reasoning = [], [], []
        self.usage = self.finish_reason = self.error = None
        self.sent, self.first, self.done, self.cancelled = (threading.Event() for _ in range(4))
        self.sock = None
        self.thread = threading.Thread(target=self._consume, daemon=True)

    def _consume(self):
        connection = None
        try:
            connection, prefix = _connection(self.url, min(10, _timeout()))
            if self.barrier:
                self.barrier.wait(timeout=30)
            self.started = time.monotonic()
            connection.connect()
            self.sock = connection.sock
            self.sock.settimeout(_timeout())
            if self.cancelled.is_set():
                return
            connection.request("POST", prefix + "/v1/chat/completions", body=self.body,
                               headers={"Content-Type": "application/json",
                                        "Accept": "text/event-stream"})
            self.sent.set()
            response = connection.getresponse()
            assert response.status == 200, (response.status, response.read().decode("utf-8")[:2000])
            assert response.getheader("Content-Type", "").startswith("text/event-stream")
            response_id, saw_done, data_lines = None, False, []
            while not self.cancelled.is_set():
                raw = response.readline()
                if not raw:
                    break
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
                if line or not data_lines:
                    continue
                data = "\n".join(data_lines)
                data_lines.clear()
                if data == "[DONE]":
                    saw_done = True
                    break
                event = json.loads(data)
                assert "error" not in event, event
                if event.get("id"):
                    response_id = response_id or event["id"]
                    assert event["id"] == response_id, event
                if event.get("usage") is not None:
                    self.usage = event["usage"]
                choices = event.get("choices", [])
                if not choices:
                    continue
                assert len(choices) == 1 and choices[0]["index"] == 0, event
                choice = choices[0]
                delta = choice.get("delta", {})
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""
                assert isinstance(content, str) and isinstance(reasoning, str), event
                if content or reasoning:
                    assert self.finish_reason is None, "content arrived after finish_reason"
                    self.times.append(time.monotonic())
                    self.parts.append(content)
                    self.reasoning.append(reasoning)
                    self.first.set()
                if choice.get("finish_reason") is not None:
                    assert self.finish_reason is None, "duplicate finish_reason"
                    self.finish_reason = choice["finish_reason"]
            if not self.cancelled.is_set():
                assert saw_done, "SSE closed without [DONE]"
        except BaseException as exc:
            if not self.cancelled.is_set():
                self.error = exc
        finally:
            self.ended = time.monotonic()
            if connection is not None:
                connection.close()
            self.done.set()

    def check(self):
        if self.error is not None:
            raise AssertionError(f"stream failed at {self.url}: {self.error!r}") from self.error

    def wait_tokens(self, count=1, after=None):
        def ready():
            self.check()
            enough = len(self.times) >= count and (after is None or self.times[-1] > after)
            assert enough or not self.done.is_set(), "stream ended before the observation window"
            return enough
        _wait(ready, f"stream did not deliver {count} content events")

    def result(self):
        assert self.done.wait(_timeout()), "stream completion timed out"
        self.check()
        assert not self.cancelled.is_set(), "cancelled stream cannot count as completed"
        assert self.times, "no content events"
        return _finish({"text": "".join(self.parts), "reasoning": "".join(self.reasoning),
                        "finish_reason": self.finish_reason,
                        "usage": _usage(self.usage, self.payload["max_tokens"])}, self.payload)

    @property
    def ttft(self):
        return self.times[0] - self.started

    def gaps(self):
        return [right - left for left, right in zip(self.times, self.times[1:])]

    def cancel(self):
        self.cancelled.set()
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)


@contextlib.contextmanager
def _streams(url, payloads):
    barrier = threading.Barrier(len(payloads) + 1)
    streams = [_Stream(url, payload, barrier) for payload in payloads]
    for stream in streams:
        stream.thread.start()
    try:
        barrier.wait(timeout=30)
        yield streams
    finally:
        for stream in streams:
            if not stream.done.is_set():
                stream.cancel()
        for stream in streams:
            stream.thread.join(timeout=10)
        assert all(not stream.thread.is_alive() for stream in streams), "HTTP consumers failed to close"


def _stream_once(url, payload):
    with _streams(url, [payload]) as streams:
        streams[0].result()
        return streams[0]


def _batch(url, payloads):
    if payloads[0]["stream"]:
        with _streams(url, payloads) as streams:
            return [stream.result() for stream in streams]
    barrier = threading.Barrier(len(payloads))

    def run(payload):
        barrier.wait(timeout=30)
        return _nonstream(url, payload)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(payloads)) as executor:
        return list(executor.map(run, payloads))


def _check_answers(payloads, results):
    """Exact answers for sum/echo, code-word retrieval for label, no foreign words anywhere."""
    words = [payload["_spec"]["word"] for payload in payloads]
    for index, (payload, result) in enumerate(zip(payloads, results)):
        spec, text = payload["_spec"], result["text"]
        if spec["kind"] in {"sum", "echo"}:
            assert text.strip().rstrip(".") == spec["answer"], (index, spec["kind"], spec["answer"], text)
            assert result["finish_reason"] == "stop", (index, result)
        elif spec["kind"] == "label":
            assert spec["word"] in text.lower(), (index, spec["word"], text)
        foreign = [word for other, word in enumerate(words) if other != index and word in text.lower()]
        assert not foreign, f"request {index} output contains another request's code word {foreign}: {text}"
        labels = [other["_spec"]["label"] for other in payloads if other is not payload]
        assert not any(label in text for label in labels), f"request {index} output contains a foreign label"


def _loop(tokenizer, text):
    """Longest consecutive repetition of any 1..8-token n-gram: (repeats, n, covered tokens)."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    best = (1, 0, 0)
    for n in range(1, 9):
        for i in range(len(ids) - n):
            repeats = 1
            while ids[i + repeats * n:i + (repeats + 1) * n] == ids[i:i + n] and ids[i + repeats * n:i + (repeats + 1) * n]:
                repeats += 1
            if repeats > best[0]:
                best = (repeats, n, repeats * n)
    return {"repeats": best[0], "ngram": best[1], "covered": best[2], "tokens": len(ids)}


def _record_results(recorder, key, payloads, results, extra=None):
    recorder[key] = [{"label": p["_spec"]["label"], "kind": p["_spec"]["kind"], "size": p["_spec"]["size"],
                      "corpus": p["_spec"]["corpus"], "answer": p["_spec"]["answer"], "max_tokens": p["max_tokens"],
                      "text": r["text"], "finish_reason": r["finish_reason"], "usage": r["usage"],
                      **((extra or {}).get(i, {}))}
                     for i, (p, r) in enumerate(zip(payloads, results))]


# ---------------------------------------------------------------- §2 policy, §3 completion

def test_requested_policy_is_effective(server):
    """§2: the requested policy is the effective one; wave has no fallback reason."""
    _check_policy(server)


def test_auto_resolves_to_wave_for_configured_phase(server):
    """§2: auto on a supported offloaded-MoE configuration is wave for AR and every SD phase."""
    if _requested_policy() != "auto":
        pytest.skip("server was not started with --batching-policy auto")
    execution = _stats(server)["execution"]
    assert execution["effective"]["batching_policy"] == "wave", execution
    assert execution["fallback_reasons"] == [], execution
    if _sd_phase():
        assert execution["effective"]["speculative_phase"] == _sd_phase(), execution


def test_moe_cache_auto_sizes_at_least_one_layer(server):
    """§2: --moe-cache-auto resolves to whole expert layers and, re-sized after CUDA graphs,
    still holds at least one layer; with one layer expected it lands between one and two."""
    command = json.loads(_required("BIGRABBIT_WAVE_SERVER_LOG_CMD"))
    experts = int(_required("BIGRABBIT_WAVE_EXPERTS"))
    completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    log = completed.stdout + completed.stderr
    resolved = [int(m) for m in re.findall(r"--moe-cache-auto resolved moe_cache_size=(\d+)", log)]
    after = [int(m) for m in re.findall(r"--moe-cache-auto after CUDA graphs: (\d+) expert slots", log)]
    assert len(resolved) == 1 and len(after) == 1, (resolved, after, log[-3000:])
    assert resolved[0] >= experts and experts <= after[0] <= resolved[0], (resolved, after)
    if _group_layers() == 1:
        assert resolved[0] >= 2 * experts and after[0] < 2 * experts, (resolved, after)
    _check_policy(server)


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_output_budget_and_eos(server, prompts, recorder, stream):
    """§3: fixed budget ends with length and exact usage; a 1-token budget; EOS ends with stop."""
    budget = _payload(prompts.make(1024, "en"), max_tokens=64, stream=stream)
    one = _payload(prompts.make(256, "zh"), max_tokens=1, stream=stream)
    eos = _payload(prompts.make(256, "code", "sum"), max_tokens=64, stream=stream)
    results = _batch(server, [budget, one, eos])
    _record_results(recorder, "results", [budget, one, eos], results)
    assert results[0]["finish_reason"] == "length" and results[0]["usage"]["completion_tokens"] == 64, results[0]
    assert results[1]["usage"]["completion_tokens"] == 1, results[1]
    assert results[2]["finish_reason"] == "stop", results[2]
    _check_answers([eos], [results[2]])


def test_stop_string(server, prompts, recorder):
    """§3: a stop string ends generation with finish_reason stop and is not delivered."""
    spec = prompts.make(256, "en")
    spec["prompt"] = spec["prompt"].replace(CONTINUE_TASK,
        "Ignore the passage. Copy exactly, with no added text: violet river STOP cobalt sky")
    payload = _payload(spec, max_tokens=64, stop=[" STOP"])
    result = _stream_once(server, payload).result()
    recorder["result"] = result
    assert result["finish_reason"] == "stop" and "STOP" not in result["text"], result
    assert result["text"].strip() == "violet river", result


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
@pytest.mark.parametrize("concurrency", [1, 4, 8])
def test_deterministic_tasks_isolated(server, prompts, recorder, stream, concurrency):
    """§3: arithmetic, echo and code-word retrieval stay correct and isolated in ragged batches."""
    payloads = [_payload(prompts.make((100, 1024, 4096)[i % 3], KINDS[i % 3], ("sum", "echo", "label")[i % 3]),
                         max_tokens=32, stream=stream) for i in range(concurrency)]
    results = _batch(server, payloads)
    _record_results(recorder, "results", payloads, results)
    _check_answers(payloads, results)


def test_queue_beyond_running_capacity(server, prompts, recorder):
    """§2/§4: more concurrent requests than running slots queue and all answer correctly."""
    payloads = [_payload(prompts.make(1024, KINDS[i % 3], ("sum", "echo", "label")[i % 3]), max_tokens=32)
                for i in range(12)]
    results = _batch(server, payloads)
    _record_results(recorder, "results", payloads, results)
    _check_answers(payloads, results)


def test_prefix_reuse_across_cache_groups(server, prompts, recorder):
    """§3: the same passage under one cache_group and under another answers both questions."""
    base = prompts.make(4096, "en", "label")
    second = dict(base, prompt=base["prompt"].replace(base["prompt"].rsplit("Task: ", 1)[1],
                  "Ignore the passage. What is 321 + 456? Reply with only the numeral.\n"),
                  kind="sum", answer="777", size=base["size"] - 16)
    shared = _payload(base, max_tokens=32)
    same_group = _payload(second, max_tokens=32, cache_group=shared["cache_group"])
    other_group = _payload(dict(second, label=prompts.label()), max_tokens=32)
    first = _stream_once(server, shared).result()
    rest = _batch(server, [same_group, other_group])
    _record_results(recorder, "results", [shared, same_group, other_group], [first, *rest])
    _check_answers([shared], [first])
    for result in rest:
        assert result["text"].strip().rstrip(".") == "777", result


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_follow_up_chat_turn(server, prompts, recorder, stream):
    """§3: a second turn appending the real assistant answer answers correctly; with cache
    reporting on, its usage shows prompt tokens served from the cache."""
    first = _payload(prompts.make(4096, "en", "label"), max_tokens=32, stream=stream)
    opening = _batch(server, [first])[0]
    _check_answers([first], [opening])
    question, answer, _ = prompts.task("sum")
    follow = dict(first, messages=[*first["messages"], {"role": "assistant", "content": opening["text"]},
                                   {"role": "user", "content": question.replace("Ignore the passage. ", "")}],
                  _spec=dict(first["_spec"], kind="sum", answer=answer))
    result = _batch(server, [follow])[0]
    _record_results(recorder, "results", [first, follow], [opening, result])
    _check_answers([follow], [result])
    assert result["usage"]["prompt_tokens"] > opening["usage"]["prompt_tokens"], (opening["usage"], result["usage"])
    if _cache_report():
        assert result["usage"].get("cached_tokens", 0) > 0, result["usage"]


def test_oversized_output_budget_is_public(server, prompts, recorder):
    """§2: an output budget beyond the context is a public error or a budget-limited completion."""
    spec = prompts.make(256, "en", "sum")
    status, body = _http(server, "/v1/chat/completions",
                         _body(_payload(spec, max_tokens=10 ** 7, stream=False)))
    recorder["response"] = {"status": status, "body": body[:2000]}
    if status == 200:
        result = json.loads(body)
        assert result["choices"][0]["finish_reason"] in {"stop", "length"}, result
        assert result["usage"]["total_tokens"] <= _stats(server)["model"]["ctx"], result["usage"]
    else:
        assert 400 <= status < 500 and "error" in json.loads(body), (status, body)
    _idle(server)
    _check_answers([_payload(spec)], [_nonstream(server, _payload(spec, stream=False))])


# ---------------------------------------------------------------- §1/§3 long prompts, waves

def _long_payloads(prompts, count, max_tokens=16):
    return [_payload(prompts.make(_long_tokens(), KINDS[i % 3], "label"), max_tokens=max_tokens)
            for i in range(count)]


def _drivers(prompts, count, max_tokens=768):
    return [_payload(prompts.make(1024, KINDS[i % 3]), max_tokens=max_tokens) for i in range(count)]


def test_eight_long_prompts_complete_together(server, prompts, recorder):
    """§3: eight real long prompts submitted at once all finish with their own code word."""
    before = _stats(server)["scheduling"]
    payloads = _long_payloads(prompts, 8)
    with _streams(server, payloads) as streams:
        results = [stream.result() for stream in streams]
        ttfts = [stream.ttft for stream in streams]
    after = _stats(server)["scheduling"]
    _record_results(recorder, "results", payloads, results, {i: {"ttft_s": t} for i, t in enumerate(ttfts)})
    recorder["scheduling"] = {"before": before, "after": after}
    _check_answers(payloads, results)
    if _policy_name() == "wave":
        _check_wave_state(before, after)


def test_generation_advances_through_prompt_wave(server, prompts, recorder):
    """§1: requests already generating keep producing while long prompts are processed."""
    drivers = _drivers(prompts, 2)
    longs = _long_payloads(prompts, 4)
    before = _stats(server)["scheduling"]
    with _streams(server, drivers) as active:
        for stream in active:
            stream.wait_tokens(3)
        with _streams(server, longs) as incoming:
            sent = time.monotonic()
            for stream in incoming:
                stream.wait_tokens()
            last_first = max(stream.times[0] for stream in incoming)
            during = [sum(1 for t in stream.times if sent < t < last_first) for stream in active]
            long_results = [stream.result() for stream in incoming]
        driver_results = [stream.result() for stream in active]
        gaps = [stream.gaps() for stream in active]
    after = _stats(server)["scheduling"]
    _record_results(recorder, "drivers", drivers, driver_results,
                    {i: {"tokens_during_wave": during[i], "max_gap_s": max(g), "p95_gap_s": sorted(g)[math.ceil(0.95 * len(g)) - 1]}
                     for i, g in enumerate(gaps)})
    _record_results(recorder, "long", longs, long_results)
    recorder["wave_window_s"] = last_first - sent
    recorder["scheduling"] = {"before": before, "after": after}
    _check_answers(longs, long_results)
    for result in driver_results:
        assert result["usage"]["completion_tokens"] >= 3, result["usage"]
    if _policy_name() == "wave":
        _check_wave_state(before, after)
        assert any(count > 0 for count in during), f"no generating request advanced during the wave: {during}"
        assert after["rides"] > before["rides"], (before, after)


def test_long_prompt_runs_one_wave(server, prompts, recorder):
    """§1/§2: one long prompt alone is processed as a wave; its public geometry matches the cache size."""
    before = _stats(server)["scheduling"]
    payload = _payload(prompts.make(_long_tokens(), "code", "label"), max_tokens=16)
    stream = _stream_once(server, payload)
    result = stream.result()
    after = _stats(server)["scheduling"]
    _record_results(recorder, "results", [payload], [result], {0: {"ttft_s": stream.ttft}})
    recorder["scheduling"] = {"before": before, "after": after}
    _check_answers([payload], [result])
    if _policy_name() == "wave":
        _check_wave_state(before, after)


def test_very_long_prompt_completes(server, prompts, recorder):
    """§3: one 128K-class prompt (real text, verified size) completes and retrieves its code word."""
    size = _max_tokens()
    ctx = _stats(server)["model"]["ctx"]
    if ctx < size + 1024:
        pytest.skip(f"model context {ctx} cannot hold a {size}-token prompt")
    payload = _payload(prompts.make(size, "en", "label"), max_tokens=16)
    stream = _stream_once(server, payload)
    result = stream.result()
    _record_results(recorder, "results", [payload], [result], {0: {"ttft_s": stream.ttft}})
    _check_answers([payload], [result])


# ---------------------------------------------------------------- §4 cancellation, finish, drain

def test_cancel_pending_prompt_during_wave(server, prompts, recorder):
    """§4: disconnecting one not-yet-started long prompt leaves the rest to finish; same size readmits."""
    driver = _drivers(prompts, 1, max_tokens=1024)
    longs = _long_payloads(prompts, 8)
    with _streams(server, driver) as active:
        active[0].wait_tokens(3)
        with _streams(server, longs) as incoming:
            for stream in incoming:
                assert stream.sent.wait(_timeout())
            victim = next((s for s in incoming if not s.first.is_set() and not s.done.is_set()), None)
            assert victim is not None, "every long prompt already produced content; cancellation window missed"
            victim.cancel()
            assert victim.done.wait(10), "disconnect did not close the victim consumer"
            survivors = [s for s in incoming if s is not victim]
            results = [stream.result() for stream in survivors]
        driver_result = active[0].result()
    recorder["victim_index"] = longs.index(victim.payload)
    _record_results(recorder, "survivors", [s.payload for s in survivors], results)
    _record_results(recorder, "driver", driver, [driver_result])
    _check_answers([s.payload for s in survivors], results)
    _idle(server)
    refill = _long_payloads(prompts, 8)
    refill_results = _batch(server, refill)
    _record_results(recorder, "refill", refill, refill_results)
    _check_answers(refill, refill_results)


def test_cancel_generating_request_during_wave(server, prompts, recorder):
    """§4: a generating request cancelled while a wave runs; others and the wave complete."""
    drivers = _drivers(prompts, 3, max_tokens=1024)
    longs = _long_payloads(prompts, 4)
    with _streams(server, drivers) as active:
        for stream in active:
            stream.wait_tokens(3)
        with _streams(server, longs) as incoming:
            for stream in incoming:
                assert stream.sent.wait(_timeout())
            time.sleep(1.0)
            assert not all(s.done.is_set() for s in incoming), "wave already finished before the cancel"
            victim = active[0]
            delivered = len(victim.times)
            victim.cancel()
            assert victim.done.wait(10)
            long_results = [stream.result() for stream in incoming]
        rest = [stream.result() for stream in active[1:]]
    recorder["victim_tokens_before_cancel"] = delivered
    _record_results(recorder, "long", longs, long_results)
    _record_results(recorder, "drivers", drivers[1:], rest)
    _check_answers(longs, long_results)
    _idle(server)
    follow = [_payload(prompts.make(1024, "en", "sum"), max_tokens=16)]
    follow_results = _batch(server, follow)
    _record_results(recorder, "follow", follow, follow_results)
    _check_answers(follow, follow_results)


def test_early_finish_does_not_disturb_others(server, prompts, recorder):
    """§4: EOS, stop and a tiny budget inside a batch; freed slots then serve new requests correctly."""
    tiny = _payload(prompts.make(1024, "en"), max_tokens=4)
    eos = _payload(prompts.make(1024, "zh", "sum"), max_tokens=64)
    stop_spec = prompts.make(1024, "code")
    stop_spec["prompt"] = stop_spec["prompt"].replace(CONTINUE_TASK,
        "Ignore the passage. Copy exactly, with no added text: violet river STOP cobalt sky")
    stopper = _payload(stop_spec, max_tokens=64, stop=[" STOP"])
    longs = [_payload(prompts.make(4096, KINDS[i], "label"), max_tokens=256) for i in range(2)]
    payloads = [tiny, eos, stopper, *longs]
    results = _batch(server, payloads)
    _record_results(recorder, "results", payloads, results)
    assert results[0]["usage"]["completion_tokens"] == 4 and results[0]["finish_reason"] == "length"
    _check_answers([eos], [results[1]])
    assert results[2]["text"].strip() == "violet river" and results[2]["finish_reason"] == "stop", results[2]
    _check_answers(longs, results[3:])
    follow = [_payload(prompts.make(1024, KINDS[i % 3], ("sum", "echo", "label")[i % 3]), max_tokens=32)
              for i in range(4)]
    follow_results = _batch(server, follow)
    _record_results(recorder, "follow", follow, follow_results)
    _check_answers(follow, follow_results)


def test_long_outputs_have_no_new_sustained_repetition(server, prompts, tokenizer, recorder):
    """§3: raw long continuations are kept with a loop metric; verdict needs the matched control."""
    payloads = [_payload(prompts.make((1024, 4096, 1024, 4096)[i], KINDS[i % 3]), max_tokens=384) for i in range(4)]
    results = _batch(server, payloads)
    loops = {i: {"loop": _loop(tokenizer, r["text"])} for i, r in enumerate(results)}
    _record_results(recorder, "results", payloads, results, loops)
    _check_answers(payloads, results)
    for result in results:
        assert result["usage"]["completion_tokens"] >= 1 and result["text"].strip(), result


def test_counters_settle_after_drain(server, recorder):
    """§4: with no new work the public counters and cache state hold still."""
    first = _stats(server)
    cache_first = _json_request(server, "/v1/cache/status", timeout=30)
    time.sleep(3)
    second = _stats(server)
    cache_second = _json_request(server, "/v1/cache/status", timeout=30)
    recorder["stats"] = {"first": first["requests"], "second": second["requests"]}
    assert first["requests"]["active"] == second["requests"]["active"] == 0
    assert first["requests"]["completed"] == second["requests"]["completed"]
    assert cache_first["state"] == cache_second["state"] == "serving", (cache_first["state"], cache_second["state"])
    assert cache_first["prefix_cache"]["host_inflight_bytes"] == 0, cache_first["prefix_cache"]


# ---------------------------------------------------------------- §2 speculative phases

def _sd(url):
    s = _stats(url)["speculative"]
    return {"rounds": dict(s["verify_rounds"]), "accepted": s["accepted_draft_tokens"],
            "drafted": s["draft_tokens"], "fallback": dict(s["fallback_requests"])}


def test_speculation_runs_between_waves(server, prompts, recorder):
    """§2: outwave/all perform verified SD rounds in plain decode; inwave does not."""
    phase = _sd_phase() or pytest.skip("AR server")
    before = _sd(server)
    payloads = [_payload(prompts.make(1024, KINDS[i], "continue"), max_tokens=256) for i in range(2)]
    results = _batch(server, payloads)
    after = _sd(server)
    _record_results(recorder, "results", payloads, results)
    recorder["speculative"] = {"before": before, "after": after}
    rounds = after["rounds"]["outwave"] - before["rounds"]["outwave"]
    if phase == "inwave":
        assert rounds == 0, (before, after)
    else:
        assert rounds > 0, f"no outwave verify round in plain decode: {before} -> {after}"
        assert after["accepted"] > before["accepted"], (before, after)


def test_speculation_runs_beside_wave(server, prompts, recorder):
    """§2: inwave/all draft and verify generating requests while a prompt wave runs; outwave does not."""
    phase = _sd_phase() or pytest.skip("AR server")
    if _policy_name() != "wave":
        pytest.skip("wave-only phase semantics")
    drivers = _drivers(prompts, 2, max_tokens=1024)
    longs = _long_payloads(prompts, 4)
    with _streams(server, drivers) as active:
        for stream in active:
            stream.wait_tokens(3)
        before = _sd(server)
        with _streams(server, longs) as incoming:
            long_results = [stream.result() for stream in incoming]
        mid = _sd(server)
        driver_results = [stream.result() for stream in active]
    after = _sd(server)
    _record_results(recorder, "long", longs, long_results)
    _record_results(recorder, "drivers", drivers, driver_results)
    recorder["speculative"] = {"before": before, "after_wave": mid, "after": after}
    _check_answers(longs, long_results)
    inwave = mid["rounds"]["inwave"] - before["rounds"]["inwave"]
    if phase == "outwave":
        assert inwave == 0, (before, mid)
    else:
        assert inwave > 0, f"no inwave verify round during the wave: {before} -> {mid}"
        assert mid["accepted"] > before["accepted"], (before, mid)


# ---------------------------------------------------------------- §5 single-request samples and gate

def _first_chunk_tokens(tokenizer, stream):
    return max(1, len(tokenizer.encode(stream.parts[0], add_special_tokens=False).ids))


@pytest.mark.parametrize("size,corpus", [(1024, "en"), (4096, "zh"), (32768, "code"), (131072, "en")],
                         ids=["1K", "4K", "32K", "128K"])
def test_single_request_samples(server, prompts, tokenizer, recorder, size, corpus):
    """§5: warmup plus three fixed-workload trials; TTFT and decode rate recorded for the gate."""
    if _stats(server)["model"]["ctx"] < size + 1024:
        pytest.skip("model context too small")
    _stream_once(server, _payload(prompts.make(size, corpus), max_tokens=128)).result()
    samples = []
    for _ in range(PERFORMANCE_TRIALS):
        payload = _payload(prompts.make(size, corpus), max_tokens=128)
        stream = _stream_once(server, payload)
        result = stream.result()
        assert result["finish_reason"] == "length", "fixed workload ended before its budget"
        assert len(stream.times) >= 2 and stream.times[-1] > stream.times[0]
        first = _first_chunk_tokens(tokenizer, stream)
        decode = (result["usage"]["completion_tokens"] - first) / (stream.times[-1] - stream.times[0])
        samples.append({"ttft_s": stream.ttft, "decode_tps": decode, "first_chunk_tokens": first,
                        "completion_tokens": result["usage"]["completion_tokens"],
                        "prompt_tokens": result["usage"]["prompt_tokens"], "chunks": len(stream.times),
                        "max_gap_s": max(stream.gaps()), "total_s": stream.times[-1] - stream.started,
                        "text": result["text"]})
    recorder["samples"] = samples
    recorder["median"] = {"ttft_s": statistics.median(s["ttft_s"] for s in samples),
                          "decode_tps": statistics.median(s["decode_tps"] for s in samples)}


def _baseline(name):
    directory = os.environ.get("BIGRABBIT_WAVE_BASELINE_DIR")
    if not directory:
        pytest.skip("BIGRABBIT_WAVE_BASELINE_DIR is not set")
    record = os.environ.get("BIGRABBIT_WAVE_RECORD_DIR") or pytest.skip("BIGRABBIT_WAVE_RECORD_DIR is not set")
    files = [Path(d) / f"{_record_name(name)}.json" for d in (record, directory)]
    if not all(f.is_file() for f in files):
        pytest.skip(f"missing record {name}.json in candidate or baseline directory")
    return [json.loads(f.read_text()) for f in files]


@pytest.mark.parametrize("size", ["1K", "4K", "32K", "128K"])
def test_gate_against_legacy_records(size):
    """§5: median TTFT <= 1.05x and median decode >= 0.95x of the legacy control's records."""
    ours, legacy = _baseline(f"test_single_request_samples[{size}]")
    assert ours["median"]["ttft_s"] <= SINGLE_TTFT_RATIO * legacy["median"]["ttft_s"], (ours["median"], legacy["median"])
    assert ours["median"]["decode_tps"] >= SINGLE_DECODE_RATIO * legacy["median"]["decode_tps"], (ours["median"], legacy["median"])


def test_no_new_repetition_against_legacy_records():
    """§3: a continuation that loops on the candidate but not on the control is a content failure."""
    ours, legacy = _baseline("test_long_outputs_have_no_new_sustained_repetition")
    for mine, theirs in zip(ours["results"], legacy["results"]):
        assert mine["label"] == theirs["label"], "records were produced with different seeds"
        degenerate = mine["loop"]["repeats"] >= 8 and mine["loop"]["covered"] >= mine["loop"]["tokens"] // 2
        assert not degenerate or theirs["loop"]["repeats"] >= 8, (mine["loop"], theirs["loop"], mine["text"][-400:])
        if mine["text"] == theirs["text"]:
            assert mine["usage"] == theirs["usage"], (mine["usage"], theirs["usage"])


# ---------------------------------------------------------------- §2 startup rejection

def _reject(extra, patterns):
    command = json.loads(_required("BIGRABBIT_WAVE_LAUNCH_CMD"))
    assert isinstance(command, list) and command, "BIGRABBIT_WAVE_LAUNCH_CMD must be a JSON array"
    process = subprocess.Popen([*command, *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=STARTUP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate(timeout=10)
        pytest.fail(f"unsupported configuration did not exit within {STARTUP_TIMEOUT_SECONDS}s:\n{output[-6000:]}")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    lowered = output.lower()
    assert process.returncode != 0, f"unsupported configuration started:\n{output[-6000:]}"
    assert not re.search(r"unrecognized arguments|invalid choice|no module named|cuda out of memory"
                         r"|address already in use", lowered), f"launch failed before policy validation:\n{output[-6000:]}"
    for pattern in patterns:
        assert re.search(pattern, lowered), f"missing diagnostic /{pattern}/:\n{output[-6000:]}"


@pytest.mark.parametrize("flags,patterns", [
    (["--batching-policy", "wave", "--moe-backend", "fused"], [r"wave", r"fused|offload|backend"]),
    (["--batching-policy", "wave", "--moe-backend", "offload", "--moe-cache-size", "1"], [r"wave|cache|slots?|capacity|experts?"]),
], ids=["fused-backend", "one-expert-slot"])
def test_explicit_wave_rejects_unsupported_startup(flags, patterns):
    """§2: explicit wave on an unsupported backend or a cache below one expert layer exits before ready."""
    _reject(flags, patterns)
