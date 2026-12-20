"""HTTP and CLI checks for the metrics documented in docs/monitoring.md and docs/cli.md."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

import requests

PACKAGE = os.environ.get("BR_METRICS_PACKAGE", str(Path(__file__).resolve().parents[3] / "python"))
PYTHON = os.environ.get("BR_METRICS_PYTHON", sys.executable)
# Client-side extras such as textual for `br monitor`, when the interpreter lacks them.
CLIENT_PATH = os.pathsep.join(filter(None, (PACKAGE, os.environ.get("BR_METRICS_EXTRA_PYTHONPATH"))))
THINKING_OFF = os.environ.get("BR_METRICS_THINKING_OFF", "1") == "1"

CHAT, COMPLETIONS, RESPONSES, MESSAGES = "chat/completions", "completions", "responses", "messages"
PROTOCOLS = (CHAT, COMPLETIONS, RESPONSES, MESSAGES)
THINKING = {CHAT: {"chat_template_kwargs": {"enable_thinking": False}},
            RESPONSES: {"reasoning": {"effort": "none"}},
            MESSAGES: {"thinking": {"type": "disabled"}}}
COUNT_TASK = "Count from 1 to 500 in digits, separated by commas. Output nothing else."
# One tag per pytest session, so two servers can be given byte-identical prompts.
SESSION_TAG = uuid.uuid4().hex[:8]
COLORS = ("amber", "cobalt", "crimson", "ivory", "jade", "ochre", "violet")


def document(tag, sentences):
    """A prompt whose first token is unique to `tag`, about 15 tokens per sentence."""
    lines = (f"Line {i}: the {COLORS[i % 7]} lantern rests beside stone {i * 7 % 113}."
             for i in range(sentences))
    return f"{tag} reference.\n" + " ".join(lines)


def get(base, path, **params):
    response = requests.get(base + path, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def stats(base):
    return get(base, "/v1/stats")


def engine_total(snapshot):
    return snapshot["requests"]["engine_output_tokens_total"] or 0


def released_total(snapshot):
    return snapshot["requests"]["completion_tokens_total"]


def delta(after, before, *path):
    """Counter growth; a missing parent (engine null before its first report) counts as 0, as at ready."""
    a, b = after, before
    for key in path:
        a, b = (a or {}).get(key), (b or {}).get(key)
    return (a or 0) - (b or 0)


def end_cursor(base):
    _, cursor = new_records(base, 0)
    return cursor


def new_records(base, since):
    """monitoring.md: "Poll with the returned cursor for subsequent records."""
    entries, cursor = [], since
    while True:
        page = get(base, "/v1/requests", since=cursor, limit=100)
        entries += page["entries"]
        if not page["entries"] or page["next_cursor"] == cursor:
            return entries, page["next_cursor"]
        cursor = page["next_cursor"]


def drain(base, timeout=180):
    """Wait until no request is active and the engine's idle report has arrived.

    monitoring.md `engine`: "sent about once a second while it works and once when it goes idle".
    """
    deadline = time.monotonic() + timeout
    last, since = object(), time.monotonic()
    while time.monotonic() < deadline:
        s = stats(base)
        key = (s["engine"] or {}).get("sample_time_s")
        if key != last or s["requests"]["active"]:
            last, since = key, time.monotonic()
        elif time.monotonic() - since >= 2.0:
            return s
        time.sleep(0.25)
    raise AssertionError("server did not drain")


class Poller:
    """Collect (client monotonic time, /v1/stats) pairs in the background."""

    def __init__(self, base, period=0.25):
        self.base, self.period, self.samples = base, period, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append((time.monotonic(), stats(self.base)))
            except requests.RequestException:
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def body(api, model, text, max_tokens, stream, history=()):
    if api == COMPLETIONS:
        payload = {"model": model, "prompt": text, "max_tokens": max_tokens}
    else:
        messages = [*history, {"role": "user", "content": text}]
        if api == RESPONSES:
            payload = {"model": model, "input": messages, "max_output_tokens": max_tokens}
        else:
            payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if THINKING_OFF:
            payload.update(THINKING[api])
    payload.update(stream=stream, temperature=0)
    if stream and api in (CHAT, COMPLETIONS):
        payload["stream_options"] = {"include_usage": True}
    return payload


@dataclass
class Reply:
    api: str
    stream: bool
    status: int
    id: str = None
    usage: dict = None
    text: str = ""
    error: dict = None
    sent: float = 0.0
    first: float = None  # client monotonic time of the first generated delta
    done: float = 0.0

    @property
    def halted(self):
        return self.error is not None and "safety_halted" in json.dumps(self.error)


def _text(api, data):
    if api == CHAT:
        message = data["choices"][0]["message"]
        return (message.get("content") or "") + (message.get("reasoning_content") or "")
    if api == COMPLETIONS:
        return data["choices"][0]["text"] or ""
    if api == RESPONSES:
        return "".join(p.get("text") or "" for item in data.get("output", []) for p in item.get("content") or [])
    return "".join(p.get("text") or p.get("thinking") or "" for p in data.get("content", []))


def _event(api, ev):
    """Return (delta text, response id, usage, error) of one stream event."""
    if api in (CHAT, COMPLETIONS):
        key = ("content", "reasoning_content") if api == CHAT else None
        choices = ev.get("choices") or []
        if api == CHAT:
            text = "".join((c.get("delta") or {}).get(k) or "" for c in choices for k in key)
        else:
            text = "".join(c.get("text") or "" for c in choices)
        # monitoring.md: usage comes "in a final chunk with empty `choices`".
        assert not (ev.get("usage") and choices), ev
        return text, ev.get("id"), ev.get("usage"), ev.get("error")
    kind = ev.get("type", "")
    if api == RESPONSES:
        response = ev.get("response") or {}
        text = ev.get("delta") if kind.endswith(".delta") and isinstance(ev.get("delta"), str) else ""
        # monitoring.md: Responses usage arrives in response.completed (or response.incomplete/response.failed).
        final = kind in ("response.completed", "response.incomplete", "response.failed")
        usage = response.get("usage") if final else None
        error = response.get("error") if kind == "response.failed" else ev.get("error")
        return text, response.get("id"), usage, error
    if kind == "message_start":
        # monitoring.md: "message_start carries zero counts"; the final usage is in message_delta.
        return "", ev["message"]["id"], None, None
    if kind == "message_delta":
        return "", None, ev.get("usage"), None
    if kind == "content_block_delta":
        d = ev["delta"]
        return d.get("text") or d.get("thinking") or d.get("partial_json") or "", None, None, None
    return "", None, None, ev.get("error") if kind == "error" else None


def call(base, api, payload):
    sent = time.monotonic()
    stream = payload.get("stream", False)
    response = requests.post(f"{base}/v1/{api}", json=payload, stream=stream,
                             headers={"anthropic-version": "2023-06-01"}, timeout=(10, 900))
    reply = Reply(api, stream, response.status_code, sent=sent)
    if not stream or response.status_code != 200:
        data = response.json()
        reply.done = time.monotonic()
        reply.id, reply.usage = data.get("id"), data.get("usage")
        if response.status_code >= 400 or data.get("error"):
            reply.error = data.get("error") or data
        else:
            reply.text = _text(api, data)
            reply.first = reply.done if reply.text else None
        return reply
    for raw in response.iter_lines():
        if not raw.startswith(b"data:") or raw[5:].strip() == b"[DONE]":
            continue
        text, rid, usage, error = _event(api, json.loads(raw[5:]))
        if text and reply.first is None:
            reply.first = time.monotonic()
        reply.text += text
        reply.id = reply.id or rid
        if usage:
            assert reply.usage is None, ("usage arrived twice", reply.usage, usage)
            reply.usage = usage
        reply.error = reply.error or error
    reply.done = time.monotonic()
    return reply


def stream_until(base, api, payload, should_cancel, timeout=300):
    """Stream on a raw socket and close it as soon as should_cancel() is true.

    Returns (HTTP status, raw bytes, cancelled). cancelled is False when the server finished first.
    """
    url = urlsplit(base)
    data = json.dumps(payload).encode()
    head = (f"POST /v1/{api} HTTP/1.1\r\nHost: {url.netloc}\r\nContent-Type: application/json\r\n"
            f"anthropic-version: 2023-06-01\r\nContent-Length: {len(data)}\r\n\r\n")
    sock = socket.create_connection((url.hostname, url.port), timeout=10)
    raw, cancelled = b"", False
    try:
        sock.sendall(head.encode() + data)
        sock.settimeout(0.2)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                chunk = None
            if chunk == b"" or b"[DONE]" in raw:
                break
            raw += chunk or b""
            if should_cancel():
                cancelled = True
                break
    finally:
        sock.close()
    status = int(raw.split(b" ", 2)[1]) if raw.startswith(b"HTTP/") else None
    return status, raw, cancelled


def ctl(base, *args, as_json=False, timeout=120):
    command = [PYTHON, "-m", "bigrabbit.cli", "ctl", "--base-url", base, *(["--json"] if as_json else []), *args]
    env = {**os.environ, "PYTHONPATH": CLIENT_PATH}
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)


def ctl_popen(base, *args, as_json=False):
    command = [PYTHON, "-m", "bigrabbit.cli", "ctl", "--base-url", base, *(["--json"] if as_json else []), *args]
    env = {**os.environ, "PYTHONPATH": CLIENT_PATH, "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def json_documents(text):
    decoder, docs, i = json.JSONDecoder(), [], 0
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i == len(text):
            return docs
        doc, i = decoder.raw_decode(text, i)
        docs.append(doc)


UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}
SIZE = r"[\d.]+ (?:B|KiB|MiB|GiB|TiB)"


def size(text):
    number, unit = text.split()
    return float(number) * UNITS[unit]


def same_size(printed, actual):
    """A printed one-decimal size matches the byte count it formats."""
    unit = UNITS[printed.split()[1]]
    return abs(size(printed) - actual) <= 0.051 * unit


def close(a, b, rel=1e-3, abs_tol=0.051):
    return a is not None and math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def check_rate(rate, numerator, seconds):
    """A phase with zero elapsed time has no measured rate."""
    if not seconds:
        assert rate is None, (rate, numerator, seconds)
    else:
        assert close(rate, numerator / seconds), (rate, numerator, seconds)


RECORD_KEYS = {"ts", "method", "path", "status", "model", "stream", "outcome", "error", "duration_ms", "ttft_ms",
               "decode_ms", "decode_tps", "prefill_tokens", "prefill_ms", "prefill_tps", "prefill_compute_tps", "id", "client_id",
               "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "engine", "engine_pending"}


def check_record(record, reply=None):
    """Check the request fields and the order of engine, frontend and client events."""
    assert RECORD_KEYS <= record.keys(), RECORD_KEYS - record.keys()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["ts"]), record["ts"]
    # monitoring.md: duration_ms, ttft_ms "Integer ms"; ttft_ms "null without output".
    assert isinstance(record["duration_ms"], int) and isinstance(record["ttft_ms"], (int, type(None))), record
    engine = record["engine"] or {}
    # monitoring.md engine_pending: "True only while an engine report can still arrive"; a finished request with
    # its engine report is no longer pending.
    assert isinstance(record["engine_pending"], bool) and not (record["engine"] and record["engine_pending"]), record
    first, ttft, total = engine.get("first_token_ms"), record["ttft_ms"], record["duration_ms"]
    if first is not None and ttft is not None:
        assert first <= ttft + 1, record
    if ttft is not None:
        assert ttft <= total + 1, record
    if reply is not None:
        # monitoring.md: "A client's own first-delta time comes after these."
        if reply.first is not None and ttft is not None:
            assert (reply.first - reply.sent) * 1000 >= ttft - 1, (reply.first - reply.sent, record)
        assert (reply.done - reply.sent) * 1000 >= total - 1, (reply.done - reply.sent, record)


def by_id(records):
    return {r["id"]: r for r in records if r["id"] is not None}


def line_numbers(pattern, line):
    match = re.search(pattern, line)
    assert match, (pattern, line)
    return match.groups()
