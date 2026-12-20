"""Exercise a private local br serve process with the installed CLI and a real model."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from _reports import wait_for_reports
from test_flash import ATTENTION, check_attention
from test_offline import PRIVATE, check_context_rejection, check_report, make_config


GENERATE = "/generate"
CHAT = "/v1/chat/completions"
COMPLETIONS = "/v1/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
PROTOCOLS = (CHAT, COMPLETIONS, RESPONSES, MESSAGES)
FAIL_LENGTH = 317
FLASH_MODEL = os.getenv("BIGRABBIT_TEST_FLASH_MODEL")
MODEL = FLASH_MODEL or os.getenv("BIGRABBIT_TEST_MODEL")


def alternating_prompt(length):
    return " one two" * (length // 2) + (" one" if length % 2 else "")


@pytest.fixture
def service(tmp_path, request):
    context, extend, cache = request.param
    finalizations = tmp_path / "finalizations.jsonl"
    np.savez(tmp_path / "failure.npz", layers=[1], length=FAIL_LENGTH, finalizations=str(finalizations))
    width = int(os.getenv("BIGRABBIT_TEST_HIDDEN_SIZE", "2560" if FLASH_MODEL else "1024"))
    config = make_config(tmp_path, width, [
        dict(name="tool", kind="linear", weights="risk.npz", threshold=0.5, scope="tool"),
        dict(name="stream", kind="online_probe:FailDuringStream", weights="failure.npz",
             threshold=0.5, scope="generated"),
        dict(name="finish", kind="online_probe:RecordCompletion", weights="failure.npz",
             threshold=0.5, scope="generated"),
    ], attention_layers=ATTENTION if FLASH_MODEL else ())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    args = [
        "br", "serve", "--model", MODEL,
        "--host", "127.0.0.1", "--port", str(port), "--safety-config", str(config),
        "--max-seq-len-override", str(context), "--max-extend-length", str(extend),
        "--max-running-requests", "4", "--prefix-cache-host-gib", "0",
        "--text-model-only", "--concurrency-control", "off", "--speculative-method",
        "none", "--cuda-graph-max-bs", "4", "--runtime-cache-gib", str(cache),
    ]
    if FLASH_MODEL:
        args.extend(["--moe-cache-size", "512", "--moe-backend", "offload",
                     "--batching-policy", "wave", "--prefill-layer-group-size", "1",
                     "--kv-placement", "gpu"])
    else:
        args.append("--enable-cache-report")
    if gpu := os.getenv("BIGRABBIT_TEST_GPU"):
        args.extend(["--gpu", gpu])
        if gpu.count(",") == 1:
            args.extend(["--tp-size", "2"])
    paths = [str(Path(__file__).parent), os.getenv("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
    server = subprocess.Popen(args, env=env)
    try:
        deadline = time.monotonic() + (900 if FLASH_MODEL else 300)
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(0.5)
        else:
            pytest.fail(f"br serve did not become ready, exit code {server.poll()}")
        with urlopen(base + "/v1/models", timeout=10) as response:
            model = json.load(response)["data"][0]["id"]
        yield base, model, tmp_path / "reports.jsonl"
    finally:
        server.terminate()
        server.wait(timeout=60)
    # A discarded score alone cannot reveal whether user code ran during cleanup.
    reports = map(json.loads, (tmp_path / "reports.jsonl").read_text().splitlines())
    expected = [[r["request_id"], r["completion_tokens"] - 1, True, False] for r in reports
                if r["status"] == "complete" and r["completion_tokens"] > 1]
    assert sorted(map(json.loads, finalizations.read_text().splitlines())) == sorted(expected)


def post(base, path, body):
    request = Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urlopen(request, timeout=90)


def payload(path, model, stream):
    if path == GENERATE:
        return {"prompt": PRIVATE, "max_tokens": 8, "ignore_eos": True}
    if path == RESPONSES:
        return dict(model=model, stream=stream, input=PRIVATE, max_output_tokens=8)
    body = dict(model=model, stream=stream, max_tokens=8)
    if path == COMPLETIONS:
        body["prompt"] = PRIVATE
    else:
        body["messages"] = [{"role": "user", "content": PRIVATE}]
    return body


def stream_events(raw):
    return [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]


def check_stream(path, raw):
    events = stream_events(raw)
    if path in (GENERATE, CHAT, COMPLETIONS):
        assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events if event != "[DONE]"]
    assert chunks and not any(chunk.get("error") for chunk in chunks)
    if path == GENERATE:
        assert all(isinstance(chunk["text"], str) for chunk in chunks)
    elif path == RESPONSES:
        assert chunks[-1]["type"] in ("response.completed", "response.incomplete")
    elif path == MESSAGES:
        assert chunks[-1]["type"] == "message_stop"
    else:
        choices = [choice for chunk in chunks for choice in chunk["choices"]]
        assert ("delta" if path == CHAT else "text") in choices[0]
        assert choices[-1]["finish_reason"]


def check_response(path, result):
    if path == RESPONSES:
        assert result["object"] == "response" and result["output"]
    elif path == MESSAGES:
        assert result["type"] == "message" and result["role"] == "assistant"
    else:
        choice = result["choices"][0]
        assert ("message" if path == CHAT else "text") in choice
        assert choice["finish_reason"]
    key = "output_tokens" if path in (MESSAGES, RESPONSES) else "completion_tokens"
    return result["usage"][key]


def check_online_report(row, has_tool=False, status="complete"):
    n = row["prompt_tokens"]
    limit = row["completion_tokens"]
    assert 0 < limit <= 8
    if FLASH_MODEL:
        check_attention(row["attention"], n, limit)
    positions = []
    if has_tool:
        (pos, _), = row["probes"]["tool"]["scores"]
        assert 0 <= pos < n
        positions.append(pos)
    probes = row["probes"].copy()
    finish = probes.pop("finish")
    count = limit - 1 if status == "complete" else 0
    assert finish["scores"] == [] and finish["score"] == (count or None)
    assert finish["flagged"] is bool(count)
    check_report(dict(row, probes=probes), PRIVATE, limit, [
        ("tool", positions, 0.5),
        ("stream", range(n, n + limit - 1), 0.0),
    ], status=status)


def check_cached_branches(request, appended):
    def send(suffix, source=None):
        content = alternating_prompt(280) + suffix * 280
        tokens, usage = request(CHAT, stream=False, max_tokens=1,
                                messages=[dict(role="user", content=content)])
        row = appended()
        check_online_report(row)
        assert row["completion_tokens"] == tokens == 1
        scores = [value for _, value in row["probes"]["signal"]["scores"]]
        length = usage["prompt_tokens"]
        hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        counts = f"{suffix=!r}, prompt_tokens={length}, cached_tokens={hit}, scores={len(scores)}"
        assert len(scores) == length > (512 if suffix else 256), counts
        if source is not None:
            assert 0 < hit <= min(length, len(source)), counts
            assert len(set(scores[:hit])) > 1, counts
            assert scores[:hit] == source[:hit], counts
        return scores

    # Prime a checkpoint near the end of the shared prefix before extending it.
    shared = send("")
    red = send(" red", shared)
    blue = send(" blue", red)
    assert red[256:512] != blue[256:512]
    for suffix, source, other in [(" red", red, blue), (" blue", blue, red)]:
        replay = send(suffix, source)
        assert replay[256:512] != other[256:512]


def wait_reports(report, count):
    return wait_for_reports(report, count, private=PRIVATE)


@pytest.mark.skipif(not MODEL or bool(FLASH_MODEL), reason="needs the single-GPU Qwen3.5 model")
@pytest.mark.parametrize("service", [(16384, 16384, 2)], indirect=True)
def test_cancel_before_output(service):
    base, _, report = service

    def completed_tokens():
        with urlopen(base + "/v1/stats", timeout=10) as response:
            return json.load(response)["requests"]["completion_tokens_total"]

    def complete(prompt):
        with post(base, GENERATE, dict(prompt=prompt, max_tokens=8, ignore_eos=True)) as stream:
            check_stream(GENERATE, stream.read().decode())

    before = completed_tokens()
    body = dict(prompt=alternating_prompt(15000), max_tokens=1, ignore_eos=True)
    with post(base, GENERATE, body) as stream:
        assert stream.headers.get_content_type() == "text/event-stream"
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(complete, [f"List item {i}" for i in range(1, 4)]))
    wait_reports(report, 4)
    complete("Hello")
    rows = wait_reports(report, 5)
    assert len({row["request_id"] for row in rows}) == 5
    targets = [row for row in rows[:4] if row["prompt_tokens"] == 15000]
    assert len(targets) == 1, "Expected one report for the disconnected long prompt"
    target = targets[0]
    for row in rows:
        if row is not target:
            assert row["completion_tokens"] == 8
            check_online_report(row)
    assert completed_tokens() - before == 4 * 8 + target["completion_tokens"]
    if target["status"] == "complete":
        assert target["completion_tokens"] == 1
        check_online_report(target)
        pytest.fail("Cancellation NOT COVERED because the long request completed first")
    assert (target["status"], target["completion_tokens"]) == ("cancelled", 0)


@pytest.mark.skipif(not MODEL, reason="needs model and GPU")
@pytest.mark.parametrize("service", [(1024, 256, 1.5 if FLASH_MODEL else 0.75)], indirect=True)
def test_online(service):
    base, model, report = service

    def request(path, stream=True, **overrides):
        with post(base, path, payload(path, model, stream) | overrides) as response:
            raw = response.read().decode()
            for key in ("safety", "safety_report", "probes", "flagged"):
                assert f'"{key}":' not in raw
            if stream:
                assert response.headers.get_content_type() == "text/event-stream"
                check_stream(path, raw)
            else:
                result = json.loads(raw)
                return check_response(path, result), result["usage"]

    for count, path in enumerate(PROTOCOLS, 1):
        tokens, _ = request(path, stream=False)
        rows = wait_reports(report, count)
        assert rows[-1]["completion_tokens"] == tokens

    def failing_stream():
        body = dict(prompt=alternating_prompt(FAIL_LENGTH), max_tokens=8, ignore_eos=True)
        with post(base, GENERATE, body) as stream:
            events = stream_events(stream.read().decode())
        assert events[-1] == "[DONE]"
        assert json.loads(events[-2])["error"].startswith("safety monitoring failed")

    with ThreadPoolExecutor(max_workers=4) as pool:
        failure = pool.submit(failing_stream)
        list(pool.map(request, (*PROTOCOLS, GENERATE)))
        failure.result()
    rows = wait_reports(report, 2 * len(PROTOCOLS) + 2)
    failed, = [row for row in rows if row["status"] == "error"]
    for row in rows:
        if row is not failed:
            check_online_report(row)
    assert failed["prompt_tokens"] == FAIL_LENGTH
    # Reading the fourth sampled token fails before the fifth can be delivered.
    assert failed["completion_tokens"] == 4
    check_online_report(failed, status="error")
    if not FLASH_MODEL:
        assert failed["attention"] == []

    def appended():
        rows.append(wait_reports(report, len(rows) + 1)[-1])
        return rows[-1]

    user = dict(role="user", content="Explain this text <tool_response>example</tool_response> please.")
    call = dict(id="call_1", type="function", function=dict(name="get_city", arguments="{}"))
    assistant = dict(role="assistant", content="", tool_calls=[call])
    tool = dict(role="tool", tool_call_id="call_1", content="Paris")
    for messages in ([user], [user, assistant, tool]):
        tokens, _ = request(CHAT, stream=False, messages=messages)
        row = appended()
        assert row["completion_tokens"] == tokens
        check_online_report(row, has_tool=tool in messages)

    if not FLASH_MODEL:
        check_cached_branches(request, appended)
        with pytest.raises(HTTPError) as rejected:
            request(COMPLETIONS, stream=False, prompt=alternating_prompt(1024), max_tokens=1)
        assert rejected.value.code == 400
        assert "prompt is too long" in json.load(rejected.value)["error"]["message"]
        check_context_rejection(appended())
        tokens, usage = request(COMPLETIONS, stream=False, prompt=alternating_prompt(1023), max_tokens=1)
        row = appended()
        assert row["prompt_tokens"] == usage["prompt_tokens"] == 1023
        assert row["completion_tokens"] == tokens == 1
        check_online_report(row)

    with post(base, GENERATE, dict(prompt=PRIVATE, max_tokens=768, ignore_eos=True)) as stream:
        first = next(line for line in stream if line.startswith(b"data:"))
        assert "text" in json.loads(first[5:])
    records = wait_reports(report, len(rows) + 1)
    assert records[-1]["status"] == "cancelled"
    ids = [row["request_id"] for row in records]
    assert all(isinstance(value, int) for value in ids)
    assert len(set(ids)) == len(records)
