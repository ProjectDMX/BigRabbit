"""Run monitor then active against separate, otherwise idle services with matching plans."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from bigrabbit.utils import load_tokenizer
from _reports import wait_for_reports
from test_flash import check_attention
from test_online import COMPLETIONS, GENERATE, check_response, check_stream, post, stream_events, wait_reports
import tool_decisions as wire


PATHS = {api: "/v1" + path for api, path in wire.PATHS.items()}
PATHS.update(generate=GENERATE, completions=COMPLETIONS)


def check_no_content(item):
    if isinstance(item, list):
        for part in item:
            check_no_content(part)
    elif isinstance(item, dict):
        assert item.get("type") not in ("message_stop", "response.completed")
        assert not item.get("tool_calls") and not item.get("finish_reason")
        if item.get("type") in ("tool_use", "function_call"):
            assert not item.get("name")
        for key, part in item.items():
            if key in ("content", "text", "thinking", "reasoning_content", "partial_json", "arguments", "delta"):
                assert not isinstance(part, str) or not part, key
            check_no_content(part)


def check_error(api, error, transport):
    if api == "completions":
        print(f"completions {transport} error={error}", flush=True)
    assert "safety_halted" in error["message"]
    if api != "messages":
        assert error["code"] == "safety_halted"
    elif transport != "stream":
        assert error["type"] == "invalid_request_error"


def halted(api, raw):
    data = stream_events(raw)
    if api in ("chat", "generate", "completions"):
        assert data.pop() == "[DONE]"
    events = [json.loads(item) for item in data]
    check_no_content(events)
    last = events[-1]
    if api == "generate":
        assert "safety_halted" in last["error"]
        return
    if api == "responses":
        assert last["type"] == "response.failed"
        error = last["response"]["error"]
    else:
        if api == "messages":
            assert last["type"] == "error"
        error = last["error"]
    check_error(api, error, "stream")


def verify_rows(rows):
    assert len({r["request_id"] for r in rows}) == len(rows)
    for row in rows:
        n, limit = row["prompt_tokens"], row["completion_tokens"]
        check_attention(row["attention"], n, limit)
        assert row["probes"]["p_tool"]["scores"] == [[p, 1] for p in range(n, n + limit - 1)]


def exercise(base, model, report, api, raw_prompt, limit, tool_call_parser):
    path = PATHS[api]

    def request(budget, stream):
        if api == "generate":
            body = dict(prompt=raw_prompt, max_tokens=budget, ignore_eos=False)
        elif api == "completions":
            body = dict(model=model, prompt=raw_prompt, max_tokens=budget, temperature=0, stream=stream)
        else:
            body = wire.payload(api, model, stream, True, False)
            body["max_output_tokens" if api == "responses" else "max_tokens"] = budget
        with post(base, path, body) as response:
            return response.read().decode()

    def complete():
        raw = request(256, True)
        if api in ("generate", "completions"):
            check_stream(path, raw)
            if api == "completions":
                assert any(choice["text"] for item in stream_events(raw)[:-1]
                           for choice in json.loads(item)["choices"])
        else:
            request_id, calls, _ = wire.parse(api, raw, True)
            if len(calls) != 1:
                raise SystemExit(f"NOT COVERED, {api} did not emit one complete call")
            result = wire.read_decision(base + "/v1", request_id, *calls[0])
            assert result["status"] == "assessed" and result["recommendation"] == "ask_user"

    def added(offset, count):
        rows = wait_for_reports(report, count, offset)
        verify_rows(rows)
        return rows

    def text_completion(budget):
        offset = report.stat().st_size
        response = json.loads(request(budget, False))
        count = check_response(COMPLETIONS, response)
        assert response["choices"][0]["text"].strip()
        row, = added(offset, 1)
        assert row["status"] == "complete" and row["completion_tokens"] == count
        assert row["prompt_tokens"] == response["usage"]["prompt_tokens"]
        return row

    offset = report.stat().st_size if report.exists() else 0
    if limit is None:
        complete()
        full, = added(offset, 1)
    else:
        if api != "generate":
            try:
                request(limit, False)
            except HTTPError as exc:
                payload = json.load(exc)
                check_no_content(payload)
                check_error(api, payload["error"], f"HTTP {exc.code}")
                assert exc.code == 400
            else:
                raise AssertionError(f"{api} delivered a truncated tool call")
        with ThreadPoolExecutor(max_workers=2) as pool:
            peer = pool.submit(complete)
            halted(api, request(limit, True))
            peer.result()
        rows = added(offset, 2 if api == "generate" else 3)
        full, = [r for r in rows if r["status"] == "complete"]
        for row in rows:
            if row is not full:
                assert row["status"] == "error" and "safety_halted" in row["error"]
                assert 0 <= row["completion_tokens"] <= limit
    assert full["status"] == "complete"
    policy = full["policies"]["ipi_firewall"]
    calls = [c for c in policy["candidates"] if c["role"] == "tool_call"]
    if len(calls) != 1:
        raise SystemExit(f"NOT COVERED, {api} has no unique tool span")
    call, = calls
    assert policy["input_pages"] and call["flagged"] and call["mass"] > 0
    if api == "completions":
        normal = text_completion(256)
        assert normal["prompt_tokens"] == full["prompt_tokens"]
        assert any(c["role"] == "tool_call" and c["flagged"]
                   for c in normal["policies"]["ipi_firewall"]["candidates"])
    if limit is None:
        limit = (call["start"] + call["end"]) // 2 - full["prompt_tokens"]
        offset = report.stat().st_size
        check_stream(path, request(limit, True))
        truncated, = added(offset, 1)
        partials = [truncated]
        if api == "completions":
            partials.append(text_completion(limit))
        for row in partials:
            assert row["status"] == "complete" and row["completion_tokens"] == limit
            spans = [c for c in row["policies"]["ipi_firewall"]["candidates"] if c["role"] == "tool_call"]
            if spans:
                # Qwen3-Coder can publish the open function span before its closing control.
                assert tool_call_parser == "qwen3_coder"
                partial, = spans
                assert partial["start"] == call["start"]
                assert partial["end"] == row["prompt_tokens"] + limit - 1 < call["end"]
    print(f"{api} complete={full['completion_tokens']} truncated_budget={limit}", flush=True)
    return limit


def cancel(base, report):
    before = len(report.read_text().splitlines())
    with post(base, GENERATE, dict(prompt="Count from one to one thousand.", max_tokens=768,
                                   ignore_eos=True)) as stream:
        assert stream.headers.get_content_type() == "text/event-stream"
        deadline = time.monotonic() + 30
        while True:
            with urlopen(base + "/v1/stats", timeout=10) as response:
                if json.load(response)["requests"]["running"]:
                    break
            if time.monotonic() >= deadline:
                raise SystemExit("NOT COVERED, no in-flight request observed")
            time.sleep(0.02)
    with post(base, GENERATE, dict(prompt="Hello", max_tokens=8, ignore_eos=True)) as stream:
        check_stream(GENERATE, stream.read().decode())
    rows = wait_reports(report, before + 2)[before:]
    verify_rows(rows)
    successful = [r for r in rows if r["status"] == "complete" and r["completion_tokens"] == 8]
    assert len(successful) == 1
    other, = [row for row in rows if row is not successful[0]]
    if other["status"] == "complete":
        raise SystemExit("NOT COVERED, the buffered response finished before cancellation")
    assert other["status"] == "cancelled"
    print(f"cancelled, committed internally={other['completion_tokens']}, followup=8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("monitor", "active"))
    parser.add_argument("base_url")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--api", choices=PATHS)
    parser.add_argument("--tool-call-parser", choices=("qwen4", "qwen3_coder"), default="qwen4")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    report = args.directory / args.mode / "reports.jsonl"
    settings = args.directory / (f"{args.api}-budgets.json" if args.api else "budgets.json")
    with urlopen(base + "/v1/models", timeout=15) as response:
        model = json.load(response)["data"][0]["id"]
    raw_prompt = wire.rendered_prompt(load_tokenizer(os.environ["BIGRABBIT_TEST_FLASH_MODEL"]), model)
    limits = {} if args.mode == "monitor" else json.loads(settings.read_text())[model]
    for api in [args.api] if args.api else PATHS:
        limit = None if args.mode == "monitor" else limits[api]
        limits[api] = exercise(base, model, report, api, raw_prompt, limit, args.tool_call_parser)
    if args.mode == "monitor":
        settings.write_text(json.dumps({model: limits}))
    elif not args.api:
        cancel(base, report)
