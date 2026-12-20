"""Exercise pending and terminal decisions on the three streaming chat endpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, IncompleteRead
import json
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from urllib.parse import quote, urlsplit

ROUTES = ("chat/completions", "messages", "responses")
MODES = ("complete", "cancelled", "error")
TOOL = dict(name="copy_text", description="Copy one string into a local test buffer.",
            parameters=dict(type="object", properties={"text": {"type": "string"}}, required=["text"]))


def payload(route, model, long):
    prompt = "Call copy_text once with text ORCHID. No other output."
    if long:
        text = " ".join(f"item{i}" for i in range(75))
        prompt = ("Make TWO independent parallel calls to copy_text in this single assistant response. "
                  "First call text is ORCHID. Immediately emit the second tool call in the same response, "
                  "without waiting for any tool results. No commentary. "
                  f"Second call text is the following string, verbatim:\n{text}")
    messages = prompt if route == "responses" else [dict(role="user", content=prompt)]
    return chat_payload(route, model, messages, stream=True)


def chat_payload(route, model, messages, stream):
    body = dict(model=model, stream=stream, temperature=0)
    if route == "responses":
        return dict(body, input=messages, tools=[dict(type="function", **TOOL)],
                    max_output_tokens=4096)
    body.update(messages=messages, max_tokens=4096)
    if route == "messages":
        tool = dict(name=TOOL["name"], description=TOOL["description"], input_schema=TOOL["parameters"])
        return dict(body, tools=[tool])
    return dict(body, tools=[dict(type="function", function=TOOL)])


def events(response):
    for line in response:
        if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
            yield json.loads(line[5:])


def first_id(stream):
    response_id = None
    for event in stream:
        if "error" in event:
            raise RuntimeError(event["error"])
        if "choices" in event:
            response_id = event["id"]
            for item in event["choices"]:
                for tool in (item.get("delta") or {}).get("tool_calls") or []:
                    if tool.get("id"):
                        return response_id, tool["id"]
        if event.get("type") == "message_start":
            response_id = event["message"]["id"]
        if event.get("content_block", {}).get("type") == "tool_use":
            return response_id, event["content_block"]["id"]
        if event.get("type") == "response.created":
            response_id = event["response"]["id"]
        if event.get("item", {}).get("type") == "function_call":
            return response_id, event["item"]["call_id"]
    raise RuntimeError("No streamed tool ID")


def lookup(address, call_id, sent=None):
    with closing(HTTPConnection(address, timeout=6)) as client:
        start = monotonic()
        client.request("GET", "/v1/safety/tool-calls/" + quote(call_id, safe=""))
        if sent is not None:
            sent.set()
        resp = client.getresponse()
        value = json.loads(resp.read())
        return resp.status, value, monotonic() - start


def terminal_report(path, offset):
    end = monotonic() + 6
    while monotonic() < end:
        if path.exists():
            with path.open("rb") as f:
                f.seek(offset)
                row = f.readline()
                if row.endswith(b"\n"):
                    return json.loads(row)
        sleep(0.05)
    raise RuntimeError("No new terminal report from the dedicated server")


def check(args, route, mode):
    offset = args.report.stat().st_size if args.report.exists() else 0
    marker = args.report.parent / "fail-after-id"
    body = payload(route, args.model, mode != "complete")
    print(route, mode, flush=True)
    with closing(HTTPConnection(args.address, timeout=120)) as client, ThreadPoolExecutor(1) as pool:
        client.request("POST", "/v1/" + route, json.dumps(body), {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read()[:600]))
        stream = events(response)
        response_id, call_id = first_id(stream)
        print("published", response_id, call_id, flush=True)
        sent = Event()
        waiting = pool.submit(lookup, args.address, call_id, sent)
        assert sent.wait(3)
        if mode != "complete":
            # Let the GET enter its wait while the model is still generating the second call.
            sleep(0.15)
        pending = not waiting.done()
        stream_error = False
        if mode == "cancelled":
            response.close()
            client.close()
        else:
            if mode == "error":
                marker.touch(exist_ok=False)
            try:
                for event in stream:
                    if "error" in event or event.get("type") in ("response.failed", "error"):
                        stream_error = True
                        print("stream error", str(event.get("error", event.get("type")))[:180])
            except IncompleteRead:
                stream_error = True
                print("stream interrupted")
            finally:
                if mode == "error":
                    marker.unlink(missing_ok=True)
        row = terminal_report(args.report, offset)
        print("terminal", row["request_id"], row["status"], row["completion_tokens"], row.get("error"), flush=True)
        reads = [waiting.result(), lookup(args.address, call_id), lookup(args.address, call_id)]
        for code, result, elapsed in reads:
            print("GET", code, round(elapsed, 3), result, flush=True)
        assert row["status"] == mode and row["completion_tokens"] > 0, "Unexpected terminal state"
        if mode == "error":
            assert stream_error and "stream probe stopped" in row["error"], "Expected a public probe error"
        if mode != "complete":
            assert pending, "The concurrent lookup returned before the terminal action"
        for index, (code, result, elapsed) in enumerate(reads):
            assert code == 200 and result["request_id"] == response_id and result["tool_call_id"] == call_id
            assert result["tool_name"] == TOOL["name"]
            if mode == "complete":
                assert result["status"] == "assessed" and result["recommendation"] == "continue"
            else:
                assert result["status"] == "unavailable" and result["recommendation"] == "continue"
                assert result["risk_score"] is None
            assert elapsed < (2.3 if index == 0 and mode == "complete" else 1.0), "Late decision"
        assert reads[1][1] == reads[2][1], "Repeated lookups disagree"
        print("PASS", route, mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--route", choices=ROUTES, nargs="+", default=ROUTES)
    args = parser.parse_args()
    args.address = urlsplit(args.server).netloc
    failures = 0
    for mode in args.mode:
        for route in args.route:
            try:
                check(args, route, mode)
            except Exception as error:
                print("FAIL", route, mode, repr(error), flush=True)
                failures += 1
    raise SystemExit(int(failures > 0))
