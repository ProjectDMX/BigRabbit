#!/usr/bin/env python3
"""CPU-only black-box check of HTTP client's logging under stdout backpressure."""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace


REQUESTS = ["anchor", "arrival-0", "arrival-1"]
EVENTS = 24
COHORT = "cpu-stdout-selfcheck"
MODEL = "selfcheck-model"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def start_stub():
    state = SimpleNamespace(
        requests=[], payloads={}, events={}, stats=[], errors=[],
        stream_started=threading.Event(), lock=threading.Lock(),
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/v1/stats":
                self.send_error(404)
                return
            with state.lock:
                serial = len(state.stats) + 1
                payload = {
                    "instance_id": "selfcheck",
                    "speculative": {"windows": {"1": {"windows": serial, "gpu_ms": float(serial)}}},
                    "selfcheck_serial": serial,
                    "selfcheck_blob": "s" * 350_000,
                }
                state.stats.append(payload)
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                require(self.path == "/v1/chat/completions", "unexpected POST path")
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = payload["messages"][-1]["content"]
                first_line = prompt.splitlines()[0]
                require(first_line.startswith("Request ") and first_line.endswith("."), "request label missing")
                request = first_line[len("Request "):-1]
                with state.lock:
                    state.requests.append(request)
                    state.payloads[request] = payload
                    state.events[request] = []
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for index in range(EVENTS):
                    event = {
                        "id": "selfcheck-" + request,
                        "object": "chat.completion.chunk",
                        "model": MODEL,
                        "choices": [{"index": 0, "delta": {
                            "content": f"{request}:{index} ",
                            "reasoning_content": f"step {index}. ",
                        }, "finish_reason": None}],
                    }
                    state.events[request].append({"wall_time": time.time(), "payload": event})
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                    self.wfile.flush()
                    state.stream_started.set()
                    time.sleep(0.03)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception as error:
                state.errors.append(str(error))
                self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state


def run_client(client, output_dir, server, state):
    base_url = f"http://127.0.0.1:{server.server_port}"
    command = [
        sys.executable, str(client), "--base-url", base_url, "--model", MODEL,
        "--families", "prose", "--arrivals", "2", "--interval", "0.06",
        "--anchor-tokens", str(EVENTS), "--arrival-tokens", str(EVENTS),
        "--prefill-paragraphs", "1", "--concurrency", "3", "--timeout", "8",
        "--stats-url", base_url + "/v1/stats", "--stats-interval", "0.02",
        "--trace-output", str(output_dir / "trace.jsonl"), "--cohort", COHORT,
    ]
    (output_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    pause = None
    with (output_dir / "stdout.jsonl").open("wb") as stdout, (output_dir / "stderr.txt").open("wb") as stderr:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr)
        deadline = time.monotonic() + 20
        try:
            while True:
                require(time.monotonic() < deadline, "client did not finish within 20 seconds")
                if pause is None and state.stream_started.is_set():
                    start = time.time()
                    # A large stats record fills the pipe while SSE keeps arriving.
                    time.sleep(0.55)
                    pause = (start, time.time())
                if select.select([process.stdout], [], [], 0.005)[0]:
                    data = os.read(process.stdout.fileno(), 65_536)
                    if not data:
                        break
                    stdout.write(data)
            require(process.wait(timeout=2) == 0, "client exited unsuccessfully; see stderr.txt")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
    require(pause is not None, "stub never began streaming")
    return base_url, pause


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_records(output_dir, state, base_url, pause, expect_blocked):
    require(not state.errors, f"HTTP stub failed: {state.errors}")
    require(state.requests == REQUESTS, f"request order/count changed: {state.requests}")
    stdout = read_records(output_dir / "stdout.jsonl")
    trace = read_records(output_dir / "trace.jsonl")
    require(sum(record["kind"] == "environment" for record in stdout) == 1, "environment record missing/duplicated")
    stats = [record for record in stdout if record["kind"] == "stats"]
    require(len(stats) == len(state.stats) and len(stats) >= 2, "stats records lost/duplicated")
    require([record["payload"] for record in stats] == state.stats, "stats payload changed, reordered or truncated")
    for record in stats:
        require({"wall_time", "family", "delta"} <= record.keys(), "stats fields missing")
        require(record["resolution"] == "interval_aggregate", "stats resolution changed")
    for record in trace:
        request = record["request"]
        require(request in REQUESTS, "unexpected trace request")
        require(record["family"] == "prose" and record["cohort"] == COHORT, "trace context changed")
        require(record["case_id"] == f"{COHORT}/prose/{request}", "trace case_id changed")
        require(record["request_role"] == ("anchor" if request == "anchor" else "arrival"), "trace role changed")
        require(isinstance(record["wall_time"], (int, float)), "trace wall_time missing")

    trace_delays, chunk_delays = [], []
    for request in REQUESTS:
        payload = state.payloads[request]
        require(payload["model"] == MODEL and payload["stream"] is True, "POST model/stream changed")
        require(payload["max_tokens"] == EVENTS and payload["temperature"] == 0, "POST generation parameters changed")
        records = [record for record in trace if record["request"] == request]
        payload_records = [record for record in records if record["kind"] == "request_payload"]
        sse = [record for record in records if record["kind"] == "sse"]
        responses = [record for record in records if record["kind"] == "response_text"]
        require(len(payload_records) == len(responses) == 1, f"{request}: payload/response trace missing or duplicated")
        require(len(records) == EVENTS + 2 and len(sse) == EVENTS, f"{request}: SSE trace lost/duplicated")
        require(payload_records[0]["url"] == base_url + "/v1/chat/completions", "trace URL changed")
        require(payload_records[0]["payload"] == payload, "trace request payload changed")
        require(json.loads(payload_records[0]["request_json"]) == payload, "trace request_json changed")
        events = state.events[request]
        require([record["payload"] for record in sse] == [event["payload"] for event in events], "SSE payload changed/reordered")
        deltas = [event["payload"]["choices"][0]["delta"] for event in events]
        require(responses[0]["response_ids"] == ["selfcheck-" + request], "response ids changed")
        for field in ("content", "reasoning_content"):
            require(responses[0][field] == "".join(delta[field] for delta in deltas), f"response {field} changed")
        logs = [record for record in stdout if record.get("request") == request]
        starts = [record for record in logs if record["kind"] == "request_start"]
        ends = [record for record in logs if record["kind"] == "request_end"]
        chunks = [record for record in logs if record["kind"] == "chunk"]
        require(len(starts) == len(ends) == 1 and len(chunks) == EVENTS, "request/chunk logs lost or duplicated")
        require(ends[0]["chunks"] == EVENTS, "request_end chunk count changed")
        require([record["chunk"] for record in chunks] == list(range(chunks[0]["chunk"], chunks[0]["chunk"] + EVENTS)), "chunk sequence changed")
        for chunk, event, delta, sse_record in zip(chunks, events, deltas, sse):
            require({"family", "wall_time", "gap_ms", "elapsed_ms"} <= chunk.keys(), "chunk fields missing")
            require(chunk["content_characters"] == len(delta["content"]), "chunk content size changed")
            require(chunk["reasoning_characters"] == len(delta["reasoning_content"]), "chunk reasoning size changed")
            trace_delays.append((sse_record["wall_time"] - event["wall_time"]) * 1000)
            chunk_delays.append((chunk["wall_time"] - event["wall_time"]) * 1000)

    paused_events = sum(pause[0] + 0.05 < event["wall_time"] < pause[1] - 0.05
                        for events in state.events.values() for event in events)
    require(paused_events >= 8, "not enough SSE events arrived during stdout pause")
    require(min(trace_delays + chunk_delays) >= -10, "timestamps precede server events")
    trace_max, chunk_max = max(trace_delays), max(chunk_delays)
    if expect_blocked:
        require(trace_max >= 250 or chunk_max >= 250, "old-client logger blocking was not reproduced")
        result = "PASS: CPU logger blocking reproduced"
    else:
        require(max(trace_max, chunk_max) < 150, "SSE receipt timestamps delayed by stdout backpressure")
        result = "PASS: CPU slow-stdout acceptance"
    return {"result": result, "trace_max_delay_ms": round(trace_max, 2),
            "chunk_max_delay_ms": round(chunk_max, 2), "requests": len(state.requests),
            "sse_events": len(trace_delays), "stats_records": len(stats),
            "paused_sse_events": paused_events, "integrity": "complete",
            "scope": "CPU reproduction only; no attribution of earlier GPU differences"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--expect-blocked", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or Path(tempfile.mkdtemp(prefix="http-logger-selfcheck-"))
    output_dir.mkdir(parents=True, exist_ok=True)
    server, state = start_stub()
    try:
        base_url, pause = run_client(args.client, output_dir, server, state)
        (output_dir / "server_events.json").write_text(json.dumps({"pause": pause, "events": state.events}) + "\n")
        result = check_records(output_dir, state, base_url, pause, args.expect_blocked)
        result["output_dir"] = str(output_dir)
        (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return 0
    except (AssertionError, KeyError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        print(f"FAIL: {error}; evidence: {output_dir}", file=sys.stderr)
        return 1
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
