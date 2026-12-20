"""HTTP-only monitoring acceptance tests against an otherwise idle model server."""

import argparse
import concurrent.futures
import json
import math
import sys
import time
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path

CONFIG = None
OBSERVATIONS = []
OUTCOMES = ("successful", "rejected", "failed", "cancelled")
TOKEN_FIELDS = ("prompt_tokens_total", "cached_prompt_tokens_total",
                "prefill_tokens_total", "completion_tokens_total")
PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages",
         "/v1/responses", "/generate")


def open_http(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        CONFIG.base_url.rstrip("/") + path, data=data,
        headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(request, timeout=CONFIG.timeout)
    except urllib.error.HTTPError as error:
        return error


def http_json(path, body=None):
    with open_http(path, body) as response:
        return response.status, json.loads(response.read())


def sse_events(response):
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                value = "\n".join(data)
                yield value if value == "[DONE]" else json.loads(value)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        value = "\n".join(data)
        yield value if value == "[DONE]" else json.loads(value)


def generation_body(path, prompt, stream=False, max_tokens=5):
    if path == "/generate":
        return {"prompt": prompt, "max_tokens": max_tokens, "ignore_eos": True}
    body = {"model": CONFIG.model, "stream": stream}
    if path in ("/v1/chat/completions", "/v1/messages"):
        body.update(messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens)
    elif path == "/v1/completions":
        body.update(prompt=prompt, max_tokens=max_tokens)
    else:
        body.update(input=prompt, max_output_tokens=max_tokens)
    return body


def usage_counts(payload):
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        return usage["prompt_tokens"], usage["completion_tokens"]
    if "input_tokens" in usage and "output_tokens" in usage:
        # Anthropic reports reused input separately from newly processed input.
        prompt = usage["input_tokens"] + usage.get("cache_read_input_tokens", 0)
        prompt += usage.get("cache_creation_input_tokens", 0)
        return prompt, usage["output_tokens"]
    return None


def text_event_count(events):
    count = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        text = event.get("text")
        delta = event.get("delta")
        if isinstance(delta, str):
            text = text or delta
        elif isinstance(delta, dict):
            text = text or delta.get("text") or delta.get("thinking")
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            text = text or choice.get("text") or delta.get("content") or delta.get("reasoning_content")
        count += bool(text)
    return count


def stream_errors(events):
    return [event for event in events if isinstance(event, dict)
            and (event.get("error") or event.get("type") == "error")]


class MonitoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if CONFIG is None:
            raise unittest.SkipTest("Pass --base-url to this script")

    def stats(self):
        status, result = http_json("/v1/stats")
        self.assertEqual(status, 200)
        requests = result["requests"]
        for key in (*OUTCOMES, "completed", "active", "queued", "running",
                    *TOKEN_FIELDS):
            self.assertIsInstance(requests[key], int, key)
            self.assertGreaterEqual(requests[key], 0, key)
        self.assertEqual(requests["completed"], sum(requests[k] for k in OUTCOMES))
        self.assertEqual(requests["active"], requests["queued"] + requests["running"])
        return result

    def records(self, since=0):
        status, page = http_json(f"/v1/requests?since={since}&limit=512")
        self.assertEqual(status, 200)
        self.assertIsInstance(page["entries"], list)
        self.assertLessEqual(len(page["entries"]), 512)
        self.assertIsInstance(page["next_cursor"], int)
        self.assertGreaterEqual(page["next_cursor"], since)
        return page

    def wait_idle(self):
        deadline = time.monotonic() + CONFIG.timeout
        while True:
            result = self.stats()
            if result["requests"]["active"] == 0:
                return result
            self.assertLess(time.monotonic(), deadline, "engine did not become idle")
            time.sleep(0.05)

    def wait_records(self, cursor, count=1):
        deadline = time.monotonic() + CONFIG.timeout
        while True:
            entries = self.records(cursor)["entries"]
            if len(entries) >= count:
                self.assertEqual(len(entries), count,
                                 "request recorded twice or server has competing clients")
                return entries
            self.assertLess(time.monotonic(), deadline, "missing HTTP request record")
            time.sleep(0.05)

    def assert_record(self, entry, path, status, outcome, stream):
        for key in ("ts", "method", "path", "status", "model", "duration_ms",
                    "ttft_ms", "prompt_tokens", "completion_tokens", "stream",
                    "error", "outcome", "cached_prompt_tokens"):
            self.assertIn(key, entry)
        self.assertEqual(entry["method"], "POST")
        self.assertEqual(entry["path"], path)
        self.assertEqual(entry["status"], status)
        self.assertEqual(entry["outcome"], outcome)
        self.assertEqual(entry["stream"], stream)
        self.assertGreaterEqual(entry["duration_ms"], 0)
        for key in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens"):
            self.assertIsInstance(entry[key], int, key)
            self.assertGreaterEqual(entry[key], 0, key)
        self.assertLessEqual(entry["cached_prompt_tokens"], entry["prompt_tokens"])
        if entry["completion_tokens"]:
            self.assertIsNotNone(entry["ttft_ms"])
            self.assertGreaterEqual(entry["ttft_ms"], 0)
            self.assertLessEqual(entry["ttft_ms"], entry["duration_ms"] + 1)
        else:
            self.assertIsNone(entry["ttft_ms"])

    def generate(self, path, prompt="Write the word hello.", stream=False, max_tokens=5):
        body = generation_body(path, prompt, stream, max_tokens)
        with open_http(path, body) as response:
            status = response.status
            if stream or path == "/generate":
                payload = list(sse_events(response))
                self.assertTrue(payload, "empty event stream")
                errors = stream_errors(payload)
                self.assertEqual(errors, [], errors)
                if path == "/generate":
                    self.assertEqual(payload[-1], "[DONE]")
            else:
                payload = json.loads(response.read())
        self.assertEqual(status, 200, payload)
        return status, payload

    def assert_outcome_delta(self, before, after, outcome, count=1):
        for key in OUTCOMES:
            self.assertEqual(after["requests"][key] - before["requests"][key],
                             count if key == outcome else 0, key)
        self.assertEqual(after["requests"]["completed"] - before["requests"]["completed"], count)

    def test_01_success_tokens_and_endpoint_records(self):
        """Each supported HTTP mode records once, with engine totals matching usage."""
        for path in PATHS:
            for stream in ((True,) if path == "/generate" else (False, True)):
                with self.subTest(path=path, stream=stream):
                    before = self.wait_idle()
                    cursor = self.records()["next_cursor"]
                    status, payload = self.generate(path, stream=stream)
                    entry = self.wait_records(cursor)[0]
                    after = self.wait_idle()
                    self.assert_record(entry, path, status, "successful", stream)
                    self.assertEqual(entry["model"], CONFIG.model)
                    self.assertGreater(entry["prompt_tokens"], 0)
                    self.assertGreater(entry["completion_tokens"], 0)
                    self.assertLessEqual(entry["completion_tokens"], 5)
                    self.assert_outcome_delta(before, after, "successful")
                    for total, record in (("prompt_tokens_total", "prompt_tokens"),
                                          ("cached_prompt_tokens_total", "cached_prompt_tokens"),
                                          ("completion_tokens_total", "completion_tokens")):
                        self.assertEqual(after["requests"][total] - before["requests"][total],
                                         entry[record], total)
                    self.assertGreaterEqual(after["requests"]["prefill_tokens_total"],
                                            before["requests"]["prefill_tokens_total"])
                    if not stream:
                        usage = usage_counts(payload)
                        self.assertIsNotNone(usage, payload)
                        self.assertEqual(usage, (entry["prompt_tokens"], entry["completion_tokens"]))
                    observation = {"case": "successful", "record": entry}
                    if stream:
                        observation["text_event_count"] = text_event_count(payload)
                    OBSERVATIONS.append(observation)

    def test_02_invalid_inputs_are_rejected_once(self):
        """Missing fields and invalid token limits reject without engine work."""
        for path in PATHS:
            invalid = generation_body(path, "Say hello.")
            invalid["max_output_tokens" if path == "/v1/responses" else "max_tokens"] = "invalid"
            for body in ({}, invalid):
                with self.subTest(path=path, body=body):
                    before = self.wait_idle()
                    cursor = self.records()["next_cursor"]
                    with open_http(path, body) as response:
                        status = response.status
                        stream = "text/event-stream" in response.headers.get("Content-Type", "")
                        response.read()
                    self.assertGreaterEqual(status, 400)
                    self.assertLess(status, 500)
                    entry = self.wait_records(cursor)[0]
                    after = self.wait_idle()
                    self.assert_record(entry, path, status, "rejected", stream)
                    self.assert_outcome_delta(before, after, "rejected")
                    for key in TOKEN_FIELDS:
                        self.assertEqual(after["requests"][key], before["requests"][key], key)
                    self.assertEqual(entry["prompt_tokens"], 0)
                    self.assertEqual(entry["completion_tokens"], 0)
                    OBSERVATIONS.append({"case": "rejected", "record": entry})

    def test_03_repeated_prefix_accounting(self):
        """Full input remains counted when cache reuse reduces actual prefill work."""
        prompt = (f"Document {uuid.uuid4()}. "
                  + "A small brown rabbit lives beside the quiet river. " * 64
                  + "Reply with one word.")
        entries = []
        for _ in range(2):
            before = self.wait_idle()
            cursor = self.records()["next_cursor"]
            self.generate("/v1/chat/completions", prompt=prompt, max_tokens=3)
            entry = self.wait_records(cursor)[0]
            after = self.wait_idle()
            for total, key in (("prompt_tokens_total", "prompt_tokens"),
                               ("cached_prompt_tokens_total", "cached_prompt_tokens")):
                self.assertEqual(after["requests"][total] - before["requests"][total], entry[key])
            prefill = after["requests"]["prefill_tokens_total"] - before["requests"]["prefill_tokens_total"]
            self.assertGreaterEqual(prefill, entry["prompt_tokens"] - entry["cached_prompt_tokens"])
            entries.append(entry)
            OBSERVATIONS.append({"case": "cache_repeat", "record": entry, "prefill_delta": prefill})
        self.assertEqual(entries[0]["prompt_tokens"], entries[1]["prompt_tokens"])
        if CONFIG.require_cache:
            self.assertGreater(entries[1]["cached_prompt_tokens"], entries[0]["cached_prompt_tokens"])

    def test_04_cancelled_stream_retains_partial_work(self):
        """Disconnect after output is cancelled even though HTTP headers said 200."""
        before = self.wait_idle()
        cursor = self.records()["next_cursor"]
        path = "/generate"
        body = generation_body(path, "List the numbers from one to one thousand.",
                               stream=True, max_tokens=256)
        with open_http(path, body) as response:
            self.assertEqual(response.status, 200)
            for event in sse_events(response):
                if isinstance(event, dict) and event.get("text"):
                    live = self.stats()
                    self.assertGreater(live["throughput"]["decode_tps"], 0)
                    self.assertGreater(live["requests"]["completion_tokens_total"],
                                       before["requests"]["completion_tokens_total"])
                    break
            else:
                self.fail("generation ended before a cancellable output event")
        entry = self.wait_records(cursor)[0]
        after = self.wait_idle()
        self.assert_record(entry, path, 200, "cancelled", True)
        self.assertGreater(entry["completion_tokens"], 0)
        self.assert_outcome_delta(before, after, "cancelled")
        for total, key in (("prompt_tokens_total", "prompt_tokens"),
                           ("cached_prompt_tokens_total", "cached_prompt_tokens"),
                           ("completion_tokens_total", "completion_tokens")):
            self.assertGreaterEqual(after["requests"][total] - before["requests"][total], entry[key])
        OBSERVATIONS.append({"case": "cancelled", "record": entry})

    def test_05_trailing_five_second_rates(self):
        """Rates measure recent engine tokens and expire after an idle window."""
        self.wait_idle()
        time.sleep(5.2)
        before = self.stats()
        for rate in ("prefill_tps", "prefill_compute_tps", "decode_tps"):
            self.assertEqual(before["throughput"][rate], 0, rate)
        started = time.monotonic()
        self.generate("/v1/completions", prompt=f"Say hello {uuid.uuid4()}.", max_tokens=5)
        after = self.wait_idle()
        elapsed = time.monotonic() - started
        self.assertGreater(after["throughput"]["decode_tps"], 0)
        for rate, total in (("prefill_tps", "prompt_tokens_total"),
                            ("prefill_compute_tps", "prefill_tokens_total"),
                            ("decode_tps", "completion_tokens_total")):
            value = after["throughput"][rate]
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0)
            if elapsed < 4.5:
                expected = (after["requests"][total] - before["requests"][total]) / 5
                self.assertAlmostEqual(value, expected, delta=0.051, msg=rate)
        OBSERVATIONS.append({"case": "rates", "elapsed_s": elapsed,
                             "throughput": after["throughput"],
                             "exact_window_checked": elapsed < 4.5})
        time.sleep(5.2)
        idle = self.stats()
        for rate in ("prefill_tps", "prefill_compute_tps", "decode_tps"):
            self.assertEqual(idle["throughput"][rate], 0, rate)

    def test_06_monitoring_polls_do_not_record_requests(self):
        self.wait_idle()
        before = self.stats()
        cursor = self.records()["next_cursor"]
        for path in ("/health", "/v1/stats", f"/v1/requests?since={cursor}&limit=512"):
            self.assertEqual(http_json(path)[0], 200)
        status, _ = http_json("/v1/messages/count_tokens", {
            "model": CONFIG.model, "messages": [{"role": "user", "content": "Hello."}]})
        self.assertEqual(status, 200)
        after = self.stats()
        self.assertEqual(after["requests"], before["requests"])
        self.assertEqual(self.records(cursor)["entries"], [])

    def test_07_empty_input_outcomes_match_actual_response(self):
        """Empty-input outcomes follow HTTP errors and explicit stream errors."""
        for path in PATHS:
            with self.subTest(path=path):
                before = self.wait_idle()
                cursor = self.records()["next_cursor"]
                with open_http(path, generation_body(path, "")) as response:
                    status = response.status
                    stream = "text/event-stream" in response.headers.get("Content-Type", "")
                    payload = list(sse_events(response)) if stream else json.loads(response.read())
                self.assertTrue(status == 200 or 400 <= status < 500, status)
                errors = stream_errors(payload) if stream else []
                outcome = "rejected" if status >= 400 else "failed" if errors else "successful"
                if stream:
                    self.assertTrue(payload, "empty event stream")
                    if path == "/generate" and outcome == "successful":
                        self.assertEqual(payload[-1], "[DONE]")
                entry = self.wait_records(cursor)[0]
                after = self.wait_idle()
                self.assert_record(entry, path, status, outcome, stream)
                self.assert_outcome_delta(before, after, outcome)
                for total, key in (("prompt_tokens_total", "prompt_tokens"),
                                   ("cached_prompt_tokens_total", "cached_prompt_tokens"),
                                   ("completion_tokens_total", "completion_tokens")):
                    self.assertEqual(after["requests"][total] - before["requests"][total], entry[key])
                OBSERVATIONS.append({"case": "empty_input", "record": entry, "stream_errors": errors})

    def test_08_one_token_output_boundary(self):
        """Single-token limits must hold even when the engine accepts token groups."""
        for path in PATHS:
            with self.subTest(path=path):
                before = self.wait_idle()
                cursor = self.records()["next_cursor"]
                _, payload = self.generate(path, max_tokens=1)
                entry = self.wait_records(cursor)[0]
                after = self.wait_idle()
                self.assertEqual(entry["outcome"], "successful")
                self.assertGreater(entry["completion_tokens"], 0)
                self.assertLessEqual(entry["completion_tokens"], 1)
                self.assertEqual(after["requests"]["completion_tokens_total"]
                                 - before["requests"]["completion_tokens_total"], entry["completion_tokens"])
                if path != "/generate":
                    self.assertEqual(usage_counts(payload),
                                     (entry["prompt_tokens"], entry["completion_tokens"]))
                OBSERVATIONS.append({"case": "one_token", "record": entry})

    def test_09_prompt_array_counts_one_http_request(self):
        """Prompt lists aggregate nonstream work; streaming lists reject before work."""
        path = "/v1/completions"
        prompts = ["Write the word hello.", "Write the word goodbye."]
        for stream in (False, True):
            with self.subTest(stream=stream):
                before = self.wait_idle()
                cursor = self.records()["next_cursor"]
                status, payload = http_json(path, generation_body(path, prompts, stream, max_tokens=3))
                outcome = "rejected" if stream else "successful"
                self.assertEqual(status, 400 if stream else 200, payload)
                entry = self.wait_records(cursor)[0]
                after = self.wait_idle()
                self.assert_record(entry, path, status, outcome, False)
                self.assert_outcome_delta(before, after, outcome)
                for total, key in (("prompt_tokens_total", "prompt_tokens"),
                                   ("cached_prompt_tokens_total", "cached_prompt_tokens"),
                                   ("completion_tokens_total", "completion_tokens")):
                    self.assertEqual(after["requests"][total] - before["requests"][total], entry[key])
                usage = usage_counts(payload)
                if stream:
                    self.assertIn("Streaming completions only support a single text prompt", json.dumps(payload))
                    self.assertEqual(entry["prompt_tokens"], 0)
                    self.assertEqual(entry["completion_tokens"], 0)
                    for key in TOKEN_FIELDS:
                        self.assertEqual(after["requests"][key], before["requests"][key], key)
                else:
                    self.assertGreater(entry["prompt_tokens"], 0)
                    self.assertGreater(entry["completion_tokens"], 0)
                    self.assertLessEqual(entry["completion_tokens"], len(prompts) * 3)
                    self.assertEqual({choice["index"] for choice in payload["choices"]},
                                     set(range(len(prompts))))
                    self.assertEqual(usage, (entry["prompt_tokens"], entry["completion_tokens"]))
                OBSERVATIONS.append({"case": "prompt_array", "record": entry,
                                     "usage": usage, "requested_stream": stream})

    def test_20_queue_pressure_and_terminal_gauges(self):
        """Supported concurrent work exposes a queue and respects the running cap."""
        before = self.wait_idle()
        cursor = self.records()["next_cursor"]
        count = CONFIG.max_running_requests + 2
        snapshots = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=count) as executor:
            futures = [executor.submit(
                self.generate, "/generate",
                f"Request {index}: " + "Describe a small rabbit beside a river. " * 64,
                True, CONFIG.load_max_tokens) for index in range(count)]
            while True:
                requests = self.stats()["requests"]
                snapshots.append({key: requests[key] for key in ("active", "queued", "running")})
                self.assertLessEqual(requests["running"], CONFIG.max_running_requests)
                if all(future.done() for future in futures):
                    break
                time.sleep(0.03)
            for future in futures:
                future.result()
        entries = self.wait_records(cursor, count)
        after = self.wait_idle()
        self.assertTrue(any(row["queued"] > 0 for row in snapshots), snapshots)
        self.assertTrue(any(row["running"] > 0 for row in snapshots), snapshots)
        self.assert_outcome_delta(before, after, "successful", count)
        for entry in entries:
            self.assert_record(entry, "/generate", 200, "successful", True)
            self.assertGreater(entry["completion_tokens"], 0)
            self.assertLessEqual(entry["completion_tokens"], CONFIG.load_max_tokens)
        for total, key in (("prompt_tokens_total", "prompt_tokens"),
                           ("cached_prompt_tokens_total", "cached_prompt_tokens"),
                           ("completion_tokens_total", "completion_tokens")):
            self.assertEqual(after["requests"][total] - before["requests"][total],
                             sum(entry[key] for entry in entries))
        time.sleep(0.2)
        stable = self.stats()["requests"]
        self.assertEqual((stable["active"], stable["queued"], stable["running"]), (0, 0, 0))
        OBSERVATIONS.append({"case": "queue", "snapshots": snapshots, "records": entries})

    def assert_latency_summary(self):
        self.wait_idle()
        entries = self.records()["entries"]
        summaries = self.stats()["latency"]
        for summary_key, entry_key in (("ttft_ms", "ttft_ms"), ("e2e_ms", "duration_ms")):
            summary = summaries[summary_key]
            samples = [entry[entry_key] for entry in entries if entry[entry_key] is not None]
            for key in ("count", "mean", "p50", "p95", "p99"):
                self.assertIn(key, summary)
            self.assertEqual(summary["count"], len(samples), summary_key)
            self.assertLessEqual(summary["count"], 512)
            if samples:
                for key in ("mean", "p50", "p95", "p99"):
                    self.assertTrue(math.isfinite(summary[key]), (summary_key, key))
                    self.assertGreaterEqual(summary[key], min(samples) - 0.11)
                    self.assertLessEqual(summary[key], max(samples) + 0.11)
                self.assertAlmostEqual(summary["mean"], sum(samples) / len(samples), delta=0.11)
                self.assertLessEqual(summary["p50"], summary["p95"])
                self.assertLessEqual(summary["p95"], summary["p99"])
                ordered = sorted(samples)
                for key, percentile in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
                    expected = ordered[math.ceil(percentile * len(ordered)) - 1]
                    self.assertAlmostEqual(summary[key], expected, delta=0.11, msg=key)
            else:
                self.assertEqual([summary[key] for key in ("mean", "p50", "p95", "p99")],
                                 [0, 0, 0, 0])
        OBSERVATIONS.append({"case": "latency", "record_count": len(entries),
                             "summaries": summaries})

    def test_21_latency_matches_recent_http_records(self):
        """Latency uses completed HTTP records, including queue wait and nonstream work."""
        self.assert_latency_summary()

    def test_30_loading_rejections_are_recorded_once(self):
        """The real startup window rejects generation without counting model work."""
        before = self.stats()
        cursor = self.records()["next_cursor"]
        _, health = http_json("/health")
        self.assertEqual(health["status"], "loading", "run --phase loading during model startup")
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(PATHS)) as executor:
            futures = {path: executor.submit(
                http_json, path, generation_body(path, "Say hello.", max_tokens=1)) for path in PATHS}
            for path, future in futures.items():
                status, payload = future.result()
                self.assertEqual(status, 503, (path, payload))
        entries = self.wait_records(cursor, len(PATHS))
        after = self.stats()
        self.assert_outcome_delta(before, after, "rejected", len(PATHS))
        self.assertEqual(sorted(entry["path"] for entry in entries), sorted(PATHS))
        for entry in entries:
            self.assert_record(entry, entry["path"], 503, "rejected", False)
            self.assertEqual(entry["prompt_tokens"], 0)
            self.assertEqual(entry["completion_tokens"], 0)
        for key in TOKEN_FIELDS:
            self.assertEqual(after["requests"][key], before["requests"][key], key)
        OBSERVATIONS.append({"case": "loading", "records": entries})

    def test_22_history_and_latency_keep_latest_512(self):
        """Eviction bounds both history and latency without resetting cumulative counters."""
        before = self.wait_idle()
        cursor = self.records()["next_cursor"]
        for _ in range(513):
            with open_http("/v1/completions", {}) as response:
                self.assertGreaterEqual(response.status, 400)
                self.assertLess(response.status, 500)
                response.read()
        entries = self.wait_records(cursor, 512)
        after = self.wait_idle()
        self.assert_outcome_delta(before, after, "rejected", 513)
        self.assertEqual(len(self.records()["entries"]), 512)
        for entry in entries:
            self.assertEqual(entry["path"], "/v1/completions")
            self.assertEqual(entry["outcome"], "rejected")
            self.assertEqual(entry["prompt_tokens"], 0)
            self.assertEqual(entry["completion_tokens"], 0)
        for key in TOKEN_FIELDS:
            self.assertEqual(after["requests"][key], before["requests"][key], key)
        status, first = http_json("/v1/requests?since=0&limit=7")
        self.assertEqual(status, 200)
        status, second = http_json(f"/v1/requests?since={first['next_cursor']}&limit=7")
        self.assertEqual(status, 200)
        self.assertEqual(first["entries"] + second["entries"], entries[:14])
        self.assertGreater(second["next_cursor"], first["next_cursor"])
        end_cursor = self.records()["next_cursor"]
        self.assertEqual(self.records(end_cursor), {"entries": [], "next_cursor": end_cursor})
        self.assert_latency_summary()


def main():
    global CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", help="Defaults to the single model from /v1/models")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument("--max-running-requests", type=int, default=2,
                        help="The running-request cap configured on the dedicated server")
    parser.add_argument("--load-max-tokens", type=int, default=64)
    parser.add_argument("--phase", choices=("phase1", "phase2", "loading", "all"), default="all")
    parser.add_argument("--test", action="append",
                        choices=unittest.defaultTestLoader.getTestCaseNames(MonitoringTests),
                        help="Run only this test within the selected phase; may be repeated")
    CONFIG = parser.parse_args()
    if CONFIG.max_running_requests < 1 or CONFIG.load_max_tokens < 1:
        parser.error("running cap and load token limit must be positive")
    if CONFIG.model is None:
        if CONFIG.phase == "loading":
            parser.error("--model is required during startup")
        status, models = http_json("/v1/models")
        if status != 200 or len(models["data"]) != 1:
            parser.error("supply --model or run a ready single-model server")
        CONFIG.model = models["data"][0]["id"]
    names = unittest.defaultTestLoader.getTestCaseNames(MonitoringTests)
    prefixes = {"phase1": ("test_0",), "phase2": ("test_2",),
                "loading": ("test_3",), "all": ("test_0", "test_2")}
    names = [name for name in names if name.startswith(prefixes[CONFIG.phase])]
    if CONFIG.test:
        names = [name for name in names if name in CONFIG.test]
        if not names:
            parser.error("selected tests do not belong to the selected phase")
    suite = unittest.TestSuite(MonitoringTests(name) for name in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if CONFIG.report:
        CONFIG.report.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.report.write_text(json.dumps({
            "base_url": CONFIG.base_url, "model": CONFIG.model, "phase": CONFIG.phase,
            "tests_run": result.testsRun, "successful": result.wasSuccessful(),
            "failures": [{"test": str(test), "traceback": traceback}
                         for test, traceback in result.failures + result.errors],
            "observations": OBSERVATIONS,
        }, indent=2) + "\n")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
