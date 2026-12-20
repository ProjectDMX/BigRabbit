"""Source-blind HTTP and public CLI checks for throughput and request phase timing."""

import argparse
import concurrent.futures
import json
import math
import shlex
import subprocess
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path

import test_monitoring as http

CONFIG = None
OBSERVATIONS = []
COUNTERS = ("prompt_tokens_total", "cached_prompt_tokens_total",
            "prefill_tokens_total", "completion_tokens_total")
RATES = (("input_tokens", "prefill_tps", "prompt_tokens_total"),
         ("prefill_tokens", "prefill_compute_tps", "prefill_tokens_total"),
         ("decode_tokens", "decode_tps", "completion_tokens_total"))


class ThroughputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if CONFIG is None:
            raise unittest.SkipTest("Pass --base-url to this script")
        http.CONFIG = CONFIG

    def stats(self):
        status, result = http.http_json("/v1/stats")
        self.assertEqual(status, 200)
        self.assertIsInstance(result["instance_id"], str)
        self.assertTrue(result["instance_id"])
        self.assertTrue(math.isfinite(result["sample_time_s"]))
        self.assertGreater(result["sample_time_s"], 0)
        self.assertEqual(result["throughput"]["window_s"], 5)
        self.assertNotIn("input_tps", result["throughput"])
        for key in COUNTERS:
            self.assertIsInstance(result["requests"][key], int)
            self.assertGreaterEqual(result["requests"][key], 0)
        return result

    def idle(self):
        deadline = time.monotonic() + CONFIG.timeout
        while True:
            snapshot = self.stats()
            if snapshot["requests"]["active"] == 0:
                return snapshot
            self.assertLess(time.monotonic(), deadline, "engine did not become idle")
            time.sleep(0.03)

    def records(self, cursor=0):
        status, result = http.http_json(f"/v1/requests?since={cursor}&limit=512")
        self.assertEqual(status, 200)
        return result

    def wait_record(self, cursor, outcome=None):
        deadline = time.monotonic() + CONFIG.timeout
        while True:
            entries = self.records(cursor)["entries"]
            selected = [entry for entry in entries if outcome is None or entry["outcome"] == outcome]
            if selected:
                self.assertEqual(len(selected), 1, selected)
                return selected[0]
            self.assertLess(time.monotonic(), deadline, "request record missing")
            time.sleep(0.03)

    def generate(self, path="/generate", prompt="List numbers starting with one.",
                 stream=True, max_tokens=16):
        body = http.generation_body(path, prompt, stream, max_tokens)
        with http.open_http(path, body) as response:
            self.assertEqual(response.status, 200)
            if stream or path == "/generate":
                payload = list(http.sse_events(response))
                self.assertTrue(payload)
                self.assertEqual(http.stream_errors(payload), [])
            else:
                payload = json.loads(response.read())
        return payload

    def request(self, path="/generate", prompt="List numbers starting with one.",
                stream=True, max_tokens=16):
        before = self.idle()
        cursor = self.records()["next_cursor"]
        payload = self.generate(path, prompt, stream, max_tokens)
        entry = self.wait_record(cursor)
        after = self.idle()
        self.assertEqual(entry["outcome"], "successful")
        self.assertEqual(after["requests"]["successful"] - before["requests"]["successful"], 1)
        for total, key in (("prompt_tokens_total", "prompt_tokens"),
                           ("cached_prompt_tokens_total", "cached_prompt_tokens"),
                           ("completion_tokens_total", "completion_tokens")):
            self.assertEqual(after["requests"][total] - before["requests"][total], entry[key])
        if not stream and path != "/generate":
            self.assertEqual(http.usage_counts(payload),
                             (entry["prompt_tokens"], entry["completion_tokens"]))
        return entry, before, after

    def assert_rate(self, count, duration_ms, rate):
        self.assertGreater(duration_ms, 0)
        self.assertTrue(math.isfinite(rate))
        # Millisecond values may be rounded to three decimals; rates to one.
        self.assertGreaterEqual(rate, count * 1000 / (duration_ms + 0.0005) - 0.051)
        if duration_ms > 0.0005:
            self.assertLessEqual(rate, count * 1000 / (duration_ms - 0.0005) + 0.051)

    def assert_decode(self, entry, incomplete_batch=False):
        duration, rate = entry["decode_ms"], entry["decode_tps"]
        count = entry["completion_tokens"]
        if count <= 1:
            self.assertIsNone(rate)
            self.assertIn(duration, (None, 0))
        elif duration is None or duration == 0:
            self.assertIsNone(rate)
        elif rate is None:
            self.assertTrue(incomplete_batch, entry)
        else:
            self.assertIsInstance(duration, float)
            self.assert_rate(count, duration, rate)
            if not incomplete_batch:
                self.assertLessEqual(duration, entry["duration_ms"] + 1)

    def continuous_load(self, stop):
        while not stop.is_set():
            self.generate(max_tokens=CONFIG.load_max_tokens)

    def wait_live_tokens(self, before):
        deadline = time.monotonic() + CONFIG.timeout
        while True:
            current = self.stats()
            if current["requests"]["completion_tokens_total"] > before["requests"]["completion_tokens_total"]:
                return
            self.assertLess(time.monotonic(), deadline, "load produced no tokens")
            time.sleep(0.03)

    def sample_interval(self, interval):
        first = self.stats()
        time.sleep(interval)
        last = self.stats()
        self.assertEqual(first["instance_id"], last["instance_id"])
        window = last["sample_time_s"] - first["sample_time_s"]
        self.assertGreaterEqual(window, interval)
        deltas = {}
        for key in COUNTERS:
            deltas[key] = last["requests"][key] - first["requests"][key]
            self.assertGreaterEqual(deltas[key], 0)
        return {"requested_interval": interval, "window_s": window, "deltas": deltas,
                "first": first, "last": last}

    def test_01_independent_observation_intervals(self):
        before = self.idle()
        stop = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            load = pool.submit(self.continuous_load, stop)
            try:
                self.wait_live_tokens(before)
                collectors = [pool.submit(self.sample_interval, interval) for interval in (0.3, 1.0)]
                previous = self.stats()
                while not all(future.done() for future in collectors):
                    current = self.stats()
                    self.assertEqual(current["instance_id"], previous["instance_id"])
                    self.assertGreater(current["sample_time_s"], previous["sample_time_s"])
                    for key in COUNTERS:
                        self.assertGreaterEqual(current["requests"][key], previous["requests"][key])
                    previous = current
                    time.sleep(0.03)
                samples = [future.result() for future in collectors]
                self.assertTrue(any(sample["deltas"]["completion_tokens_total"] > 0 for sample in samples))
                OBSERVATIONS.append({"case": "independent_intervals", "samples": samples})
            finally:
                stop.set()
                load.result()
        first = self.idle()
        second = self.stats()
        for key in COUNTERS:
            self.assertEqual(first["requests"][key], second["requests"][key])

    def cli(self, interval, as_json):
        args = shlex.split(CONFIG.cli_command)
        args += (["--json"] if as_json else []) + ["stats", "--interval", str(interval)]
        started = time.monotonic()
        result = subprocess.run(args, check=False, capture_output=True, text=True, timeout=CONFIG.timeout)
        return result, time.monotonic() - started

    def test_02_cli_uses_its_own_measured_interval(self):
        if not CONFIG.cli_command:
            self.skipTest("Pass --cli-command to test the public CLI")
        before = self.idle()
        stop = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            load = pool.submit(self.continuous_load, stop)
            try:
                self.wait_live_tokens(before)
                futures = [(interval, pool.submit(self.cli, interval, True)) for interval in (0.3, 1.0)]
                while not all(future.done() for _, future in futures):
                    self.stats()
                    time.sleep(0.03)
                after = self.stats()
                measured = []
                for interval, future in futures:
                    result, elapsed = future.result()
                    self.assertEqual(result.returncode, 0, result.stderr)
                    value = json.loads(result.stdout)
                    self.assertEqual(value["instance_id"], before["instance_id"])
                    self.assertGreaterEqual(value["sample_time_s"], before["sample_time_s"])
                    self.assertLessEqual(value["sample_time_s"], after["sample_time_s"])
                    throughput = value["throughput"]
                    self.assertNotIn("input_tps", throughput)
                    window = throughput["window_s"]
                    self.assertGreaterEqual(window, interval)
                    self.assertLessEqual(window, elapsed + 0.01)
                    for tokens, rate, counter in RATES:
                        count = throughput[tokens]
                        self.assertIsInstance(count, int)
                        self.assertGreaterEqual(count, 0)
                        self.assertLessEqual(count, after["requests"][counter] - before["requests"][counter])
                        self.assertAlmostEqual(throughput[rate], count / window, delta=0.051)
                    measured.append(value)
                self.assertTrue(any(value["throughput"]["decode_tokens"] > 0 for value in measured))
                OBSERVATIONS.append({"case": "cli_json", "snapshots": measured})
            finally:
                stop.set()
                load.result()
        result, elapsed = self.cli(0.3, False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreaterEqual(elapsed, 0.3)
        self.assertTrue(result.stdout.strip())
        OBSERVATIONS.append({"case": "cli_text", "stdout": result.stdout, "elapsed_s": elapsed})
        for interval in (0, -0.1):
            result, _ = self.cli(interval, True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("interval", (result.stdout + result.stderr).lower())

    def test_03_decode_uses_all_output_tokens(self):
        measured = []
        for path in http.PATHS:
            for stream in ((True,) if path == "/generate" else (False, True)):
                with self.subTest(path=path, stream=stream):
                    entry, _, _ = self.request(path, stream=stream)
                    self.assert_decode(entry)
                    self.assert_prefill(entry)
                    measured.append(entry)
        self.assertTrue(any(entry["decode_tps"] is not None for entry in measured))
        OBSERVATIONS.append({"case": "decode", "records": measured})

    def test_04_single_token_and_batch_timing(self):
        for prompt in ("Say hello.", ["Say hello.", "Say goodbye."]):
            entry, _, _ = self.request("/v1/completions", prompt=prompt, stream=False, max_tokens=1)
            self.assertIsNone(entry["decode_tps"])
            self.assert_decode(entry, incomplete_batch=isinstance(prompt, list))
            OBSERVATIONS.append({"case": "one_token", "record": entry})
        entry, _, _ = self.request("/v1/completions", prompt=[
            "List the numbers from one to one hundred.", "Describe a rabbit in detail."], stream=False)
        self.assert_decode(entry, incomplete_batch=True)
        OBSERVATIONS.append({"case": "batch_decode", "record": entry})

    def test_05_cancellation_keeps_observed_decode_span(self):
        self.idle()
        cursor = self.records()["next_cursor"]
        body = http.generation_body("/generate", "List numbers from one to one thousand.", True, 256)
        with http.open_http("/generate", body) as response:
            self.assertEqual(response.status, 200)
            for event in http.sse_events(response):
                if isinstance(event, dict) and event.get("text"):
                    break
            else:
                self.fail("no output event before cancellation")
        entry = self.wait_record(cursor)
        self.idle()
        self.assertEqual(entry["outcome"], "cancelled")
        self.assertGreater(entry["completion_tokens"], 0)
        self.assert_decode(entry)
        self.assert_prefill(entry)
        OBSERVATIONS.append({"case": "cancelled_decode", "record": entry})

    def assert_prefill(self, entry, batch=False):
        self.assertNotIn("input_tps", entry)
        duration = entry["prefill_ms"]
        computed = entry["prefill_tokens"]
        if not entry["completion_tokens"]:
            self.assertIsNone(duration)
            self.assertIsNone(entry["prefill_tps"])
            self.assertIsNone(entry["prefill_compute_tps"])
            if computed is not None:
                self.assertIsInstance(computed, int)
                self.assertGreaterEqual(computed, 0)
            return
        self.assertIsInstance(duration, float)
        self.assertGreater(duration, 0)
        self.assertIsInstance(computed, int)
        self.assertGreaterEqual(computed, entry["prompt_tokens"] - entry["cached_prompt_tokens"])
        self.assert_rate(entry["prompt_tokens"], duration, entry["prefill_tps"])
        self.assert_rate(computed, duration, entry["prefill_compute_tps"])
        if not batch:
            self.assertLessEqual(duration, entry["ttft_ms"] + 1)

    def test_20_primary_prefill_full_and_computed_rates(self):
        prompt = (f"Document {uuid.uuid4()}. "
                  + "A small brown rabbit lives beside the quiet river. " * 64
                  + "Reply with one word.")
        entries = []
        for _ in range(2):
            entry, before, after = self.request("/v1/chat/completions", prompt, False, 8)
            self.assert_prefill(entry)
            self.assertGreaterEqual(entry["prefill_tps"], entry["prefill_compute_tps"])
            service_computed = after["requests"]["prefill_tokens_total"] - before["requests"]["prefill_tokens_total"]
            self.assertGreaterEqual(service_computed, entry["prefill_tokens"])
            entries.append(entry)
            OBSERVATIONS.append({"case": "primary_prefill", "record": entry,
                                 "service_computed_tokens": service_computed})
        self.assertEqual(entries[0]["prompt_tokens"], entries[1]["prompt_tokens"])
        if CONFIG.require_cache:
            self.assertGreater(entries[1]["cached_prompt_tokens"], entries[0]["cached_prompt_tokens"])
            self.assertLess(entries[1]["prefill_tokens"], entries[1]["prompt_tokens"])
            self.assertGreater(entries[1]["prefill_tps"], entries[1]["prefill_compute_tps"])

    def test_21_batched_primary_prefill(self):
        prompts = [f"Document {uuid.uuid4()}. " + sentence * 48 + "Summarize in a sentence."
                   for sentence in ("The river flows past a quiet village. ",
                                    "A rabbit lives in a green meadow. ")]
        entry, before, after = self.request("/v1/completions", prompts, False, 16)
        self.assert_decode(entry, incomplete_batch=True)
        self.assert_prefill(entry, batch=True)
        self.assertGreaterEqual(after["requests"]["prefill_tokens_total"]
                                - before["requests"]["prefill_tokens_total"], entry["prefill_tokens"])
        OBSERVATIONS.append({"case": "batch_primary_prefill", "record": entry})

    def test_22_no_output_has_no_phase_rate(self):
        self.idle()
        cursor = self.records()["next_cursor"]
        status, _ = http.http_json("/v1/completions", {})
        self.assertTrue(400 <= status < 500)
        entry = self.wait_record(cursor)
        self.assertEqual(entry["completion_tokens"], 0)
        self.assert_decode(entry)
        self.assert_prefill(entry)
        OBSERVATIONS.append({"case": "rejected_phases", "record": entry})

        count = CONFIG.max_running_requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
            blockers = [pool.submit(self.generate, max_tokens=max(256, CONFIG.load_max_tokens))
                        for _ in range(count)]
            deadline = time.monotonic() + CONFIG.timeout
            while self.stats()["requests"]["running"] < count:
                self.assertLess(time.monotonic(), deadline, "blocking requests never became runnable")
                self.assertFalse(any(future.done() for future in blockers), "blocking request ended too early")
                time.sleep(0.03)
            cursor = self.records()["next_cursor"]
            body = http.generation_body("/generate", "Describe a rabbit.", True, 16)
            with http.open_http("/generate", body) as response:
                self.assertEqual(response.status, 200)
                while self.stats()["requests"]["queued"] == 0:
                    self.assertLess(time.monotonic(), deadline, "request was not queued")
                    self.assertFalse(any(future.done() for future in blockers), "blocking request ended too early")
                    time.sleep(0.03)
            entry = self.wait_record(cursor, outcome="cancelled")
            self.assertEqual(entry["completion_tokens"], 0)
            self.assertIsNone(entry["ttft_ms"])
            self.assert_decode(entry)
            self.assert_prefill(entry)
            OBSERVATIONS.append({"case": "cancelled_before_output", "record": entry})
            for future in blockers:
                future.result()
        self.idle()

    def test_23_queue_wait_is_outside_primary_prefill(self):
        before = self.idle()
        cursor = self.records()["next_cursor"]
        count = CONFIG.max_running_requests + 2
        queued_at = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
            futures = [pool.submit(self.generate, prompt=f"List numbers for request {index}.",
                                   max_tokens=CONFIG.load_max_tokens) for index in range(count)]
            while not all(future.done() for future in futures):
                snapshot = self.stats()
                if snapshot["requests"]["queued"]:
                    queued_at.append(snapshot["sample_time_s"])
                time.sleep(0.03)
            for future in futures:
                future.result()
        after = self.idle()
        entries = self.records(cursor)["entries"]
        self.assertEqual(len(entries), count)
        self.assertTrue(queued_at, "no observed queue pressure")
        gaps = []
        for entry in entries:
            self.assertEqual(entry["outcome"], "successful")
            self.assert_decode(entry)
            self.assert_prefill(entry)
            gaps.append(entry["ttft_ms"] - entry["prefill_ms"])
        observed_queue_ms = (queued_at[-1] - queued_at[0]) * 1000
        self.assertGreaterEqual(max(gaps), min(50, observed_queue_ms / 2))
        self.assertGreaterEqual(after["requests"]["prefill_tokens_total"]
                                - before["requests"]["prefill_tokens_total"],
                                sum(entry["prefill_tokens"] for entry in entries))
        OBSERVATIONS.append({"case": "queued_prefill", "records": entries,
                             "observed_queue_ms": observed_queue_ms})


def main():
    global CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--cli-command", help="Public CLI prefix ending before --json/stats")
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument("--max-running-requests", type=int, default=2)
    parser.add_argument("--load-max-tokens", type=int, default=64)
    parser.add_argument("--phase", choices=("phase1", "phase2", "all"), default="all")
    parser.add_argument("--test", action="append",
                        choices=unittest.defaultTestLoader.getTestCaseNames(ThroughputTests))
    parser.add_argument("--report", type=Path)
    CONFIG = parser.parse_args()
    http.CONFIG = CONFIG
    if CONFIG.model is None:
        status, models = http.http_json("/v1/models")
        if status != 200 or len(models["data"]) != 1:
            parser.error("provide --model or run a ready single-model server")
        CONFIG.model = models["data"][0]["id"]
    names = unittest.defaultTestLoader.getTestCaseNames(ThroughputTests)
    prefixes = {"phase1": ("test_0",), "phase2": ("test_2",), "all": ("test_0", "test_2")}
    names = [name for name in names if name.startswith(prefixes[CONFIG.phase])]
    if CONFIG.test:
        names = [name for name in names if name in CONFIG.test]
    if not names:
        parser.error("no tests selected")
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(ThroughputTests(name) for name in names))
    if CONFIG.report:
        CONFIG.report.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.report.write_text(json.dumps({
            "base_url": CONFIG.base_url, "model": CONFIG.model, "phase": CONFIG.phase,
            "tests_run": result.testsRun, "successful": result.wasSuccessful(),
            "skipped": [{"test": str(test), "reason": reason} for test, reason in result.skipped],
            "failures": [{"test": str(test), "traceback": traceback}
                         for test, traceback in result.failures + result.errors],
            "observations": OBSERVATIONS,
        }, indent=2) + "\n")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
