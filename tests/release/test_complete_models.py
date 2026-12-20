"""Black-box checks for a running BigRabbit model, using only public HTTP APIs."""

import argparse
import json
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class CompleteModelHTTP(unittest.TestCase):
    base_url = None
    model = None
    timeout = 300

    @classmethod
    def setUpClass(cls):
        if cls.base_url is None:
            raise unittest.SkipTest("Pass --base-url and --model to this script")

    def request(self, path, payload=None):
        request = Request(
            self.base_url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            response = urlopen(request, timeout=self.timeout)
        except HTTPError as error:
            self.fail(f"{path}: HTTP {error.code}: {error.read().decode()}")
        self.assertEqual(response.status, 200)
        return response

    def completion(self, stream):
        return self.request(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
                "max_tokens": 128,
                "temperature": 0,
                "stream": stream,
            },
        )

    def check_usage(self, usage):
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.assertIs(type(usage[key]), int, key)
            self.assertGreater(usage[key], 0, key)
        self.assertEqual(
            usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"]
        )
        self.assertLessEqual(usage["completion_tokens"], 128)

    def test_01_health_and_model(self):
        with self.request("/health"):
            pass
        with self.request("/v1/models") as response:
            models = json.load(response)
        self.assertIn(self.model, [item["id"] for item in models["data"]])

    def test_02_nonstream_completion(self):
        with self.completion(False) as response:
            result = json.load(response)
        self.assertEqual(result["model"], self.model)
        self.assertEqual(len(result["choices"]), 1)
        choice = result["choices"][0]
        message = choice["message"]
        self.assertEqual(message["role"], "assistant")
        generated = (message.get("content") or "") + (message.get("reasoning_content") or "")
        self.assertTrue(generated.strip())
        self.assertIn(choice["finish_reason"], ("stop", "length"))
        self.check_usage(result["usage"])

    def test_03_stream_completion(self):
        content, finish_reason, done = [], None, False
        with self.completion(True) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            for raw_line in response:
                line = raw_line.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                self.assertNotIn("error", event)
                self.assertEqual(event["model"], self.model)
                for choice in event["choices"]:
                    self.assertEqual(choice["index"], 0)
                    delta = choice["delta"]
                    content.append((delta.get("content") or "") + (delta.get("reasoning_content") or ""))
                    finish_reason = choice.get("finish_reason") or finish_reason
                if event.get("usage") is not None:
                    self.check_usage(event["usage"])
        self.assertTrue(done, "Stream ended without [DONE]")
        self.assertTrue("".join(content).strip(), "Stream produced no text")
        self.assertIn(finish_reason, ("stop", "length"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    CompleteModelHTTP.base_url = args.base_url.rstrip("/")
    CompleteModelHTTP.model = args.model
    CompleteModelHTTP.timeout = args.timeout
    unittest.main(argv=[__file__], verbosity=2)
