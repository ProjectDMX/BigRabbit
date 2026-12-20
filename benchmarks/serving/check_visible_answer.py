#!/usr/bin/env python3
"""Probe visible answer text and natural completion through the public SSE API."""

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bench_unified_hbm_serving import get_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = {"passed": False, "status": None, "sse": "", "content": "",
              "reasoning_content": "", "usage": None, "finish_reason": None,
              "done": False, "error": None}
    try:
        model = get_json(args.base_url, "/v1/models")["data"][0]["id"]
        payload = {"model": model, "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                   "max_tokens": 1024, "thinking_budget": 32, "temperature": 0,
                   "stream": True, "stream_options": {"include_usage": True}}
        report["payload"] = payload
        request = Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                          data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=600) as response:
            report["status"] = response.status
            for raw in response:
                report["sse"] += raw.decode("utf-8")
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    report["done"] = True
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(json.dumps(event["error"]))
                if event.get("usage") is not None:
                    report["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    report["content"] += delta.get("content") or ""
                    report["reasoning_content"] += delta.get("reasoning_content") or ""
                    if choice.get("finish_reason") is not None:
                        report["finish_reason"] = choice["finish_reason"]
        assert report["status"] == 200, report["status"]
        assert report["content"], "No visible answer content"
        assert report["finish_reason"] == "stop", report["finish_reason"]
        assert report["done"], "Missing [DONE]"
        tokens = report["usage"]["completion_tokens"]
        assert type(tokens) is int and 1 <= tokens <= 1024, tokens
        report["passed"] = True
    except HTTPError as error:
        report.update(status=error.code, error=error.read().decode(errors="replace"))
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("passed", "status", "content", "finish_reason", "usage", "error")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
