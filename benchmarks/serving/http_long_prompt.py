"""Freeze one long chat prompt, then measure streamed TTFT and actual usage."""

import argparse
import json
from pathlib import Path
import time
import urllib.request


def freeze(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    entry = ("A community library lends books, preserves local history, teaches research, "
             "and provides a quiet place to study. Its librarians check the catalog, "
             "repair damaged books, and help visitors compare sources.\n")
    for count in range(1, 100):
        messages = [{"role": "user", "content":
                     "Read these library notes and answer the final question.\n" + entry * count +
                     "\nThe final catalog code is LIBRARY-128. In one short sentence, "
                     "state the final catalog code."}]
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True)["input_ids"]
        if len(tokens) >= 1400:
            break
    assert 1300 <= len(tokens) <= 1500 and len(tokens) + 128 <= 2048
    fixture = {"messages": messages, "token_ids": tokens, "prompt_tokens": len(tokens),
               "tokenizer": str(Path(args.tokenizer).resolve()), "add_generation_prompt": True,
               "max_tokens": 128, "context_tokens": 2048, "temperature": 0,
               "expected_text": "LIBRARY-128"}
    args.output.write_text(json.dumps(fixture, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "prompt_tokens": len(tokens), "max_tokens": 128}))


def capture(args):
    fixture = json.loads(args.fixture.read_text())
    model = args.model
    if model is None:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/v1/models", timeout=30) as response:
            models = json.load(response)["data"]
        if len(models) != 1:
            raise ValueError("pass --model when /v1/models does not contain exactly one model")
        model = models[0]["id"]
    body = {"model": model, "messages": fixture["messages"], "max_tokens": fixture["max_tokens"],
            "temperature": fixture["temperature"], "stream": True,
            "stream_options": {"include_usage": True}}
    result = {"fixture": fixture, "request": body, "base_url": args.base_url,
              "wall_time": time.time(), "chunks": [], "usage": None, "finish_reason": None,
              "done": False, "ttft_ms": None, "content_ttft_ms": None}
    request = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    begin = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result["http_status"] = response.status
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    result["done"] = True
                    break
                event = json.loads(payload)
                if event.get("usage") is not None:
                    result["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    if choice.get("finish_reason") is not None:
                        result["finish_reason"] = choice["finish_reason"]
                    delta = choice.get("delta", {})
                    content = delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or ""
                    if not content and not reasoning:
                        continue
                    elapsed = (time.perf_counter() - begin) * 1000
                    if result["ttft_ms"] is None:
                        result["ttft_ms"] = elapsed
                    if content and result["content_ttft_ms"] is None:
                        result["content_ttft_ms"] = elapsed
                    result["chunks"].append({"elapsed_ms": elapsed, "content": content,
                                             "reasoning_content": reasoning})
        result["elapsed_ms"] = (time.perf_counter() - begin) * 1000
        result["content"] = "".join(chunk["content"] for chunk in result["chunks"])
        result["reasoning_content"] = "".join(chunk["reasoning_content"] for chunk in result["chunks"])
        result["expected_text_seen"] = fixture["expected_text"] in result["content"]
        if not result["done"] or result["finish_reason"] is None or result["ttft_ms"] is None:
            raise RuntimeError("stream did not finish with output and a finish reason")
        if result["usage"] is None:
            raise RuntimeError("stream did not provide actual usage")
        prompt_tokens = result["usage"]["prompt_tokens"]
        result["local_prompt_count_matches"] = prompt_tokens == fixture["prompt_tokens"]
        if not 1300 <= prompt_tokens <= 1500 or prompt_tokens + fixture["max_tokens"] > 2048:
            raise RuntimeError("actual usage does not meet the long-prompt context fixture")
        result["status"] = "complete"
    except Exception as error:
        result.update(status="error", error=str(error), elapsed_ms=(time.perf_counter() - begin) * 1000)
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "ttft_ms", "content_ttft_ms", "elapsed_ms",
                                                  "usage", "finish_reason", "expected_text_seen")}))


def compare(args):
    records = [json.loads(path.read_text()) for path in (args.before, args.change, args.after)]
    assert all(record["status"] == "complete" for record in records)
    assert all(record["fixture"] == records[0]["fixture"] for record in records)
    assert len({record["usage"]["prompt_tokens"] for record in records}) == 1
    summary = {"roles": dict(zip(("control_before", "change", "control_after"),
                                 [{key: record[key] for key in ("ttft_ms", "content_ttft_ms", "elapsed_ms",
                                                               "usage", "finish_reason", "expected_text_seen")}
                                  for record in records])),
               "ttft_note": "First nonempty content or reasoning delta; chunks are not token counts.",
               "quality_note": "expected_text_seen is a visible-answer smoke observation, not a quality verdict.",
               "seed_note": "Temperature is fixed at zero; no seed or thinking override is sent."}
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("--tokenizer", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model")
    run.add_argument("--timeout", type=float, default=600)
    comparison = commands.add_parser("compare")
    for role in ("before", "change", "after"):
        comparison.add_argument("--" + role, type=Path, required=True)
    for command in (fixture, run, comparison):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"fixture": freeze, "capture": capture, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
