"""Streaming HTTP requests and deadlines for ReplaySSM acceptance."""

import json
import signal
import time
import urllib.error
import urllib.request


def stream_data(response):
    lines = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].lstrip())
        elif not line and lines:
            yield "\n".join(lines)
            lines = []


def request_deadline(_signal, _frame):
    raise TimeoutError("request wall-clock deadline exceeded")


def request_body(args, case):
    return {"model": args.model, "messages": [{"role": "user", "content": case["prompt"]}],
            "temperature": 0, "max_tokens": case["max_tokens"], "stream": True,
            "stream_options": {"include_usage": True}}


def generate(args, case):
    body = request_body(args, case)
    base = args.base_url.rstrip("/")
    url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    result = {key: value for key, value in case.items() if key != "prompt"}
    result.update(request=body, errors=[], http_status=None)
    content, reasoning = [], []
    first = last = None
    usage = finish = timings = None
    done = False
    chunks = 0
    last_visible_event = last_usage_event = -1
    start_wall = time.time()
    start = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, args.timeout)
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result["http_status"] = response.status
            for event_index, data in enumerate(stream_data(response)):
                now = time.perf_counter()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    result["errors"].append({"stream_error": event["error"]})
                    break
                if event.get("id"):
                    result["response_id"] = event["id"]
                if event.get("usage") is not None:
                    usage = event["usage"]
                    last_usage_event = event_index
                if event.get("timings") is not None:
                    timings = event["timings"]
                visible = False
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or ""
                    if not isinstance(text, str) or not isinstance(thought, str):
                        raise ValueError("text response contains a non-string delta")
                    content.append(text)
                    reasoning.append(thought)
                    visible |= bool(text or thought)
                    if choice.get("finish_reason") is not None:
                        finish = choice["finish_reason"]
                if visible:
                    first = now if first is None else first
                    last = now
                    last_visible_event = event_index
                    chunks += 1
    except urllib.error.HTTPError as error:
        result["http_status"] = error.code
        try:
            detail = error.read().decode("utf-8", errors="replace")
        except Exception as read_error:
            detail = f"{type(read_error).__name__}: {read_error}"
        result["errors"].append(f"HTTP {error.code}: {detail}")
    except Exception as error:
        result["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    end = time.perf_counter()
    end_wall = time.time()
    if not result["errors"]:
        if not done:
            result["errors"].append("missing [DONE]")
        if finish not in ("stop", "length"):
            result["errors"].append(f"invalid or missing finish_reason: {finish!r}")
        if not isinstance(usage, dict) or last_usage_event < last_visible_event:
            result["errors"].append("missing final usage after the last visible output")
        else:
            for key in ("prompt_tokens", "completion_tokens"):
                if type(usage.get(key)) is not int or usage[key] < 0:
                    result["errors"].append(f"invalid usage.{key}")
            if type(usage.get("completion_tokens")) is int and usage["completion_tokens"] > case["max_tokens"]:
                result["errors"].append("completion_tokens exceeds the requested budget")
    result.update(content="".join(content), reasoning_content="".join(reasoning), usage=usage,
                  finish_reason=finish, done_received=done, visible_chunks=chunks,
                  started_at_unix_s=start_wall, ended_at_unix_s=end_wall,
                  started_at_monotonic_s=start, ended_at_monotonic_s=end, timings=timings,
                  first_visible_offset_ms=1000 * (first - start) if first is not None else None,
                  last_visible_offset_ms=1000 * (last - start) if last is not None else None,
                  final_usage_event=last_usage_event, last_visible_event=last_visible_event,
                  ttft_ms=1000 * (first - start) if first is not None else None,
                  e2e_ms=1000 * (end - start),
                  visible_span_ms=1000 * (last - first) if first is not None else None)
    counts = usage if isinstance(usage, dict) else {}
    tokens = counts.get("completion_tokens")
    details = counts.get("prompt_tokens_details")
    result["cached_prompt_tokens"] = details.get("cached_tokens") if isinstance(details, dict) else None
    result["protocol_valid"] = not result["errors"]
    result["full_budget"] = type(tokens) is int and tokens == case["max_tokens"]
    result["output_kind"] = ("content_and_reasoning" if any(content) and any(reasoning)
                             else "content_only" if any(content) else "reasoning_only" if any(reasoning) else "empty")
    result["client_visible_rate_tokens_s"] = (
        tokens / (last - first) if result["protocol_valid"] and type(tokens) is int
        and first is not None and last > first else None)
    return result
