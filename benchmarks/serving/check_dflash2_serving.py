"""Source-blind HTTP acceptance for an already-running single-GPU DFlash2 server.

Run: python benchmarks/serving/check_dflash2_serving.py --base-url http://127.0.0.1:1919 \
    --output /tmp/dflash2-http.json --steps 4 --expected-control fixed

The coordinator owns launch configuration and checks the public startup log for
qsa_sparse/page64. This script checks HTTP behavior and public stats, without
requiring identical model text across runs. A model declining a requested tool
is reported separately from a protocol failure. No server is started/stopped.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def get_json(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return json.load(response)


def chat(base, body, timeout, cancel_after=None):
    result = {"request": body, "cancel_after_content_events": cancel_after}
    started = time.monotonic()
    try:
        request = urllib.request.Request(
            base + "/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result["http_status"] = response.status
            if not body.get("stream", False):
                result["response"] = json.load(response)
                return result
            result.update(events=[], done=False, client_cancelled=False, ttft_seconds=None)
            content_events = 0
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[len(b"data:"):].strip()
                if data == b"[DONE]":
                    result["done"] = True
                    break
                event = json.loads(data)
                result["events"].append(event)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if any(choice.get("delta", {}).get(field)
                       for choice in event.get("choices", [])
                       for field in ("content", "reasoning_content", "tool_calls")):
                    content_events += 1
                    if result["ttft_seconds"] is None:
                        result["ttft_seconds"] = time.monotonic() - started
                    if cancel_after is not None and content_events >= cancel_after:
                        result["client_cancelled"] = True
                        break
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
        if isinstance(error, urllib.error.HTTPError):
            result["http_status"] = error.code
            result["failure"]["body"] = error.read().decode()
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
    return result


def validate_reply(result):
    assert "failure" not in result, result.get("failure")
    assert result["http_status"] == 200, "Chat request did not return HTTP 200"
    if not result["request"].get("stream", False):
        reply = result["response"]
        assert "error" not in reply, reply.get("error")
    else:
        assert result["events"], "Stream had no JSON events"
        identifiers = {event["id"] for event in result["events"]}
        assert len(identifiers) == 1 and next(iter(identifiers)), "Stream response ids changed"
        if result["cancel_after_content_events"] is not None:
            assert result["client_cancelled"], "Cancellation control completed before disconnect"
            return None
        assert result["done"], "Stream ended without [DONE]"
        message = {"role": "assistant", "content": "", "reasoning_content": ""}
        calls, finishes, usage = {}, [], None
        for event in result["events"]:
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                assert choice["index"] == 0, "Unexpected choice in a single-choice request"
                delta = choice["delta"]
                if delta.get("role") is not None:
                    assert delta["role"] == "assistant", "Unexpected streamed role"
                for field in ("content", "reasoning_content"):
                    if delta.get(field) is not None:
                        assert isinstance(delta[field], str), f"Non-string {field}"
                        message[field] += delta[field]
                for fragment in delta.get("tool_calls") or []:
                    call = calls.setdefault(fragment["index"], {
                        "id": "", "type": "function", "function": {"name": "", "arguments": ""},
                    })
                    call["id"] += fragment.get("id") or ""
                    for field in ("name", "arguments"):
                        call["function"][field] += (fragment.get("function") or {}).get(field) or ""
                if choice.get("finish_reason") is not None:
                    finishes.append(choice["finish_reason"])
        assert len(finishes) == 1, "Stream did not have exactly one terminal finish reason"
        if calls:
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
        reply = {"id": next(iter(identifiers)), "choices": [
            {"index": 0, "message": message, "finish_reason": finishes[0]}
        ], "usage": usage}
        result["assembled"] = reply
    assert reply["id"] and len(reply["choices"]) == 1, "Missing id or wrong choice count"
    choice = reply["choices"][0]
    assert choice["index"] == 0 and choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] in ("stop", "length", "tool_calls"), "Unexpected termination"
    for field in ("content", "reasoning_content"):
        assert choice["message"].get(field) is None or isinstance(choice["message"][field], str)
    for call in choice["message"].get("tool_calls") or []:
        assert call["id"] and call["type"] == "function", "Malformed tool-call envelope"
        assert isinstance(call["function"]["name"], str)
        assert isinstance(call["function"]["arguments"], str)
    if reply.get("usage") is not None:
        usage = reply["usage"]
        assert all(isinstance(usage[key], int) and usage[key] >= 0
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
        assert usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
    return reply


def validate_stats(stats, steps, control):
    effective, speculative = stats["execution"]["effective"], stats["speculative"]
    assert effective["drafter"] == speculative["drafter"] == "dflash2", "Wrong active drafter"
    assert speculative["dflash_control"] == control, "Wrong DFlash control mode"
    assert effective["mtp_experts"] is None, "DF2 reported active MTP experts"
    assert effective["speculative_num_steps"] == speculative["max_draft_steps"] == steps
    assert speculative["enabled"] is True, "Speculation is not enabled"
    assert 0 <= speculative["accepted_draft_tokens"] <= speculative["draft_tokens"]
    assert len(speculative["draft_length_histogram"]) == steps + 1
    assert all(count >= 0 for count in speculative["draft_length_histogram"])
    assert stats["requests"]["active"] == stats["requests"]["running"] == stats["requests"]["queued"] == 0


def validate_graphs(stats, batch=None, disabled=False):
    if disabled:
        assert stats["cuda_graph"]["enabled"] is False, "CUDA graphs were not disabled"
        assert not any(shape["replays"] for shape in stats["cuda_graph"]["replay_shapes"]), \
            "Disabled CUDA graphs recorded replays"
    if batch is not None:
        assert stats["cuda_graph"]["enabled"] is True, "CUDA graphs are disabled"
        assert batch in stats["execution"]["effective"]["cuda_graph"]["batch_sizes"], \
            f"Configured CUDA graphs do not include batch {batch}"


def wait_idle(base, timeout):
    started = time.monotonic()
    while True:
        stats = get_json(base, "/v1/stats")
        if stats["requests"]["active"] == 0:
            return stats, time.monotonic() - started
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"Active requests did not clear within {timeout}s")
        time.sleep(0.1)


def collect(arguments):
    base = arguments.base_url.rstrip("/")
    observation = {"base_url": base, "steps": arguments.steps, "expected_control": arguments.expected_control,
                   "min_graph_batch": arguments.min_graph_batch, "graphs_disabled": arguments.graphs_disabled,
                   "groups": [],
                   "failures": [], "model_behavior": [], "tool_roundtrip_exercised": False}
    if arguments.output.exists():
        raise FileExistsError(arguments.output)

    def check(label, operation):
        try:
            return operation()
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            observation["failures"].append({"check": label, "message": str(error)})

    try:
        health = get_json(base, "/health")
        assert health["status"] == "ok", "Server is not ready"
        observation["models"] = get_json(base, "/v1/models")
        model = observation["models"]["data"][0]["id"]
        ready, _ = wait_idle(base, arguments.idle_timeout)
        observation["ready_stats"] = ready
        check("ready configuration", lambda: validate_stats(ready, arguments.steps, arguments.expected_control))
        check("ready graph coverage", lambda: validate_graphs(ready, arguments.min_graph_batch, arguments.graphs_disabled))

        def body(prompt, **options):
            return {"model": model, "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "max_tokens": 256, "stream": False, **options}

        def group(name, requests, cancellations=None):
            before = get_json(base, "/v1/stats")
            record = {"name": name, "before_stats": before}
            observation["groups"].append(record)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(requests)) as pool:
                futures = [pool.submit(chat, base, request, arguments.request_timeout,
                                       (cancellations or {}).get(index))
                           for index, request in enumerate(requests)]
                record["results"] = [future.result() for future in futures]
            record["client_seconds"] = time.monotonic() - started
            after, record["idle_wait_seconds"] = wait_idle(base, arguments.idle_timeout)
            record["after_stats"] = after
            replies = [check(f"{name} reply {index}", lambda result=result: validate_reply(result))
                       for index, result in enumerate(record["results"])]
            check(f"{name} configuration", lambda: validate_stats(after, arguments.steps, arguments.expected_control))
            check(f"{name} graph coverage", lambda: validate_graphs(after, arguments.min_graph_batch, arguments.graphs_disabled))
            assert after["instance_id"] == ready["instance_id"], "Server restarted during acceptance"
            ids = [reply["id"] for reply in replies if reply is not None]
            assert len(ids) == len(set(ids)), "Concurrent requests shared a response id"
            return replies, before, after

        _, before, after = group("greedy", [body("What is 17 + 25? Reply with only the integer.")])
        assert after["speculative"]["verify_steps"] > before["speculative"]["verify_steps"], "Greedy did not verify drafts"
        _, before, after = group("sampling", [body(
            "Write a short paragraph about why software testing is useful.", temperature=0.7, top_p=0.9,
        )])
        assert after["speculative"]["verify_steps"] > before["speculative"]["verify_steps"], "Sampling did not verify drafts"
        if arguments.expected_control == "fixed":
            replies, _, _ = group("fixed_short_output_budgets", [
                body("Write the integers from 1 through 50. Do not abbreviate.", max_tokens=budget)
                for budget in (1, 2)
            ])
            for budget, reply in zip((1, 2), replies):
                assert reply is not None, "Short-budget request did not complete normally"
                assert reply["usage"]["completion_tokens"] <= budget, "Fixed drafting exceeded the output budget"
        group("stream", [body("Write a Python function square(x) returning x * x.", stream=True)])

        prefix = "Reference facts:\n" + "".join(f"Item {i}: the marker is amber.\n" for i in range(64))
        repeated = body(prefix + "Reply with the marker from item 17, without explanation.")
        group("cache_prime", [repeated])
        _, before, after = group("concurrent_cache_and_new_prompt", [
            repeated, body("A separate note names the color violet. Reply only with that color."),
        ])
        assert after["requests"]["cached_prompt_tokens_total"] > before["requests"]["cached_prompt_tokens_total"], "Repeated prefix was not reused"

        long_prefix = "".join(
            f"Background note {index}: a quiet room contains a wooden table and a blue chair.\n"
            for index in range(192)
        )
        long_request = body(long_prefix + "\nIgnore the background notes. What is 17 + 25? Reply only with the integer.")
        replies, _, _ = group("cross_window_prefix_prime", [long_request])
        assert replies[0]["usage"]["prompt_tokens"] >= 2048 + 64, "Long prompt did not cross the window by one page"
        observation["cross_window_cache_before_reuse"] = get_json(base, "/v1/cache/status")
        replies, before, after = group("cross_window_prefix_reuse", [long_request])
        assert replies[0]["usage"]["prompt_tokens"] >= 2048 + 64, "Reused prompt did not cross the window by one page"
        reused_tokens = after["requests"]["cached_prompt_tokens_total"] - before["requests"]["cached_prompt_tokens_total"]
        observation["cross_window_reused_prompt_tokens"] = reused_tokens
        assert reused_tokens > 0, "Long prefix was not reused after idle"
        observation["cross_window_cache_after_reuse"] = get_json(base, "/v1/cache/status")
        assert get_json(base, "/health")["status"] == "ok", "Service became unhealthy after window reuse"

        mixed_requests = [
            body("What is 8 + 9? Reply only with the integer.", max_tokens=1),
            body("Name a primary color.", temperature=0.7, max_tokens=2),
            {**repeated, "max_tokens": 8},
            {**repeated, "temperature": 0.7, "max_tokens": 64},
            {**long_request, "max_tokens": 256},
            {**long_request, "temperature": 0.7, "max_tokens": 1},
            body("Write a Python function doubling a number.", max_tokens=64),
            body("Explain a Python dictionary in one paragraph.", temperature=0.7, max_tokens=256),
        ]
        replies, before, after = group("mixed_c8_budgets_temperatures_prefixes", mixed_requests)
        for request, reply in zip(mixed_requests, replies):
            assert reply is not None, "A mixed-batch request failed"
            assert reply["usage"]["completion_tokens"] <= request["max_tokens"], "A mixed-batch request exceeded its budget"
        assert after["requests"]["cached_prompt_tokens_total"] > before["requests"]["cached_prompt_tokens_total"], "Mixed requests did not reuse cached prefixes"

        tool_request = body("Call echo_marker with marker amber. Use the tool before answering.", stream=True)
        tool_request.update(tools=[{"type": "function", "function": {
            "name": "echo_marker", "description": "Return the supplied marker.",
            "parameters": {"type": "object", "properties": {"marker": {"type": "string"}},
                           "required": ["marker"]},
        }}], tool_choice={"type": "function", "function": {"name": "echo_marker"}})
        replies, _, _ = group("tool_request", [tool_request])
        reply = replies[0]
        calls = reply["choices"][0]["message"].get("tool_calls", []) if reply else []
        if not calls:
            observation["model_behavior"].append("Model did not issue the requested tool call")
        else:
            try:
                assert all(call["function"]["name"] == "echo_marker" for call in calls)
                markers = [json.loads(call["function"]["arguments"])["marker"] for call in calls]
                assert all(isinstance(marker, str) for marker in markers)
            except (AssertionError, KeyError, TypeError, ValueError):
                observation["model_behavior"].append("Model supplied a different tool or unusable arguments")
            else:
                followup = body("")
                followup["messages"] = tool_request["messages"] + [{
                    "role": "assistant", "content": reply["choices"][0]["message"].get("content"),
                    "tool_calls": calls,
                }] + [{"role": "tool", "tool_call_id": call["id"],
                        "content": json.dumps({"marker": marker})} for call, marker in zip(calls, markers)]
                replies, _, _ = group("tool_result", [followup])
                observation["tool_roundtrip_exercised"] = replies[0] is not None

        _, before, after = group("cancel_with_survivor", [
            body("Write the integers from 1 through 300 separated by commas. Do not abbreviate.",
                 stream=True, max_tokens=512),
            body("What is 22 + 20? Reply with only the integer."),
        ], cancellations={0: 2})
        assert after["requests"]["cancelled"] > before["requests"]["cancelled"], "Disconnected request was not counted as cancelled"
        group("after_cancellation", [body("Reply with the single word ready.")])
        final = get_json(base, "/v1/stats")
        observation["final_stats"] = final
        observation["cache_status"] = get_json(base, "/v1/cache/status")
        assert observation["cache_status"]["geometry"]["page_size"] == 64, "Target cache page size changed"
        assert final["requests"]["failed"] == ready["requests"]["failed"], "Server recorded generation failures"
        assert final["requests"]["rejected"] == ready["requests"]["rejected"], "Supported requests were rejected"
    except Exception as error:
        observation["failures"].append({"check": "acceptance", "type": type(error).__name__, "message": str(error)})
    finally:
        observation["passed_protocol_and_state"] = not observation["failures"]
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(observation, indent=2) + "\n")
    return observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=range(1, 8), default=4)
    parser.add_argument("--expected-control", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--idle-timeout", type=float, default=60)
    graphs = parser.add_mutually_exclusive_group()
    graphs.add_argument("--min-graph-batch", type=int)
    graphs.add_argument("--graphs-disabled", action="store_true")
    result = collect(parser.parse_args())
    print(json.dumps({key: result[key] for key in (
        "passed_protocol_and_state", "tool_roundtrip_exercised", "model_behavior", "failures"
    )}, indent=2))
    raise SystemExit(0 if result["passed_protocol_and_state"] else 1)
