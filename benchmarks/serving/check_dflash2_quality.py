"""Small exact-answer quality smoke against an existing OpenAI-compatible server.

Run the same fixture for every draft mode:
  python benchmarks/serving/check_dflash2_quality.py --base-url http://127.0.0.1:1919 \
      --label bf16 --output /tmp/bf16-quality.json --concurrency 1 8

Each concurrency completes the same 16 tasks once. Requests are greedy with
thinking disabled unless --enable-thinking is supplied. Only outer whitespace and simple Markdown wrapping are
removed before exact answer comparison; model-generated code is never executed.
Wrong or incomplete answers are quality observations, not server-bug verdicts.
Exit status is nonzero for request/protocol failures; answer scores are in JSON.
This small smoke is not a general model-quality benchmark.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

from check_dflash2_serving import chat, get_json, validate_reply, wait_idle


def normalize_answer(content):
    answer = content.strip()
    fence = re.fullmatch(r"```[\w+-]*[ \t]*\n(.*?)\n?```", answer, flags=re.DOTALL)
    if fence:
        answer = fence.group(1).strip()
    for wrapper in ("**", "__", "`", "*", "_"):
        if answer.startswith(wrapper) and answer.endswith(wrapper) and len(answer) > 2 * len(wrapper):
            answer = answer[len(wrapper):-len(wrapper)].strip()
    return answer


def answer_task(base, model, task, max_tokens, timeout, enable_thinking=False):
    body = {"model": model, "messages": [{"role": "user", "content": task["prompt"]}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking}}
    observed = chat(base, body, timeout)
    result = {"id": task["id"], "category": task["category"], "expected": task["expected"],
              "observation": observed, "passed": False}
    try:
        reply = validate_reply(observed)
        assert reply.get("usage") is not None, "Response omitted actual token usage"
        choice = reply["choices"][0]
        result.update(finish_reason=choice["finish_reason"], usage=reply["usage"],
                      normalized_answer=normalize_answer(choice["message"].get("content") or ""))
        result["answer_matches"] = result["normalized_answer"] == task["expected"]
        result["passed"] = result["answer_matches"] and result["finish_reason"] == "stop"
        result["outcome"] = ("correct" if result["passed"] else
                             "wrong_answer" if result["finish_reason"] == "stop" else "incomplete")
    except Exception as error:
        result["outcome"] = "request_error"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    return result


def collect(arguments):
    tasks = json.loads(arguments.fixture.read_text())
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    if max(arguments.concurrency) > len(tasks):
        raise ValueError("Concurrency cannot exceed the number of fixture tasks")
    base = arguments.base_url.rstrip("/")
    result = {"label": arguments.label, "base_url": base, "fixture": str(arguments.fixture),
              "tasks": tasks, "temperature": 0, "enable_thinking": arguments.enable_thinking,
              "max_tokens": arguments.max_tokens, "concurrency": arguments.concurrency, "groups": []}
    try:
        assert get_json(base, "/health")["status"] == "ok", "Attach after startup is complete"
        model = get_json(base, "/v1/models")["data"][0]["id"]
        result["model"] = model
        for concurrency in arguments.concurrency:
            before, _ = wait_idle(base, 60)
            group = {"concurrency": concurrency, "before_stats": before}
            result["groups"].append(group)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(answer_task, base, model, task, arguments.max_tokens,
                                       arguments.request_timeout, arguments.enable_thinking) for task in tasks]
                group["results"] = [future.result() for future in futures]
            group["group_seconds"] = time.monotonic() - started
            group["summary"] = {"tasks": len(tasks), "passed": sum(item["passed"] for item in group["results"]),
                                "outcomes": dict(Counter(item["outcome"] for item in group["results"]))}
            group["after_stats"], _ = wait_idle(base, 60)
            assert before["instance_id"] == group["after_stats"]["instance_id"], "Server restarted"
        result["final_health"] = get_json(base, "/health")
        assert result["final_health"]["status"] == "ok", "Server did not remain healthy"
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--fixture", type=Path,
                        default=Path(__file__).with_name("workloads") / "quality16.json")
    arguments = parser.parse_args()
    if arguments.max_tokens < 1 or any(value < 1 for value in arguments.concurrency):
        parser.error("concurrency and max-tokens must be positive")
    result = collect(arguments)
    print(json.dumps({"label": result["label"], "groups": [
        {"concurrency": group["concurrency"], **group.get("summary", {})} for group in result["groups"]
    ], "failure": result.get("failure")}, indent=2))
    request_errors = any(item["outcome"] == "request_error"
                         for group in result["groups"] for item in group.get("results", []))
    raise SystemExit(1 if "failure" in result or request_errors else 0)
