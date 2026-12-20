"""Public HTTP checks for real native-MTP prefill; internal tensors stay unverified."""
import argparse
import json
from pathlib import Path
import urllib.request


def fixture(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    source = tokenizer.encode(" ".join("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), add_special_tokens=False)
    first = [value for value in dict.fromkeys(source) if value not in tokenizer.all_special_ids]
    assert len(first) >= args.requests + 10
    sequence = lambda length, index: [first[index]] + (source * (length // len(source) + 1))[:length - 1]
    cases = []
    for index, length in enumerate((1, 2, 9, 33, 97, 98, 1412)):
        cases.append(dict(name=f"cold-p{length}", prompts=[sequence(length, index)],
                          cache_group=f"mtp-cold-{length}", max_tokens=1, cold_requests=1))
    prefix = sequence(97, 7)
    continuation = prefix + source[:9]
    cases.extend([
        dict(name="prefix-warm", prompts=[prefix], cache_group="mtp-prefix", max_tokens=1, cold_requests=1),
        dict(name="prefix-continuation", prompts=[continuation], cache_group="mtp-prefix", max_tokens=1,
             cold_requests=0, require_cached=True),
        dict(name="mixed-cold", prompts=[sequence(3 if i % 2 == 0 else 5, i + 10)
                                         for i in range(args.requests)], cache_group="mtp-mixed-cold",
             max_tokens=1, cold_requests=args.requests),
        dict(name="mixed-prefix", prompts=[continuation, sequence(3, 8), sequence(5, 9)],
             cache_group="mtp-prefix", max_tokens=1, cold_requests=2, require_cached=True),
        dict(name="draft-verify", prompts=[sequence(33, 8)], cache_group="mtp-draft-verify",
             max_tokens=32, cold_requests=1),
    ])
    args.output.write_text(json.dumps({"tokenizer": args.tokenizer, "requests": args.requests,
                                      "cases": cases}, indent=2) + "\n")
    print(json.dumps({"fixture": str(args.output), "cases": len(cases),
                      "mixed_cold_history_rows_if_cold": sum(len(p) - 1 for p in cases[9]["prompts"])}))


def capture(args):
    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        call = urllib.request.Request(args.base_url.rstrip("/") + path, data=data,
                                      headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(call, timeout=args.timeout) as response:
            return json.load(response)

    data = json.loads(args.fixture.read_text())
    records, missing = [], []
    initial = request("/v1/stats")
    effective = initial.get("execution", {}).get("effective", {})
    assert effective.get("speculative_num_steps") == 2 and effective.get("mtp_experts") == "nvfp4"
    assert initial.get("speculative", {}).get("enabled") and effective.get("drafter") == "mtp"
    assert effective.get("dense_quant") == "fp8", "capture did not run the declared FP8 configuration"
    assert initial.get("model", {}).get("ctx") == 2048, "resolved context differs from the public case"
    assert initial.get("cuda_graph", {}).get("enabled") == (args.graphs == "enabled")
    assert effective.get("batching_policy") == args.batching_policy
    for case in data["cases"]:
        before = request("/v1/stats")
        body = dict(model=args.model, prompt=case["prompts"], cache_group=case["cache_group"],
                    max_tokens=case["max_tokens"], temperature=0, ignore_eos=True)
        response = request("/v1/completions", body)
        after = request("/v1/stats")
        usage = response["usage"]
        assert usage["prompt_tokens"] == sum(map(len, case["prompts"])), "raw-token length changed"
        assert len(response["choices"]) == len(case["prompts"]), "missing batched completions"
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
        if cached is None or case.get("require_cached") and cached <= 0:
            missing.append(case["name"] + ": cached-token coverage is unobservable or absent")
        elif case["cold_requests"] == len(case["prompts"]) and cached != 0:
            missing.append(case["name"] + ": requested cold inputs reused a prefix")
        history = lambda stats: stats.get("speculative", {}).get("mtp_history_rows")
        previous, current = history(before), history(after)
        delta = current - previous if previous is not None and current is not None else None
        expected = usage["prompt_tokens"] - cached - case["cold_requests"] if cached is not None else None
        records.append(dict(name=case["name"], request=body, response=response,
                            stats_before=before, stats_after=after, history_delta_observed=delta,
                            prefill_history_rows_contract=expected))
        print(json.dumps({"case": case["name"], "prompt_tokens": usage["prompt_tokens"],
                          "cached_tokens": cached, "history_delta_diagnostic": delta}), flush=True)
    final = request("/v1/stats")
    result = dict(fixture=data, initial_stats=initial, final_stats=final, cases=records,
                  graphs=args.graphs, batching_policy=args.batching_policy,
                  missing_coverage=missing,
                  counter_timing="Stats follow the last worker report; history deltas are diagnostic, not synchronized to HTTP completion.",
                  unverified=["prefill graph replay versus eager route", "exact physical tile and mixed-batch composition",
                              "projection/history/tail tensor bit identity and post-forward active-batch cleanup"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def compare(args):
    before, after = (json.loads(path.read_text()) for path in (args.before, args.after))
    assert before["fixture"] == after["fixture"], "public inputs differ"
    assert len(before["cases"]) == len(after["cases"]), "case coverage differs"
    failures, rows = [], []
    for old, new in zip(before["cases"], after["cases"]):
        assert old["name"] == new["name"] and old["request"] == new["request"]
        normalize = lambda record: [{key: choice.get(key) for key in ("index", "text", "finish_reason")}
                                    for choice in sorted(record["response"]["choices"], key=lambda c: c["index"])]
        same = normalize(old) == normalize(new)
        if not same:
            failures.append(old["name"])
        probabilities = [[c.get("logprobs") for c in record["response"]["choices"]] for record in (old, new)]
        rows.append(dict(case=old["name"], greedy_outputs_identical=same,
                         logprobs_identical=probabilities[0] == probabilities[1]
                         if all(value is not None for group in probabilities for value in group) else None))
    missing = before["missing_coverage"] + after["missing_coverage"]
    activity = []
    for capture in (before, after):
        values = [record["stats_before"]["speculative"] for record in capture["cases"]]
        values.extend(record["stats_after"]["speculative"] for record in capture["cases"])
        values.extend((capture["initial_stats"]["speculative"], capture["final_stats"]["speculative"]))
        activity.append({key: max(v.get(key, 0) for v in values) - values[0].get(key, 0)
                         for key in ("mtp_draft_positions", "verify_steps")})
    if any(not all(value > 0 for value in delta.values()) for delta in activity):
        missing.append("draft/verify activity is not established by reported counters")
    result = dict(greedy_outputs_pass=not failures, failing_cases=failures, cases=rows,
                  missing_coverage=missing, draft_verify_activity=activity,
                  activity_counters_diagnostic=True,
                  tensor_bit_identity="unverified through the public HTTP interface")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "greedy_outputs_pass": not failures,
                      "missing_coverage": missing}))
    raise SystemExit(1 if failures or missing else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("fixture")
    make.add_argument("--tokenizer", required=True)
    make.add_argument("--requests", type=int, choices=range(1, 33), default=32)
    run = commands.add_parser("capture")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", default="shipping-control")
    run.add_argument("--graphs", choices=["enabled", "disabled"], required=True)
    run.add_argument("--batching-policy", choices=["legacy", "wave"], required=True)
    run.add_argument("--timeout", type=float, default=600)
    diff = commands.add_parser("compare")
    diff.add_argument("--before", type=Path, required=True)
    diff.add_argument("--after", type=Path, required=True)
    for command in (make, run, diff):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"fixture": fixture, "capture": capture, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
