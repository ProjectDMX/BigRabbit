"""Compare a running or local build against a captured reference.

Two backends:

* ``score`` (default) -- HTTP ``/v1/score`` against a serving build. The score
  readout returns natural-log probabilities of candidate IDs over the full
  vocabulary (python/bigrabbit/score.py), so each stored position is replayed
  by scoring the reference support IDs on the recorded prefix text. Top-1 is
  then *support-restricted*: the best ID inside the stored support. This needs
  no local GPU and no tokenizer, only the server.
* ``engine`` -- in-process LLM through the DMI logits (the same path the
  capture uses). Top-1 is the exact full-vocabulary argmax. Use this for
  release-blocking verdicts and whenever prefix replay is not acceptable.

Exit codes: 0 = gate passed, 1 = gate failed, 2 = environment/usage error.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import uuid

from .metrics import argmax_first, evaluate_gate, position_result, summarize_positions
from .schema import load_reference


def _post_json(url: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(url.rstrip("/") + "/v1/score",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _score_batch(url: str, prompts: list[str], id_rows: list[list[int]], group: str,
                 timeout: float) -> tuple[list[list[float]], int]:
    reply = _post_json(url, {"prompt": prompts, "token_ids": id_rows, "cache_group": group},
                       timeout)
    out = []
    for index, result in enumerate(sorted(reply["results"], key=lambda r: r["index"])):
        if result["index"] != index:
            raise RuntimeError(f"/v1/score returned unexpected result order: {result['index']}")
        out.append([item["logprob"] for item in result["logprobs"]])
    return out, int(reply.get("usage", {}).get("total_tokens", 0))


def compare_score(reference: dict, url: str, timeout: float) -> list[list[dict]]:
    """Replay every position through /v1/score; batch prompts per position.

    The server tokenizes each replayed prefix text with the served checkpoint's
    tokenizer. The total prompt-token count must equal what capture recorded;
    a mismatch means the decode/re-encode round trip drifted and the measurement
    is not trustworthy, so compare aborts instead of guessing.
    """
    prompts = reference["prompts"]
    n_pos = max(len(p["positions"]) for p in prompts)
    group = "qg-" + uuid.uuid4().hex
    per_prompt: list[list[dict]] = [[] for _ in prompts]
    expected_total = sum(pos["prefix_token_count"]
                         for prompt in prompts for pos in prompt["positions"])
    seen_tokens = 0
    for zi in range(n_pos):
        batch = [(bi, p) for bi, p in enumerate(prompts) if zi < len(p["positions"])]
        texts = [p["positions"][zi]["prefix_text"] for _, p in batch]
        id_rows = [p["positions"][zi]["support_token_ids"] for _, p in batch]
        logprobs, used = _score_batch(url, texts, id_rows, group, timeout)
        seen_tokens += used
        for (bi, prompt), lps in zip(batch, logprobs, strict=True):
            pos = prompt["positions"][zi]
            run_top1 = pos["support_token_ids"][argmax_first(lps)]
            per_prompt[bi].append(position_result(pos, run_top1, lps))
    if seen_tokens != expected_total:
        raise RuntimeError(
            f"tokenizer round-trip drift: server counted {seen_tokens} prompt tokens, "
            f"capture recorded {expected_total}; the score backend cannot replay these "
            "prefixes reliably (use --backend engine)")
    return per_prompt


def summarize(reference: dict, per_prompt: list[list[dict]], top1_exact: bool) -> dict:
    thresholds = reference["thresholds"]
    all_results = [r for rows in per_prompt for r in rows]
    summary = summarize_positions(all_results)
    passed, reasons = evaluate_gate(summary["top1_agreement"], summary["mean_kl"],
                                    thresholds["min_top1_agreement"],
                                    thresholds["max_mean_kl"])
    categories: dict[str, list[dict]] = {}
    for prompt, rows in zip(reference["prompts"], per_prompt, strict=True):
        categories.setdefault(prompt["category"], []).extend(rows)
    per_category = {}
    for name, rows in sorted(categories.items()):
        agg = summarize_positions(rows)
        per_category[name] = {k: agg[k] for k in ("positions", "top1_agreement", "mean_kl")}
    return {"summary": summary, "passed": passed, "reasons": reasons,
            "top1_exact": top1_exact, "per_category": per_category}


def _print_report(reference: dict, per_prompt: list[list[dict]], report: dict) -> None:
    summary = report["summary"]
    capture = reference["capture"]
    print(f"reference: {reference['golden_set']} captured from build "
          f"{capture['build_sha'][:12]} ({capture['precision']}, {capture['hardware']})")
    print(f"backend top-1: {'exact full-vocabulary' if report['top1_exact'] else 'support-restricted'}")
    print()
    header = f"{'prompt':<14} {'category':<12} {'pos':>4} {'top-1':>8} {'mean KL':>10} {'max KL':>10}"
    print(header)
    for prompt, rows in zip(reference["prompts"], per_prompt, strict=True):
        agg = summarize_positions(rows)
        print(f"{prompt['id']:<14} {prompt['category']:<12} {agg['positions']:>4} "
              f"{agg['top1_agreement']:>8.4f} {agg['mean_kl']:>10.6f} {agg['max_kl']:>10.6f}")
    print()
    for name, agg in report["per_category"].items():
        print(f"  {name:<12} positions={agg['positions']:<4} top-1={agg['top1_agreement']:.4f} "
              f"mean KL={agg['mean_kl']:.6f}")
    print()
    print(f"overall: positions={summary['positions']} "
          f"top-1 agreement={summary['top1_agreement']:.4f} "
          f"mean KL={summary['mean_kl']:.6f} max KL={summary['max_kl']:.6f}")
    if "mean_target_logprob_delta" in summary:
        print(f"mean target logprob delta: {summary['mean_target_logprob_delta']:+.6f}")
    verdict = "PASS" if report["passed"] else "FAIL"
    print(f"gate: {verdict}" + ("" if report["passed"] else " (" + "; ".join(report["reasons"]) + ")"))


def cmd_compare(args) -> int:
    try:
        reference = load_reference(args.reference)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.min_top1 is not None:
        reference["thresholds"]["min_top1_agreement"] = args.min_top1
    if args.max_kl is not None:
        reference["thresholds"]["max_mean_kl"] = args.max_kl

    try:
        if args.backend == "score":
            if not args.url:
                print("score backend needs --url", file=sys.stderr)
                return 2
            per_prompt = compare_score(reference, args.url, args.timeout)
            top1_exact = False
        else:
            if not args.model:
                print("engine backend needs --model", file=sys.stderr)
                return 2
            per_prompt, top1_exact = _engine_compare(reference, args)
    except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
        print(f"compare failed: {exc}", file=sys.stderr)
        return 2

    report = summarize(reference, per_prompt, top1_exact)
    _print_report(reference, per_prompt, report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"report": report, "reference": args.reference,
                       "per_prompt_positions": per_prompt}, handle, indent=1)
        print(f"wrote {args.json}")
    return 0 if report["passed"] else 1


def _engine_compare(reference: dict, args):
    from .engine_rows import capture_positions

    requests = []
    for prompt in reference["prompts"]:
        # Rebuild the prefilled text from stored prefix token counts: position
        # zi replays prefix_token_count(zi) tokens, the longest prefix being
        # prompt + full continuation. Text replay is exact here because the
        # engine tokenizes the same checkpoint's tokenizer locally.
        prefix_count_max = max(pos["prefix_token_count"] for pos in prompt["positions"])
        targets = {pos["prefix_token_count"] - 1: pos["target_token_id"]
                   for pos in prompt["positions"]}
        probes = {pos["prefix_token_count"] - 1: pos["support_token_ids"]
                  for pos in prompt["positions"]}
        requests.append({"text": prompt["prompt"] + prompt["continuation_text"],
                         "targets": targets, "probes": probes, "want_topk": False,
                         "prefix_count": prefix_count_max})
    max_len = max(r["prefix_count"] for r in requests) + 256
    rows = capture_positions(args.model, requests, 1, max(16384, max_len))
    per_prompt = []
    for prompt, row_map in zip(reference["prompts"], rows, strict=True):
        results = []
        for pos in prompt["positions"]:
            input_pos = pos["prefix_token_count"] - 1
            row = row_map[input_pos]
            results.append(position_result(pos, row["argmax_id"], row["probe_logprobs"]))
        per_prompt.append(results)
    return per_prompt, True


def add_compare_arguments(parser) -> None:
    parser.add_argument("--reference", required=True, help="captured reference file")
    parser.add_argument("--backend", choices=["score", "engine"], default="score",
                        help="score: HTTP /v1/score against a server (default); "
                             "engine: in-process exact argmax (needs GPU)")
    parser.add_argument("--url", default="http://127.0.0.1:1919",
                        help="server root for the score backend (default: %(default)s)")
    parser.add_argument("--model", default="", help="model path for the engine backend")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="per-request HTTP timeout in seconds (default: %(default)s)")
    parser.add_argument("--min-top1", type=float, default=None,
                        help="override the reference threshold")
    parser.add_argument("--max-kl", type=float, default=None,
                        help="override the reference threshold")
    parser.add_argument("--json", default="", help="write the full result as JSON here")