"""Capture a quality-gate reference from one build.

The engine backend prefills prompt + golden continuation through the in-process
LLM (docs/logit-readouts.md#observe-generation) and stores, per continuation
position: the golden target token and its logprob, the reference top-1 token,
and the reference top-k support (top-k IDs plus the target token) with each
reference logprob. Prefix texts and token counts for the HTTP score backend
are recorded at the same time, so a compare against a running server can
rebuild every position without a tokenizer.

Requires the model checkpoint and a GPU; run in a maintenance window.
"""
from __future__ import annotations

import datetime
import platform
import subprocess
import sys

from .golden import load_golden
from .schema import (DEFAULT_TOPK, MAX_SUPPORT, reference_skeleton, save_reference)


def _git_build_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _hardware_name() -> str:
    return platform.platform()


def build_capture_requests(tokenizer, golden: dict):
    """Tokenize the golden set into per-prompt capture info.

    Each info dict carries the prompt text, continuation text, the prompt and
    full token IDs. Prompt/continuation positions are filled by the caller.
    """
    infos = []
    for entry in golden["prompts"]:
        prompt, continuation = entry["prompt"], entry["continuation"]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        full_ids = tokenizer.encode(prompt + continuation, add_special_tokens=False)
        if not prompt_ids or full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"golden prompt {entry['id']!r}: tokenizing prompt+continuation merged or "
                "shifted the prompt boundary; adjust the golden texts (keep a clean space "
                "at the prompt/continuation boundary)")
        infos.append({"id": entry["id"], "category": entry["category"], "prompt": prompt,
                      "continuation_text": continuation, "prompt_ids": prompt_ids,
                      "full_ids": full_ids})
    return infos


def cmd_capture(args) -> int:
    from bigrabbit.utils import load_tokenizer

    golden = load_golden(args.golden)
    tokenizer = load_tokenizer(args.model)
    infos = build_capture_requests(tokenizer, golden)

    topk = min(args.topk, MAX_SUPPORT - 1)
    for info in infos:
        n_prompt = len(info["prompt_ids"])
        # Position p (0-based input index) predicts token p+1; continuation
        # tokens start at n_prompt and run to the end of full_ids.
        info["positions"] = list(range(n_prompt - 1, len(info["full_ids"]) - 1))
        if not info["positions"]:
            raise ValueError(f"golden prompt {info['id']!r}: the continuation tokenizes to "
                             "no positions; check the continuation text")

    max_len = max(len(i["full_ids"]) for i in infos) + 256
    requests = []
    for info in infos:
        targets = {p: info["full_ids"][p + 1] for p in info["positions"]}
        requests.append({"text": info["prompt"] + info["continuation_text"],
                         "targets": targets, "probes": {}, "want_topk": True})

    from .engine_rows import capture_positions
    rows = capture_positions(args.model, requests, topk, max(16384, max_len))

    reference = reference_skeleton(
        golden["golden_set"],
        capture={"build_sha": args.build_sha or _git_build_sha(), "model": str(args.model),
                 "precision": args.precision, "hardware": args.hardware or _hardware_name(),
                 "backend": "engine", "topk": topk,
                 "command": " ".join(sys.argv), "python": platform.python_version()},
        thresholds={"min_top1_agreement": args.min_top1, "max_mean_kl": args.max_kl},
    )
    reference["captured_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")

    for info, row_map in zip(infos, rows, strict=True):
        positions = []
        for zi, pos in enumerate(info["positions"]):
            row = row_map[pos]
            top_ids = row["topk_ids"]
            top_vals = row["topk_logprobs"]
            target = info["full_ids"][pos + 1]
            support = list(top_ids)
            support_lp = list(top_vals)
            if target not in support:
                support.append(target)
                support_lp.append(row["target_logprob"])
            prefix_ids = info["full_ids"][:len(info["prompt_ids"]) + zi]
            prefix_text = tokenizer.decode(prefix_ids)
            if tokenizer.encode(prefix_text, add_special_tokens=False) != prefix_ids:
                raise ValueError(
                    f"golden prompt {info['id']!r} position {zi}: decode/re-encode round trip "
                    "is not stable for this tokenizer; the score backend cannot replay this "
                    "position (use the engine backend)")
            positions.append({
                "index": zi,
                "target_token_id": target,
                "target_logprob": row["target_logprob"],
                "ref_top1_token_id": top_ids[0],
                "support_token_ids": support[:MAX_SUPPORT],
                "ref_support_logprobs": support_lp[:MAX_SUPPORT],
                "prefix_text": prefix_text,
                "prefix_token_count": len(prefix_ids),
            })
        reference["prompts"].append({
            "id": info["id"], "category": info["category"], "prompt": info["prompt"],
            "continuation_text": info["continuation_text"], "positions": positions,
        })

    from .schema import validate_reference
    errors = validate_reference(reference)
    if errors:
        for e in errors:
            print(f"capture produced an invalid reference: {e}", file=sys.stderr)
        return 2
    save_reference(reference, args.out)
    total = sum(len(p["positions"]) for p in reference["prompts"])
    print(f"captured {len(reference['prompts'])} prompts / {total} positions "
          f"(topk={topk}) -> {args.out}")
    return 0


def add_capture_arguments(parser) -> None:
    parser.add_argument("--model", required=True, help="model checkpoint path or GGUF file")
    parser.add_argument("--golden", default="benchmarks/quality_golden/prompts.json",
                        help="golden prompt set (default: %(default)s)")
    parser.add_argument("--out", required=True, help="reference file to write")
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK,
                        help=f"reference top-k per position (default: {DEFAULT_TOPK})")
    parser.add_argument("--precision", required=True,
                        help="numerical precision of the build (name it per CONTRIBUTING.md)")
    parser.add_argument("--hardware", default="", help="hardware used (default: auto-detect)")
    parser.add_argument("--build-sha", default="", help="build commit (default: git HEAD)")
    parser.add_argument("--min-top1", type=float, default=0.95,
                        help="default threshold stored in the reference")
    parser.add_argument("--max-kl", type=float, default=0.10,
                        help="default threshold stored in the reference")