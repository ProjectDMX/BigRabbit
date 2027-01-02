from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from bigrabbit.connection import resolve_api_key


DEFAULT_BASE_URL = "http://127.0.0.1:1919"


def _server_api_key() -> str | None:
    """``br ctl`` has no credential flag of its own, so it resolves the env
    tier of the shared connection convention (see bigrabbit.connection):
    ``BIGRABBIT_API_KEY``, the same name the server reads its key from.
    Unset -> no header is sent, exactly as before."""
    return resolve_api_key()


class ControlCliError(Exception):
    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def add_base_url(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url",
                        help="BigRabbit server URL (default: the current daemon-managed "
                             f"model, or {DEFAULT_BASE_URL} if none is running)")


def resolve_base_url(base_url: str | None, timeout: float = 1.0) -> str:
    if base_url is not None:
        return base_url
    from bigrabbit.daemon import client

    url = os.getenv("BIGRABBIT_DAEMON_URL", client.DEFAULT_URL)
    try:
        status = client.request_json("GET", url, "/engine/status",
                                     token=os.getenv("BIGRABBIT_DAEMON_TOKEN"), timeout=min(timeout, 1.0))
    except client.DaemonOffline:
        return DEFAULT_BASE_URL
    except (client.ClientError, OSError, http.client.HTTPException, ValueError) as exc:
        raise ControlCliError(f"Cannot read br daemon status ({exc}). Specify --base-url.") from exc
    if not isinstance(status, dict) or not isinstance(status.get("running"), bool):
        raise ControlCliError("Invalid br daemon status. Specify --base-url.")
    if status.get("starting") or status.get("stopping"):
        raise ControlCliError("Model is starting or stopping. Check br daemon status and retry.")
    if not status["running"]:
        return DEFAULT_BASE_URL
    if not isinstance(status.get("port"), int):
        raise ControlCliError("No model port in br daemon status. Specify --base-url.")
    try:
        return client.model_url(status["port"], status.get("host"))
    except (client.ClientError, ValueError) as exc:
        raise ControlCliError(f"{exc} Specify --base-url.") from exc


def positive_seconds(token: str) -> float:
    seconds = float(token)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return seconds


def parse_count(token: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*", token)
    if not match:
        raise ValueError(f"invalid count: {token!r}")
    multiplier = {"": 1, "k": 1024, "m": 1024 * 1024}[match.group(2).lower()]
    value = float(match.group(1)) * multiplier
    if value <= 0 or value != int(value):
        raise ValueError(f"invalid count: {token!r}")
    return int(value)


def _build_url(base_url: str, path: str, query: dict[str, Any] | None = None) -> str:
    url = f"{base_url.rstrip('/')}{path}"
    if query:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    return url


def _decode_error_body(raw: bytes) -> str:
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(doc, dict):
        for key in ("error", "detail", "message"):
            value = doc.get(key)
            if value:
                return str(value)
        status = doc.get("status")
        if status:
            return str(status)
    return text


def _request_json(
    method: str,
    base_url: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    with _open_request(
        method,
        base_url,
        path,
        body=body,
        query=query,
        accept="application/json",
        timeout=timeout,
    ) as response:
        raw = response.read()

    try:
        doc = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ControlCliError("server returned invalid JSON", exit_code=1) from exc
    if not isinstance(doc, dict):
        raise ControlCliError("server returned a non-object JSON document", exit_code=1)
    return doc


def _request_sse_text(
    method: str,
    base_url: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float,
) -> str:
    with _open_request(
        method,
        base_url,
        path,
        body=body,
        accept="text/event-stream",
        timeout=timeout,
    ) as response:
        return _read_sse_text(response)


@contextmanager
def _open_request(
    method: str,
    base_url: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    accept: str,
    timeout: float,
) -> Iterator[Any]:
    data = None
    headers = {"Accept": accept}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if (key := _server_api_key()) is not None:
        headers["Authorization"] = f"Bearer {key}"

    try:
        request = urllib.request.Request(
            _build_url(base_url, path, query), data=data, headers=headers, method=method,
        )
        try:
            response = urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            message = _decode_error_body(exc.read()) or exc.reason
            raise ControlCliError(f"HTTP {exc.code}: {message}") from exc
        with response:
            yield response
    except urllib.error.URLError as exc:
        raise ControlCliError(f"failed to reach {base_url}: {exc.reason}") from exc
    except TimeoutError as exc:
        hint = " Increase --timeout before generate." if path == "/generate" else ""
        raise ControlCliError(f"request to {base_url}{path} timed out after {timeout:g}s.{hint}") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ControlCliError(f"request to {base_url}{path} failed: {exc}") from exc


def _read_sse_text(response: Any) -> str:
    chunks: list[str] = []
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload == "[DONE]":
            return "".join(chunks)
        try:
            doc = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(doc, dict) and doc.get("error"):
            raise ControlCliError(f"generation failed: {doc['error']}", exit_code=1)
        if isinstance(doc, dict) and isinstance(doc.get("text"), str):
            chunks.append(doc["text"])
    # a stream cut before [DONE] is a failure too, never a short success
    raise ControlCliError("generation failed: the stream ended before [DONE]", exit_code=1)


def _fmt_bool(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _format_health(doc: dict[str, Any]) -> str:
    status = doc.get("status", "unknown")
    parts = [f"status={status}"]
    for key in ("model", "maintenance", "phase", "uptime_s", "version"):
        value = doc.get(key)
        if value is not None:
            parts.append(f"{key}={value}")
    progress = doc.get("progress")
    if isinstance(progress, dict) and progress.get("step"):
        from bigrabbit.readiness import format_progress

        parts.append(f"progress={format_progress(doc)}")
    elif isinstance(progress, dict):
        done = progress.get("done_bytes", 0)
        total = progress.get("total_bytes", 0)
        parts.append(f"progress={done}/{total} bytes")
    message = doc.get("message")
    if message:
        parts.append(f"message={message}")
    return " ".join(parts)


def _format_live(doc: dict[str, Any]) -> list[str]:
    """The headline lines: phase rates first, then service rates and memory, over the CLI's
    own interval (``br ctl stats`` replaces ``throughput`` with it)."""
    from bigrabbit.cli.cache_report import format_bytes, format_shared_pool
    from bigrabbit.metrics_report import format_phase, format_value

    throughput, requests = doc["throughput"], doc["requests"]
    concurrency = (doc.get("scheduling") or {}).get("concurrency") or {}
    head = (f"{throughput['window_s']:.1f}s  active {requests['active']}  "
            f"running {requests['running']}  queued {requests['queued']}")
    for name, report in concurrency.items():
        if isinstance(report, dict) and "target" in report:
            head += f"  {name} target {report['target']}"
    if doc.get("safety"):
        head += f"  Safety {doc['safety']}"
    counts = throughput["engine_counts"]
    service = (f"Service tok/s  engine output {format_value(throughput['engine_output_tps'])}"
               f"    released {throughput['decode_tps']}")
    if throughput["draft_tokens"]:
        service += (f"    drafts accepted {throughput['accepted_draft_tokens']}/"
                    f"{throughput['draft_tokens']} "
                    f"({100 * throughput['accepted_draft_tokens'] / throughput['draft_tokens']:.0f}%)")
    lines = [head,
             "Phase tok/s    " + (format_phase(counts) if counts is not None else "—"),
             service]
    readings = {g["uuid"]: g for g in (doc.get("telemetry") or {}).get("gpus", [])}
    for gpu, rank in zip(doc.get("gpus") or [], doc.get("ranks") or []):
        process = (readings.get(gpu["uuid"]) or {}).get("server_process_bytes")
        lines.append(f"GPU {gpu['index']}  process "
                     f"{format_bytes(process) if process is not None else 'unavailable'}  "
                     f"torch allocated {format_bytes(rank['allocated_bytes'])}  "
                     f"reserved {format_bytes(rank['reserved_bytes'])} "
                     # Ranks report at idle and wave open; a collective per poll would cost more.
                     f"(as of {doc['sample_time_s'] - rank['sample_time_s']:.0f} s ago)")
    if doc.get("shared_pool"):
        lines.extend("       " + line for line in format_shared_pool(doc["shared_pool"]))
    return lines


def _format_stats(doc: dict[str, Any]) -> str:
    model = doc.get("model") if isinstance(doc.get("model"), dict) else {}
    throughput = doc.get("throughput") if isinstance(doc.get("throughput"), dict) else {}
    requests = doc.get("requests") if isinstance(doc.get("requests"), dict) else {}
    lines = _format_live(doc) + [
        " ".join(
            [
                f"model={model.get('id', 'unknown')}",
                f"ctx={model.get('ctx', 'unknown')}",
                f"attn={model.get('attn', 'unknown')}",
                f"moe={_fmt_bool(model.get('moe', 'unknown'))}",
                f"uptime_s={doc.get('uptime_s', 0)}",
            ]
        ),
        (
            f"throughput interval_s={throughput.get('window_s', 0):.3f} "
            f"prefill_tps={throughput.get('prefill_tps', 0)} (includes cached input) "
            f"decode_tps={throughput.get('decode_tps', 0)}"
        ),
        f"diagnostic prefill_compute_tps={throughput.get('prefill_compute_tps', 0)} (excludes cached input)",
        (
            f"requests active={requests.get('active', 0)} "
            f"running={requests.get('running', 0)} queued={requests.get('queued', 0)} "
            f"completed={requests.get('completed', 0)}"
        ),
        "outcomes " + " ".join(f"{key}={requests.get(key, 0)}" for key in
                               ("successful", "rejected", "failed", "cancelled")),
        (
            f"tokens input_total={requests.get('prompt_tokens_total', 0)} "
            f"cached_input_total={requests.get('cached_prompt_tokens_total', 0)} "
            f"prefill_total={requests.get('prefill_tokens_total', 0)} "
            f"output_total={requests.get('completion_tokens_total', 0)}"
        ),
    ]
    for name, summary in doc.get("latency", {}).items():
        lines.append(f"latency {name} " + " ".join(
            f"{key}={summary[key]}" for key in ("count", "mean", "p50", "p95", "p99")))
    lines.append(f"vram_bytes={doc.get('vram_bytes', 0)}")
    kv = doc.get("kv")
    if isinstance(kv, dict):
        lines.append(
            f"kv={kv.get('used_pages', 0)}/{kv.get('total_pages', 0)} pages "
            f"page_size={kv.get('page_size', 0)}"
        )
    else:
        lines.append("kv=none")
    mamba = doc.get("mamba")
    if isinstance(mamba, dict):
        lines.append(f"mamba={mamba.get('used_slots', 0)}/{mamba.get('total_slots', 0)} slots")
    else:
        lines.append("mamba=none")
    return "\n".join(lines)


def _format_cache_status(doc: dict[str, Any]) -> str:
    """The pool table (shared with the shell's ``/cache`` -- see bigrabbit.cli.cache_report), plus
    the one thing only this CLI reports: the outcome of the last rebuild."""
    from bigrabbit.cli.cache_report import format_cache_status

    lines = [format_cache_status(doc, prefix="")]
    last = doc.get("last_rebuild")
    if isinstance(last, dict):
        lines.append(f"  last rebuild  {last.get('status', 'unknown')}")
    return "\n".join(lines)


def _format_rebuild(doc: dict[str, Any]) -> str:
    parts = [
        f"status={doc.get('status', 'unknown')}",
        f"moe={doc.get('moe_cache_size', 'unknown')}",
    ]
    if doc.get("error"):
        parts.append(f"error={doc['error']}")
    return " ".join(parts)


def _format_requests(doc: dict[str, Any]) -> str:
    from bigrabbit.metrics_report import format_request

    entries = doc.get("entries") if isinstance(doc.get("entries"), list) else []
    lines = [format_request(entry) for entry in entries if isinstance(entry, dict)]
    lines.append(f"next_cursor={doc.get('next_cursor', 0)}")
    return "\n".join(lines)


def _build_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    add_base_url(parser)
    parser.add_argument("--timeout", type=positive_seconds,
                        help="HTTP timeout in seconds (default: 120 for generate, 10 otherwise)")
    parser.add_argument("--json", action="store_true", help="Print JSON output")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Show /health")
    stats = sub.add_parser("stats", help="Measure service throughput between two /v1/stats snapshots")
    stats.add_argument("--interval", type=positive_seconds, default=1.0,
                       help="Observation interval in seconds (default: 1)")
    stats.add_argument("--watch", action="store_true",
                       help="Keep printing, one report per interval; each interval starts where "
                            "the previous one ended (stop with Ctrl-C)")

    generate = sub.add_parser("generate", help="Run one prompt through /generate")
    generate.add_argument("prompt", nargs="?", default="Hello", help="Prompt text")
    generate.add_argument("--max-tokens", type=int, default=16)
    generate.add_argument("--ignore-eos", action="store_true")

    cache = sub.add_parser("cache", help="Inspect or rebuild cache pools")
    _add_rebuild_args(cache)
    cache_sub = cache.add_subparsers(dest="cache_command")
    cache_sub.add_parser("status", help="Show /v1/cache/status")
    rebuild = cache_sub.add_parser("rebuild", help="POST /v1/cache/rebuild")
    _add_rebuild_args(rebuild)

    requests = sub.add_parser(
        "requests", help="Show /v1/requests, one completion summary line per request")
    requests.add_argument("--since", type=int, default=0)
    requests.add_argument("--limit", type=int, default=100)
    return parser


def _add_rebuild_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--moe",
        type=parse_count,
        dest="moe_cache_size",
        help="MoE cache slots (k=1024, m=1024*1024)",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=300.0,
        help="Server-side rebuild wait timeout",
    )


def _print_doc(doc: dict[str, Any], formatter, *, raw_json: bool) -> None:
    if raw_json:
        print(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(formatter(doc))


def main(argv: Sequence[str] | None = None, *, prog: str = "br ctl") -> int:
    parser = _build_parser(prog)
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.timeout is None:
            args.timeout = 120.0 if args.command == "generate" else 10.0
        if args.command == "stats":
            _observe_stats(args)
            return 0
        args.base_url = resolve_base_url(args.base_url, args.timeout)
        if args.command == "health":
            doc = _request_json("GET", args.base_url, "/health", timeout=args.timeout)
            _print_doc(doc, _format_health, raw_json=args.json)
            return 0
        if args.command == "generate":
            text = _request_sse_text(
                "POST",
                args.base_url,
                "/generate",
                body={
                    "prompt": args.prompt,
                    "max_tokens": args.max_tokens,
                    "ignore_eos": args.ignore_eos,
                },
                timeout=args.timeout,
            )
            if args.json:
                print(json.dumps({"text": text}, ensure_ascii=False, indent=2, sort_keys=True))
            else:
                print(text)
            return 0
        if args.command == "requests":
            query = {"since": args.since, "limit": args.limit}
            doc = _request_json(
                "GET",
                args.base_url,
                "/v1/requests",
                query=query,
                timeout=args.timeout,
            )
            _print_doc(doc, _format_requests, raw_json=args.json)
            return 0
        if args.command == "cache" and args.cache_command in (None, "status"):
            if args.cache_command is None and args.moe_cache_size is not None:
                return _run_cache_rebuild(args)
            doc = _request_json("GET", args.base_url, "/v1/cache/status", timeout=args.timeout)
            _print_doc(doc, _format_cache_status, raw_json=args.json)
            return 0
        if args.command == "cache" and args.cache_command == "rebuild":
            return _run_cache_rebuild(args)
    except ControlCliError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code

    print(f"error: unsupported command: {args.command}", file=sys.stderr)
    return 2


def _telemetry(base_url: str, timeout: float = 10.0) -> dict | None:
    try:
        return _request_json("GET", base_url, "/v1/telemetry", timeout=timeout)
    except ControlCliError:
        return None


def _same_instance(stats: dict, *docs: dict | None) -> bool:
    instance = stats["instance_id"]
    return all(doc is None or doc.get("instance_id", instance) == instance for doc in docs)


def _observe_stats(args: argparse.Namespace) -> None:
    before, previous_url = None, None
    try:
        while True:
            try:
                url = resolve_base_url(args.base_url, args.timeout)
                # Telemetry has no instance ID. Keep it between the two identified snapshots.
                telemetry = _telemetry(url, args.timeout) if url == previous_url else None
                after = _request_json("GET", url, "/v1/stats", timeout=args.timeout)
            except (ControlCliError, OSError) as exc:
                if not args.watch:
                    raise
                print(f"no snapshot: {exc}", file=sys.stderr)
            else:
                if before is not None and (url != previous_url or not _same_instance(after, before, telemetry)):
                    if not args.watch:
                        raise ControlCliError("server restarted during observation; run stats again")
                    print("server restarted; the next interval starts now", file=sys.stderr)
                elif before is not None:
                    doc = _interval(before, after)
                    doc["telemetry"] = telemetry
                    _print_doc(doc, _format_stats, raw_json=args.json)
                    if not args.watch:
                        return
                before, previous_url = after, url
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return


def _interval(before: dict, after: dict) -> dict:
    """``after`` with ``throughput`` replaced by rates between the two snapshots."""
    from bigrabbit.metrics_report import engine_delta, phase_rates, ratio

    seconds = after["sample_time_s"] - before["sample_time_s"]
    deltas = {
        name: after["requests"][key] - before["requests"][key]
        for name, key in (("input", "prompt_tokens_total"), ("prefill", "prefill_tokens_total"),
                          ("decode", "completion_tokens_total"))
    }
    drafts = {key: after["speculative"][key] - before["speculative"][key]
              for key in ("draft_tokens", "accepted_draft_tokens")}
    engine = {"engine_counts": None, "engine_output_tps": None,
              "wave_prefill_tps": None, "effective_decode_tps": None}
    if before["engine"] and after["engine"]:
        counts = engine_delta(after["engine"], before["engine"])
        # Engine reports stop while the scheduler idles: a service rate needs the server's
        # own interval, and only the phase rates have busy-time denominators of their own.
        engine = {"engine_counts": counts,
                  "engine_output_tps": ratio(counts["output_tokens"], seconds), **phase_rates(counts)}
    after["throughput"] = {
        "window_s": seconds,
        **engine,
        **drafts,
        **{f"{name}_tokens": count for name, count in deltas.items()},
        **{name: round(deltas[key] / seconds, 1) for name, key in
           (("prefill_tps", "input"), ("prefill_compute_tps", "prefill"), ("decode_tps", "decode"))},
    }
    return after


def _run_cache_rebuild(args: argparse.Namespace) -> int:
    if args.moe_cache_size is None:
        raise ControlCliError("cache rebuild requires --moe", exit_code=2)
    status = _request_json("GET", args.base_url, "/v1/cache/status", timeout=args.timeout)
    if "moe_experts" not in (status.get("geometry") or {}).get("limits", {}):
        raise ControlCliError("This server has no resizable expert cache", exit_code=2)
    body = {"moe_cache_size": args.moe_cache_size, "timeout": args.wait}
    doc = _request_json(
        "POST",
        args.base_url,
        "/v1/cache/rebuild",
        body=body,
        timeout=args.wait + args.timeout,
    )
    if args.json or doc.get("status") != "ok":
        _print_doc(doc, _format_rebuild, raw_json=args.json)
        return 0 if doc.get("status") == "ok" else 1
    # Report the geometry the engine landed on rather than an echo of the request: it resolves
    # the sizes itself. Same answer `br ctl cache status` gives, and the same table the shell's
    # /cache prints. Best-effort -- the rebuild already succeeded.
    print("status=ok")
    try:
        print(_format_cache_status(_request_json("GET", args.base_url, "/v1/cache/status")))
    except ControlCliError:
        pass
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
