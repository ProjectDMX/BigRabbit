"""Check the public cache CLI and, with --base-url, a dedicated idle server."""

import argparse
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def br(*args):
    # Use the installed br entry point with the same Python environment as this test.
    return subprocess.run(
        [sys.executable, "-c", "from bigrabbit.cli import main; raise SystemExit(main())", *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
    )


def check_options(command, retained, retired, required_args=()):
    help_result = br(*command, "--help")
    assert help_result.returncode == 0, help_result.stdout
    options = set(re.findall(r"--[\w-]+", help_result.stdout))
    for flag in retained:
        assert flag in options, f"Missing {flag} in {' '.join(command)} --help"
    for flag in retired:
        assert flag not in options, f"Obsolete {flag} in {' '.join(command)} --help"
        result = br(*command, *required_args, f"{flag}=1024")
        assert result.returncode != 0 and flag in result.stdout, (flag, result.stdout)


def check_cli():
    with TemporaryDirectory() as empty_model:
        check_options(
            ["serve"], ["--runtime-cache-gib", "--max-seq-len-override", "--moe-cache-size"],
            ["--num-pages", "--num-tokens", "--gdn-state-budget-bytes", "--kv-reserve-tokens"],
            ["--model", empty_model],
        )
    cache = ["ctl", "--base-url", "http://127.0.0.1:1", "cache"]
    for command in (cache, [*cache, "rebuild"]):
        check_options(command, ["--moe"], ["--kv", "--mamba", "--swa"])


def check_server(base_url, expert_slots):
    def api(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(base_url.rstrip("/") + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as response:
            return json.load(response)

    if expert_slots is not None:
        result = br("ctl", "--base-url", base_url, "cache", "--moe", str(expert_slots))
        assert result.returncode == 0, result.stdout
    for field in ("num_pages", "num_mamba_slots", "num_swa_pages", "swa_full_tokens_ratio"):
        payload = {field: 1}
        if expert_slots is not None:
            payload["moe_cache_size"] = expert_slots
        try:
            result = api("/v1/cache/rebuild", payload)
        except HTTPError as exc:
            assert 400 <= exc.code < 500, (field, exc.code, exc.read())
        else:
            assert result.get("error") or result.get("ok") is False, (field, result)

    model = api("/v1/models")["data"][0]["id"]
    reply = api("/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": "Count from one."}],
        "max_tokens": 4, "stream": False,
    })
    assert reply["choices"] and 0 < reply["usage"]["completion_tokens"] <= 4, reply
    status = api("/v1/cache/status")
    assert status["prefix_cache"]["runtime"]["budget_bytes"] > 0, status
    if expert_slots is not None:
        assert status["geometry"]["moe_cache_size"] == expert_slots, status["geometry"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="also check a dedicated, idle server at this URL")
    parser.add_argument("--expert-slots", type=int, help="resize an explicit expert cache to N slots")
    args = parser.parse_args()
    if args.expert_slots is not None and not args.base_url:
        parser.error("--expert-slots requires --base-url")
    check_cli()
    if args.base_url:
        check_server(args.base_url, args.expert_slots)
    print("PASS")
