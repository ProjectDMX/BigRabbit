"""Run against an idle br serve with a cold prompt cache.

Defaults cover single-GPU GLM-5.3-Flash UD-Q4_K_XL with
--prefill-layer-group-size 1 --max-running-requests 4.
"""

import argparse
import json
import time
from urllib.request import Request, urlopen


def idle(stats):
    return all(stats["requests"][key] == 0 for key in ("active", "running", "queued"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1919")
    parser.add_argument("--prefix", default="A", help="Change between runs to avoid cached prompts")
    parser.add_argument("--lines", type=int, default=2400)
    parser.add_argument("--per-wave", type=int, nargs=3, default=(41, 40, 1),
                        metavar=("ATTEMPTS", "SUCCESSES", "SKIPPED_CAPACITY"))
    args = parser.parse_args()

    def api(path, body=None):
        data = json.dumps(body).encode() if body else None
        request = Request(f"{args.base_url}/v1/{path}", data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=900) as response:
            return json.load(response)

    model = api("models")["data"][0]["id"]
    before = api("stats")
    if not idle(before):
        raise SystemExit(f"Server busy before request: {before['requests']}")

    result = api("completions", {
        "model": model,
        "prompt": args.prefix + "\n" + "The sky is blue.\n" * args.lines + "\nCount to 100.\n1, 2, 3, 4, 5,",
        "temperature": 0,
        "max_tokens": 8,
    })
    choice, usage = result["choices"][0], result["usage"]
    print(json.dumps({"model": model, "choice": choice, "usage": usage}, ensure_ascii=False))
    if not choice["text"].strip() or not 1 <= usage["completion_tokens"] <= 8:
        raise SystemExit("Invalid completion")

    keys = ("prefetch_attempts", "prefetch_successes", "prefetch_skipped_capacity")
    want_prefetch = args.per_wave[1] > 0
    deadline = time.monotonic() + 10
    while True:
        after = api("stats")
        scheduling = after["scheduling"]
        waves = scheduling["waves"] - before["scheduling"]["waves"]
        actual = {key: scheduling[key] - before["scheduling"][key] for key in keys}
        expected = {key: count * waves for key, count in zip(keys, args.per_wave)}
        last = scheduling["last_wave"]
        if (idle(after) and waves > 0 and actual == expected
                and last and last["prefetch"] is want_prefetch):
            print(json.dumps({"idle": True, "waves": waves, "delta": actual, "last_wave": last}))
            return
        if time.monotonic() >= deadline:
            raise SystemExit(f"Expected idle and at least one wave. Got {after['requests']}, "
                             f"waves={waves}, last_wave={last}, "
                             f"delta={actual}, expected={expected}")
        time.sleep(0.2)


if __name__ == "__main__":
    main()
