"""Run on an idle br serve instance. Add --zero-fetch for --moe-hybrid-max-fetch 0."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def check_decode(before, after, count, zero_fetch):
    assert after["draft_tokens"] > before["draft_tokens"]
    batches = {}
    for size, window in after["windows"].items():
        old = before["windows"].get(size, {})
        if window["windows"] == old.get("windows", 0):
            continue
        active, misses, supplied, fetched = (
            window[key] - old.get(key, 0)
            for key in ("expert_active", "expert_misses", "expert_supplied", "expert_fetched")
        )
        assert 0 <= fetched <= misses == supplied <= active, (size, active, misses, supplied, fetched)
        if zero_fetch:
            assert fetched == 0, (size, fetched)
        batches[int(size)] = (fetched, misses)
    assert batches and (max(batches) > 1 if count > 1 else max(batches) == 1), batches
    print(f"{count} requests, batch size -> (fetched, misses) {batches}")
    return sum(misses for _, misses in batches.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1919")
    parser.add_argument("--zero-fetch", action="store_true")
    args = parser.parse_args()

    def api(path, **body):
        url = args.base_url.rstrip("/") + "/v1/" + path
        data = json.dumps(body).encode() if body else None
        request = Request(url, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as response:
            return json.load(response)

    before = api("stats")
    model = before["model"]["id"]
    config = before["execution"]["effective"]
    backend = config["moe_backend"]
    assert backend in ("hybrid", "offload") and (not args.zero_fetch or backend == "hybrid")
    assert before["safety"] == "off" and config["batching_policy"] == "wave"
    assert config["drafter"] == "mtp" and config["speculative_num_steps"] == 2
    print(model, backend)

    def complete(numbers):
        reply = api("completions", model=model, prompt=" ".join(map(str, numbers)),
                    temperature=0, max_tokens=32)
        text = reply["choices"][0]["text"]
        expected = "".join(f" {n}" for n in range(numbers.stop, numbers.stop + 32))
        assert len(text) >= 32 and expected.startswith(text), (numbers, text)
        assert reply["usage"]["completion_tokens"] == 32, reply
        return reply["usage"]["prompt_tokens"]

    misses = 0
    concurrent = [range(n, n + 24) for n in range(150, 950, 50)]
    with ThreadPoolExecutor(len(concurrent)) as pool:
        for prompts in ([range(100, 124)], concurrent, [range(200, 960)], [range(950, 974)]):
            tokens = sum(pool.map(complete, prompts))
            after = api("stats")
            assert before["instance_id"] == after["instance_id"]
            count = len(prompts)
            for key, expected in (("successful", count), ("prompt_tokens_total", tokens),
                                  ("completion_tokens_total", 32 * count)):
                actual = after["requests"][key] - before["requests"][key]
                assert actual == expected, (key, expected, actual)
            misses += check_decode(before["speculative"], after["speculative"], count, args.zero_fetch)
            before = after
    assert not args.zero_fetch or misses > 0, "No misses to exercise the zero-fetch setting"


if __name__ == "__main__":
    main()
