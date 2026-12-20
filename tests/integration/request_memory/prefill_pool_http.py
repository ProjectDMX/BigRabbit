"""Manual HTTP checks with Qwen4-35B-A3B UD-Q4_K_XL.

Use two MTP steps and --safety-config off. Start a fresh server per case.
RTX A6000
  mixed   --memory-ratio 0.45 --max-running-requests 50
  queued  --memory-ratio 0.141 --max-running-requests 1 --max-seq-len-override 32768
RTX 4090
  eager   --batching-policy legacy --graph 0 --max-running-requests 50 --max-seq-len-override 32768
"""

import argparse
import json
import random
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("mixed", "queued", "eager"))
    parser.add_argument("--url", default="http://127.0.0.1:28719")
    args = parser.parse_args()

    def get(path):
        with urlopen(args.url + path, timeout=10) as response:
            return json.load(response)

    model = get("/v1/models")["data"][0]["id"]
    # Distinct first tokens keep every request out of the shared prefix cache.
    starts = list(string.ascii_letters)
    random.shuffle(starts)

    def complete(size, count, ready=None):
        letters = [starts.pop()] + random.choices(string.ascii_letters, k=size - 1)
        body = {
            "model": model,
            "prompt": " " + " ".join(letters),
            "temperature": 0,
            "max_tokens": count,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = Request(
            args.url + "/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        usage = finish = None
        with urlopen(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                assert not chunk.get("error"), chunk
                for choice in chunk["choices"]:
                    finish = choice.get("finish_reason") or finish
                    if ready and choice.get("text"):
                        ready.put(None)
                        ready = None
                usage = chunk.get("usage") or usage
            else:
                raise AssertionError("stream ended without [DONE]")
        assert finish == "length", finish
        assert usage and usage["prompt_tokens"] == size, usage
        assert usage["completion_tokens"] == count, usage

    with ThreadPoolExecutor(50) as pool:
        if args.case == "mixed":
            ready = Queue()
            jobs = [pool.submit(complete, 128, 64, ready) for _ in range(4)]
            for job in jobs:
                job.add_done_callback(ready.put)
            for _ in jobs:
                finished = ready.get(timeout=60)
                if finished is not None:
                    finished.result()
                    raise AssertionError("a short stream finished before all four produced text")
            complete(8192, 8)
        elif args.case == "queued":
            complete(8192, 4)
            jobs = [pool.submit(complete, 8192, 4) for _ in range(2)]
        else:
            complete(128, 64)
            complete(8192, 8)
            jobs = [pool.submit(complete, 128, 64) for _ in range(50)]
        for job in as_completed(jobs):
            job.result()

    health = get("/health")
    assert health["status"] == "ok", health
    print(f"{args.case} passed")


if __name__ == "__main__":
    main()
