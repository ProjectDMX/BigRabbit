# Qwen4 Q4 on one RTX 4070: BigRabbit and Strata

On this 12 GB card, with a different question in every request and up to 2,048 output
tokens, BigRabbit v0.0.2 raised its output 1.57 times from one client to eight. At 16
clients, fixing the concurrency at 16 slots gave 39% more output than the default AIMD
controller, which was still climbing when each test ended.

Strata's median over three rounds was 87.1 tok/s at one client and 107.2 at eight, but its
rounds varied by up to 2.2 times. With 16 slots its expert cache shrank to 0.23 GiB of VRAM,
and it delivered 21.1 tok/s.

An earlier repeated-prompt comparison on BigRabbit v0.0.1 is kept
[at the end](#repeated-prompts-bigrabbit-v001-and-strata-0189). Its numbers are dominated
by prefix cache reuse and aren't comparable with the tables below.

## Distinct prompts

Each request sends a different MATH question, with up to 2,048 output tokens. No request
on either server reused any cached input. Each cell gives one value per round. Output is
`summary.window_output_tps`: what the client received during a 180-second window,
including queueing, prefill and reasoning tokens.

### BigRabbit v0.0.2

| Clients | Concurrency | Output (tok/s) | Time to first token, p50 (s) | Per-request rate, p50 (tok/s) |
|---:|---|---:|---:|---:|
| 1 | default (AIMD) | 92.6 / 95.5 | 0.37 / 0.33 | 95.8 / 99.1 |
| 8 | default (AIMD) | 139.1 / 156.1 | 32.91 / 16.86 | 42.4 / 35.0 |
| 16 | default (AIMD) | 143.4 / 158.5 | 63.53 / 54.74 | 36.8 / 31.9 |
| 16 | 16 fixed slots | **214.9 / 203.7** | **7.12 / 7.57** | 16.1 / 15.5 |

- **From one client to eight,** output rose 1.57 times on average.
- **At 16 clients, fixed slots gave 39% more output than the default** and a much shorter
  wait. AIMD started at 3 running requests and moved up one step at a time. It had reached
  6 when each test ended, after 17 and 15 rounds, and its last tries upward had all won.
  A longer run might climb further. The full AIMD history is in
  [#14](https://github.com/ProjectDMX/BigRabbit/issues/14).
- **BigRabbit's default KV placement is already overflow.** In v0.0.2, `--kv-placement auto`
  chooses overflow for Qwen4, and the startup log of every run above reports overflow KV,
  so a separate `--kv-placement overflow` row would repeat the default.

### Strata engine 0.1.94

| Clients | Slots · context | Output (tok/s) | Time to first token, p50 (s) | Per-request rate, p50 (tok/s) |
|---:|---|---:|---:|---:|
| 1 | 8 · 32,768 | 67.3 / 145.1 / 87.1 | 0.89 / 0.42 / 0.59 | 73.2 / 156.7 / 128.8 |
| 8 | 8 · 32,768 | 91.6 / 165.3 / 107.2 | 0.76 / 0.59 / 0.67 | 15.5 / 21.4 / 15.7 |
| 16 | 16 · 65,536 | 21.1 | 17.73 | 1.5 |

- **Strata's slots share one KV pool,** so the context covers all eight slots together.
  In an earlier try at 8,192 tokens on engine 0.1.93, the pool ran out at eight clients with
  these longer answers and two requests failed. At 32,768 the
  peak use was 47% of the pool and no request failed.
- **The rounds disagree.** Round 2 was the fastest at both client counts, and round 1 the
  slowest. The engine's batch summary at eight clients shows 194, 91 and 134 ms per decode
  window. In round 1 the extra time was mostly waiting on the GPU (100 ms against 24–29).
  In round 3 it was CPU expert work (88 ms against 53). The expert cache had the same size
  each time (4.31–4.37 GiB). I didn't isolate the cause. The table gives every round rather
  than picking one.
- **16 clients did not run usefully.** Sixteen slot sessions at 65,536 tokens took 3.86 GiB
  of VRAM, which left an expert cache of 118 slots (0.23 GiB) instead of about 2,200
  (4.3 GiB). Decode windows took 0.9–1.3 s. Round 1 delivered 21.1 tok/s and took 35 minutes
  to drain. Round 2 had not finished after an hour, so it was stopped and isn't reported.
  Sixteen slots with a smaller context weren't tried.
- **The launcher's warning is misleading.** It printed that Qwen4-35B-A3B answers one
  request at a time and that `--parallel` is not used. The engine logs showed `--batch 8`
  or `--batch 16` and the same number of MTP slot drafters.

## Reproduce

Measured on a GeForce RTX 4070 12 GB, Ryzen 7 9700X and 64 GB RAM, with the
[Unsloth Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL)
shards and int8 KV on both servers. Start one server at a time. The host OS, storage
paths, MTP implementations, cache policies and context limits differ, and the runs were
two days apart: BigRabbit on 2026-12-24, Strata on 2026-12-25 and 26 after a driver update
to 621.47. These are two local configurations, not an isolated comparison of schedulers.

**BigRabbit v0.0.2** ran in Ubuntu 26.04 under WSL2 (30 GiB available to Linux), with the
GGUF shards on the Linux filesystem, hybrid MoE, two MTP steps and Safety off. Set `MODEL`
to the first shard, with the second in the same directory.

```bash
br serve --model-path "$MODEL" --host 127.0.0.1 --port 1919 --gpu 0 \
  --host-table-backend disk --max-seq-len-override 8192 \
  --speculative-num-steps 2 --prefix-cache-host-gib 1 --kv-dtype int8 \
  --safety-config off --max-prefill-length 2048 --expert-load serial --moe-backend hybrid
```

The fixed-slot runs added `--concurrency-control off --max-running-requests 16`.

**Strata** ran natively on Windows 11 (CLI 0.2.35, CUDA engine 0.1.94), with WSL shut down.
Check the engine log for the batch size and slot drafters before comparing results. Its
conversation cache logged itself off for lack of free RAM in two of the four logged starts.
Every request still reported zero cached input tokens.

```bash
strata launch --model ud-q4_k_xl --family qwen4-35b-a3b --context 32768 \
  --kv int8 --vision off --parallel 8 --mtp on --tune skip --access local \
  --port 8383 --no-tui --yes --set prefill=512 --set STRATA_BATCH_MTP=1
```

The 16-client runs used `--context 65536 --parallel 16`.

**Client:** [`measure.py`](https://github.com/ProjectDMX/BigRabbit/tree/v0.0.2/benchmarks/serving/throughput)
from v0.0.2 on Windows, at temperature 0, with the MATH questions that `datasets.py` builds.
Before each timed test, eight warmup requests and a 30-second burn-in used other questions.
On both servers the one- and eight-client tests shared a server start in each round. For
BigRabbit, every 16-client test had its own start, in the order default, fixed, fixed,
default. For Strata, the order was 8 slots, 16 slots, 8 slots, 16 slots, and then 8 slots
for the third round.

<details>
<summary><strong>Repeated prompts, BigRabbit v0.0.1 and Strata 0.1.89</strong> (2026-12-21)</summary>

## Repeated prompts, BigRabbit v0.0.1 and Strata 0.1.89

This is a short, **repeated-prompt** test, not a coding accuracy test. All streams
reached the 128-token cap during reasoning, before any visible answer. The numbers
below include those reasoning tokens. They don't measure time to working code, and
prefix cache reuse makes up most of each prompt.

BigRabbit more than doubled its end-to-end throughput from one client to eight. Strata
finished the eight requests sooner at one and four clients. At eight, both finished in
about six seconds: Strata started streaming sooner, while BigRabbit generated slightly
faster per request after the first token.

Each cell gives **round 1 / round 2**. Each round ran the same eight
[`coding8`](workloads/coding8.json) prompts at each concurrency, with 1,024 completion
tokens per group. One eight-client warmup preceded both rounds.

| Server | Clients | Group output (tok/s) | Median time to first token (s) | Median request generation (tok/s) |
|---|---:|---:|---:|---:|
| BigRabbit | 1 | 73.6 / 73.4 | 0.349 / 0.345 | 88.9 / 91.0 |
| Strata | 1 | 117.0 / 113.8 | 0.118 / 0.135 | 132.1 / 129.3 |
| BigRabbit | 4 | 128.0 / 134.4 | 0.503 / 0.539 | 39.5 / 40.6 |
| Strata | 4 | 152.4 / 149.0 | 0.150 / 0.154 | 42.2 / 40.7 |
| BigRabbit | 8 | 169.9 / 169.4 | 1.345 / 1.319 | 28.3 / 28.4 |
| Strata | 8 | 171.9 / 177.5 | 0.706 / 0.698 | 26.5 / 26.6 |

- **Group output** is the sum of the streamed completion counts divided by wall time
  for all eight requests, including queueing and prompt processing. The per-request
  rate excludes the first token and the time spent waiting for it. Both are client
  measurements, not GPU kernel rates.
- **Cache reuse differed.** Both servers reported 2,028 input tokens per group
  (237–271 per request). In every measured group BigRabbit reused 1,728 and Strata
  reused 1,996. Neither reused any in the warmup. The warmups ran at 137.1 and
  106.0 tok/s respectively; a single warmup is not a fresh-prompt benchmark.
- **Check the counters, not just the warmup.** On another start with less free RAM,
  Strata logged that its automatic conversation cache was off. With zero input tokens
  reused at eight clients it delivered 109.1 / 109.4 tok/s. The runs above explicitly
  allowed short prompts in the conversation cache.

### Reproduce the repeated-prompt test

Same PC and weights as above, with an 8,192-token limit and eight request slots on both
servers.

**BigRabbit v0.0.1**, under WSL2 as above:

```bash
br serve --model-path "$MODEL" --host 127.0.0.1 --port 1919 --gpu 0 \
  --host-table-backend disk --max-running-requests 8 --max-seq-len-override 8192 \
  --speculative-num-steps 2 --prefix-cache-host-gib 1 --kv-dtype int8 \
  --safety-config off --max-prefill-length 2048 --expert-load serial --moe-backend hybrid
```

**Strata** (CLI 0.2.35, CUDA engine 0.1.89). Despite a single-request warning in the
launcher, the engine log showed `--batch 8`, `--spec 3`, eight slot drafters and batched
verification. The explicit cache settings below are for this short workload.

```bash
strata launch --model ud-q4_k_xl --family qwen4-35b-a3b --context 8192 \
  --kv int8 --vision off --parallel 8 --mtp on --tune skip --access local \
  --port 8383 --no-tui --yes --set prefill=512 --set STRATA_BATCH_MTP=1 \
  --set conversation-cache-mib=1792 --set conversation-cache-min-tokens=0 \
  --set conversation-cache-slots=8
```

**Client:** from `benchmarks/serving` in Git Bash on Windows, run this once per
server, changing `1919` to `8383` for Strata. The same Windows Python 3.14 client
used the repository's [stream reader](check_dflash2_serving.py) for both servers
without requiring BigRabbit-specific statistics endpoints. Output columns are
clients, input tokens, cached tokens, group seconds, group tok/s, median first-token
seconds and median request tok/s.

```bash
python - http://127.0.0.1:1919 <<'PY'
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from check_dflash2_serving import chat, get_json, validate_reply

base = sys.argv[1]
model = get_json(base, "/v1/models")["data"][0]["id"]
prompts = json.loads(Path("workloads/coding8.json").read_text(encoding="utf-8"))
bodies = [dict(model=model, messages=[dict(role="user", content=p)], temperature=0,
               max_tokens=128, stream=True, stream_options={"include_usage": True}) for p in prompts]
for clients in (8, 1, 4, 8, 1, 4, 8):  # discard the first row
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(chat, base, body, 180) for body in bodies]
        streams = [f.result() for f in futures]
    elapsed = time.monotonic() - start
    replies = [validate_reply(s) for s in streams]
    usage = [r["usage"] for r in replies]
    tokens = [u["completion_tokens"] for u in usage]
    cached = sum(u["prompt_tokens_details"]["cached_tokens"] for u in usage)
    assert tokens == [128] * 8 and all(r["choices"][0]["finish_reason"] == "length" for r in replies)
    assert all(r["choices"][0]["message"]["reasoning_content"] and
               not r["choices"][0]["message"]["content"] for r in replies)
    ttft = median(s["ttft_seconds"] for s in streams)
    rate = median((n - 1) / (s["elapsed_seconds"] - s["ttft_seconds"]) for n, s in zip(tokens, streams))
    print(clients, sum(u["prompt_tokens"] for u in usage), cached,
          f"{elapsed:.3f} {sum(tokens)/elapsed:.1f} {ttft:.3f} {rate:.1f}")
PY
```

</details>
