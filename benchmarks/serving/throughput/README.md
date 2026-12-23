# Reproduce the serving benchmarks

[Results](../../../docs/performance.md) · [Measurements and server commands](../../../docs/data/serving-0.0.2.csv) · [Dataset revisions](sources.json)

Use two terminals, one for the server and one for the client. The **single-request** runs need only public inputs. The **sustained** runs also need access to GPQA Diamond.

## Prepare the inputs

In the client terminal, start at the repository root with Python 3.12. For sustained runs, set `GPQA_CSV` to an [authorized copy of GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa/blob/83022cefff930aea54f654c0b282e74b9eeda5c6/gpqa_diamond.csv) and add `--gpqa "$GPQA_CSV"` to the last command.

```bash
tools="$PWD/benchmarks/serving/throughput"
work=$(mktemp -d)
cd "$work"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pyarrow==23.0.0
python "$tools/datasets.py"
```

| Input | Source | Requests |
|:---|:---|---:|
| Warmup and tuning | MATH train, separate splits | 512 each |
| Single request | LongBench LCC and WildChat at 1K and 8K | 10 per group |
| Sustained | GPQA Diamond, BeyondAIME, APEX Shortlist, HMMT and MATH-500 | 800 |

We verified the ordered prompts against the original JSONL export. Reconstruction from the gated CSV is unverified. The repository contains no question text.

## Start one server

Use [BigRabbit v0.0.2](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.2) on a dedicated GPU. We measured build `d480e50b`, which matches the release engine source except for the version string. We built DMI on each machine and reused the precompiled v0.0.1 kernels with PyTorch 2.11.0 and CUDA 13.0. The benchmark hosts used separate CPU cores for the server and client.

For GGUF, download every shard of the chosen quantization and set `GGUF` to the first shard in the server terminal.

| Model | Weights |
|:---|:---|
| Qwen4-35B-A3B | [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL) · [Q8_0](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/Q8_0) · [UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q8_K_XL) |
| Qwen4 HF-BF16 | Set `HF_MODEL` to the [checkpoint directory](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), including `tokenizer-compat/`. Use `--model-path "$HF_MODEL" --dense-quant bf16`. |
| Flash-Next 125B | Keep the [Unsloth quantization directories](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a). For MTP, place [the draft weights](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/MTP) in `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` alongside the quantization directories. |

### RTX 5090

For the README's **Qwen4 Q4** result, start a fresh server with fixed concurrency and run the sustained client with `clients=32`.

```bash
br serve --model-path "$GGUF" --host 127.0.0.1 --port "${PORT:-1919}" \
  --safety-config off --max-seq-len-override 262144 \
  --moe-backend offload --speculative-num-steps 3 --kv-placement gpu \
  --max-running-requests 32 --concurrency-control off
```

For another row, point `GGUF` at that model and replace the options from `--moe-backend` onward.

| Model | Clients | Server options | Runs | Output tok/s |
|:---|---:|:---|---:|---:|
| Qwen4 Q4 | 32 | Fixed, as above | 1 | 2,047.8 |
| Qwen4 Q4 | 24 | `--moe-backend offload --speculative-num-steps 3 --kv-placement gpu` | 3 | 1,783.3 |
| Qwen4 Q4 | 8 | `--moe-backend offload --speculative-num-steps 5` | 1 | 1,076.9 |
| Flash-Next IQ2 | 16 | `--moe-backend hybrid --speculative-num-steps 3 --moe-hybrid-max-fetch 0` | 2 | 522.1 |

The last three rows use adaptive concurrency (AIMD). Qwen4 at eight clients used the default overflow KV placement. Use the same settings for the 5090 Qwen4 Q4 single-request run. For other weights, GPUs and engines, copy the [matching server command](../../../docs/data/serving-0.0.2.csv). Start a fresh process for each run and keep the model and kernel caches across restarts. If the default port is busy, set `PORT` in both terminals.

## Measure from the client terminal

Once the server is ready, run these eight warmup requests. For a remote server, set `BENCH_URL` to its API root. Use a new output directory for each run.

```bash
url="${BENCH_URL:-http://127.0.0.1:${PORT:-1919}}"
out=$(mktemp -d)
head -n 8 warmup.jsonl > "$out/first.jsonl"
tail -n +9 warmup.jsonl > "$out/burn.jsonl"
python "$tools/measure.py" --url "$url" --prompts "$out/first.jsonl" \
  --out "$out/start.json" --clients 8 --count 8 --max-tokens 256
sleep 1.15
```

### Sustained requests

Set `clients` to the value from your row. Each client submits a new question as soon as its last reply ends. The 60-second warmup drains before the timed run. Every run starts at the first formal question and stops issuing requests at 300 seconds.

```bash
clients=32
python "$tools/measure.py" --url "$url" --prompts "$out/burn.jsonl" \
  --out "$out/burn.json" --clients "$clients" --warmup 0 --duration 60 --max-tokens 1024 --timeout 1000 &&
sleep 1.15 &&
python "$tools/measure.py" --url "$url" --prompts formal.jsonl \
  --out "$out/score.json" --clients "$clients" --warmup 0 --duration 300 --max-tokens 2048 --timeout 1200
```

Use `summary.window_output_tps` for the chart. The client estimates output inside the window from the timing of nonempty stream chunks. `summary.full_output_tps` includes the final drain. Both include queueing, prefill and reasoning tokens. The client uses temperature zero. Use only complete responses with token counts.

### Single request

On a fresh server, run the eight warmup requests above, then the four groups in order. Each group sends ten requests sequentially. For BigRabbit, save a [counter snapshot](../../../docs/monitoring.md) after each group. Omit the `curl` line for other engines.

```bash
for group in code-1k chat-1k code-8k chat-8k
do
  python "$tools/measure.py" --url "$url" --prompts "$group.jsonl" \
    --out "$out/$group.json" --clients 1 --count 10 --max-tokens 1024 || break
  sleep 1.15
  curl -fsS "$url/v1/stats" -o "$out/$group.stats.json"
done
```

| Metric | Calculation |
|:---|:---|
| Input throughput, `input_per_ttft` | Divide total input tokens by the sum of `ttft_s`. The first nonempty chunk may contain reasoning. |
| README decode, `standalone_tps` | For LongBench LCC 8K, subtract the `chat-1k` snapshot from `code-8k` on the same server. Divide the change in `engine.decode_tokens_total` by the change in `engine.decode_seconds_total`. This counts standalone decode steps only. |
| Performance page generation, `stream_after_first_tps` | Across replies with more than one token and a positive time span, divide the sum of `output_tokens - 1` by the sum of `last_s - first_s`. The same client measures all engines. |

## Read the measurements

The concurrent chart uses context limits of 256K for BigRabbit and Strata and 32K for FreeToken. Check `context_limit` for each run, especially single requests. An 8K input refers to prompt length.

To reproduce the chart, filter by GPU, model and quantization. Keep `curve`, `control`, `series` and `aligned` rows with at least two clients, a 300-second window and a 2,048-token output cap. Take the median `wall_window_tps` for each engine, command and client count, then choose each engine's highest median. A single run contributes its measured rate.

- **curve** uses MATH training questions to select settings separately for one client, 2–8 clients and 16 or more. Screening uses 4, 8 and 16 requests capped at 512 tokens. A second pass uses 8, 16 and 32 fresh questions capped at 1,024 tokens. On the two main curves, the fastest Qwen4 Q4 setting gets two additional starts and the fastest Flash-Next IQ2 setting gets one.
- **aligned** uses additional Strata slot counts at 256K. Check the actual slots in `concurrency.serving` under `/v1/status`.
- **control** includes fixed concurrency and reruns of the previous release's configurations. Client counts include waiting requests. A fixed 16-slot server can have 32 clients.
- **series** holds the BigRabbit configuration constant for 1, 8 and 16 clients on Qwen4 Q4, Qwen4 UD-Q8_K_XL and Flash-Next IQ2.
- **longout** raises BigRabbit’s timed output cap to 8,192 tokens while keeping both warmups unchanged. `capped` counts replies that hit the limit.
- **single** reports each successive group from the single-request run. A blank cache count means the engine did not report it.

## Other engines

We reused Strata and FreeToken measurements from the same machines, using the same ordered inputs and client protocol.

- **Strata** used [CLI 0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35), [CUDA engine 0.1.89](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) for Qwen4 and 0.1.84 for Flash-Next. For Qwen4, set `STRATA_UPDATE_FEED=https://github.com/Niko1221/Strata/releases/download/v0.2.37` in the server environment. Confirm the loaded engine version and drafting mode in the launch log.
- **FreeToken** used [0.2.5](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.5) for Qwen4 and [0.2.4](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.4) for Flash-Next. Set `DFLASH` to the [Qwen4 draft directory](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) or [Flash-Next draft directory](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6). Set `MTP` to the Flash-Next MTP file when the command uses it.
