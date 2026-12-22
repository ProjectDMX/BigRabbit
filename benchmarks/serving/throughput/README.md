# Reproduce the serving benchmarks

[Results](../../../docs/performance.md) · [All runs and launch commands](../../../docs/data/serving-0.0.1.csv) · [Dataset revisions and row selection](sources.json)

Start with the **single-request** run. It needs only public inputs. The sustained run also needs access to GPQA Diamond.

## Prepare the inputs

From the repository root, use Python 3.12 on the client machine. Keep the generated prompts outside the checkout.

```bash
tools="$PWD/benchmarks/serving/throughput"
work=$(mktemp -d)
cd "$work"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pyarrow==23.0.0
python "$tools/datasets.py"
```

This rebuilds 512 warmup requests, 512 tuning requests and four groups of ten single requests from MATH train, LongBench LCC and WildChat. For the sustained run, set `GPQA_CSV` to the local CSV file and add `--gpqa "$GPQA_CSV"` to the last command. Use an [authorized copy of GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa/blob/83022cefff930aea54f654c0b282e74b9eeda5c6/gpqa_diamond.csv).

The 800 formal problems mix GPQA Diamond, BeyondAIME, APEX Shortlist, HMMT and MATH-500. We verified the exact prompt order and content against the original request export using the JSONL input option. We have not verified reconstruction from the gated CSV. No question text is distributed here.

## Start one server

Download both shards of [Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL). Set `GGUF` to the first shard on your machine. Use the [v0.0.1 release](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.1) on a dedicated GPU. Start each point in a separate terminal with a fresh process. Keep the model and kernel caches across restarts.

For the **Qwen4 README result**, use the command below with `clients=24`. Run it three times, starting a fresh server each time. The median includes queueing and prefill.

```bash
br serve --model-path "$GGUF" --host 127.0.0.1 --port "${PORT:-1919}" \
  --safety-config off --max-seq-len-override 262144 \
  --moe-backend offload --speculative-num-steps 3 --kv-placement gpu
```

The CSV records hardware and server settings. The benchmark hosts separated client and server CPU cores. Choose CPU affinity for your own machine if needed. Commands use the visible GPU and the system CPU scheduler. Set `PORT` in both terminals if the default port is busy. An adaptive server can run fewer requests than its slot limit.

For the RTX 5090 single-request groups, run this command.

```bash
br serve --model-path "$GGUF" --host 127.0.0.1 --port "${PORT:-1919}" \
  --safety-config off --max-seq-len-override 262144 \
  --moe-backend offload --speculative-num-steps 5
```

## Measure from the client terminal

Run this once per fresh server, after it is ready. For a server on another host, set `BENCH_URL` to its API root. Use a new output directory for each run.

```bash
url="${BENCH_URL:-http://127.0.0.1:${PORT:-1919}}"
out=$(mktemp -d)
head -n 8 warmup.jsonl > "$out/first.jsonl"
tail -n +9 warmup.jsonl > "$out/burn.jsonl"
python "$tools/measure.py" --url "$url" --prompts "$out/first.jsonl" \
  --out "$out/start.json" --clients 8 --count 8 --max-tokens 256
sleep 1.15
```

### Single request

Run the four groups in order on the same server. Each sends ten requests sequentially with a 1,024-token output cap.

```bash
for group in code-1k chat-1k code-8k chat-8k
do
  python "$tools/measure.py" --url "$url" --prompts "$group.jsonl" \
    --out "$out/$group.json" --clients 1 --count 10 --max-tokens 1024 || break
  sleep 1.15
done
```

For input speed, divide total prompt tokens by the sum of `ttft_s`. For generation, divide the sum of `output_tokens - 1` by the sum of `last_s - first_s` across replies with positive spans and more than one output token. The first nonempty chunk can contain reasoning.

### Sustained requests

Start a fresh server and run the eight-request startup above once. Each client submits a new question as soon as its last reply ends. The 60-second warmup drains before measurement. Every configuration starts at the first formal question and stops issuing requests at 300 seconds.

```bash
clients=24
python "$tools/measure.py" --url "$url" --prompts "$out/burn.jsonl" \
  --out "$out/burn.json" --clients "$clients" --duration 60 --max-tokens 1024 --timeout 1000 &&
sleep 1.15 &&
python "$tools/measure.py" --url "$url" --prompts formal.jsonl \
  --out "$out/score.json" --clients "$clients" --duration 300 --max-tokens 2048 --timeout 1200
```

Read `summary.window_output_tps` for the chart. The client estimates the share of output inside the window from each request's nonempty stream chunks. `summary.full_output_tps` includes the final drain. Both include queueing and prefill. The client uses temperature zero and counts reasoning tokens. Discard runs with stream errors, missing usage or incomplete responses.

## Interpret the CSV

- **curve** uses a separate MATH training split to select settings for one client, 2–8 clients and 16 or more. The screen used 4, 8 and 16 requests capped at 512 tokens. Candidates were retested on 8, 16 and 32 fresh questions capped at 1,024. The highest point on each Qwen4 Q4 curve had two more independent starts. Flash-Next IQ2 had one additional start. Take the median for repeated points.
- **aligned** records additional Strata slot counts at the same 256K context limit. Verify the effective number of slots in `concurrency.serving` under `/v1/status`. The CSV distinguishes clients, configured limits and server slots.
- **series** adds BigRabbit load curves. For Qwen4 [UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q8_K_XL), set `GGUF` to its first shard and use the command in the matching row. The Q4 and Q8 settings differ.
- **longout** uses the same protocol with `--max-tokens 8192` on the timed command. The startup and warmup caps stay unchanged. `capped` counts responses that reached the output limit.
- **control** records matched fixed-slot settings for the separate BigRabbit configuration table. The 5090 AIMD rows come from the original curve. For Q4, `reference-br` uses the base settings across loads. A fixed 16-slot run with more clients includes waiting time. The labels in the CSV describe the settings. A blank cache count means the engine did not supply it. On the 4090 the tiered 16-client point is the median of three starts. Each other cell is one run. Fixed-slot controls do not enter the README chart.
- The concurrent chart uses a 256K context limit for BigRabbit and Strata. The original FreeToken concurrent results use a 32K limit. The per-run commands also record context limits for single requests. The 8K label on the client benchmark describes prompt length.
- BigRabbit v0.0.1 ran with Safety off and used AIMD for the README results. The throughput table reports the best measured point per engine. Take the median across identical repeats before selecting the best point.
- FreeToken used [0.2.5](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.5). Set `DFLASH` to the [Qwen4 DFlash2 directory](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). For Strata we used [CLI 0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) and the [0.1.89 CUDA Qwen4 engine](https://github.com/Niko1221/Strata/releases/tag/v0.2.37). Set `STRATA_UPDATE_FEED=https://github.com/Niko1221/Strata/releases/download/v0.2.37` in the Strata server environment. Confirm the actual engine version and drafting mode in the launch log.

## Flash-Next

Use the [Unsloth GGUF revision](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a) and keep the original quantization directory. Set `GGUF` to the first shard. For MTP, place `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` beside the quantization directory and set `MTP` to that file. If a run calls for `DFLASH`, use [these weights](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6). Flash-Next used FreeToken 0.2.4 and Strata CUDA engine 0.1.84.
