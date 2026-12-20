# Performance

[← README](../README.md#sota-performance) · [Agent workloads](#agent-workloads) · [Maximum throughput](#maximum-throughput) · [Single request](#single-request) · [Long prompts](#long-prompts) · [Safety](#safety)

## Agent workloads

### Eight-agent replay

Eight coding agents built [*Big Rabbit Ride*](../assets/readme/rabbit-ride-demo.mp4), a 3D animation, in 48 steps. On a single RTX 5090, BigRabbit replayed all **953 requests in 15.9 minutes**.

<p align="center">
  <a href="../assets/readme/rabbit-ride-demo.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/benchmarks/ride-still.jpg"><img width="376" align="middle" src="../assets/benchmarks/ride.webp" alt="A rabbit cycles past cherry trees. Watch the full 3D animation."></picture></a>
  <picture><source type="image/svg+xml" srcset="../assets/readme/build-time.svg"><img width="454" align="middle" src="../assets/readme/build-time.png" alt="Replay time in minutes. BigRabbit 15.9, Strata 18.0, FreeToken 45.7, llama.cpp 62.6 and Ollama 104.3."></picture>
</p>

Queueing and prefill took **0.7 s per request** on BigRabbit, compared with **4.6 s** on four-slot Strata.

<details>
<summary>Replay setup and engine versions</summary>

We preserved the request dependencies from this WorldBuild Bench task and timed the replay through the last response. Median input and output lengths were 24K and 60 tokens.

All engines served Qwen3.8-Flash-Next UD-IQ2_XS with speculative decoding off. Each completed 953 requests and generated 140,609 tokens.

| Engine | Slots | Minutes |
|---|---:|---:|
| BigRabbit | Adaptive, up to 8 | **15.9** |
| Strata 0.2.11 | 4 | 18.0 |
| FreeToken 0.2.2 | 4 | 45.7 |
| llama.cpp b12590 | 6 | 62.6 |
| Ollama 0.40.16 | 6 | 104.3 |

[Figure 2](https://arxiv.org/pdf/2612.22935#page=2) · [Evaluation in §8.2](https://arxiv.org/pdf/2612.22935#page=14)

</details>

### Coding agents

Across nine GPU and quantization combinations, BigRabbit averaged **1.39×** Strata’s aggregate decode throughput on SWE-rebench.

<picture>
  <source media="(max-width: 690px)" srcset="../assets/benchmarks/swe-rebench-mobile.svg">
  <img width="100%" src="../assets/benchmarks/swe-rebench.svg" alt="Aggregate decode throughput on SWE-rebench. BigRabbit led Strata in all nine combinations, ranging from 1.08× on the RTX 5090 with IQ4_XS to 1.75× on the RTX A6000 with IQ3_XXS. Exact results follow.">
</picture>

<sub>Qwen3.8-Flash-Next (125B) · 64 concurrent sessions · Speculative decoding off · [Figure 7](https://arxiv.org/pdf/2612.22935#page=14)</sub>

<details>
<summary>Throughput by GPU and quantization · 64 sessions</summary>

| GPU | GGUF | BigRabbit tok/s | Strata tok/s | Strata slots | Ratio |
|---|---|---:|---:|---:|---:|
| RTX 4090 | UD-IQ2_XS | 174.91 | 145.05 | 8 | 1.21× |
| RTX 4090 | UD-IQ3_XXS | 149.49 | 125.95 | 8 | 1.19× |
| RTX 4090 | UD-IQ4_XS | 121.60 | 96.30 | 4 | 1.26× |
| RTX 5090 | UD-IQ2_XS | 419.77 | 289.51 | 8 | 1.45× |
| RTX 5090 | UD-IQ3_XXS | 366.39 | 261.72 | 8 | 1.40× |
| RTX 5090 | UD-IQ4_XS | 249.48 | 231.36 | 8 | 1.08× |
| RTX A6000 | UD-IQ2_XS | 341.33 | 203.14 | 8 | 1.68× |
| RTX A6000 | UD-IQ3_XXS | 338.94 | 194.22 | 8 | **1.75×** |
| RTX A6000 | UD-IQ4_XS | 276.58 | 179.13 | 8 | 1.54× |

BigRabbit divides all decoded tokens, including tokens generated during prefill, by the time spent on decode-only steps. Time spent on mixed steps counts toward prefill. The 1.39× average is the arithmetic mean of the nine unrounded BigRabbit-to-Strata ratios.

Each pair used the same checkpoint on one GPU with 64 closed-loop sessions and a 131,072-token context limit. We compared the default concurrency with a setting tuned in three-minute trials and report the better result. Strata 0.2.11 was the fastest baseline on this workload.

[Full results for coding, math and other workloads · §8](https://arxiv.org/abs/2612.22935)

</details>

## Maximum throughput

On one RTX 5090, BigRabbit served Qwen4-35B-A3B at **1,552.0 tok/s** for five minutes with a median time to first token of **197 ms**. That’s **1.97×** FreeToken’s best result and **3.10×** Strata’s on the same checkpoint.

Each engine ran at several client counts. The table shows its best output in tokens per second of wall time, including prefill and queueing.

| Model | GPU | BigRabbit | FreeToken | Strata |
|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 4090 | **742.6** | 397.8 | 490.8 |
| Qwen4 Q4 | 5090 | **1,552.0** | 789.3 | 500.4 |
| Flash-Next IQ2 | 4090 | **221.4** | 106.8 | 132.3 |
| Flash-Next IQ2 | 5090 | **326.3** | 232.0 | 211.9 |
| Flash-Next IQ2 | A6000 | **319.8** | 187.7 | 183.9 |
| Flash-Next IQ3 | 4090 | **185.4** | 83.5 | 116.9 |
| Flash-Next IQ3 | 5090 | **264.1** | 189.9 | 181.1 |
| Flash-Next IQ3 | A6000 | **294.5** | 150.7 | 156.5 |
| Flash-Next IQ4 | 4090 | **135.6** | 57.3 | 89.3 |
| Flash-Next IQ4 | 5090 | **191.9** | 116.6 | 142.3 |
| Flash-Next IQ4 | A6000 | **239.5** | 118.5 | 150.7 |

Qwen4 uses UD-Q4_K_XL. Flash-Next 125B uses UD-IQ2_XS, UD-IQ3_XXS and UD-IQ4_XS. [All measured client counts and builds](data/scaling.csv)

<details>
<summary>Client count at each engine’s maximum</summary>

| Model | GPU | BigRabbit | FreeToken | Strata |
|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 4090 | 16 | 16 | 8 |
| Qwen4 Q4 | 5090 | 24 | 8 | 1 |
| Flash-Next IQ2 | 4090 | 16 | 4 | 1 |
| Flash-Next IQ2 | 5090 | 16 | 8 | 1 |
| Flash-Next IQ2 | A6000 | 16 | 8 | 8 |
| Flash-Next IQ3 | 4090 | 8 | 4 | 1 |
| Flash-Next IQ3 | 5090 | 16 | 4 | 1 |
| Flash-Next IQ3 | A6000 | 16 | 8 | 8 |
| Flash-Next IQ4 | 4090 | 8 | 4 | 1 |
| Flash-Next IQ4 | 5090 | 8 | 2 | 1 |
| Flash-Next IQ4 | A6000 | 16 | 8 | 8 |

Client counts include queued requests. We tested all three engines up to 16 clients. Only BigRabbit ran above 16 on Qwen4.
</details>

<details>
<summary>Qwen4-35B-A3B Q4 · Output by client count</summary>

**RTX 4090**

| Engine | 1 | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|
| BigRabbit | 240.6 | 421.5 | 578.3 | 742.6 |
| FreeToken | 259.3 | 374.7 | 395.1 | 397.8 |
| Strata | 351.1 | 393.1 | 490.8 | 472.5 |

**RTX 5090**

| Engine | 1 | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|
| BigRabbit | 338.2 | 705.0 | 1,042.8 | 1,366.3 |
| FreeToken | 344.5 | 594.2 | 789.3 | 656.2 |
| Strata | 500.4 | 447.6 | 481.4 | 453.0 |

BigRabbit also ran above 16 clients. On the 4090, 24 and 32 clients delivered 707.0 and 646.5 tok/s. On the 5090, 24, 32 and 48 clients delivered 1,552.0, 1,316.5 and 1,317.8 tok/s.

</details>

<details>
<summary>Flash-Next 125B IQ4 · Output by client count</summary>

**RTX 4090**

| Engine | 1 | 2 | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|---:|
| BigRabbit | 82.5 | 110.0 | 120.1 | 135.6 | 127.0 |
| FreeToken | 50.9 | 55.2 | 57.3 | 44.5 | 33.2 |
| Strata | 89.3 | 71.1 | 75.8 | 68.4 | 65.0 |

**RTX 5090**

| Engine | 1 | 2 | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|---:|
| BigRabbit | 120.7 | 152.1 | 174.9 | 191.9 | 191.7 |
| FreeToken | 109.6 | 116.6 | 104.0 | 88.9 | 76.4 |
| Strata | 142.3 | 131.6 | 129.8 | 109.4 | 108.5 |

**RTX A6000**

| Engine | 1 | 2 | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|---:|
| BigRabbit | 88.6 | 131.1 | 158.1 | 216.0 | 239.5 |
| FreeToken | 67.8 | 73.7 | 94.2 | 118.5 | 78.5 |
| Strata | 118.8 | 119.2 | 136.7 | 150.7 | 145.1 |

</details>

<details>
<summary>RTX 5090 · Qwen4 Q4 latency and throughput</summary>

At 24 clients we recorded 309 first-token timings and zero errors. BigRabbit used the offload backend and four MTP steps. At 32 and 48 clients the concurrency controller reduced the number of running requests, increasing queue time.

| Clients | Output tok/s | Mean active | Tok/s per active stream | First token p50 | p95 |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,366.3 | 16.0 | 85.4 | 166 ms | 218 ms |
| 24 | 1,552.0 | 24.0 | 64.8 | 197 ms | 263 ms |
| 32 | 1,316.5 | 24.1 | 54.6 | 8.44 s | 15.98 s |
| 48 | 1,317.8 | 28.2 | 46.7 | 22.38 s | 29.11 s |

Per-stream output divides total throughput by the mean number of active requests before rounding. The 16-client result uses `42c112fb`. Higher loads use `9db822f9`.
</details>

<details>
<summary>Qwen4 · 8-bit and BF16 throughput across formats</summary>

| Precision | GPU | BigRabbit | FreeToken | Strata |
|:---|:---|---:|---:|---:|
| 8-bit | 4090 | 362.5 | 145.6 | 223.4 |
| 8-bit | 5090 | 858.4 | 372.7 | 385.6 |
| BF16 | 4090 | 124.5 | 37.4 | — |
| BF16 | 5090 | 175.6 | 78.1 | — |

BigRabbit and FreeToken used Q8_0. Strata used UD-Q8_K_XL. For BF16, BigRabbit used the official Hugging Face checkpoint with `--dense-quant bf16`, and FreeToken used GGUF. We excluded FP8 dense runs. These results use different files and are outside the 11 matched comparisons.
</details>

<details>
<summary>Workload, hardware and engine settings</summary>

Clients drew from the same set of 372 GPQA Diamond and math prompts with greedy decoding and a 2,048-token output cap. Each client started a new request when its stream ended. We counted tokens received during each warm measurement window. Different client counts can reuse prior prefixes.

- **RTX 4090** · 24 GB, PCIe 4.0 ×16, i9-14900KF. BigRabbit used offload with four MTP steps for Qwen4 Q4 at one client and hybrid with two steps at higher loads.
- **RTX 5090** · 32 GB, PCIe 5.0 ×16, Ryzen 9 7950X, 400 W limit. Both BigRabbit maxima in the README used a 262,144-token context limit. Qwen4 Q4 used offload with four MTP steps and Flash-Next IQ2 used hybrid with two.
- **RTX A6000** · 48 GB, dual EPYC 7313, 14 server cores. Only windows passing the host-interference filter are included. Other traffic on the shared PCIe switch remained.

The throughput benchmarks in December 2026 used BigRabbit `42c112fb` and `9db822f9` with Safety off. Qwen4 used Strata 0.2.33 and FreeToken 0.2.5. Flash-Next used Strata 0.2.11 and FreeToken 0.2.4.

Windows lasted 5–15 minutes on the 4090 and 5090, and ten minutes on the A6000. We took the median of repeated windows for the same configuration before selecting the best result at each load. Most settings have one window. [Build, window count and duration per point](data/scaling.csv)
</details>

## Single request

The [README](../README.md#sota-performance) pairs BigRabbit’s **8K prefill** and **decode** rates in tok/s. Each bar shows the highest measured group for that GPU and format. The two bars can come from different runs. Qwen4 Q8 uses Q8_0.

| Model | GPU | 8K prefill | Decode |
|:---|:---|---:|---:|
| Qwen4 Q4 | 4090 | 6,772.7 | 293.6 |
| Qwen4 Q4 | 5090 | 9,236.1 | 449.0 |
| Qwen4 Q8 | 4090 | 5,729.4 | 177.9 |
| Qwen4 Q8 | 5090 | 7,330.3 | 307.1 |
| Qwen4 BF16 | 4090 | 3,048.9 | 86.3 |
| Qwen4 BF16 | 5090 | 5,307.8 | 136.4 |
| Flash-Next IQ2 | 4090 | 2,983.7 | 109.8 |
| Flash-Next IQ2 | 5090 | 3,894.2 | 178.5 |
| Flash-Next IQ3 | 4090 | 3,086.7 | 103.2 |
| Flash-Next IQ3 | 5090 | 3,873.8 | 160.3 |
| Flash-Next IQ4 | 4090 | 2,921.8 | 89.7 |
| Flash-Next IQ4 | 5090 | 3,905.4 | 130.2 |

[Prefill samples and timing](data/readme-prefill.csv) · [Decode settings and counters](data/readme-decode.csv)

<details>
<summary>How to read the bars</summary>

**8K prefill** divides the actual input token count by the sum of client times to first token (TTFT) for fresh 8K code or chat prompts. It includes the wait before computation begins. Each group has ten requests except for the two-prompt 4090 Q4 tuning run. The best ten-prompt group there reached 6,406.9 tok/s.

**Decode** uses [engine decode time](monitoring.md#engine-output-and-phase-rates), including drafting, verification and commit. The 5090 Q4 result used two 1K code prompts with five MTP steps. The 4090 Q4 result used eight counting prompts. The other bars use a single client sending GPQA Diamond and math prompts in sequence.
</details>

<details>
<summary>One client · End-to-end output on GPQA Diamond and math</summary>

One client sends requests sequentially. These rates include the time to first token, using the same wall clock as the maximum throughput table.

| Model | GPU | BigRabbit | FreeToken | Strata |
|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 4090 | 240.6 | 259.3 | **351.1** |
| Qwen4 Q4 | 5090 | 338.2 | 344.5 | **500.4** |
| Flash-Next IQ2 | 4090 | 105.4 | 78.8 | **132.3** |
| Flash-Next IQ2 | 5090 | 169.5 | 156.5 | **211.9** |
| Flash-Next IQ2 | A6000 | 96.0 | 100.2 | **135.2** |
| Flash-Next IQ3 | 4090 | 99.2 | 68.6 | **116.9** |
| Flash-Next IQ3 | 5090 | 152.1 | 139.2 | **181.1** |
| Flash-Next IQ3 | A6000 | 95.3 | 88.2 | **126.5** |
| Flash-Next IQ4 | 4090 | 82.5 | 50.9 | **89.3** |
| Flash-Next IQ4 | 5090 | 120.7 | 109.6 | **142.3** |
| Flash-Next IQ4 | A6000 | 88.6 | 67.8 | **118.8** |

</details>

## Single-request decode

For a comparison across engines we time the response from the first to the last content chunk. We divide the total number of tokens after the first token in each reply by the sum of these intervals. Each run uses ten prompts per group from LongBench LCC (code) or WildChat (chat), with up to 512 generated tokens per reply.

<details>
<summary>Qwen4-35B-A3B Q4 · 1K and 8K prompts</summary>

**RTX 4090**

| Engine | Code 1K | Code 8K | Chat 1K | Chat 8K |
|:---|---:|---:|---:|---:|
| BigRabbit · offload MTP4 | 247.9 | 251.4 | 188.8 | 216.5 |
| BigRabbit · auto MTP2 | 199.9 | 202.3 | 165.6 | 177.8 |
| FreeToken · DFlash2 | 318.4 | 323.3 | 209.0 | 219.5 |
| FreeToken · MTP3 | 285.8 | 295.0 | 228.5 | 243.3 |
| Strata · DFlash2 | 385.5 | 397.8 | 277.3 | 281.5 |

**RTX 5090**

| Engine | Code 1K | Code 8K | Chat 1K | Chat 8K |
|:---|---:|---:|---:|---:|
| BigRabbit · offload MTP4 | 384.0 | 389.1 | 269.9 | 278.7 |
| BigRabbit · auto MTP2 | 258.1 | 263.2 | 216.8 | 226.2 |
| FreeToken · DFlash2 | 406.3 | 453.2 | 271.8 | 264.2 |
| FreeToken · MTP3 | 401.5 | 404.7 | 314.6 | 332.1 |
| Strata · DFlash2 | 575.9 | 565.7 | 423.5 | 409.7 |

On the 4090, BigRabbit (`9db822f9`) ran once per setting and both baselines ran twice. On the 5090, each setting ran three times. BigRabbit used `42c112fb`. Strata DFlash2 was fastest in all four groups on both cards.
</details>

<details>
<summary>Flash-Next 125B · 8K code and chat prompts</summary>

Each cell shows decode tok/s for **code / chat**. The 4090 used BigRabbit with two MTP steps. The 5090 used offload with three. FreeToken used MTP and Strata used DFlash2. Each cell covers one start.

| Format | GPU | BigRabbit | FreeToken | Strata |
|:---|:---|---:|---:|---:|
| UD-IQ2_XS | 4090 | 104.5 / 100.2 | 50.1 / 45.3 | 141.1 / 124.7 |
| UD-IQ2_XS | 5090 | 175.7 / 164.0 | 158.3 / 160.9 | 231.7 / 203.2 |
| UD-IQ3_XXS | 4090 | 92.1 / 95.7 | 39.8 / 39.5 | 115.9 / 113.0 |
| UD-IQ3_XXS | 5090 | 149.9 / 153.0 | 132.7 / 145.7 | 193.3 / 181.0 |
| UD-IQ4_XS | 4090 | 78.0 / 79.8 | 30.6 / 28.1 | 87.5 / 81.9 |
| UD-IQ4_XS | 5090 | 113.7 / 124.8 | 105.1 / 113.6 | 147.3 / 140.9 |

</details>

[Client timings and sample sizes](data/single-request.csv)

## Long prompts

**Qwen4 on RTX 4090.** On fresh 64K documents, BigRabbit processed 7,102 prompt rows/s during Wave prefill. Median time to first token was 9.68 seconds. For repeated questions about a shared document, the third question reused 65,216 tokens with `--prefix-cache-policy continuation`. The two measured starts gave 0.64 and 0.73 seconds to first token. The baseline policy recorded no reuse on this workload.

**Flash-Next UD-IQ4_XS on RTX A6000.** Eight simultaneous requests each received an independent LongBench v2 document. Server-side output is measured during a 45-second window following preparation.

| Prompt per client | Preparation | Decode tok/s |
|:---|---:|---:|
| 8K | 44.2 s | 212.2 |
| 32K | 166.6 s | 211.7 |
| 64K | 339.1 s | 151.8 |

<details>
<summary>Flash-Next · Throughput by weight format on the shared A6000</summary>

| Format | 1 client | 4 clients | 8 clients |
|:---|---:|---:|---:|
| BigRabbit 2-bit | 100.5 | 208.9 | 262.4 |
| GSQ-RCO IQ2_XS | 109.0 | 200.0 | 282.4 |
| UD-IQ3_XXS | 94.2 | 180.2 | 233.1 |
| NVFP4 | 87.1 | 169.2 | 162.1 |
| UD-Q4_K_XL | 81.1 | 141.0 | 144.2 |

Each cell reports client output tok/s across two five-minute windows. The Flash-Next 2-bit, GSQ-RCO and NVFP4 checkpoints match the [quality comparison](quality.md).
</details>

## Safety

On the 4090, a controlled Qwen4 tool-review exercise used three background chat clients. The first engine token arrived at about 0.26 s in all three modes. The first visible output arrived at 0.40–0.42 s with Safety off, 0.27–0.46 s in monitor mode and 0.83–1.02 s in active mode. Each range spans two run medians. Active mode holds content while it checks the turn.

Other clients continued streaming during ten-second simulated approval waits. We set the review threshold to zero to trigger approvals in this timing exercise.
