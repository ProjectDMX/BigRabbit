# Performance

**English** · [简体中文](zh-CN/performance.md)　|　[Reproduce](../benchmarks/serving/throughput/) · [Measurements and launch commands](data/serving-0.0.2.csv)

## Agent workloads

Eight coding agents built [*Big Rabbit Ride*](../assets/readme/rabbit-ride-demo.mp4), a 3D animation. BigRabbit replayed all **953 requests in 15.9 minutes** on one RTX 5090.

<p align="center">
  <a href="../assets/readme/rabbit-ride-demo.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/benchmarks/ride-still.jpg"><img width="376" align="middle" src="../assets/benchmarks/ride.webp" alt="A rabbit cycles past cherry trees. Watch the full 3D animation."></picture></a>
  <picture><source type="image/svg+xml" srcset="../assets/readme/build-time.svg"><img width="454" align="middle" src="../assets/readme/build-time.png" alt="Replay time in minutes. BigRabbit 15.9, Strata 18.0, FreeToken 45.7, llama.cpp 62.6 and Ollama 104.3."></picture>
</p>

<sub>Paper results · Flash-Next 125B · [Eight-agent replay](https://arxiv.org/pdf/2612.22935#page=2) · [SWE-rebench with 64 sessions](https://arxiv.org/pdf/2612.22935#page=14)</sub>

## Sustained throughput

**One RTX 5090 · output tok/s**

GPQA Diamond · BeyondAIME · APEX Shortlist · HMMT · MATH-500

| Model | BigRabbit · 256K | Strata · 256K | FreeToken · 32K |
|:---|---:|---:|---:|
| Qwen4-35B-A3B · UD-Q4_K_XL | **2,047.8** (32) | 871.5 (8) | 836.4 (24) |
| Flash-Next 125B · UD-IQ2_XS | **522.1** (16) | 376.9 (16) | 272.9 (16) |

<sub>Best output rate (clients) with up to 2,048 tokens per request. Repeats use the median. Headers show context limits.</sub>

BigRabbit reached **2,047.8 tok/s** on Qwen4 with 32 fixed slots in one five-minute run. At 24 clients, adaptive concurrency (AIMD) delivered a median of **1,783.3 tok/s** over three runs. Flash-Next used AIMD at 16 clients over two runs.

Each five-minute window includes queueing and prefill. Each row uses the same GPU, weights and prompt order.

Both throughput and single-request tests used BigRabbit’s v0.0.2 engine source with Safety off and Strata [CLI 0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35).

<sub>**Qwen4** · Strata CUDA engine 0.1.89 (shipped with [v0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37)) · FreeToken [0.2.5](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.5)<br>
**Flash-Next** · Strata CUDA engine 0.1.84 · FreeToken [0.2.4](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.4)</sub>

<details>
<summary>RTX 4090 · sustained throughput</summary>

| Model | BigRabbit · 256K | Strata · 256K | FreeToken · 32K |
|:---|---:|---:|---:|
| Qwen4-35B-A3B · UD-Q4_K_XL | **919.4** (16) | 459.8 (8) | 429.2 (16) |
| Flash-Next 125B · UD-IQ2_XS | **250.2** (16) | 155.7 (8) | 108.7 (32) |

</details>

### Eight concurrent clients

On Qwen4 Q4, BigRabbit delivered **23.6% more output tokens per second** than Strata on the RTX 5090.

| GPU | Model | BigRabbit | Strata | FreeToken |
|:---|:---|---:|---:|---:|
| RTX 5090 | Qwen4 Q4 | 1,076.9 | 871.5 | 673.4 |
| RTX 4090 | Qwen4 Q4 | 670.4 | 459.8 | 424.6 |
| RTX 5090 | Flash-Next IQ2 | 465.7 | 368.9 | 271.0 |
| RTX 4090 | Flash-Next IQ2 | 244.1 | 155.7 | 108.1 |

<sub>Best 300-second rate at eight clients in tok/s, with up to 2,048 tokens per request. Clients include queued requests. The [CSV](data/serving-0.0.2.csv) lists the server slots for each run.</sub>

## BigRabbit configurations

**Qwen4 Q4 · 256K context limit · three MTP steps · output tok/s**

| GPU | MoE backend | Concurrency | KV placement | 16 clients | 32 clients |
|:---|:---|:---|:---|---:|---:|
| RTX 5090 | offload | AIMD | GPU | 1,562.6 | 1,377.8 |
| RTX 5090 | offload | Fixed | GPU | 1,565.6 | 2,047.8 |
| RTX 4090 | hybrid | Fixed | overflow | 883.3 | 733.7 |
| RTX 4090 | hybrid | Fixed | GPU | 919.4 | 779.0 |

<sub>Fixed runs use one slot per client. AIMD adjusts the number of running requests as the load changes.</sub>

<details>
<summary>1–32 clients · Qwen4 Q4 and Flash-Next IQ2</summary>

Best measured output rate at each client count, in tok/s. Settings can change between rows. On the 4090, the highest Qwen4 rate at 32 clients came from running 16 requests at a time.

| Clients | Qwen4 · 5090 | Qwen4 · 4090 | Flash-Next · 5090 | Flash-Next · 4090 |
|:---|---:|---:|---:|---:|
| 1 | 352.6 | 231.6 | 180.3 | 122.0 |
| 2 | 467.5 | 355.9 | 268.4 | 162.8 |
| 4 | 726.1 | 455.8 | 339.7 | 195.5 |
| 8 | 1,076.9 | 670.4 | 465.7 | 244.1 |
| 16 | 1,565.6 | 919.4 | 522.1 | 250.2 |
| 24 | 1,790.0 | 862.6 | 480.2 | 246.0 |
| 32 | 2,047.8 | 804.9 | 473.7 | 239.9 |

</details>

<details>
<summary>More weight formats · 1, 8 and 16 clients</summary>

In this table, Qwen4 Q4 uses hybrid, overflow KV and MTP 2 at all three loads. UD-Q8_K_XL uses hybrid and GPU KV with MTP off. BF16, IQ3 and IQ4 use settings selected for each load.

| GPU | Weights | 1 client | 8 clients | 16 clients |
|:---|:---|---:|---:|---:|
| RTX 5090 | Qwen4 · UD-Q4_K_XL | 295.9 | 972.4 | 1,415.9 |
| RTX 5090 | Qwen4 · UD-Q8_K_XL | 153.9 | 527.8 | 624.6 |
| RTX 5090 | Qwen4 · BF16 | 122.9 | 163.9 | 156.5 |
| RTX 5090 | Flash-Next · UD-IQ3_XXS | 172.6 | 358.0 | 434.5 |
| RTX 5090 | Flash-Next · UD-IQ4_XS | 140.5 | 309.3 | 345.5 |
| RTX 4090 | Qwen4 · UD-Q4_K_XL | 202.7 | 603.4 | 795.5 |
| RTX 4090 | Qwen4 · UD-Q8_K_XL | 94.0 | 305.2 | 340.9 |
| RTX 4090 | Qwen4 · BF16 | 71.0 | 93.7 | 107.0 |
| RTX 4090 | Flash-Next · UD-IQ3_XXS | 112.0 | 204.3 | 205.0 |
| RTX 4090 | Flash-Next · UD-IQ4_XS | 93.6 | 150.7 | 149.0 |

</details>

<details>
<summary>Qwen4 Q4 · 2,048 and 8,192 output tokens per request</summary>

Within each pair, only the output limit changes. Rates are in tok/s. “At cap” shows how many replies reached the limit.

| GPU | Output cap | 1 client | At cap | 8 clients | At cap |
|:---|---:|---:|---:|---:|---:|
| RTX 5090 | 2,048 | 352.6 | 33 / 71 | 1,076.9 | 97 / 213 |
| RTX 5090 | 8,192 | 362.7 | 0 / 30 | 1,170.6 | 0 / 96 |
| RTX 4090 | 2,048 | 231.6 | 24 / 51 | 670.4 | 63 / 136 |
| RTX 4090 | 8,192 | 244.8 | 0 / 18 | 729.3 | 1 / 60 |

</details>

## Single request

**8K inputs · input / generation (tok/s)**

Each cell covers ten prompts. Input speed is total input tokens divided by the sum of times to first token. The same client measures generation speed after the first token for all three engines.

| Weights | GPU | Dataset | BigRabbit | Strata | FreeToken |
|:---|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 5090 | LongBench LCC | 9,642 / 419 | 7,345 / 685 | 6,767 / 460 |
| Qwen4 Q4 | 5090 | WildChat | 9,737 / 276 | 7,193 / 450 | 6,518 / 287 |
| Qwen4 Q4 | 4090 | LongBench LCC | 6,176 / 259 | 3,932 / 365 | 3,876 / 314 |
| Qwen4 Q4 | 4090 | WildChat | 6,482 / 189 | 3,875 / 255 | 4,351 / 202 |
| Flash-Next IQ2 | 5090 | LongBench LCC | 4,307 / 191 | 7,983 / 310 | 4,915 / 184 |
| Flash-Next IQ2 | 5090 | WildChat | 4,312 / 166 | 7,662 / 267 | 4,864 / 185 |
| Flash-Next IQ2 | 4090 | LongBench LCC | 3,254 / 118 | 4,934 / 164 | 2,507 / 83 |
| Flash-Next IQ2 | 4090 | WildChat | 3,228 / 106 | 4,716 / 149 | 2,935 / 86 |

<sub>BigRabbit and Strata used 256K context limits. FreeToken used 256K for Qwen4 on the 5090 and 32K elsewhere.</sub>

<details>
<summary>1K inputs · input / generation (tok/s)</summary>

| Weights | GPU | Dataset | BigRabbit | Strata | FreeToken |
|:---|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 5090 | LongBench LCC | 7,144 / 390 | 5,292 / 653 | 1,834 / 456 |
| Qwen4 Q4 | 5090 | WildChat | 7,026 / 272 | 5,010 / 443 | 1,735 / 277 |
| Qwen4 Q4 | 4090 | LongBench LCC | 2,438 / 254 | 3,091 / 363 | 861 / 306 |
| Qwen4 Q4 | 4090 | WildChat | 2,348 / 180 | 2,880 / 239 | 827 / 199 |
| Flash-Next IQ2 | 5090 | LongBench LCC | 1,133 / 201 | 2,966 / 307 | 1,302 / 185 |
| Flash-Next IQ2 | 5090 | WildChat | 1,103 / 161 | 2,859 / 262 | 1,255 / 179 |
| Flash-Next IQ2 | 4090 | LongBench LCC | 688 / 126 | 1,349 / 160 | 567 / 84 |
| Flash-Next IQ2 | 4090 | WildChat | 661 / 111 | 1,259 / 146 | 548 / 89 |

</details>

<details>
<summary>README chart · BigRabbit prefill and decode on 8K code prompts</summary>

The README pairs input speed on LongBench LCC with the engine’s standalone decode rate. Decode counts only tokens and time from decode steps. Both rates are in tok/s.

| Weights | 5090 input | 5090 decode | 4090 input | 4090 decode |
|:---|---:|---:|---:|---:|
| Qwen4 · UD-Q4_K_XL | 9,642 | 419.1 | 6,176 | 260.5 |
| Qwen4 · Q8_0 | 7,896 | 316.8 | 5,641 | 166.8 |
| Qwen4 · BF16 | 5,449 | 99.9 | 3,164 | 63.7 |
| Flash-Next · UD-IQ2_XS | 4,307 | 191.3 | 3,254 | 118.0 |
| Flash-Next · UD-IQ3_XXS | 4,309 | 168.7 | 3,330 | 108.4 |
| Flash-Next · UD-IQ4_XS | 4,073 | 140.8 | 3,303 | 93.5 |

</details>

[Run data and commands](data/serving-0.0.2.csv) · [Datasets and scripts](../benchmarks/serving/throughput/)

## Community leaderboard

Each GPU and model pair shows its highest average output rate over a complete run. [Submit a result →](https://github.com/ProjectDMX/BigRabbit/issues/new?template=6-benchmark.yml)

### RTX 4070 · 12 GB

| Model | Max tok/s | Quantization | Contributor | Window | Dataset | Concurrency |
|:---|---:|:---|:---|---:|:---|:---|
| Qwen4-35B-A3B | **214.9** | UD-Q4_K_XL | [Joseph Ao](https://github.com/killerfrost22) · [#6](../benchmarks/serving/qwen4-rtx4070.md) | 180 s | MATH | 16 fixed |
