# Performance

**English** · [简体中文](zh-CN/performance.md)　|　[Reproduce](../benchmarks/serving/throughput/) · [Measurements and launch commands](data/serving-0.0.1.csv)

## Agent workloads

Eight coding agents built [*Big Rabbit Ride*](../assets/readme/rabbit-ride-demo.mp4), a 3D animation. BigRabbit replayed all **953 requests in 15.9 minutes** on one RTX 5090.

<p align="center">
  <a href="../assets/readme/rabbit-ride-demo.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/benchmarks/ride-still.jpg"><img width="376" align="middle" src="../assets/benchmarks/ride.webp" alt="A rabbit cycles past cherry trees. Watch the full 3D animation."></picture></a>
  <picture><source type="image/svg+xml" srcset="../assets/readme/build-time.svg"><img width="454" align="middle" src="../assets/readme/build-time.png" alt="Replay time in minutes. BigRabbit 15.9, Strata 18.0, FreeToken 45.7, llama.cpp 62.6 and Ollama 104.3."></picture>
</p>

<sub>Paper results · Flash-Next 125B · [Eight-agent replay](https://arxiv.org/pdf/2612.22935#page=2) · [SWE-rebench with 64 sessions](https://arxiv.org/pdf/2612.22935#page=14)</sub>

## Sustained throughput

**RTX 5090 · output tok/s**

GPQA Diamond · BeyondAIME · APEX Shortlist · HMMT · MATH-500

| Checkpoint | BigRabbit · 256K | Strata · 256K | FreeToken · 32K |
|:---|---:|---:|---:|
| Qwen4-35B-A3B · UD-Q4_K_XL | 1,708.4 (24) | 871.5 (8) | 836.4 (24) |
| Flash-Next 125B · UD-IQ2_XS | 518.4 (16) | 368.9 (8) | 272.9 (16) |

<sub>Headers show context limits. Best rates on the measured curves, with clients in parentheses. BigRabbit used adaptive concurrency. Repeated runs use the median.</sub>

## BigRabbit configurations

**Qwen4 Q4 · 256K context limit · three MTP steps · output tok/s**

| GPU | MoE backend | Concurrency | KV placement | 16 clients | 32 clients |
|:---|:---|:---|:---|---:|---:|
| RTX 5090 | offload | Adaptive | GPU | 1,496.4 | 1,323.8 |
| RTX 5090 | offload | Fixed | GPU | 1,501.2 | **1,935.6** |
| RTX 4090 | hybrid | Fixed | Tiered | 670.9 | 608.7 |
| RTX 4090 | hybrid | Fixed | Overflow | 827.9 | 722.7 |
| RTX 4090 | hybrid | Fixed | GPU | **876.0** | **757.3** |

<sub>Adaptive runs use AIMD to set concurrency. Fixed runs allow one running request per client.</sub>

<details>
<summary>Q4 · 1 to 32 clients with settings selected by load</summary>

| Clients | 5090 tok/s | 5090 settings | 4090 tok/s | 4090 settings |
|---:|---:|:---|---:|:---|
| 1 | 347.9 | offload · tiered · MTP 5 · AIMD | 228.6 | offload · tiered · MTP 4 · AIMD |
| 2 | 441.8 | offload · tiered · MTP 5 · AIMD | 325.7 | hybrid · tiered · MTP 3 · AIMD ≤16 |
| 4 | 673.3 | offload · tiered · MTP 5 · AIMD | 403.0 | hybrid · tiered · MTP 3 · AIMD ≤16 |
| 8 | 969.5 | offload · tiered · MTP 5 · AIMD | 549.6 | hybrid · tiered · MTP 3 · AIMD ≤16 |
| 16 | 1,496.4 | offload · GPU · MTP 3 · AIMD | 670.9 | hybrid · tiered · MTP 3 · fixed 16 |
| 24 | 1,708.4 | offload · GPU · MTP 3 · AIMD | 636.7 | hybrid · tiered · MTP 3 · fixed 16 |
| 32 | 1,323.8 | offload · GPU · MTP 3 · AIMD | 641.7 | hybrid · tiered · MTP 3 · fixed 16 |

</details>

<details>
<summary>Q4 and Q8 · same settings across client counts within each row, AIMD, output tok/s</summary>

| GPU | Weights | Settings | 1 client | 8 clients | 16 clients |
|:---|:---|:---|---:|---:|---:|
| 5090 | UD-Q4_K_XL | hybrid · tiered · MTP 2 | 293.0 | 838.3 | 1,154.2 |
| 5090 | UD-Q8_K_XL | hybrid · GPU · MTP off | 152.4 | 513.8 | 612.6 |
| 4090 | UD-Q4_K_XL | hybrid · tiered · MTP 2 | 200.8 | 490.5 | 595.0 |
| 4090 | UD-Q8_K_XL | hybrid · GPU · MTP off | 93.5 | 294.4 | 327.6 |

</details>

<details>
<summary>Q4 · 2,048 vs 8,192 output tokens allowed, same settings at each load, tok/s</summary>

| GPU | Output cap | 1 client | At cap | 8 clients | At cap |
|:---|---:|---:|---:|---:|---:|
| 5090 | 2,048 | 347.9 | 33 / 70 | 969.5 | 84 / 195 |
| 5090 | 8,192 | 361.0 | 0 / 30 | 970.8 | 0 / 76 |
| 4090 | 2,048 | 228.6 | 24 / 50 | 549.6 | 53 / 110 |
| 4090 | 8,192 | 246.0 | 0 / 18 | 502.0 | 1 / 45 |

</details>

## Single request

**8K inputs · input / generation (tok/s)**

| Checkpoint | GPU | Dataset | BigRabbit | Strata | FreeToken |
|:---|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 5090 | LongBench LCC | 9,172 / 409 | 7,345 / 685 | 6,767 / 460 |
| Qwen4 Q4 | 5090 | WildChat | 8,873 / 275 | 7,193 / 450 | 6,518 / 287 |
| Qwen4 Q4 | 4090 | LongBench LCC | 5,660 / 242 | 3,932 / 365 | 3,876 / 314 |
| Qwen4 Q4 | 4090 | WildChat | 5,310 / 187 | 3,875 / 255 | 4,351 / 202 |
| Flash-Next IQ2 | 5090 | LongBench LCC | 3,630 / 192 | 7,983 / 310 | 4,915 / 184 |
| Flash-Next IQ2 | 5090 | WildChat | 3,498 / 165 | 7,662 / 267 | 4,864 / 185 |
| Flash-Next IQ2 | 4090 | LongBench LCC | 2,907 / 131 | 4,934 / 164 | 2,507 / 83 |
| Flash-Next IQ2 | 4090 | WildChat | 2,767 / 110 | 4,716 / 149 | 2,935 / 86 |


<details>
<summary>1K inputs · input / generation (tok/s)</summary>

| Checkpoint | GPU | Dataset | BigRabbit | Strata | FreeToken |
|:---|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 5090 | LongBench LCC | 5,875 / 380 | 5,292 / 653 | 1,834 / 456 |
| Qwen4 Q4 | 5090 | WildChat | 5,700 / 268 | 5,010 / 443 | 1,735 / 277 |
| Qwen4 Q4 | 4090 | LongBench LCC | 2,111 / 245 | 3,091 / 363 | 861 / 306 |
| Qwen4 Q4 | 4090 | WildChat | 1,923 / 186 | 2,880 / 239 | 827 / 199 |
| Flash-Next IQ2 | 5090 | LongBench LCC | 771 / 185 | 2,966 / 307 | 1,302 / 185 |
| Flash-Next IQ2 | 5090 | WildChat | 755 / 162 | 2,859 / 262 | 1,255 / 179 |
| Flash-Next IQ2 | 4090 | LongBench LCC | 588 / 128 | 1,349 / 160 | 567 / 84 |
| Flash-Next IQ2 | 4090 | WildChat | 546 / 113 | 1,259 / 146 | 548 / 89 |

</details>

[Run data and commands](data/serving-0.0.1.csv) · [Datasets and scripts](../benchmarks/serving/throughput/)
