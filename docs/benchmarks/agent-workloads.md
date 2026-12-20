# Agent workloads

[← Performance](../performance.md) · [Eight-agent replay](#eight-agent-replay)

## Coding agents

BigRabbit averaged **1.39×** Strata’s decode throughput on SWE-rebench.

<picture>
  <source media="(max-width: 690px)" srcset="../../assets/benchmarks/swe-rebench-mobile.svg">
  <img width="100%" src="../../assets/benchmarks/swe-rebench.svg" alt="Aggregate decode throughput on SWE-rebench. BigRabbit led Strata in all nine combinations, ranging from 1.08× on the RTX 5090 with IQ4_XS to 1.75× on the RTX A6000 with IQ3_XXS. Exact results follow.">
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

## Eight-agent replay

BigRabbit replayed **953 requests in 15.9 minutes** on one RTX 5090 for the 3D animation [*Big Rabbit Ride*](../../assets/readme/rabbit-ride-demo.mp4).

<p align="center">
  <a href="../../assets/readme/rabbit-ride-demo.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../../assets/benchmarks/ride-still.jpg"><img width="376" align="middle" src="../../assets/benchmarks/ride.webp" alt="A rabbit cycles past cherry trees. Watch the full 3D animation."></picture></a>
  <picture><source type="image/svg+xml" srcset="../../assets/readme/build-time.svg"><img width="454" align="middle" src="../../assets/readme/build-time.png" alt="Replay time in minutes. BigRabbit 15.9, Strata 18.0, FreeToken 45.7, llama.cpp 62.6 and Ollama 104.3."></picture>
</p>

Queueing and prefill took **0.7 s per request** on BigRabbit, compared with **4.6 s** on four-slot Strata.

<details>
<summary>Replay setup and engine versions</summary>

Eight coding agents built the scene in 48 steps. We preserved the request dependencies from this WorldBuild Bench task and timed the replay through the last response. Median input and output lengths were 24K and 60 tokens.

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
