# 推理性能

[English](../performance.md) · **简体中文**　|　[复现步骤](../../benchmarks/serving/throughput/) · [测量数据与启动参数](../data/serving-0.0.1.csv)

## 智能体工作负载

八个编程智能体协作制作了三维动画 [Big Rabbit Ride](../../assets/readme/rabbit-ride-demo.mp4)。在一张 RTX 5090 上，大白兔用 **15.9 分钟**回放了全部 953 个请求。

<p align="center">
  <a href="../../assets/readme/rabbit-ride-demo.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../../assets/benchmarks/ride-still.jpg"><img width="376" align="middle" src="../../assets/benchmarks/ride.webp" alt="小兔骑车穿过樱花林，点击观看完整动画。"></picture></a>
  <picture><source type="image/svg+xml" srcset="../../assets/readme/build-time.svg"><img width="454" align="middle" src="../../assets/readme/build-time.png" alt="回放耗时，单位为分钟。 BigRabbit 15.9, Strata 18.0, FreeToken 45.7, llama.cpp 62.6，Ollama 104.3."></picture>
</p>

<sub>论文实验 · Flash-Next 125B · [八智能体回放](https://arxiv.org/pdf/2612.22935#page=2) · [SWE-rebench 64 路对照](https://arxiv.org/pdf/2612.22935#page=14)</sub>

## 并发吞吐

**RTX 5090 · 持续输出 tok/s**

GPQA Diamond · BeyondAIME · APEX Shortlist · HMMT · MATH-500

| 模型 | 大白兔 · 256K | Strata · 256K | FreeToken · 32K |
|:---|---:|---:|---:|
| Qwen4-35B-A3B · UD-Q4_K_XL | 1,708.4 (24) | 871.5 (8) | 836.4 (24) |
| Flash-Next 125B · UD-IQ2_XS | 518.4 (16) | 368.9 (8) | 272.9 (16) |

<sub>列标题标明上下文上限，括号内为客户端数。大白兔使用自动调度。各取实测曲线最高点，重复测量取中位数。</sub>

## 大白兔配置对照

**Qwen4 Q4 · 256K 上下文上限 · MTP 3 步 · 输出 tok/s**

| 显卡 | 专家计算 | 并发调度 | KV 放置 | 16 个客户端 | 32 个客户端 |
|:---|:---|:---|:---|---:|---:|
| RTX 5090 | offload | 自动 | GPU | 1,496.4 | 1,323.8 |
| RTX 5090 | offload | 固定 | GPU | 1,501.2 | **1,935.6** |
| RTX 4090 | hybrid | 固定 | 分层 | 670.9 | 608.7 |
| RTX 4090 | hybrid | 固定 | overflow | 827.9 | 722.7 |
| RTX 4090 | hybrid | 固定 | GPU | **876.0** | **757.3** |

<sub>自动调度由 AIMD 决定同时运行的请求数。固定调度的运行上限等于客户端数。</sub>

<details>
<summary>Q4 · 1 到 32 个客户端，按负载选参</summary>

| 客户端 | 5090 tok/s | 5090 配置 | 4090 tok/s | 4090 配置 |
|---:|---:|:---|---:|:---|
| 1 | 347.9 | offload · tiered · MTP 5 · AIMD | 228.6 | offload · tiered · MTP 4 · AIMD |
| 2 | 441.8 | offload · tiered · MTP 5 · AIMD | 325.7 | hybrid · tiered · MTP 3 · AIMD ≤16 |
| 4 | 673.3 | offload · tiered · MTP 5 · AIMD | 403.0 | hybrid · tiered · MTP 3 · AIMD ≤16 |
| 8 | 969.5 | offload · tiered · MTP 5 · AIMD | 549.6 | hybrid · tiered · MTP 3 · AIMD ≤16 |
| 16 | 1,496.4 | offload · GPU · MTP 3 · AIMD | 670.9 | hybrid · tiered · MTP 3 · 固定 16 |
| 24 | 1,708.4 | offload · GPU · MTP 3 · AIMD | 636.7 | hybrid · tiered · MTP 3 · 固定 16 |
| 32 | 1,323.8 | offload · GPU · MTP 3 · AIMD | 641.7 | hybrid · tiered · MTP 3 · 固定 16 |

</details>

<details>
<summary>Q4 与 Q8 · 各档沿用同一行的配置，AIMD，输出 tok/s</summary>

| 显卡 | 权重 | 配置 | 单路 | 8 路 | 16 路 |
|:---|:---|:---|---:|---:|---:|
| 5090 | UD-Q4_K_XL | hybrid · tiered · MTP 2 | 293.0 | 838.3 | 1,154.2 |
| 5090 | UD-Q8_K_XL | hybrid · GPU · 关闭 MTP | 152.4 | 513.8 | 612.6 |
| 4090 | UD-Q4_K_XL | hybrid · tiered · MTP 2 | 200.8 | 490.5 | 595.0 |
| 4090 | UD-Q8_K_XL | hybrid · GPU · 关闭 MTP | 93.5 | 294.4 | 327.6 |

</details>

<details>
<summary>Q4 · 输出上限 2,048 与 8,192，复用对应档位的选参</summary>

| 显卡 | 输出上限 | 单路 tok/s | 达到上限 | 8 路 tok/s | 达到上限 |
|:---|---:|---:|---:|---:|---:|
| 5090 | 2,048 | 347.9 | 33 / 70 | 969.5 | 84 / 195 |
| 5090 | 8,192 | 361.0 | 0 / 30 | 970.8 | 0 / 76 |
| 4090 | 2,048 | 228.6 | 24 / 50 | 549.6 | 53 / 110 |
| 4090 | 8,192 | 246.0 | 0 / 18 | 502.0 | 1 / 45 |

</details>

## 单请求

**8K 输入 · 输入 / 生成（tok/s）**

| 模型 | 显卡 | 数据集 | 大白兔 | Strata | FreeToken |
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
<summary>1K 输入 · 输入 / 生成（tok/s）</summary>

| 模型 | 显卡 | 数据集 | 大白兔 | Strata | FreeToken |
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

[复现表格与启动命令](../data/serving-0.0.1.csv) · [数据集与脚本](../../benchmarks/serving/throughput/)
