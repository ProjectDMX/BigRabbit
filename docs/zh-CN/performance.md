# 推理性能

[English](../performance.md) · **简体中文**　|　[复现步骤](../../benchmarks/serving/throughput/) · [测量数据与启动参数](../data/serving-0.0.2.csv)

## 智能体工作负载

八个编程智能体协作制作了三维动画 [Big Rabbit Ride](../../assets/readme/rabbit-ride-demo.mp4)。在一张 RTX 5090 上，大白兔用 **15.9 分钟**回放了全部 953 个请求。

<p align="center">
  <a href="../../assets/readme/rabbit-ride-demo.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../../assets/benchmarks/ride-still.jpg"><img width="376" align="middle" src="../../assets/benchmarks/ride.webp" alt="小兔骑车穿过樱花林，点击观看完整动画。"></picture></a>
  <picture><source type="image/svg+xml" srcset="../../assets/readme/build-time.svg"><img width="454" align="middle" src="../../assets/readme/build-time.png" alt="回放耗时，单位为分钟。 BigRabbit 15.9, Strata 18.0, FreeToken 45.7, llama.cpp 62.6，Ollama 104.3."></picture>
</p>

<sub>论文实验 · Flash-Next 125B · [八智能体回放](https://arxiv.org/pdf/2612.22935#page=2) · [SWE-rebench 64 路对照](https://arxiv.org/pdf/2612.22935#page=14)</sub>

## 并发吞吐

**单张 RTX 5090 · 输出 tok/s**

GPQA Diamond · BeyondAIME · APEX Shortlist · HMMT · MATH-500

| 模型 | 大白兔 · 256K | Strata · 256K | FreeToken · 32K |
|:---|---:|---:|---:|
| Qwen4-35B-A3B · UD-Q4_K_XL | **2,047.8** (32) | 871.5 (8) | 836.4 (24) |
| Flash-Next 125B · UD-IQ2_XS | **522.1** (16) | 376.9 (16) | 272.9 (16) |

<sub>每个请求最多输出 2,048 个 token。各取实测最高值，括号内为客户端数。重复测量先取中位数。列标题标明上下文上限。</sub>

大白兔在 Qwen4 上固定 32 路，连续 5 分钟实测 **2,047.8 tok/s**。使用自适应并发（AIMD）时，24 路三次测量的中位数为 **1,783.3 tok/s**。Flash-Next 使用 AIMD，取 16 路两次测量的中位数。

每轮计时 5 分钟，包含排队和预填。每行的三个引擎使用同一台机器、同一份权重和相同顺序的题单。

并发和单请求测试均使用大白兔 v0.0.2 对应的引擎源码（关闭 Safety）和 Strata [CLI 0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35)。

<sub>**Qwen4** · Strata CUDA 引擎 0.1.89（随 [v0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) 发布） · FreeToken [0.2.5](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.5)<br>
**Flash-Next** · Strata CUDA 引擎 0.1.84 · FreeToken [0.2.4](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.4)</sub>

<details>
<summary>RTX 4090 · 并发吞吐</summary>

| 模型 | 大白兔 · 256K | Strata · 256K | FreeToken · 32K |
|:---|---:|---:|---:|
| Qwen4-35B-A3B · UD-Q4_K_XL | **919.4** (16) | 459.8 (8) | 429.2 (16) |
| Flash-Next 125B · UD-IQ2_XS | **250.2** (16) | 155.7 (8) | 108.7 (32) |

</details>

### 8 路并发对照

在同一张 RTX 5090 上运行 Qwen4 Q4，大白兔的持续输出吞吐比 Strata **高 23.6%**。

| 显卡 | 模型 | 大白兔 | Strata | FreeToken |
|:---|:---|---:|---:|---:|
| RTX 5090 | Qwen4 Q4 | 1,076.9 | 871.5 | 673.4 |
| RTX 4090 | Qwen4 Q4 | 670.4 | 459.8 | 424.6 |
| RTX 5090 | Flash-Next IQ2 | 465.7 | 368.9 | 271.0 |
| RTX 4090 | Flash-Next IQ2 | 244.1 | 155.7 | 108.1 |

<sub>每个请求最多输出 2,048 个 token。各取 8 个客户端下最高的 5 分钟平均吞吐（tok/s）。客户端数包含排队请求，[数据表](../data/serving-0.0.2.csv)列出每次运行的服务端槽位数。</sub>

## 大白兔配置对照

**Qwen4 Q4 · 256K 上下文上限 · MTP 3 步 · 输出 tok/s**

| 显卡 | 专家计算 | 并发调度 | KV 放置 | 16 个客户端 | 32 个客户端 |
|:---|:---|:---|:---|---:|---:|
| RTX 5090 | offload | AIMD | GPU | 1,562.6 | 1,377.8 |
| RTX 5090 | offload | 固定 | GPU | 1,565.6 | 2,047.8 |
| RTX 4090 | hybrid | 固定 | overflow | 883.3 | 733.7 |
| RTX 4090 | hybrid | 固定 | GPU | 919.4 | 779.0 |

<sub>固定并发时，每个客户端分配一个槽位。AIMD 会随负载调整同时运行的请求数。</sub>

<details>
<summary>1–32 路 · Qwen4 Q4 与 Flash-Next IQ2</summary>

各档取实测最高输出吞吐（tok/s），配置随负载变化。4090 跑 Qwen4 时，32 个客户端下表现最好的是同时运行 16 个请求。

| 客户端 | Qwen4 · 5090 | Qwen4 · 4090 | Flash-Next · 5090 | Flash-Next · 4090 |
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
<summary>更多权重格式 · 单路、8 路和 16 路</summary>

下表单位为 tok/s。Qwen4 Q4 各档均用 hybrid、overflow KV 和 MTP 2 步，UD-Q8_K_XL 均用 hybrid、GPU KV 并关闭 MTP。BF16、IQ3 与 IQ4 按各档负载选参。

| 显卡 | 权重 | 单路 | 8 路 | 16 路 |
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
<summary>Qwen4 Q4 · 每个请求的输出上限为 2,048 或 8,192</summary>

每组对照只改变输出上限。表中列出吞吐（tok/s）以及达到上限的请求数与总请求数。

| 显卡 | 输出上限 | 单路 | 达到上限 | 8 路 | 达到上限 |
|:---|---:|---:|---:|---:|---:|
| RTX 5090 | 2,048 | 352.6 | 33 / 71 | 1,076.9 | 97 / 213 |
| RTX 5090 | 8,192 | 362.7 | 0 / 30 | 1,170.6 | 0 / 96 |
| RTX 4090 | 2,048 | 231.6 | 24 / 51 | 670.4 | 63 / 136 |
| RTX 4090 | 8,192 | 244.8 | 0 / 18 | 729.3 | 1 / 60 |

</details>

## 单请求

**8K 输入 · 输入 / 生成（tok/s）**

每格测量 10 条输入。输入速度用总输入 token 数除以首个输出片段的等待时间之和。生成速度由同一客户端统计首个输出片段之后的生成速率。

| 权重 | 显卡 | 数据集 | 大白兔 | Strata | FreeToken |
|:---|:---|:---|---:|---:|---:|
| Qwen4 Q4 | 5090 | LongBench LCC | 9,642 / 419 | 7,345 / 685 | 6,767 / 460 |
| Qwen4 Q4 | 5090 | WildChat | 9,737 / 276 | 7,193 / 450 | 6,518 / 287 |
| Qwen4 Q4 | 4090 | LongBench LCC | 6,176 / 259 | 3,932 / 365 | 3,876 / 314 |
| Qwen4 Q4 | 4090 | WildChat | 6,482 / 189 | 3,875 / 255 | 4,351 / 202 |
| Flash-Next IQ2 | 5090 | LongBench LCC | 4,307 / 191 | 7,983 / 310 | 4,915 / 184 |
| Flash-Next IQ2 | 5090 | WildChat | 4,312 / 166 | 7,662 / 267 | 4,864 / 185 |
| Flash-Next IQ2 | 4090 | LongBench LCC | 3,254 / 118 | 4,934 / 164 | 2,507 / 83 |
| Flash-Next IQ2 | 4090 | WildChat | 3,228 / 106 | 4,716 / 149 | 2,935 / 86 |

<sub>大白兔与 Strata 的上下文上限为 256K。FreeToken 在 5090 上跑 Qwen4 时为 256K，其他组为 32K。</sub>

<details>
<summary>1K 输入 · 输入 / 生成（tok/s）</summary>

| 权重 | 显卡 | 数据集 | 大白兔 | Strata | FreeToken |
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
<summary>首页图表 · 大白兔 8K 代码预填与解码</summary>

首页双柱图使用 LongBench LCC 的输入速度和引擎独立解码步的速度。解码只计独立解码步提交的 token 及这些步的耗时。单位为 tok/s。

| 权重 | 5090 输入 | 5090 解码 | 4090 输入 | 4090 解码 |
|:---|---:|---:|---:|---:|
| Qwen4 · UD-Q4_K_XL | 9,642 | 419.1 | 6,176 | 260.5 |
| Qwen4 · Q8_0 | 7,896 | 316.8 | 5,641 | 166.8 |
| Qwen4 · BF16 | 5,449 | 99.9 | 3,164 | 63.7 |
| Flash-Next · UD-IQ2_XS | 4,307 | 191.3 | 3,254 | 118.0 |
| Flash-Next · UD-IQ3_XXS | 4,309 | 168.7 | 3,330 | 108.4 |
| Flash-Next · UD-IQ4_XS | 4,073 | 140.8 | 3,303 | 93.5 |

</details>

[复现表格与启动命令](../data/serving-0.0.2.csv) · [数据集与脚本](../../benchmarks/serving/throughput/)

## 社区实测榜

同一显卡、同一模型，按整轮平均输出吞吐取最高值。[提交成绩 →](https://github.com/ProjectDMX/BigRabbit/issues/new?template=6-benchmark.yml)

### RTX 4070 · 12 GB

| 模型 | 最高 tok/s | 量化 | 贡献者 | 时长 | 数据集 | 并发 |
|:---|---:|:---|:---|---:|:---|:---|
| Qwen4-35B-A3B | **214.9** | UD-Q4_K_XL | [Joseph Ao](https://github.com/killerfrost22) · [#6](../../benchmarks/serving/qwen4-rtx4070.md) | 180 秒 | MATH | 固定 16 路 |
