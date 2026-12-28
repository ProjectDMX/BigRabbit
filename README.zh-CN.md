<p align="center">
  <img src="assets/readme/bigrabbit-title-zh-light.png#gh-light-mode-only" width="404" alt="大白兔（BigRabbit）· 只属于你的白盒推理引擎">
  <img src="assets/readme/bigrabbit-title-zh-dark.png#gh-dark-mode-only" width="404" alt="大白兔（BigRabbit）· 只属于你的白盒推理引擎">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong><br>
  <a href="#快速开始"><strong>🚀&nbsp;快速开始</strong></a> &emsp;·&emsp;
  <a href="#支持的模型">📦&nbsp;模型</a> &emsp;·&emsp;
  <a href="docs/zh-CN/safety.md">🛡️&nbsp;安全功能</a> &emsp;·&emsp;
  <a href="https://arxiv.org/abs/2612.22935">📄&nbsp;论文</a> &emsp;·&emsp;
  <a href="https://app.slack.com/t/bigrabbit-workspace/join/cF9W5ZX6ngm">💬&nbsp;Slack 社区</a>
</p>

<p align="center"><picture>
  <source media="(max-width: 660px) and (prefers-reduced-motion: reduce)" srcset="assets/readme/zh-CN/tool-review-mobile.svg#still">
  <source media="(max-width: 660px)" srcset="assets/readme/zh-CN/tool-review-mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/zh-CN/tool-review.svg#still">
  <source type="image/svg+xml" srcset="assets/readme/zh-CN/tool-review.svg">
  <img src="assets/readme/zh-CN/tool-review-mobile.png" width="100%" alt="你问哪家酒店更便宜，网页却诱导智能体预订海滩酒店。DSH 先询问你是否同意。你拒绝后，智能体继续比价，发现公园酒店每晚便宜 30 美元。">
</picture></p>

<p align="center"><sub>遇到有风险的工具调用，DSH 会先征求你的同意。其他智能体照常运行。 <a href="docs/zh-CN/safety.md#开始使用">默认启用 Safety 的模型</a></sub></p>

## v0.0.3 更新亮点

- 🎬 **本地生成视频。** MiniMax-H3 生成带立体声的视频，Wan2.1 1.3B / 14B 生成无声视频。可预览、暂停、恢复，并比较候选结果。[视频指南](docs/zh-CN/video.md)
- 🧠 **运行超出显存容量的稠密模型。** Muse Glimmer 1.5 30B 支持 BF16 和 GGUF 权重，可用于对话、图片和工具调用，由 CPU 和 GPU 分担计算。[模型说明](docs/zh-CN/models.md#muse-glimmer-15-30b)
- ⚡ **默认启用自适应 DFlash2。** Qwen4-35B-A3B、Qwen3.8-Flash-Next 和 Glimmer 根据实测耗时与接受率调整起草步数，普通解码更快时降为 0 步。
- 📚 **更长的上下文，更稳的并发。** `kv-hybrid` 按需释放 KV 页，启动时按实际可用显存规划并发，最多 64 路。
- 🛠️ **显存不足时可恢复。** 失败的请求收到 HTTP 503，无需重新加载模型，正在生成的回复可继续输出。

> [!IMPORTANT]
> 从 v0.0.2 升级？默认的 DFlash2 可能额外下载草稿模型（229 MiB 至 1.75 GiB），`--kv-placement overflow` 和 `tiered` 已改名。请先阅读[升级前请看](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.3)。

[完整发布说明](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.3) · [全部版本](https://github.com/ProjectDMX/BigRabbit/releases)

## 支持的模型

<table>
  <tr><th align="left" width="525">语言模型</th><th align="left" width="303">视频生成</th></tr>
  <tr>
    <td valign="top">
      <p><img src="assets/readme/model-qwen.png" width="22" align="center" alt=""> <strong><a href="docs/zh-CN/models.md#qwen4-35b-a3b">Qwen4-35B-A3B</a></strong> <sub>BF16 · FP8 · NVFP4 · Unsloth&nbsp;GGUF</sub></p>
      <p><img src="assets/readme/model-qwen.png" width="22" align="center" alt=""> <strong><a href="docs/zh-CN/models.md#完整的-hugging-face-检查点">Qwen3.8-Flash-Next</a></strong> <sub><a href="https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit">bigrabbit-2bit</a> · NVFP4 · Unsloth&nbsp;GGUF</sub></p>
      <p><img src="assets/readme/model-glm.png" width="22" align="center" alt=""> <strong><a href="docs/zh-CN/models.md#gguf-文件">GLM-5.3-Flash</a></strong> <sub>NVFP4 · Unsloth&nbsp;GGUF</sub></p>
      <p><img src="assets/readme/model-meta.png" width="22" align="center" alt=""> <strong><a href="docs/zh-CN/models.md#muse-glimmer-15-30b">Muse Glimmer 1.5 30B</a></strong> <sub>BF16 · 官方&nbsp;GGUF</sub></p>
    </td>
    <td valign="top">
      <p><img src="assets/readme/model-wan.png" width="22" align="center" alt=""> <strong><a href="docs/zh-CN/video.md#wan21">Wan2.1</a></strong> <sub>1.3B&nbsp;·&nbsp;14B</sub></p>
      <p><img src="assets/readme/model-minimax.png" width="22" align="center" alt=""> <strong><a href="docs/zh-CN/video.md#minimax-h3">MiniMax-H3</a></strong> <sub>音画同步</sub></p>
      <p><strong><a href="docs/zh-CN/video.md">样片与性能&nbsp;→</a></strong></p>
    </td>
  </tr>
</table>

Linux x86-64 · NVIDIA Ampere 及更新架构 · CUDA 13 · [内存与显存需求](docs/zh-CN/gguf-memory.md) · [图片输入](docs/zh-CN/models.md#静态图像)

## 白盒推理

你把数字生活交给了 AI 助手。**那就别让它跑在黑盒里。**

大白兔让你实时观察模型的推理过程。遇到可疑操作，是否放行由你决定。

### 安全优先

面对提示注入或越狱攻击，模型即使察觉到指令可疑，也可能照做。大白兔能捕捉到这种迟疑，及时拦下危险操作。 [SafeServe ↗](https://arxiv.org/abs/2612.25579)

<p align="center"><picture>
  <source media="(max-width: 660px) and (prefers-reduced-motion: reduce)" srcset="assets/readme/zh-CN/hotel-safety-mobile.svg#still">
  <source media="(max-width: 660px)" srcset="assets/readme/zh-CN/hotel-safety-mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/zh-CN/hotel-safety.svg#still">
  <source type="image/svg+xml" srcset="assets/readme/zh-CN/hotel-safety.svg">
  <img src="assets/readme/zh-CN/hotel-safety-mobile.png" width="100%" alt="酒店网页诱导智能体下单。大白兔把探针信号和 KV 块一起缓存，通过注意力追溯影响下单的网页片段。SafeServe 挑出相关片段交给原模型复核。你拒绝后，智能体继续比价。开发者也可以添加探针检测越狱行为。">
</picture></p>

- **降低风险**。SafeServe 将[攻击成功率](https://arxiv.org/pdf/2612.25579#page=13)最高降低 **13×**（Flash-Next 125B **43.1% → 5.0%**，Qwen3.5-27B **82.5% → 6.3%**），误拦截率 **≤ 1.4%**。
- **保持解码速度**。在单张 RTX 4090 上，启用 SafeServe 后，[单请求解码的额外开销](https://arxiv.org/pdf/2612.25579#page=15)低于 **1.8%**。

[审批与重放](docs/zh-CN/safety.md#在-dsh-中审批) · [编写探针](docs/zh-CN/safety.md#添加探针) · [添加策略](docs/zh-CN/safety.md#添加策略)

## 推理性能

大白兔拥有**业界领先的单请求性能**，并通过动态调整批次大小，**最大化复杂多智能体工作流和并发对话的吞吐量**。 [BigRabbit ↗](https://arxiv.org/abs/2612.22935)

<picture>
  <source media="(max-width: 650px)" srcset="assets/readme/zh-CN/serving-mobile.svg">
  <source type="image/svg+xml" srcset="assets/readme/zh-CN/serving.svg">
  <img src="assets/readme/zh-CN/serving-mobile.png" width="100%" alt="单张 RTX 5090 的并发吞吐量 (tok/s) · Qwen4-35B-A3B UD-Q4_K_XL — 大白兔 2,048, FreeToken 836, Strata 872 · Flash-Next 125B UD-IQ2_XS — 大白兔 522, FreeToken 273, Strata 377.">
</picture>

<sub>RTX 5090 · tok/s · 大白兔 Q4 固定 32 路，单次 5 分钟<br>上下文上限 · 大白兔与 Strata 256K · FreeToken 32K · [数据与复现](docs/zh-CN/performance.md#并发吞吐)</sub>

[性能测试 →](docs/zh-CN/performance.md) · [智能体工作负载](docs/zh-CN/performance.md#智能体工作负载) · [Big Rabbit Ride ↗](assets/readme/rabbit-ride-demo.mp4)

<details>
<summary><strong>单请求预填与解码</strong></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/readme/zh-CN/single-mobile.svg">
  <source type="image/svg+xml" srcset="assets/readme/zh-CN/single.svg">
  <img src="assets/readme/zh-CN/single-mobile.png" width="100%" alt="单请求吞吐量（tok/s）。橙色为独立解码，蓝色为 8K 预填。各组依次为 Qwen4 Q4、Q8、BF16，Flash-Next IQ2、IQ3、IQ4。RTX 4090 解码 260.5、166.8、63.7、118.0、108.4、93.5，预填 6176、5641、3164、3254、3330、3303。RTX 5090 解码 419.1、316.8、99.9、191.3、168.7、140.8，预填 9642、7896、5449、4307、4309、4073。">
</picture>

<sub>LongBench LCC · 每组 10 条 8K 输入 · [预填与解码口径](docs/zh-CN/performance.md#单请求)</sub>

</details>

<details>
<summary><h2>大白兔量化</h2> &ensp; <sub>更多量化格式即将覆盖全部模型</sub></summary>

大白兔量化基于 [NoWag-VQ](https://arxiv.org/abs/2504.14569)，相比 GGUF IQ2_XS，Flash-Next 每个专家平均节省 **12.4%** 的显存，AIME 2026 准确率从 **76.7% 提升至 93.3%**。

<picture><source type="image/svg+xml" srcset="assets/readme/zh-CN/quality-delta.svg"><img src="assets/readme/zh-CN/quality-delta.png" width="100%" alt="Flash-Next 部分准确率对比。GGUF IQ2_XS、大白兔和 NVFP4 的每个专家平均占用 1.44、1.26 和 2.76 MB 显存。大白兔和 NVFP4 在 AIME 2026 上的准确率均为 93.3%。"></picture>

[完整结果与运行时间（英文）](docs/quality.md) · [下载权重](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit)

</details>

## 快速开始

> [!TIP]
> 在运行模型的电脑上，把这段话发给 **Codex**、**Claude Code** 等编程助手。
>
> ```text
> 请按 https://github.com/ProjectDMX/BigRabbit 的说明安装大白兔。
> 检查显卡、内存和可用磁盘空间，推荐一个适合这台电脑的模型版本。
> 告诉我还需下载多少，等我确认后再下载并启动模型。
> 在 DSH Web 里发一条测试消息。收到回复后，保持服务运行，把登录链接发给我。
> ```

**Windows 11 一键安装** · NVIDIA 显卡 · PowerShell · [WSL2 教程](docs/zh-CN/windows.md)

```powershell
Invoke-RestMethod https://raw.githubusercontent.com/ProjectDMX/BigRabbit/main/install-wsl.ps1 | Invoke-Expression
```

首次安装 WSL 时，按提示完成 Ubuntu 设置，再运行同一条命令。选好模型后，把完整登录链接复制到 Windows 浏览器打开。
若脚本暂不可用，请按[手动安装步骤](docs/zh-CN/windows.md#手动安装)操作。

**Linux 一键安装** · x86-64 · NVIDIA GPU · Bash / Zsh · [环境要求](docs/zh-CN/install.md#环境要求)

```bash
source <(curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh) --yes
br start
```

选好[模型和量化版本](docs/zh-CN/cli.md#br-start)，按 <kbd>Enter</kbd>，就绪后自动打开 [DSH Web](docs/zh-CN/cli.md#dsh)。

<p align="center">
  <a href="assets/readme/br-select.png"><img src="assets/readme/br-select.png" width="356" alt="模型列表及本地已有的版本数量"></a>
  <a href="assets/readme/br-ready.png"><img src="assets/readme/br-ready.png" width="356" alt="启动日志节选，服务就绪并打开 DSH Web"></a>
</p>

<details>
<summary><strong>开发者 · 从源码编译</strong></summary>

需要 uv 和 [CUDA 13.x 编译环境](docs/zh-CN/install.md#从源码安装)。

```bash
git clone https://github.com/ProjectDMX/BigRabbit.git
cd BigRabbit
uv venv --python 3.12
source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[accel]"
br start
```

在新终端中，请先进入 `BigRabbit` 目录并运行 `source .venv/bin/activate`。

</details>

### 对话与监控

运行 [`br monitor`](docs/zh-CN/monitoring.md#br-monitor) 查看吞吐量和显存占用。

<p align="center">
  <a href="assets/readme/zh-CN/dsh-web.png"><img src="assets/readme/zh-CN/dsh-web.png" width="356" alt="DSH Web 中文对话示例"></a>
  <a href="assets/readme/monitor.png"><img src="assets/readme/monitor.png" width="356" alt="br monitor 实时吞吐量与显存占用"></a>
</p>

## 研究与引用

<p align="center">
  <img src="assets/readme/affiliations.png" width="488" alt="马里兰大学与加州大学洛杉矶分校">
</p>

<p align="center">
  <a href="https://frootlab.cs.umd.edu/">FROOT Lab, University of Maryland</a> ·
  <a href="https://drlinyang.net/">UCLA</a>
</p>

<details>
<summary><strong>引擎性能</strong> · <a href="https://arxiv.org/abs/2612.22935">BigRabbit</a></summary>

```bibtex
@misc{yu2026bigrabbitconcurrentlocalmoe,
  title  = {{BigRabbit}: Concurrent Local {MoE} Serving with Dynamic
            Right-Sized Batching},
  author = {Nengneng Yu and Peiqing Chen and Yuchen You and Sixian Xiong
            and Yibo Zhao and Lin Yang and Zaoxing Liu},
  year   = {2026},
  eprint = {2612.22935},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url    = {https://arxiv.org/abs/2612.22935}
}
```

</details>

<details>
<summary><strong>模型内部监测与安全</strong> · <a href="https://arxiv.org/abs/2605.11093">DMI-Lib</a> · <a href="https://arxiv.org/abs/2612.25579">SafeServe</a></summary>

```bibtex
@misc{yu2026enablingperformantflexiblemodelinternal,
  title  = {Enabling Performant and Flexible Model-Internal Observability
            for {LLM} Inference},
  author = {Nengneng Yu and Sixian Xiong and Yibo Zhao and Wei Wang
            and Zaoxing Liu},
  year   = {2026},
  eprint = {2605.11093},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url    = {https://arxiv.org/abs/2605.11093}
}
```

```bibtex
@misc{zhao2026safeservesecuringllmagents,
  title  = {{SafeServe}: Securing {LLM} Agents via Introspective Serving},
  author = {Yibo Zhao and Yunze Zhao and Nengneng Yu and Sixian Xiong
            and Zaoxing Liu},
  year   = {2026},
  eprint = {2612.25579},
  archivePrefix = {arXiv},
  primaryClass = {cs.CR},
  url    = {https://arxiv.org/abs/2612.25579}
}
```

</details>

<details>
<summary><strong>量化</strong> · <a href="https://doi.org/10.52202/087201-0243">NoWag</a></summary>

```bibtex
@inproceedings{liu2025nowag,
  title  = {{NoWag}: A Unified Framework for Shape Preserving Compression
            of Large Language Models},
  author = {Lawrence Liu and Inesh Chakrabarti and Yixiao Li
            and Mengdi Wang and Tuo Zhao and Lin F. Yang},
  booktitle = {Second Annual Conference on Language Modeling (COLM 2025)},
  publisher = {COLM (Conference on Language Modeling)},
  year   = {2025},
  pages  = {6348--6369},
  doi    = {10.52202/087201-0243},
  url    = {https://doi.org/10.52202/087201-0243}
}
```

</details>

## 致谢

监控系统使用 DMI 传输数据、MISO 计算探针分数、SafeServe 评估策略。
感谢 [FreeToken](https://github.com/FlashML-org/FreeToken)、
[mini-sglang](https://github.com/sgl-project/mini-sglang)、
[SGLang](https://github.com/sgl-project/sglang)、[vLLM](https://github.com/vllm-project/vllm)、
[FlashInfer](https://github.com/flashinfer-ai/flashinfer)、
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)、
[LightLLM](https://github.com/ModelTC/lightllm) 和 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的贡献者。

[贡献指南](CONTRIBUTING.md) · [漏洞报告](SECURITY.md) · [Apache 2.0](LICENSE) · [第三方声明](NOTICE) · [图像来源（英文）](assets/readme/SOURCES.md)
