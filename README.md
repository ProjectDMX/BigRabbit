<p align="center">
  <img src="assets/readme/bigrabbit-title-light.png#gh-light-mode-only" width="460" alt="BigRabbit — White-Box Serving for Local AI">
  <img src="assets/readme/bigrabbit-title-dark.png#gh-dark-mode-only" width="460" alt="BigRabbit — White-Box Serving for Local AI">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a><br>
  <a href="#quick-start"><strong>🚀&nbsp;Quick start</strong></a> &ensp;·&ensp;
  <a href="#supported-models">📦&nbsp;Models</a> &ensp;·&ensp;
  <a href="docs/safety.md">🛡️&nbsp;Safety</a> &ensp;·&ensp;
  <a href="https://arxiv.org/abs/2612.22935">📄&nbsp;Technical Report</a> &ensp;·&ensp;
  <a href="https://app.slack.com/t/bigrabbit-workspace/join/cF9W5ZX6ngm">💬&nbsp;Slack</a>
</p>

<p align="center"><picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/tool-review.svg#still">
  <source type="image/svg+xml" srcset="assets/readme/tool-review.svg">
  <img src="assets/readme/tool-review.png" width="100%" alt="You ask which hotel is cheaper. The website tells the agent to book Beach Hotel. DSH asks for approval. You decline and learn that Park Hotel costs $30 less per night.">
</picture></p>

<p align="center"><sub>DSH asks before running a flagged tool call. Other agents keep working. <a href="docs/safety.md#start">Models with built-in Safety</a></sub></p>

## What's new in v0.0.3

- 🎬 **Local video generation.** Stereo-audio video with MiniMax-H3 and silent video with Wan2.1 1.3B / 14B. Preview, pause, resume and compare candidates. [Video guide](docs/video.md)
- 🧠 **Dense models beyond GPU memory.** Muse Glimmer 1.5 30B runs chat, images and tool calls from BF16 or GGUF, with the CPU and GPU sharing the work. [Models](docs/models.md#muse-glimmer-15-30b)
- ⚡ **Adaptive DFlash2 by default.** Qwen4-35B-A3B, Qwen3.8-Flash-Next and Glimmer pick the draft length from measured cost and acceptance, down to zero when ordinary decoding is faster.
- 📚 **Longer contexts, steadier concurrency.** `kv-hybrid` releases KV pages on demand, and startup plans up to 64 concurrent requests from the memory actually available.
- 🛠️ **Recovers from out-of-memory.** A failed request returns HTTP 503 without a model reload, and replies already streaming can keep going.

> [!IMPORTANT]
> Upgrading from v0.0.2? The DFlash2 default may download a draft model (229 MiB to 1.75 GiB), and `--kv-placement overflow` / `tiered` were renamed. Read [Before upgrading](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.3) first.

[Full release notes](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.3) · [All releases](https://github.com/ProjectDMX/BigRabbit/releases)

## Supported models

<table>
  <tr><th align="left" width="525">Language models</th><th align="left" width="303">Video generation</th></tr>
  <tr>
    <td valign="top">
      <p><img src="assets/readme/model-qwen.png" width="22" align="center" alt=""> <strong><a href="docs/models.md#qwen4-35b-a3b">Qwen4-35B-A3B</a></strong> <sub>BF16 · FP8 · NVFP4 · Unsloth&nbsp;GGUF</sub></p>
      <p><img src="assets/readme/model-qwen.png" width="22" align="center" alt=""> <strong><a href="docs/models.md#complete-hugging-face-checkpoints">Qwen3.8-Flash-Next</a></strong> <sub><a href="https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit">bigrabbit-2bit</a> · NVFP4 · Unsloth&nbsp;GGUF</sub></p>
      <p><img src="assets/readme/model-glm.png" width="22" align="center" alt=""> <strong><a href="docs/models.md#gguf-files">GLM-5.3-Flash</a></strong> <sub>NVFP4 · Unsloth&nbsp;GGUF</sub></p>
      <p><img src="assets/readme/model-meta.png" width="22" align="center" alt=""> <strong><a href="docs/models.md#muse-glimmer-15-30b">Muse Glimmer 1.5 30B</a></strong> <sub>BF16 · Official&nbsp;GGUF</sub></p>
    </td>
    <td valign="top">
      <p><img src="assets/readme/model-wan.png" width="22" align="center" alt=""> <strong><a href="docs/video.md#wan21">Wan2.1</a></strong> <sub>1.3B&nbsp;·&nbsp;14B</sub></p>
      <p><img src="assets/readme/model-minimax.png" width="22" align="center" alt=""> <strong><a href="docs/video.md#minimax-h3">MiniMax-H3</a></strong> <sub>Stereo&nbsp;audio</sub></p>
      <p><strong><a href="docs/video.md">Demo &amp; benchmarks&nbsp;→</a></strong></p>
    </td>
  </tr>
</table>

Linux x86-64 · NVIDIA Ampere or newer · CUDA 13 · [Memory guide](docs/gguf-memory.md) · [Image inputs](docs/models.md#static-images)

## White-Box Serving

You trust your personal AI agent to manage your digital life. **So don't run it as a black box or closed API.**

BigRabbit lets you monitor your agent’s internal reasoning in real time and gives you the final say on any action it flags.
 
### Safety First

A model can show signs of doubt and still fall for a prompt injection or jailbreak. BigRabbit uses these internal signals to detect and prevent unsafe actions. [SafeServe ↗](https://arxiv.org/abs/2612.25579)

<p align="center"><picture>
  <source media="(max-width: 660px) and (prefers-reduced-motion: reduce)" srcset="assets/readme/hotel-safety-mobile.svg#still">
  <source media="(max-width: 660px)" srcset="assets/readme/hotel-safety-mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/hotel-safety.svg#still">
  <source type="image/svg+xml" srcset="assets/readme/hotel-safety.svg">
  <img src="assets/readme/hotel-safety-mobile.png" width="100%" alt="A hotel page tells a travel agent to book a room. BigRabbit caches probe signals alongside KV blocks and uses attention to trace a proposed booking to the page. SafeServe selects relevant excerpts for the same model to review. After you reject the call, the agent finishes comparing prices. A custom probe can also flag jailbreak attempts.">
</picture></p>

- **Lower risk.** SafeServe cuts [attack success](https://arxiv.org/pdf/2612.25579#page=13) up to **13×** (**43.1% → 5.0%** on Flash-Next 125B; **82.5% → 6.3%** on Qwen3.5-27B) with **≤ 1.4%** false blocks.
- **No slowdown.** On an RTX 4090, BigRabbit’s [single-request decode overhead](https://arxiv.org/pdf/2612.25579#page=15) stayed **below 1.8%**.

[Approval and replay](docs/safety.md#approval-in-dsh) · [Write a probe](docs/safety.md#add-a-probe) · [Add a policy](docs/safety.md#add-a-policy)

## SOTA performance

BigRabbit delivers **SOTA single-request performance** and uses dynamic right-sized batching to **maximize throughput for your complex multi-agent workflows and concurrent conversations**. [BigRabbit ↗](https://arxiv.org/abs/2612.22935)

<picture>
  <source media="(max-width: 650px)" srcset="assets/readme/serving-mobile.svg">
  <source type="image/svg+xml" srcset="assets/readme/serving.svg">
  <img src="assets/readme/serving-mobile.png" width="100%" alt="Concurrent output on one RTX 5090 (tok/s) · Qwen4-35B-A3B UD-Q4_K_XL — BigRabbit 2,048, FreeToken 836, Strata 872 · Flash-Next 125B UD-IQ2_XS — BigRabbit 522, FreeToken 273, Strata 377.">
</picture>

<sub>RTX 5090 · tok/s · BigRabbit Q4 · 32 fixed slots · one 5-minute run<br>Context limits · BigRabbit and Strata 256K · FreeToken 32K · [Data and scripts](docs/performance.md#sustained-throughput)</sub>

[Benchmarks →](docs/performance.md) · [Agent workloads](docs/performance.md#agent-workloads) · [Big Rabbit Ride ↗](assets/readme/rabbit-ride-demo.mp4)

<details>
<summary><strong>Single-request prefill and decode</strong></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/readme/single-mobile.svg">
  <source type="image/svg+xml" srcset="assets/readme/single.svg">
  <img src="assets/readme/single-mobile.png" width="100%" alt="Single-request throughput in tok/s. Orange shows decode and blue shows 8K prefill. In order for Qwen4 Q4, Q8, BF16 and Flash-Next IQ2, IQ3, IQ4. RTX 4090 decode 260.5, 166.8, 63.7, 118.0, 108.4, 93.5. Prefill 6176, 5641, 3164, 3254, 3330, 3303. RTX 5090 decode 419.1, 316.8, 99.9, 191.3, 168.7, 140.8. Prefill 9642, 7896, 5449, 4307, 4309, 4073.">
</picture>

<sub>LongBench LCC · 10 prompts per configuration · 8K input · [How we measure prefill and decode](docs/performance.md#single-request)</sub>

</details>

<details>
<summary><h2>BigRabbit quantization</h2> &ensp; <sub>Coming&nbsp;soon · More formats for every supported model</sub></summary>

Built on [NoWag-VQ](https://arxiv.org/abs/2504.14569), BigRabbit quantization uses **12.4% less GPU memory per Flash-Next expert** on average than GGUF IQ2_XS and scores **93.3% vs. 76.7%** on AIME 2026.

<picture><source type="image/svg+xml" srcset="assets/readme/quality-delta.svg"><img src="assets/readme/quality-delta.png" width="100%" alt="Selected Flash-Next accuracy scores for GGUF IQ2_XS, BigRabbit and NVFP4. Average on-GPU expert sizes are 1.44, 1.26 and 2.76 MB respectively. BigRabbit and NVFP4 both scored 93.3% on AIME 2026."></picture>

[Full results and runtimes](docs/quality.md) · [Download weights](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit)

</details>

## Quick start

> [!TIP]
> On your GPU machine, paste this into **Codex**, **Claude Code**, or another coding agent.
>
> ```text
> Install BigRabbit from https://github.com/ProjectDMX/BigRabbit
> Check my GPU, RAM, and free disk space. Recommend a model that fits.
> Show me the download size and wait for my approval before downloading it.
> Then start the model and send a test message in DSH Web.
> Once you get a reply, leave it running and give me the login link.
> ```

**Windows 11** · NVIDIA GPU · PowerShell · [WSL2 setup guide](docs/windows.md)

```powershell
Invoke-RestMethod https://raw.githubusercontent.com/ProjectDMX/BigRabbit/main/install-wsl.ps1 | Invoke-Expression
```

If WSL is new, finish Ubuntu setup and rerun the same command. Pick a model and open the full sign-in link in your Windows browser.
If the script is unavailable, use [manual setup](docs/windows.md#manual-setup).

**Linux** · x86-64 · NVIDIA GPU · Bash / Zsh · [Requirements](docs/install.md#requirements)

```bash
source <(curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh) --yes
br start
```

Choose a [model and version](docs/cli.md#br-start), then press <kbd>Enter</kbd> to open [DSH Web](docs/cli.md#dsh).

<p align="center">
  <a href="assets/readme/br-select.png"><img src="assets/readme/br-select.png" width="356" alt="BigRabbit model families and local version counts"></a>
  <a href="assets/readme/br-ready.png"><img src="assets/readme/br-ready.png" width="356" alt="Startup log excerpt showing the server is ready and DSH Web has opened"></a>
</p>

<details>
<summary><strong>Developers · Build from source</strong></summary>

Requires uv and the [CUDA 13.x build tools](docs/install.md#install-from-source).

```bash
git clone https://github.com/ProjectDMX/BigRabbit.git
cd BigRabbit
uv venv --python 3.12
source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[accel]"
br start
```

In a new terminal, run `source .venv/bin/activate` from the `BigRabbit` directory before using `br`.

</details>

### Chat and monitor

Run [`br monitor`](docs/monitoring.md#br-monitor) to see throughput and GPU memory use.

<p align="center">
  <a href="assets/readme/dsh-web.png"><img src="assets/readme/dsh-web.png" width="356" alt="Example conversation in DSH Web"></a>
  <a href="assets/readme/monitor.png"><img src="assets/readme/monitor.png" width="356" alt="Live throughput and GPU memory use in br monitor"></a>
</p>

## Research & Citation

<p align="center">
  <img src="assets/readme/affiliations.png" width="488" alt="University of Maryland and UCLA">
</p>

<p align="center">
  <a href="https://frootlab.cs.umd.edu/">FROOT Lab, University of Maryland</a> ·
  <a href="https://drlinyang.net/">UCLA</a>
</p>

<details>
<summary><strong>Engine performance</strong> · <a href="https://arxiv.org/abs/2612.22935">BigRabbit</a></summary>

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
<summary><strong>Model-internal monitoring &amp; safety</strong> · <a href="https://arxiv.org/abs/2605.11093">DMI-Lib</a> · <a href="https://arxiv.org/abs/2612.25579">SafeServe</a></summary>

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
<summary><strong>Quantization</strong> · <a href="https://doi.org/10.52202/087201-0243">NoWag</a></summary>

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

## Acknowledgments

The monitoring stack uses DMI for data transfer, MISO for probe scoring and
SafeServe for policy evaluation. We thank the contributors to
[FreeToken](https://github.com/FlashML-org/FreeToken),
[mini-sglang](https://github.com/sgl-project/mini-sglang),
[SGLang](https://github.com/sgl-project/sglang), [vLLM](https://github.com/vllm-project/vllm),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[LightLLM](https://github.com/ModelTC/lightllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp).

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) · [Third-party notices](NOTICE) · [Visual credits](assets/readme/SOURCES.md)
