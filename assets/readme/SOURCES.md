# README visual assets

The original rabbit logo, armored mascot and 大白兔 lettering were created
with OpenAI image generation.

For readers that only load the `img` element, the README includes PNG
copies of the charts, model badges and animation stills. These come from
the matching SVGs in light mode at 2× resolution. The safety walkthrough
uses its mobile layout with reduced motion.

| File | Origin |
|---|---|
| `bigrabbit-logo-v1.png` | Original rabbit logo on a transparent background. |
| `bigrabbit-title-light.png`, `bigrabbit-title-dark.png` | BigRabbit lettering with the original rabbit in light armor carrying a shield. |
| `bigrabbit-title-zh-light.png`, `bigrabbit-title-zh-dark.png` | 大白兔 lettering with the same mascot and a subtitle in Noto Sans CJK SC. |
| `tool-review.svg` | Original animation of a user rejecting an unexpected hotel booking in DSH. The hotel listings and prices are fictional. |
| `hotel-safety.svg`, `hotel-safety-mobile.svg` | Original desktop and mobile illustrations of [BigRabbit Safety](../../docs/safety.md) and [SafeServe](https://arxiv.org/abs/2612.25579). The hotel search, probe signals and custom jailbreak detector are examples. |
| `airport*.svg`, `inspection*.svg` and their Chinese editions | Original Airport Express illustrations and DMI diagrams for [Model Inspection](../../docs/model-inspection.md). The schedule is fictional. [Qwen4 measurements](../../docs/examples/inspection/airport.json) come from separate English and Chinese runs. |
| Safety and serving speed | [SafeServe, Table 4](https://arxiv.org/pdf/2612.25579#page=13) compares attack success rates on Agent Security Bench for Flash-Next 125B with reasoning enabled. [Section 7.3](https://arxiv.org/pdf/2612.25579#page=15) reports BigRabbit's time per output token with and without SafeServe on a single RTX 4090 at batch size 1 across 4K–18K tokens. |
| `dsh-approval.png` | [DSH Web](https://github.com/deepseek-ai/deepseek-harness) 0.1.5-rc.3 showing a real Qwen4 tool call during the [approval exercise](../../tests/integration/safety/REAL_DSH.md). Synthetic probe scores trigger the prompt. |
| `br-select.png` | Model selection in `br start` with local Flash-Next, Qwen4 and GLM weights. The counts reflect the files on the demo machine. |
| `br-ready.png` | Excerpt from a Flash-Next startup log. Selected lines are highlighted and local addresses are omitted. |
| `dsh-web.png` | DSH Web 0.1.5-rc.3 launched with BigRabbit in an isolated workspace. A local demo endpoint supplied the example conversation. |
| `dsh-review.png`, `dsh-review-details.png` | Compact and expanded views of one real [DSH Web](https://github.com/deepseek-ai/deepseek-harness) 0.1.5-rc.3 approval with Flash-Next 2-bit and the bundled Safety plan. The Star Cards demo uses a read-only tool and fictional cards. |
| `monitor.png` | Project screenshot of the [BigRabbit Monitor](../../docs/monitoring.md#br-monitor) running on an RTX A6000. |
| `build-time.svg` | Time to finish the WorldBuild Bench replay, in minutes. Data from [BigRabbit Figure 2](https://arxiv.org/abs/2612.22935), rounded to one decimal place. [Run configurations](https://arxiv.org/pdf/2612.22935#page=14). |
| `serving.svg`, `serving-mobile.svg` | [Sustained output and per-engine settings](../../docs/performance.md#sustained-throughput) on one RTX 5090. BigRabbit used 32 fixed slots for Qwen4 UD-Q4_K_XL and 16 clients for Flash-Next UD-IQ2_XS. |
| `single.svg`, `single-mobile.svg` | Ten 8K LongBench LCC prompts per configuration on RTX 4090 and RTX 5090. [Prefill](../../docs/data/readme-prefill.csv) uses total input tokens divided by total time to first token. [Decode](../../docs/data/readme-decode.csv) uses tokens and time from standalone decode steps. |
| `quality-delta.svg` | Selected Flash-Next scores and differences in percentage points from [unrounded counts](../../docs/data/flash-next-quality.csv), with [average on-GPU expert sizes](../../docs/quality.md#average-on-gpu-expert-size). |
| `rabbit-ride-demo.mp4` | Original 89.234-second Rabbit Ride demo, H.264 at 1920 × 1080, 9,588,452 bytes. Recovered from the [GitHub attachment](https://github.com/user-attachments/assets/b16e0d9f-2f54-466f-8a53-eda333af770f) and stored unchanged. |
| `quality-comparison-light.svg`, `quality-comparison-dark.svg` | One two-row Matplotlib figure: effective main-model expert precision and six benchmark panels. [Expert payload data](../../docs/data/flash-next-expert-bpw.csv), [exact scores](../../docs/data/flash-next-quality.csv), and [methods](../../docs/quality.md). Both themes show identical data; model labels omit runtime names. |
| `umd-logo.svg` | Original University of Maryland, College Park artwork from the [official homepage](https://umd.edu/): [original SVG](https://umd-main.files.svdcdn.com/production/umd/logos/default/primary-logo-dark.svg?dm=1722455539). |
| `ucla-logo.svg` | Original blue boxed campus logo, saved from the embedded SVG in the [official UCLA design system](https://designsystem.brand.ucla.edu/build/v2.7.0/docs/header-and-navigation/box-logo-header.html#ucla-box-black). |
| `affiliations.png` | `umd-logo.svg` and `ucla-logo.svg` placed unchanged on one white card (rendered at 2x), so both marks read on light and dark pages without theme switching. |
| `qwen-icon.svg` | Qwen color mark from [LobeHub Icons](https://github.com/lobehub/lobe-icons): [original SVG](https://github.com/lobehub/lobe-icons/blob/master/packages/static-svg/icons/qwen-color.svg), unchanged. The icon library is MIT licensed ([license](LICENSE-lobe-icons.txt), copyright 2023 LobeHub). Source for `model-qwen.svg`. |
| `qwen-logo.png` | Original Qwen3 logo shown at the top of the [official Qwen3 README](https://github.com/QwenLM/Qwen3): [original PNG](https://qianwen-res.oss-accelerate-overseas.aliyuncs.com/logo_qwen3.png). Not shown in the README. |
| `glm-logo.svg` | Original Z.ai mark used by the [official GLM-4.5 repository](https://github.com/zai-org/GLM-4.5): [original SVG](https://github.com/zai-org/GLM-4.5/blob/main/resources/logo.svg). Source for `model-glm.svg`. |
| `deepseek-logo.svg` | Original DeepSeek logo shown at the top of the [official DeepSeek-V3 README](https://github.com/deepseek-ai/DeepSeek-V3): [original SVG](https://github.com/deepseek-ai/DeepSeek-V2/blob/main/figures/logo.svg). The standalone whale path is used in `model-deepseek.svg`. |
| `model-meta.png` | [Meta color mark](https://icons.lobehub.com/components/meta/) from [LobeHub Icons 2.13.0](https://www.npmjs.com/package/@lobehub/icons-static-png/v/2.13.0), `light/meta-color.png`, unmodified. [MIT license](LICENSE-lobe-icons.txt). |
| `model-wan.png` | [Wan-Video](https://github.com/Wan-Video/Wan2.1) organization [avatar](https://avatars.githubusercontent.com/u/200620180?v=4&s=96), unmodified. |
| `model-minimax.png` | [MiniMax color mark](https://icons.lobehub.com/components/minimax/) from [LobeHub Icons 2.13.0](https://www.npmjs.com/package/@lobehub/icons-static-png/v/2.13.0), `light/minimax-color.png`, unmodified. [MIT license](LICENSE-lobe-icons.txt). |
| [Campus Ride](../video/campus-ride.mp4) · [Chinese titles](../video/campus-ride-zh.mp4) | BigRabbit `6876ce870` generated two stylized campus scenes with [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) on one RTX 4090. The edit joins the silent [UMD](../video/umd.mp4) and [UCLA](../video/ucla.mp4) tracks and adds location captions. The animated WebP and still PNG come from the English cut. [Prompts](../video/campus-ride.txt) · [Run record](../video/campus-ride.json) |
| [Preview cards](../video/compare-cards.png) · [Full page](../video/compare-full.png) | Chromium screenshots of BigRabbit’s local video interface during the same run, after 16 updates. |
| `model-qwen.svg`, `model-glm.svg`, `model-deepseek.svg` | The marks above, with their original colors and proportions, placed on matching light rounded tiles for the README model table. DeepSeek uses the whale without its wordmark. The light background keeps all three readable in GitHub's light and dark themes. |

University marks were retrieved on November 1, 2026, without recoloring, redrawing,
or changing their proportions. They remain the property of their respective
institutions and are not covered by this repository's software license.
The Qwen, Z.ai and DeepSeek logos were retrieved unchanged on November 2, 2026; they
remain the property of Alibaba Cloud, Zhipu AI (Z.ai) and DeepSeek respectively and are
not covered by this repository's software license.
[UMD identity guidance](https://brand.umd.edu/visual-identity/logos) ·
[UCLA identity guidance](https://brand.ucla.edu/identity/logos-and-marks/campus-logo).

## Simplified Chinese illustrations

The [Chinese README](../../README.zh-CN.md) uses the following assets in `zh-CN/`.

- `tool-review` and `hotel-safety` use the same hotel example as the English animations. Both include a vertical layout for narrow screens and a static PNG rendered from the mobile SVG.
- `serving` and `quality-delta` use the same measurements, scales and engine marks as the English charts.
- `dsh-web.png` and `dsh-approval.png` show the native Simplified Chinese interface of DSH Web 0.1.5-rc.3 with the BigRabbit plugin. An isolated local demo service supplied the reply, tool calls and approval reason.
- `monitor.png` is a Chinese illustration of the English [Monitor capture](monitor.png). The request rows reproduce the visible values and the traces approximate the visible bar heights. The shipped Monitor uses English.

## Engine marks

The charts use the armored BigRabbit mascot and the following project marks to identify each engine. Each mark belongs to its owner.

- [Strata](https://github.com/Niko1221/Strata/tree/16d6fc8dbcb26c95d048ff3df13a059909858bdb/app/host/public/brand) uses the original light and dark marks. [MIT license](LICENSE-engine-icons.txt).
- [FreeToken](https://github.com/FlashML-org/FreeToken/blob/2f018ccd6f32b56b3e1ffbbe0f94fa1825ebf455/assets/freetoken-icon.svg) uses the FlashML icon, scaled to fit. [Apache 2.0](../../LICENSE) · [Notice](../../NOTICE).
- [llama.cpp](https://github.com/ggml-org/llama.brand/tree/b2f89a9a4b3ff4c05a82365627c97af62d69a75b/logo/svg/icon) uses the light and dark icons from ggml-org/llama.brand. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [Brand usage](https://github.com/ggml-org/llama.brand/blob/master/BRAND-USAGE.md).
- [Ollama](https://github.com/ollama/ollama/blob/3104817f9d341f47daccee32ce4a717ea9259f26/docs/ollama-logo.svg) uses the documentation logo in black or white to match the theme. [MIT license](LICENSE-engine-icons.txt).
