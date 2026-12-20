# 支持的模型

[English](../models.md) | **简体中文** · [文档目录](README.md)

| 模型 | 格式 | 支持状态 |
|---|---|---|
| Qwen4-35B-A3B | BF16 · FP8 · NVFP4 · Unsloth GGUF | 已支持 |
| Qwen3.8-Flash-Next | bigrabbit-2bit · NVFP4 · [GGUF](gguf-memory.md#检查点) | 已支持 |
| GLM-5.3-Flash | NVFP4 · [GGUF](gguf-memory.md#检查点) | 已支持 |
| GLM-5.3-Flash | bigrabbit-2bit | 实验性支持 |
| DeepSeek-V4-Flash-Vision-Exp 和 DeepSeek-V4.1-Flash-1017 | 原生 Hugging Face 检查点 | 实验性支持 |

支持哪些 GPU 系列、需要多少主机内存、如何计算显存用量，详见[硬件和检查点的内存要求](gguf-memory.md)。
`/v1/models` 会返回当前加载配置下实际生效的上下文长度上限。

GLM-5.3 始终会进行推理。它的聊天模板没有关闭思考的开关，因此 `enable_thinking: false` 不生效。
如果想缩短推理过程，可以将 `chat_template_kwargs.reasoning_effort` 设为 `low` 或 `high`（默认为 `max`），
也可以设置思考预算（`thinking_budget`，详见[快速开始](quickstart.md#发送请求)）。

匹配[内置 Safety 方案](safety.md#开始使用)的检查点会自动开启主动审核。其他检查点请将 `BIGRABBIT_SAFETY_CONFIG` 设为匹配的方案路径，或显式设为 `off`。

## 静态图像

如果检查点包含兼容的视觉编码器权重，`br serve` 就会加载该编码器。
支持图像输入时，`GET /v1/models` 会将 `image` 列入 `input_modalities`。
使用 `--text-model-only` 可启动纯文本服务，将原本用于视觉编码器的显存留给运行时。
`GET /v1/stats` 通过 `vision_weight_bytes` 报告各并行进程的常驻视觉权重大小。

| 语言模型 | 视觉权重来源 |
|---|---|
| Qwen3.5 和 Qwen3.6 的稠密模型或 MoE 模型 | 受支持的 Hugging Face 检查点中的视觉张量 |
| Qwen3.8-Flash-Next 和 Qwen4-35B-A3B | Hugging Face 视觉张量，或与受支持的 GGUF 配套的 Qwen `mmproj` |
| GLM-5.3-Flash | 受支持的 Hugging Face 检查点中的视觉张量，或配套的 `glm5v` GGUF 投影器 |
| DeepSeek-V4-Flash-Vision-Exp 和 DeepSeek-V4.1-Flash-1017 | 随模型发布的视觉编码器、对齐模块和图像专用路由权重 |

支持图像输入的 Hugging Face 检查点将预处理器文件和权重放在同一目录下。
使用 GGUF 时，除了语言模型分片，还要下载配套的 `mmproj-*.gguf` 文件。
大白兔会在第一片所在的目录以及发布者提供的 `UD-*` 目录的上一级查找该文件。
也可以显式指定投影器路径。

```bash
br serve --model /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mmproj /models/mmproj-BF16.gguf
```

找不到配套文件时，GGUF 仍可提供文本服务。如果显式指定的投影器不兼容，启动时会报错。
BRW 目录中包含编码器权重和预处理器元数据时，也能处理图像。

可通过 HTTP(S) URL 或 base64 传入 PNG 或 JPEG 图像。
请将图像和问题按预期顺序放在同一个内容列表里。以下示例发送本地文件 `photo.jpg`。

```python
import base64
from pathlib import Path
import requests

api = "http://127.0.0.1:1919/v1"
model = requests.get(f"{api}/models").json()["data"][0]["id"]
photo = base64.b64encode(Path("photo.jpg").read_bytes()).decode()
response = requests.post(f"{api}/chat/completions", json={
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
        {"type": "text", "text": "What do you see?"},
    ]}],
})
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Responses 接受 `input_image` 和 `input_text`。Anthropic Messages 及其 `/v1/messages/count_tokens` 接口接受 `image` 内容块，图像来源可以是 `url` 或 `base64`。
图像展开后的 token 计入模型上下文。在上下文长度和 GPU 执行容量允许的情况下，即使单张图像展开后的 token 数超过常规预填分块大小，DeepSeek-V4 Vision-Exp 也能将这一段不可拆分的图像 token 一次处理完。

Qwen4 会逐张编码图像，因此后续轮次新增图像时，已有图像对应的视觉特征行可以复用。
与其他引擎对比贪心解码的输出时，请记录 KV 精度和预填分块大小。即使语言模型权重为 BF16，这两项设置也可能影响回答。

## Qwen4-35B-A3B

`br serve --model` 接受 Hugging Face 仓库 ID、本地检查点目录或 Unsloth GGUF 的第一片。
该模型支持聊天、工具调用、原生多 token 预测（MTP）和[静态图像](#静态图像)。

| 来源 | 下载大小 | 传给 `--model` 的值 |
|---|---:|---|
| [Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 106 GiB | `Qwen/Qwen4-35B-A3B` |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56 GiB | `Qwen/Qwen4-35B-A3B-FP8` |
| [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 44 GiB | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | 34 GiB | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| [Unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) | 27 GiB | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` |

请将两个 GGUF 分片放在同一目录。分片中包含离线提供服务所需的分词器、n-gram 嵌入表和 MTP 层。
将 Hugging Face 检查点复制到本地时，请保留 `tokenizer-compat/` 子目录。
聊天请求的 `reasoning_effort` 支持该检查点提供的 `off`、`low`、`high` 和 `xhigh`。

使用官方 BF16 权重时，指定 `--dense-quant bf16` 可让非专家投影层也保留 BF16 精度。
上述三个 Hugging Face 检查点的稠密层默认都使用 FP8。

检查点标明的上下文长度为 1,048,576 个 token。
如果缓存较小，请显式设置所需的上下文长度，例如 `br serve --model Qwen/Qwen4-35B-A3B-FP8 --max-seq-len-override 32768`。
此 FP8 版本有[内置 Safety 方案](safety.md#开始使用)。Qwen4 NVFP4 需要用 `--safety-config` 指定匹配的方案，或明确选择 `off`。
使用 `--host-table-backend disk` 可按需从检查点读取 n-gram 表。

## 完整的 Hugging Face 检查点

Qwen3.8-Flash-Next 已在单卡和双卡 RTX 4090 上测试过（双卡参数为 `--tp-size 2 --gpu 0,1`）。
以下检查点默认启用原生 MTP 生成候选 token，MTP 专家使用 NVFP4 量化。可用 `--speculative-method none` 关闭。
服务器会保留配置的上下文长度。当可用的 KV 存储空间容不下一个完整请求时，服务器会报容量不足。

| 检查点 | 专家权重 | 大小 |
|---|---|---|
| [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | 126 GiB |
| [Samfisheryu/Qwen3.8-flash-next-nowag-2bit](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit) | bigrabbit-2bit | 92 GiB |

将任一仓库 ID 或下载后的目录传给 `br serve --model` 即可。

这两个检查点默认都使用 FP8 运行稠密投影层（非专家层），并将输入嵌入表保存在主机锁页内存中，为专家缓存腾出更多显存。
bigrabbit-2bit 的[质量评测结果（英文）](../quality.md)是在稠密层权重为 FP8 时测得的。
`--dense-quant bf16` 可将投影层恢复为 BF16，`--embedding-placement gpu` 可将嵌入表移回 GPU。
首次使用 FP8 启动时，系统会花约 10 分钟选择解码内核并缓存选择结果。

bigrabbit-2bit 仓库包含完整的检查点，其中包括 RadixArk 版本 `7b719225242aacd3dbd3f9407468c2ee9a9d2594` 中未经改动的非专家权重和 MTP 权重、NoWAG 2-bit 专家权重、分词器和配置。
大白兔会自动找到 `nowag/manifest.json`，无需另备基础检查点，也无需指定 `--nowag-expert-path`。
这是大白兔专用的检查点，不适用于 Transformers 的 `AutoModel`。

## GGUF

本例使用 Flash-Next UD-IQ3_XXS 的[四分片版本](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS)。将四个分片保存在同一目录下，再把第一片传给 `br serve`。

```bash
br serve --model /path/to/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
```

[内置 Safety 方案](safety.md#开始使用)匹配此四分片版本。[内存表](gguf-memory.md#检查点)列出的三分片版本布局不同。

大白兔从 GGUF 中读取分词器、聊天模板和默认生成参数。
量化专家和受支持的线性层保留文件中的原始存储格式。
支持的后端、MTP 权重及转换规则见 [GGUF 文件](#gguf-文件)，投影器文件的说明见[静态图像](#静态图像)。

## 权重存放位置

默认情况下，Flash-Next 将路由专家存放在主机内存中，并在 GPU 上缓存专家。可通过 `--moe-backend` 选择后端。

- **offload** 在 GPU 上缓存最近使用的专家，未命中时通过 PCIe 复制。
- **hybrid** 每步通过 PCIe 复制部分未命中的专家，同时由 CPU 计算其余专家。
  对于由 CPU 计算、反复未命中的专家，系统随后会在关键路径之外将其复制到缓存，供下一步使用。
  `br bench bw` 测量传输和计算的开销，系统据此决定如何分配任务。
  `/v1/stats` 会报告这些开销（`execution.effective.moe_hybrid_fetch_costs_us`），并统计每个时间窗口内取回和新加入缓存的专家数（`speculative.windows`）。
- **cpu** 在 CPU 上计算所有专家。
- **auto**（默认）在 `hybrid` 获得 `br bench bw` 推荐时使用混合后端，否则使用 `offload`。没有测量结果时，服务器会在启动时测量并缓存结果。

Flash-Next 各层的嵌入表保存在主机锁页内存中，也可通过 `--host-table-backend disk` 改为存放在磁盘上。
嵌入表大小取决于检查点。上面的 Hugging Face 检查点约为 48 GB，列出的 GGUF 版本则为 26.82 GiB。

## GGUF 文件

`br serve --model` 也接受 llama.cpp 的 GGUF 文件。对于分片文件，只需传入第一片（`*-00001-of-0000N.gguf`），服务器会在同一目录中查找其他分片。
分词器、聊天模板、停止 token 和默认采样参数均从文件中读取。

| 架构 | 已测试的文件 |
|---|---|
| `qwen4exp`（Qwen4-35B-A3B） | Unsloth `UD-Q4_K_XL` 和 `UD-IQ3_XXS`，两者均内置 MTP |
| `qwen4exp`（Qwen3.8-Flash-Next） | unsloth `UD-Q4_K_XL`、`UD-IQ3_XXS`，MTP 文件为 `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`（运行时路由专家已转为 Q2_0） |
| `glm5-next`（GLM-5.3-Flash） | unsloth `UD-Q4_K_XL`（单卡运行需要 48 GB 显存） |

- 各层保留文件中的 ggml 类型，不支持 `--dense-quant`。当不同层的专家类型不同时，专家缓存按类型组合划分为多个池，类型组合相同的层共用一个池。
- 支持 `--moe-backend offload`、`hybrid` 和 `cpu`，不支持 `fused`。hybrid 和 cpu 使用 llama.cpp 的 CPU 内核计算专家（仅支持 x86-64）。
  当 gate/up 投影使用 K-quant 或 IQ 类型时，这些内核会以每 256 个值为一块对激活值进行舍入。
  因此，使用低比特文件（2–3 bit）进行贪心解码时，输出可能较早就与 offload 的结果出现差异。
- `br bench bw` 按专家类型标识 GGUF 专家，格式为 `gguf:<gate_up type>:<down type>`。
  `--dtype gguf` 测量的是 `gguf:Q4_K:Q5_1`（Qwen `UD-Q4_K_XL`）。
  其他文件需用各自的类型标识进行测量，例如 `--dtype gguf:IQ2_S:IQ4_NL`（Qwen `UD-IQ3_XXS`）或 `--dtype gguf:Q4_K:Q5_K`（GLM `UD-Q4_K_XL`），这样 `auto` 和 hybrid 才能使用对应的测量结果。
- 如果模型自带 MTP 层，默认就会用 MTP 生成候选 token。GLM 和上面列出的 Qwen4 GGUF 都将 MTP 层包含在模型文件中。
  Flash-Next 还支持独立的 `mtp-*.gguf` 文件，可放在模型文件所在目录或其上一级目录下的 `MTP/` 中。
  自动查找时，文件名后缀的优先顺序为 `-experts-Q2_0`、`-shared-Q8_0`、`-Q8_0`、`-shared-Q4_K_M`、`-Q4_K_M`、`-shared-BF16`、`-BF16`。
  仅当这些后缀都未匹配时，才会使用其他文件。指定 `--mtp-model`（配合 `--speculative-method mtp`）可跳过自动查找，按原样使用任意指定文件。
- Flash-Next 使用独立的 Q8_0 草稿层时，会以 Q2_0 格式运行其中的路由专家（显存占用从 2.8 GB 降至 0.8 GB）。
  如果自动选中的文件使用 Q8_0 路由专家（unsloth 的 `shared-Q8_0`），大白兔会进行一次转换。
  - 转换后的文件名为 `<name without -Q8_0>-experts-Q2_0.gguf`，写入源文件所在目录。如果该目录只读，则写入 `$XDG_CACHE_HOME/bigrabbit/mtp/`。
  - 只要转换文件中记录的源文件信息（绝对路径、大小和修改时间）仍然一致，就会复用该文件，否则重新转换。
  - 如果 Q8_0 文件旁边有按上述规则命名的文件，系统会将其视为转换结果，排除在自动选择范围之外。因此，旧版本生成的文件会在首次启动时重新转换一次。
  - 如果选中的 `-experts-Q2_0` 文件名无法由同目录中的 Q8_0 文件名按上述规则推导出，系统就会将其视为用户提供的文件，按原样使用。

  转换在 CPU 上耗时约一分钟，日志会显示 `MTP experts Q8_0 -> Q2_0`。所有其他张量和元数据条目均原样复制。
  每个包含 64 个值的块使用一个缩放因子。系统在该块最大绝对值的 0.5–1.0 倍范围内，从 17 个候选值中选出平方误差最小的一个。
  该搜索方法来自 Strata 的 `tools/mtp_pack.py`（MIT 许可）。
  可用 `--mtp-model` 按文件原有的存储格式运行，例如直接使用 Q8_0 文件。
  如果找不到 MTP 文件，Qwen GGUF 会使用自回归解码，并在日志中列出查找过的位置。
  `--speculative-method none` 可关闭候选生成。
  MTP 层的专家按文件中存储的类型运行（`--mtp-experts source`），不计入专家缓存池。
  因此，状态信息中的类型计数和各池的 `layers` 只涵盖解码器的 MoE 层（GLM-5.3-Flash 为 42 层）。
- 输入嵌入表默认保存在主机锁页内存中（`--embedding-placement
  host`）。使用 `--embedding-placement gpu` 可将其保留在 GPU 上。
  释放出的显存可供共享缓存存放请求状态，以及为专家分配可回收的槽位。
  配置的上下文长度保持不变。容量不足时，服务器会在启动时报出支持的长度，不会自动缩短上下文。
  两种方式查表时读取的都是相同的打包行，但 hybrid 可用的已缓存专家集合可能不同，因此输出仍可能有差异。
- 目前仍不支持用 `br checkpoint` 从 GGUF 转换，也不支持按张量设置缩放因子的 GGUF 和浮点格式的路由专家。

## 实验性 DFlash2

Flash-Next 可在单块 GPU 上使用外部 [DFlash2 草稿模型](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)。
此功能需要显式启用，保留目标模型的 QSA 注意力，支持用 NVFP4、bigrabbit-2bit 和 GGUF 加载目标模型。
草稿模型默认使用 BF16，需要额外显存来存放权重、注意力窗口和执行缓冲区。
默认方式仍为 MTP。

```bash
BIGRABBIT_EXPERIMENTAL=1 br serve --model <Flash-Next checkpoint> \
  --speculative-method dflash \
  --speculative-draft-model-path incoai/Qwen3.8-Flash-Next-DFlash2 \
  --speculative-num-steps 3
```

草稿模型路径也可以指向包含 `config.json` 和对应 Safetensors 权重的本地目录。
服务器根据检查点架构选择 DFlash 或 DFlash2。每个块有 8 个位置，最多可提出 7 个候选 token。
服务端会用目标模型验证这些候选，并支持批量请求。
`/v1/stats` 将此草稿模型标识为 `dflash2`。缓存状态会报告它额外占用的内存。
与 MTP 相比，实际吞吐量取决于工作负载和 GPU。

默认设置 `--dflash-control adaptive` 会测量每轮生成和验证候选的开销，如果自回归解码开销更低，就可能改用自回归解码。
要进行固定长度实验，请添加 `--dflash-control fixed`。
此时每轮最多提出 `--speculative-num-steps` 个候选 token，不再由开销控制器决定数量，但仍受剩余输出长度、容量和置信度限制。
`/v1/stats` 会报告 `speculative.dflash_control`，其中有关候选 token 数、验证和候选序列长度的计数器反映实际完成的工作。
固定长度模式要求 DFlash 草稿模型已启用，不影响 MTP。

可用 `--dflash-dense-quant fp8` 或 `nvfp4` 量化草稿模型中的注意力、MLP 和上下文融合投影层，激活值仍使用 BF16。
默认值为 `bf16`。
FP8 的每个输出行使用一个缩放因子。NVFP4 使用 E2M1 数值，每 16 个权重共用一个 FP8 缩放因子，每行还有一个 FP16 缩放因子。
对于官方的五层检查点，两种方式分别可节省约 437 MiB 和 629 MiB 的权重存储空间。
卷积层、归一化层和选择器的权重仍使用 BF16。目标模型保持不变。
缓存状态会报告草稿模型实际的 `weight_bytes` 和 `dense_quant`，`/v1/stats` 会报告 `speculative.dflash_dense_quant`。
在 Ampere 及更新架构的 GPU 上，两种量化方式分别使用已有的 W8A16 和 W4A16 内核。速度和候选接受率需要针对实际工作负载测量。
可用[同一组提示词和并发设置（英文）](../../benchmarks/README.md#compare-mtp-and-dflash2)对比 DFlash2 和 MTP。

## 预转换的检查点

`br checkpoint` 可将检查点转换为 BRW 格式。BRW 包含加载所需的全部内容，加载速度更快，`br serve --model <brw_dir>` 会自动识别该格式。
BRW 仅支持单块 GPU，且无法用 MTP 生成候选 token（转换时会丢弃 MTP 头）。
如果需要 `--tp-size 2` 或 MTP，请保留原始检查点。
