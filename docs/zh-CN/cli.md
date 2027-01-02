# 命令行参考

[English](../cli.md) | **简体中文** · [文档目录](README.md)

```
br <command> [args]
```

| 命令 | 用途 |
|---|---|
| [`br start`](#br-start) | 选模型、启动本地服务并打开 DSH Web |
| `br serve` | 启动 API 服务器（OpenAI `/v1/*`、Anthropic `/v1/messages`、Responses） |
| `br prepare-dense` | 按服务启动参数准备 FP8 稠密层内核，完成后退出。详见[缓存复用](install.md#从源码安装) |
| `br shell` | 在终端中连接服务器进行对话 |
| `br ctl` | 通过 HTTP 查询和管理运行中的服务器 |
| `br monitor` | 在只读全屏视图中监控运行中的服务器，详见[监控](monitoring.md#br-monitor) |
| `br daemon` | 用轻量级守护程序维持 `br serve` 进程运行 |
| `br launch` | 配置并启动编程智能体，让它连接指定服务器 |
| `br checkpoint` | 将 Hugging Face 检查点转换为可快速加载的 BRW 格式 |
| `br bench bw` | 测量并比较 CPU 内存带宽和 PCIe 带宽，用于选择 MoE 后端 |

`br --version` 打印已安装的版本。所有命令都支持 `--help`。

## br start

`br start --plan` 只做预览，无需关闭 Safety。启动前会检查可见 GPU、驱动、显卡架构和下载空间。文件大小只能用来估计内存压力。大白兔可以把权重放在主机内存中，实际显存需求还取决于上下文和并发。

选择 API 端口时，请同时留出下一个端口供引擎内部通信。例如使用 `--port 1919` 时，1919 和 1920 都要空闲。控制进程默认使用 1900。

升级安装或调整可见 GPU 后，启动器只会更新由它创建且空闲的本地控制进程。如果你手动启动了后台，请在原终端确认没有任务后重启它。`br daemon stop` 只停止模型。若无法核实旧模型的启动设置，启动器会保留现有进程，提示你重启后再连接。

用方向键选模型，按 **Enter** 查看版本。本地已有的权重排在前面。再按 **Enter** 启动，按 **Esc** 返回上一级。界面跟随终端的前景色和背景色，运行中也可切换深浅主题。

例如，Qwen4 FP8 带有内置 Safety 方案，默认显示 **On**。

- **S** 只切换当前版本的 Safety。匹配的版本默认使用[内置方案](safety.md#开始使用)。看到 **No matching plan** 时仍可用 `--plan` 预览。实际启动前需按 **Tab** 指定方案，或按 **S** 显式关闭 Safety。
- **Tab** 打开高级设置，按 **Esc** 应用设置并返回。
- **Local files or Hub ID** 接受本地目录、GGUF 首片或 Hugging Face 仓库名。成功启动后会记住本地路径。

GGUF 分片保留原名，放在 `--model-dir` 或其量化子目录（如 `UD-Q4_K_XL/`）即可。启动器也会查找 Hugging Face 缓存，复用同一版本的分片，只下载缺片。分片分散在不同目录时，启动器会在缓存的 `.bigrabbit/` 下创建符号链接，复用已有的图像和 MTP 配套文件。列表显示估算大小，用 `--plan` 可查看剩余下载量。

```bash
br start --plan          # 预览硬件和下载量
br start --choose --plan # 交互选版本，不下载权重或启动服务
br start --no-dsh        # 仅启动 API 服务
br start --choose        # 重新选择模型或设置
br daemon status
br daemon stop
```

启动器会保存上次成功的选择。再次运行 `br start` 可重连，关闭网页后模型仍在运行。切换模型前用 `br daemon stop` 停止服务。
已有模型用 `--model` 指定，`--model-dir` 用于设置下载缓存目录。

## br serve

```bash
br serve --model <path-or-hf-id> [options]
```

服务器会根据检查点和 GPU 确定精度、注意力后端、MoE 后端、专家缓存大小、KV 容量、CUDA 图的批大小、组批策略，以及工具调用和推理内容的解析器。
`execution` 字段列出请求的配置、实际生效的配置，以及发生回退的原因。调用 `GET /v1/stats` 即可查看。各字段说明见[运行时统计](monitoring.md)。
请求参数的限制见 [API 行为](#api-行为)。

Flash-Next 2-bit 使用默认精度时会自动启用[内置 Safety 方案](safety.md#开始使用)。
Flash-Next NVFP4 和 BRW 没有内置方案。请将 `./plan.json` 换成与检查点和精度匹配的方案路径。
只有在确认要关闭 Safety 监控和审核时，才使用 `--safety-config off`。

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit --speculative-method none
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config ./plan.json
```

### 模型

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model`、`--model-path` | 必填 | 本地目录、Hugging Face 仓库 ID、BRW 目录（自动识别）或 GGUF 文件（分片文件指定第一片，见[模型文档](models.md#gguf-文件)） |
| `--safety-config FILE or off` | 优先使用 `BIGRABBIT_SAFETY_CONFIG`，其次使用匹配的内置方案 | 选择 [Safety 方案](safety.md#开始使用)或关闭监控。找不到匹配方案时会中止启动。 |
| `--served-model-name` | `--model` 路径的最后一段 | `/v1/models` 返回的模型 ID |
| `--model-source` | huggingface | 按仓库 ID 下载模型时使用的来源，可选 `huggingface` 或 `modelscope` |
| `--dtype` | auto | 激活值和权重的数据类型，可选 `auto`、`bfloat16`、`float16`、`float32`。原生 MTP 要求 `bfloat16`。如果实际采用其他类型（包括对 FP16 检查点使用 `auto`），启动会失败。请传入 `--dtype bfloat16` 或 `--speculative-method none`。 |
| `--dense-split` | auto | 在显存不够的 GPU 上运行稠密 GGUF 模型：把每个前馈层的一部分留在主机锁页内存中。取值 `COPY+CPU`（例如 `5+10`）按每个前馈层中 256 个通道为一组计数：每一步把 COPY 组复制到 GPU 计算，另外 CPU 组由 CPU 直接计算。token 较多的步会把这些组全部复制到 GPU，从多少个 token 开始由启动时实测的 CPU 与 PCIe 速度决定，测量约需 5 秒。`auto` 只移出启动所缺的部分，模型放得下时不移出。移出的部分在显存有空余时也会放在 GPU 上：请求需要显存时按整层让出，显存空闲后再放回。手动指定的划分始终留在主机内存中。`0+0` 关闭此功能。需要单 GPU。目前支持 [Muse Glimmer 1.5 GGUF](models.md#muse-glimmer-15-30b)。 |
| `--dense-quant` | auto | 稠密投影层（非专家层）的量化方式。若投影权重为 BF16，且检查点读取器会应用稠密层量化方案（Qwen4-35B-A3B 和 Qwen3.8-Flash-Next 的 Hugging Face 检查点），`auto` 选择 `fp8`。否则沿用检查点的精度（BRW 记录的精度或 GGUF 文件中的类型）。`bf16` 保留 BF16。`fp8` 以 FP8 E4M3 存储，每个输出行使用独立的缩放因子，按 W8A16 计算。此项与专家格式无关。启动服务前可运行 `br prepare-dense` 编译并选择内核。缺少的内核选项由 `br serve` 自动准备，详见[安装](install.md)。 |
| `--embedding-placement` | 支持时为 host，否则为 gpu | `host` 将输入嵌入表按原始行格式（BF16 或 GGUF 的打包格式）存放在主机锁页内存中，仍由 GPU 查表。此模式要求使用常规 BF16 或 GGUF 的 token 嵌入，且输出头不与其共享权重。不满足条件时默认使用 gpu。 |
| `--host-table-backend` | pinned | 控制 Qwen4 和 Flash-Next 各层嵌入表的存储方式。`pinned` 将各行保留在主机内存中。`disk` 从检查点读取每批所需的行。 |
| `--text-model-only` | off | 只加载语言模型权重，拒绝图像请求。启用后，视觉编码器不占用显存。 |
| `--mmproj FILE` | 自动查找兼容的配套文件 | 指定本地 GGUF 视觉编码器。Hugging Face 模型使用自带的视觉权重。显存紧张时服务可能只接收文本。发送[图像](models.md#静态图像)前，请确认 `GET /v1/models` 返回的 `input_modalities` 包含 `image`。 |
| `--nowag-expert-path` | 从 `--model` 获取 | 与基础检查点分开导出的 NoWAG 专家目录。完整的 NoWAG 检查点已包含专家，无需此参数。 |
| `--expert-load` | auto | 将专家权重读入主机内存的方式。`parallel` 并行读取，速度快。`serial` 串行读取，峰值内存占用低。`auto` 在可用内存充足时选择并行读取。 |
| `--dummy-weight` | off | 使用随机权重，便于在没有检查点时测试 |

### 服务器和运行时

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` | 127.0.0.1 | 监听地址 |
| `--port` | 1919 | 监听端口 |
| `--api-key` | 无（鉴权关闭） | 要求受保护路由携带此密钥（`Authorization: Bearer <key>` 或 `x-api-key` 头）。可重复传参，或在单个值中用逗号分隔多个密钥；未传该 flag 时读取 `$BIGRABBIT_API_KEY`。见下方“API 密钥鉴权”一节 |
| `--gpu` | 第一块 GPU | 用逗号分隔多块 GPU，每个张量并行（TP）进程对应一块。可填写 `nvidia-smi -L` 列出的 UUID（能唯一标识该卡的前缀即可）或 `nvidia-smi` 中的序号。 |
| `--tp-size`、`--tensor-parallel-size` | 1 | 张量并行度。Qwen4-35B-A3B、Flash-Next 和 Muse Glimmer 1.5 支持 1 和 2。 |
| `--disable-pynccl` | 默认启用 PyNCCL | 使用 torch 的 NCCL 实现进行张量并行通信 |
| `--max-running-requests` | auto | 单独限制并发请求数和对应的执行缓冲区规模。自动计算的上限由显存决定，最多 64，多出的空间用作前缀缓存。启动时，如果显存在 CUDA 图和预填之外放不下这么多请求，服务器会调低上限，手动设置的值也一样，日志会给出实际数值。服务运行期间上限固定。 |
| `--max-output-tokens` | 32768 | 请求未指定输出上限时，最多可输出的 token 数 |
| `--max-seq-len-override` | 从检查点读取 | 最大序列长度，设置后保持不变。如果配置的 GPU 和主机缓存容不下一个完整请求，启动会失败并提示可支持的长度。不设置此选项时，如果模型在 `--dense-split auto` 下仍放不下自身的最大长度，则使用能放下的最长上下文。 |
| `--max-prefill-length`、`--max-extend-length` | 8192 | 一次处理的提示词 token 数上限。启动时可能缩小分块。启用循环状态缓存时，分块需容纳 64 个 token，若最长提示词更短，则按其长度计算（上下文长度减 1，为回复留一个 token）。分块至少要能容纳一页 KV。若启动提示最小值，请将上限调到该值或更高。 |
| `--num-tokenizer`、`--tokenizer-count` | 0 | 分词进程数。设为 0 时与反分词器共用进程。 |
| `--cuda-graph-max-bs`、`--graph` | 最大并发请求数 | 捕获解码 CUDA 图的最大批大小。推测解码的图还受 `--speculative-max-requests` 和可用显存限制。设为 0 可禁用 CUDA 图。 |
| `--decode-log-interval` | 40 | 每解码 N 步打印一行调度器状态 |
| `--cors-origins` | 本地 Tauri/Vite 来源 | 用逗号分隔允许跨域访问的来源。`''` 禁用 CORS，`*` 允许任意来源。 |
| `--shell-mode` | off | 由 `br shell --model` 设置，无需手动指定 |

#### API 密钥鉴权

服务器默认不做鉴权。设置 `--api-key`（或 `BIGRABBIT_API_KEY` 环境变量；flag 优先）后，受保护路由要求携带密钥：通过 `Authorization: Bearer <key>` 头（或 `x-api-key` 头）发送。可重复传参，或在单个值中用逗号分隔多个密钥——任意一个都能通过。

即使设置了密钥，以下端点保持开放：`GET /health`（生命周期探测）与只读指标端点（`GET /v1/stats`、`GET /v1/telemetry`、`GET /v1/requests`）——它们不含提示词文本、也不产生任何生成，所有客户端都能在知道密钥之前轮询。其余一律保护：整个 `/v1/*` 面（聊天、补全、messages、responses、模型列表、缓存控制、safety、admin）以及 `/generate`，在密钥缺失或错误时返回 HTTP 401 和常规的 `{"error": {...}}` 错误体。密钥比较为恒定时间，服务器从不记录密钥本身。

以密钥启动的服务器，需要让同环境的客户端也携带它：`br launch` 读取 `BIGRABBIT_API_KEY`，把同一个密钥交给它配置的智能体（并用于模型发现）；`br ctl`、`br shell` 和守护进程也会发送。任何地方都未配置密钥时，行为与之前完全一致——且无密钥服务器监听非回环 `--host` 时，启动会打一条警告（只警告，不拒绝）。

上述客户端都通过同一个共享连接模块（`bigrabbit/connection.py`）解析凭证，因此新增客户端自身无需任何鉴权代码。守护进程把凭证绑定到它管理的每个服务器实例：serve 启动时的密钥（自身的 `--api-key`，否则当时的环境变量）随实例一起记录，停止/重启/切换模型以及守护进程重新认领时一直使用该实例自己的密钥——之后守护进程环境的变化不会把它改指向别的凭证。DSH 的 Safety 与 Metrics 插件拿到与 chat provider 一致的连接设置（base URL、实例绑定与凭证，凭证经环境变量引用）。`br launch --dry-run` 会遮蔽所有凭证——包括序列化智能体配置中内嵌的密钥——输出可安全分享以排查问题。

#### 选择 GPU

```console
$ nvidia-smi -L
GPU 0: NVIDIA GeForce RTX 3060 Ti (UUID: GPU-2f3a9b1c-8d7e-4a05-b6c1-0e5f9a3d7b42)
GPU 1: NVIDIA GeForce RTX 4090 (UUID: GPU-9e8d7c6b-5a49-4f13-8207-c1b0a4e6d3f5)
```

```bash
br serve --model ... --gpu 1                  # by nvidia-smi index
br serve --model ... --gpu GPU-9e8d7c6b       # the same card by UUID prefix
br serve --model ... --tp-size 2 --gpu 0,1    # entry i is TP rank i
```

### 组批和推测解码

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--batching-policy` | auto | `wave` 将所有待处理的提示词合成一波，逐组通过驻留在 GPU 上的专家层。已经开始生成的请求随这一波一起执行，在两波之间一同解码。`legacy` 在解码前逐个处理提示词。专家后端支持时，`auto` 选择 `wave`，否则选择 `legacy`。 |
| `--prefill-layer-group-size` | 2 | 每波预填中每组包含的解码器层数，上限取决于专家缓存容量 |
| `--speculative-method` | Qwen4-35B-A3B、Qwen3.8-Flash-Next 和 Muse Glimmer 1.5 在条件满足时使用自适应 [DFlash2](models.md#dflash2)。其他情况下，有可用的 MTP 就使用 `mtp`，否则关闭 | `mtp` 使用检查点自带的常驻 GPU 的 MTP 层。`dflash` 使用外部草稿模型。`none` 关闭推测解码并跳过自动下载。计算内存需求时会计入生成候选所需的权重和状态缓冲区。`/v1/models` 返回配置的上下文长度上限。 |
| `--speculative-draft-model-path` | 默认启用 DFlash2 时自动查找 | 手动指定 `--speculative-method dflash` 时必填。可传入 Hugging Face ID、本地 safetensors 目录或 DFlash GGUF 文件。指定的草稿模型无法运行时，启动会失败。 |
| `--dflash-control` | `adaptive` | 按实测开销选择候选数量，可以为 0。选用 [`fixed`](models.md#dflash2) 时，所有模型（包括 Glimmer）都需同时指定 `--speculative-method dflash` 和 `--speculative-draft-model-path`。 |
| `--model-dir` | Hugging Face 缓存目录 | 在这个目录中查找和下载配套权重。 |
| `--local-files-only` | 关闭 | 草稿模型只使用本地或缓存中的权重。整套服务离线启动时，设置 `HF_HUB_OFFLINE=1`。 |
| `--speculative-num-steps` | MTP 为 2。DFlash2 在卸载专家权重时为 4，否则为草稿模型的块大小减一（最多 15）。不生成草稿时为 0 | 每轮最多生成的候选 token 数，范围为 1–8，使用 DFlash2 草稿模型时最多 15。设为 0 可关闭推测解码并跳过自动下载。 |
| `--speculative-max-requests` | 自适应 DFlash2、Glimmer 的固定模式和显式指定 `--speculative-num-steps` 的 MTP 不单独设限。其余情况下，卸载专家权重时为 16，否则为 32 | 同时解码的请求数超过该值时，所有请求暂停使用草稿，直到请求数回到上限以内。 |
| `--speculative-phase` | outwave | 使用 `wave` 时，`outwave` 在与提示词预填同时运行时采用自回归解码，其余时间采用推测解码。`all` 在两种情况下都用推测解码，`inwave` 仅在与预填同时运行时用推测解码。`legacy` 仅支持 `outwave`。 |
| `--speculative-draft-vocab` | 151936 | MTP 只从前 N 个 token ID 中生成候选。验证时仍对整个词表打分，因此输出不变。仅支持单 GPU。 |
| `--mtp-experts` | 支持时为 `nvfp4`，否则为 `source` | Hugging Face 草稿模型可选 `nvfp4`、`bf16`，或用 `source` 保留专家原有的存储精度。官方 Qwen4 FP8 草稿模型的专家按块以 FP8 存储。GGUF 草稿模型使用 `source` 保留文件中打包的权重。 |
| `--mtp-model` | none | 指定 MTP 层权重，接受任意文件，按原样使用。未指定时，服务器会在 GGUF 模型文件所在目录或其上一级目录的 `MTP/` 中查找 MTP 文件。文件名后缀的优先顺序为 `-experts-Q2_0`、`-shared-Q8_0`、`-Q8_0`、`-shared-Q4_K_M`、`-Q4_K_M`、`-shared-BF16`、`-BF16`。只有这些后缀都未匹配时，才使用其他文件。自动选中的 Q8_0 文件会一次性转换为 Q2_0，详见[模型文档](models.md)。 |

DFlash2 需要单卡、BF16 激活值和 FlashInfer。服务器先在目标模型所在目录查找[匹配的 GGUF 草稿文件](models.md#dflash2)，再查 Hugging Face 缓存。两处都没有时，联网启动只下载该文件。

Qwen4-35B-A3B 和 Qwen3.8-Flash-Next 可用 `--speculative-method mtp` 选择原生 MTP。未指定方法时，将 `--speculative-num-steps` 设为正数或指定 MTP 专用参数也会选择 MTP。
MTP 和 DFlash2 均已正式支持，无需开启实验功能。由目标模型本身生成草稿仍需设置 `BIGRABBIT_EXPERIMENTAL=1`。

在支持的 GatedDeltaNet 模型上，只要推测解码生效，就会同时启用 [ReplaySSM（英文）](../replayssm.md)，即使未指定 MTP 步数也是如此。

### 并发控制

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--concurrency-control` | Glimmer 默认 `off`，其他模型默认 `aimd` | 控制同时解码的请求数。有卸载专家时，`aimd` 仅根据解码吞吐量寻找目标并发数；没有时目标固定。`learn` 拟合专家缓存的未命中规律，选择预测速度最快的并发数。启用推测解码或无法测量专家开销时，它会回退到 AIMD。`off` 保留默认的请求准入方案。使用 `aimd` 或 `learn` 且未指定 `--max-running-requests` 时，系统会按每个请求保留 8K 个历史 token 计算共享运行时能容纳的请求数，并将请求槽位扩展到该数量（最多 64 个）。所有目标并发数都对应已捕获的 CUDA 图批大小。超过目标的请求会排队等待或暂停并将状态存放在主机上，不会被拒绝。 |
| `--prefill-ahead` | on | 排队的提示词超过目标并发数时，提前预填其中一部分，发送首个 token 后将状态暂存在主机上。恢复时只需复制状态，无需再次预填。系统按到达顺序尝试暂存，一旦主机无法容纳队首请求，本轮就不再尝试后续请求。尝试暂存时即分配主机空间，且不会淘汰会话恢复点。主机空间已满时不暂存任何请求。 |

没有卸载专家时，`aimd` 的目标固定为请求槽位内最大的图批大小，不做尝试；内存不足时仍可能暂停部分请求。各组件的统计数据见[运行时统计](monitoring.md)中的 `scheduling.concurrency`。每种策略都是在 `bigrabbit.concurrency.TARGETS` 中注册的类，注册名即为 `--concurrency-control` 的可选值。

### 内存和缓存

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--memory-ratio` | 0.9 | 以加载模型前的可用显存为基数，指定常驻权重和缓存可用的比例。CUDA 图、工作区和预填也需要显存，因此总占用可能超过这个比例。 |
| `--runtime-cache-gib` | auto | 自动管理卸载专家的缓存时，限制每个工作进程的 GPU 共享缓存总量，包括专家、KV、页表、token 表、循环状态及记录，以及草稿模型的历史。默认在显存预算内预留执行空间，再将余量用于缓存。若已显式指定专家缓存大小，此参数只限制专家缓存以外的请求状态空间。 |
| `--page-size` | 1 | KV 页大小。Flash-Next 的注意力模块会将其设为 64。 |
| `--kv-dtype` | auto | KV 编码。模型的 KV 池支持存储 INT8 时（Qwen4-35B-A3B、Qwen3.8-Flash-Next 和 Muse Glimmer 1.5），`auto` 选择 `int8`，否则使用原生格式（GLM-5.3 使用 BF16）。也可指定 `bf16` 或 `int8`，后者为每个 token 的每个 KV 头使用一个 BF16 缩放因子。 |
| `--kv-placement` | auto | 缓存池支持且主机预算大于零时自动选择 `kv-hybrid`，其余情况选择 `gpu`。显式指定三种 `kv-*` 策略均要求主机 KV 可用。 |
| `--kv-soft-limit` | 16384 | 每个活跃请求优先保留在 GPU 的 KV token 数，向上取整到页。仅在生效策略为 `kv-hybrid` 时可用。 |
| `--attention-backend`、`--attn` | auto | 建议保留 `auto`。Flash-Next 使用 `qsa_sparse`。 |
| `--cache-type` | radix | `radix` 复用提示词的公共前缀（包括线性注意力状态）。`naive` 禁用复用。 |
| `--prefix-cache-host-gib` | auto：取权重、专家和主机端表加载后可用主机内存的 40%、机器总内存的 25%、64 GiB 三者中的最小值；先算主机整体预算，再除以共享该主机的 TP 工作进程数（取各 TP 进程中的最小值；容器内按 cgroup 内存限额收敛）。显式指定的值按工作进程计，原样生效，不会被截断 | 每个工作进程可用的主机锁页内存，由缓存前缀、暂停的请求和分层 KV 共用。设为 0 可禁用主机缓存层。 |
| `--prefix-cache-policy` | baseline | 线性注意力状态的保存位置。`baseline` 在每个提示词末尾附近保存。`continuation` 在每轮提示词末尾、已提交内容的末尾和已观察到的分叉点保存。 |
| `--enable-special-token-ckpt` | off | 在工具调用起始 token 之后保留一个可复用的状态点。客户端改写工具调用时，只有调用正文的缓存会失效。 |

自动管理专家缓存时，引擎会分别计算一条完整上下文和一批短请求所需的显存，按较大值预留。
如果主机缓存放不下一条暂停请求的完整状态，显卡就要保留更多历史数据。
此时，投机解码的 CUDA 图可能只覆盖较小批次，预填块和同时加载的专家层数也可能缩小。
空闲块可存放更多专家，收到请求后可以收回。
`--max-running-requests` 单独控制请求准入上限，因此扩大缓存池不会自动增大捕获的 CUDA 图或执行缓冲区。
物理内存占用和专家驻留情况见[显存用量统计](monitoring.md#共享-gpu-显存统计)。

主机缓存层的自动预算在所有机器上使用同一公式：取加载模型后可用内存的 40%、机器总内存
的 25%、64 GiB 三者中的最小值。主机内存由引擎的各工作进程共享，因此先按主机整体计算
预算，再除以共享该主机的 TP 工作进程数——例如 128 GiB 机器加载后空闲 50 GiB，主机整体
预算 20 GiB，4 个工作进程各得 5 GiB——并取各 rank 中的最小值，保证各 rank 数据一致。
显式指定 `--prefix-cache-host-gib` 时按工作进程计、原样生效、不会被截断；主机缓存初始化
完成后，引擎会记录生效的预算。容器内优先读取 cgroup v2，缺少 v2 限额文件时读取 v1。
计算预算时，总内存和可用内存分别取宿主机与容器两者中的较小值。`br bench bw` 估算
CPU 内存带宽测试的缓冲区大小时，也会读取同一份剩余额度。若要恢复旧预算，传入
加载后可用内存的 10%（最多 32 GiB）。设为 0 可完全禁用主机缓存层。

自动分配内存时不会缩短用 `--max-seq-len-override` 设置的上下文。只有 `--dense-split auto` 也放不下检查点自身的长度时才会缩短，并在日志中给出所选长度。
指定 `--runtime-cache-gib` 后不会缩短上下文。预算放不下检查点自身的长度时，启动会报错退出，并给出能放下的最长上下文。
配置的预算必须容纳一个完整请求，包括暂停时所需的草稿模型历史和窗口。容量不足时会报告支持的长度。

单卡预填遇到可恢复的显存不足时，这一批正在预填的请求会失败。
在 wave 模式下，加入同批计算的解码请求会保持连接。引擎利用可复用的前缀和已提交的
token 逐条重建状态，再接着生成，不会重发已有内容。历史越长，暂停时间可能越长。
如果重建时显存仍然不足，只终止该条请求。

失败的请求会收到 HTTP 503，已经开始的流式响应会收到终止错误事件。
请丢弃这条请求未完成的输出。纯解码批次仍按整批处理可恢复的显存不足。

主机 KV 可用时，Qwen4 和 Qwen3.8-Flash-Next 默认使用 `kv-hybrid`。
并发请求可以把 KV 留在显存里。空间不足时优先释放超过额度且已有主机副本的页，
再收回借给专家的显存。只要有一个读者仍在额度内使用共享页，这页就继续受保护。
空间仍不够时，额度内有主机副本的页也可释放。额度不预留显存，不截断上下文。

使用 `--kv-placement kv-gpu-first` 会优先将活跃历史恢复到 GPU。并发请求可能排队或暂停。
单条请求独占运行仍放不下时可读取主机历史。
使用 `--kv-placement kv-cpu-offload` 会在第二个读者加入或显存不足时释放已有主机备份的页。
从主机读取可能降低解码吞吐。注意力仍在 GPU 计算，索引和可写尾页留在显存中。

使用 `--kv-placement gpu` 要求活跃上下文能放进显存。以上设置都保留已开启的主机前缀缓存。
旧启动命令中的 `overflow`、`tiered`、开发版的 `soft` 已停用，
请分别改为 `kv-gpu-first`、`kv-cpu-offload`、`kv-hybrid`。

使用 `kv-hybrid` 时，`/v1/cache/status` 的 `prefix_cache.runtime.kv_soft_limit_pages` 表示取整后的额度页数。
`/v1/stats` 报告 `kv_placement` 的请求值和生效值。支持分层存储时，`prefix_cache.runtime.kv_host_reader` 表示是否有活跃请求的历史保存在主机。
查看同一工作进程 `kv_host_read_bytes` 的增量可以了解实际读取的 KV 逻辑字节数。仅凭前缀命中量无法判断 KV 数据的位置。

### MoE 专家

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--moe-backend` | auto | `offload` 将专家保存在主机内存中，在 GPU 上缓存专家，未命中时通过 PCIe 流式传输。`hybrid` 还会让 CPU 计算部分未命中的专家。`cpu` 用 CPU 计算所有专家。`fused` 将所有专家常驻 GPU。`auto` 仅在 `hybrid` 获得 `br bench bw` 推荐时选择混合后端，否则选择 `offload`。没有测量结果时会在启动时测量。 |
| `--nvfp4-backend` | 原生权重布局 | 支持时用分组 CUDA 内核，否则用 Triton。选 `auto` 时还会根据 GPU 和模型形状考虑 Marlin 和 FlashInfer。可用 `triton`、`marlin` 或 `flashinfer` 指定单一后端。CPU 专家计算和 NVFP4 MTP 需要原生布局，BRW 则固定使用文件中的布局。 |
| `--moe-cache-auto` | on | 专家与请求状态共享同一块物理缓存。请求可以收回额外的专家槽位。 |
| `--moe-cache-size` | — | 固定专家槽位数量，适用于需要固定缓存布局的实验 |
| `--moe-cache-rate` | — | 固定缓存的专家数占全部专家的比例 |
| `--moe-cache-policy` | lrfu | 混合后端的专家缓存策略。按随时间衰减的使用次数（`lrfu`），或沿用按最近使用时间排序的策略（`lru`）。 |
| `--moe-cpu-threads` | 物理核心数 | `cpu` 和 `hybrid` 使用的 CPU 线程数 |
| `--moe-cpu-layers` | none | 使用 `offload` 时，指定在 CPU 上解码的 MoE 层（可传入 `3,7,11` 这样的层号列表、层数或比例） |
| `--moe-hybrid-max-fetch` | -1（auto） | 每层每步取回专家的上限。自动模式根据实测耗时和[运行时反馈](#混合后端的专家缓存策略)分配。设为 0 时所有未命中均由 CPU 计算。重复使用的专家仍可补入缓存，供后续步骤使用。 |
| `--disable-moe-hybrid-prefill-cpu` | 默认启用 CPU 预填 | 使用 `hybrid` 且已有开销测量数据时，启用此参数会复制短预填分块路由到的所有专家。默认情况下，若未命中的专家只被分块中的少数行选中，就由 CPU 计算，同时复制其余专家。这样得到的输出与全部复制时略有差异。只有预填内核会为跳过的路由写入零值的专家格式（目前为 GGUF）才会拆分计算。其他格式始终全部复制。 |
| `--moe-prefill-hit-d2d` | off | 保留此参数以兼容已有启动配置。无论开启还是关闭，都会原地复用已缓存的专家，只复制未命中的专家。 |
| `--disable-moe-prefill-overlap` | 默认开启重叠执行 | 禁止专家复制与预填计算重叠执行。`wave` 要求两者重叠执行。 |

### API 行为

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--sampling-defaults` | model | 从检查点的 `generation_config.json` 补全请求未指定的采样参数。`none` 使用框架默认值。 |
| `--tool-call-parser` | auto | 工具调用格式。Flash-Next 选择 `qwen3_coder`。 |
| `--reasoning-parser` | auto | 将推理内容拆分到 `reasoning_content` 中。Flash-Next 选择 `qwen3`。`off` 禁用拆分。Muse Glimmer 1.5 只接受 `auto` 和 `off`，设为 `off` 时回复不包含推理内容。 |
| `--thinking-budget-ratio` | 0.75 | [Muse Glimmer 1.5](models.md#推理与工具调用) 在所有输出上限下都按这一比例分配思考预算，切换到正文会占用剩余空间中的 6 个 token。其他模型默认在输出上限达到 2,048 个 token 时预留 25% 给答案，1,024–2,047 时预留 512 个 token，更低时不自动限制。比例设为 0 可关闭自动限制。聊天和补全请求可用 `thinking_budget` 指定 token 数来覆盖自动预算。 |
| `--enable-cache-report` / `--no-enable-cache-report` | on | 在 Chat Completions、Completions、Responses 和 Messages 的[用量统计](monitoring.md#响应用量中的缓存命中数)中报告前缀缓存命中数，未命中时返回 0。启用时，Messages 的 `input_tokens` 会扣除命中数。此参数不影响缓存复用、打分或插件响应。 |

服务器会对以下参数返回 HTTP 400，并指出具体参数名。

- Chat Completions 和 Completions 的非零 `presence_penalty` 或 `frequency_penalty`。
- 强制调用工具，包括 Chat Completions 和 Responses 的 `tool_choice: "required"` 或指定函数，以及 Messages 的 `{"type":"any"}` 或 `{"type":"tool"}`。可使用 `auto` 或 `none`。
- Chat Completions 和 Responses 的 `parallel_tool_calls: false` 及 Messages 的 `tool_choice.disable_parallel_tool_use: true`。

### 给下一个 token 打分

启动文本服务后，调用大白兔的本地扩展接口 `POST /v1/score` 即可比较同一位置的候选 token 的概率。服务不会生成回复，也无需额外的启动参数或 DMI 客户端。

```bash
curl -sS http://127.0.0.1:1919/v1/score \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A = billing. B = delivery.\nTicket: I was charged twice.\nAnswer with A or B.\n","token_ids":[32,33]}'
```

在 Qwen4 上，32 和 33 分别对应 A 和 B。请用当前模型的分词器[核对候选 ID](logit-readouts.md#查候选-id)。接口按原文打分，如需对话模板，请在提交前套好。`results[0].logprobs` 按输入顺序返回每个 `token_id` 和它在**整个词表**上的自然对数概率 `logprob`，重复的 ID 也会保留。`usage` 只统计输入 token。

批量请求可以传 `"prompt":["第一题","第二题"],"token_ids":[[32,33],[42]]`。每次提交 1–64 条非空文本，每条提供 1–256 个候选 ID。

如需自定义计算，请在运行 `br` 的 Python 环境中[安装插件](logit-readouts.md#写一个插件)，然后重启服务。默认接口为 `POST /v1/readouts/{name}`，其中 `name` 是插件在 `bigrabbit.readouts` 下注册的入口名。

打分和插件会[复用普通生成缓存的前缀](logit-readouts.md#复用前缀缓存)，仅限同一 `cache_group`（默认为 `""`），不写入新前缀。[比较分数](logit-readouts.md#复现打分结果)时，请保持输入、服务配置和命中的前缀状态一致。实际生效的分块上限见 `GET /v1/cache/status` 返回的 [`prefix_cache.runtime.readout_tile_tokens`](monitoring.md#打分和插件)。

[DMI 使用指南](dmi.md) · [接入 AnyJev](logit-readouts.md#接入-anyjev) · [编程助手接入模板（英文）](../dmi-extensions.md)

## br shell

```bash
br shell                                              # attach to a running server
br shell --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit    # serve and chat in one process
```

用 `--server URL` 指定服务器（默认读取 `$BIGRABBIT_HOST`，未设置时使用 `http://127.0.0.1:1919`）。
使用 `--model` 时，后面可以附加任意 `br serve` 参数。在交互终端中输入 `/help` 可列出可用命令。

## br ctl

`br ctl` 和 `br monitor` 默认连接当前托管的模型，没有托管模型时使用本机 1919。`br monitor` 和 `br ctl stats --watch` 每次刷新都会跟随模型切换。用 `--base-url` 可以固定地址。`generate` 默认等待 120 秒，其他命令为 10 秒。用 `--timeout` 指定等待时间。

```bash
br ctl [--base-url URL] [--timeout SECONDS] [--json] <subcommand>
```

| 子命令 | 接口 | 用途 |
|---|---|---|
| `health` | `GET /health` | 查看服务器状态、模型和加载进度 |
| `stats [--interval SECONDS] [--watch]` | `GET /v1/stats` | 查看两次快照之间各阶段的速率、整个服务的速率及内存用量（默认间隔 1 秒）。`--watch` 按连续的时间窗口重复采样，直到按下 Ctrl-C。详见[监控](monitoring.md#服务整体速率)。 |
| `generate [prompt] [--max-tokens N] [--ignore-eos]` | `POST /generate` | 直接补全文本，不套用聊天模板，详见下文 |
| `cache` | `GET /v1/cache/status` | 查看缓存池表 |
| `cache --moe N [--wait 300]` | `POST /v1/cache/rebuild` | 在服务器空闲时，调整已显式指定大小的专家缓存 |
| `requests [--since N] [--limit N]` | `GET /v1/requests` | 每行显示一个近期请求的摘要。`--json` 输出接口返回的完整文档。 |

`generate` 将 `{"prompt": ..., "max_tokens": N, "ignore_eos": false}` 发送到 `/generate`（默认值依次为 `Hello`、16、off）。
该接口不接受采样参数，使用贪心解码，对原始提示词直接分词，不套用聊天模板。
响应为服务器发送事件（SSE）流，由多个 `data: {"text": ...}` 片段组成，以 `data: [DONE]` 结束。失败时发送 `data: {"error": ...}`。
`br ctl generate` 会拼接各片段并打印文本。

自动管理的共享缓存通过借出和收回空间调整专家驻留数量。
若要修改总容量上限或请求准入上限，需要带上对应的服务启动参数重启。`/v1/cache/rebuild` 无法调整共享缓存中专家和请求状态的空间分配。

如果服务器显式指定了专家缓存大小，且使用共享存储保存请求状态，则可通过以下 HTTP 接口调整请求状态的空间预算。此操作仅限服务器空闲时执行。

```bash
curl http://127.0.0.1:1919/v1/cache/rebuild \
  -H 'Content-Type: application/json' -d '{"runtime_cache_gib": 4}'
```

## br daemon

`br daemon` 启动常驻守护进程，负责管理 `br serve`（控制端口为 1900）。
可用 `br daemon status`、`br daemon start <model> --port 1919` 和 `br daemon logs` 等客户端命令控制运行中的守护进程。
详见[守护进程指南（英文）](../../python/bigrabbit/daemon/README.md)。

## br launch

```bash
br launch {claude,codex,dsh,hermes,openclaw,opencode} [options] [-- <agent args>]
```

命令会从 `/v1/models` 读取服务器提供的模型，写入智能体的模型提供方配置，然后启动智能体。
如果尚未安装智能体 CLI，命令会先询问是否安装。在非交互式终端中请传入 `-y`，否则会取消安装并显示提示。
启动器会从智能体的环境中移除 `ANTHROPIC_API_KEY`、`OPENAI_API_KEY` 等云端聊天密钥。[DSH 网页搜索](#网页工具)使用独立密钥。
如果服务器以 API 密钥启动，请在运行 `br launch` 前把同一个密钥导出为 `BIGRABBIT_API_KEY`：启动器会把它交给智能体，并用于模型发现。未设置时，智能体照旧发送占位密钥——无鉴权的服务器会忽略它。

| 参数 | 说明 |
|---|---|
| `--server URL` | 智能体要连接的服务器（默认读取 `$BIGRABBIT_HOST`，未设置时使用 `http://127.0.0.1:1919`） |
| `--dry-run` | 打印计划执行的更改和命令，不做任何修改 |
| `-y`、`--yes` | 自动确认安装和配置提示 |
| `--config` | 只配置，不启动 |
| `--install-only` | 安装智能体 CLI 后退出，无需服务器 |
| `--force-reinstall` | 重新运行智能体安装程序 |
| `-- <args>` | 将参数原样传给智能体 |

### DSH

每个服务器地址和模型组合使用独立的 DSH 配置。打开另一个模型不会改变原窗口的聊天、Safety 或监控地址。在 DSH 的 **Choose workspace** 中选择项目目录，文件相对路径从该目录解析。

如果同一地址换了模型，或大白兔服务重启，原窗口会在发送下一条消息前暂停。按窗口提示，用 `br launch dsh --server URL` 重新连接。

DSH Web 默认使用 `3080`。如果端口已被占用，`br start` 和 `br launch dsh` 会依次尝试 `3081`、`3082` 等端口，已打开的窗口不受影响。请用 DSH 打印的完整链接登录。通过 SSH 访问时，请转发链接中的端口。

用 `br launch dsh -y -- --port 3090` 可以指定 Web 端口。如果该端口已被占用，启动器会提示你重新选择。`br start --port` 设置的是模型 API 端口。

`br launch dsh -y` 会为选定的大白兔服务器配置[工具调用审批](safety.md#在-dsh-中审批)，并打开 Web 界面。
DSH 使用 Node.js 22.19 或更高版本，以及经过测试的 `@deepseek-ai/dsh@0.1.5-rc.3`。
如果缺少指定版本的 CLI，npm 会在 `${DSH_HOME:-~/.dsh}/bigrabbit` 下安装独立副本，不影响全局安装的 DSH 版本和用户的 `settings.yaml`。
若想在加载模型前安装，可运行 `br launch dsh --install-only -y`。
启动模型服务和离线生成都不需要 Node.js 或智能体 CLI。

审批等待时间为五分钟。若提示消失，点击输入框上方的 **Recover approval**。超时后 DSH 跳过该工具并继续对话。在主动审核模式下，明确拒绝会触发[拒绝后的重放](safety.md#拒绝后的重放)。

**查看性能。** 点击回答旁的 **BigRabbit** 查看本轮统计，点击输入框下方的状态栏查看整个会话。

- **请求统计** 汇总每一步最后一次成功的请求，显示输入、缓存命中、预填和解码速率。工具等待时间不计入速率。重试和失败单独列出。
- **服务器快照** 显示本轮结束时所有会话的整体速率。实时数据见 [`br monitor`](monitoring.md#br-monitor)。
- **DSH 客户端** 显示收到首段输出的耗时。Safety 可能暂存输出，因此该值会与引擎生成首个 token 的时间不同。

服务器保留最近 512 条请求记录。**Partial turn** 表示只能找到本轮的部分记录。关闭缓存报告时，命中率显示为 **unreported**。详见[请求统计](monitoring.md#请求及其结果)。

#### 网页工具

聊天由大白兔处理。DSH 可以用 `web_fetch` 直接读取公开网址。如需启用 `web_search`，请在运行 `br start` 或 `br launch dsh` 前设置 `DEEPSEEK_SEARCH_API_KEY`。仅有聊天密钥时不会发出搜索请求。

DSH 会把搜索词和搜索密钥发给选定的服务。使用兼容服务时，请将 `DEEPSEEK_SEARCH_BASE_URL` 设为其 Anthropic Messages API 基地址，去掉末尾的 `/messages`。该地址只在本次启动中优先使用。未指定时，DSH 沿用网页搜索设置里保存的地址。两处都没设置时，使用 DeepSeek 官方服务。

若搜索返回 HTTP 401，请确认密钥与服务地址匹配，再重新启动 DSH。两种网页工具都从审批通过后开始计时，最多等待 30 秒。超时后模型可以跳过结果继续回答。点击 **停止** 可取消本轮。DSH 会忽略迟到的结果。

## br checkpoint

```bash
br checkpoint --model <hf_dir> --out <brw_dir> [--dense-quant fp8] [--nowag-expert-path <dir>]
```

将 Hugging Face safetensors 检查点转换为 BRW 格式。BRW 包含加载所需的全部内容，加载速度更快。
BRW 不会沿用原检查点的内置 Safety 方案。启动时用 `br serve --model ./brw --safety-config ./plan.json`，将两个路径换成转换后的目录和匹配的方案路径。
只有在确认要关闭监控和审核时，才改用 `--safety-config off`。

其他参数包括 `--dtype`、`--moe-backend`（默认值 `offload` 会按专家缓存所需的格式打包专家）、`--shard-gib`（默认值为 8）和 `--gpu`。
指定 `--nowag-expert-path` 后，BRW 会保存 NoWAG 专家，启动服务时不再依赖原目录。

如果 BRW 的稠密投影层使用 FP8，转换后请运行 `br prepare-dense --model <brw_dir>`，使用与 `br serve` 相同的 GPU 和服务启动参数。

Python 调用方可以从 `bigrabbit.checkpoint` 导入 `BRWReader` 和 `BRWWriter`。

## br bench bw

```bash
br bench bw                       # once per GPU
br bench bw --dtype nvfp4,nowag   # only the expert formats you serve
br bench bw --dtype gguf:IQ2_S:IQ4_NL   # a GGUF file's experts: gguf:<gate_up type>:<down type>
br bench bw --gpu 1               # a specific GPU (UUID or index)
```

使用实际的 CPU 专家内核和专家卸载内核测量主机内存带宽和 PCIe 带宽，将结果写入 `~/.cache/bigrabbit/benchbw/<gpu-uuid>.json`（在一组 GPU 上以 N 路张量并行运行时，路径为 `benchbw/tp<N>/<gpu-uuid>.json`）。
`br serve --moe-backend auto` 和 `--moe-hybrid-max-fetch -1` 会读取该文件。
推荐使用 `hybrid` 的条件是，在 CPU 上计算部分未命中专家，相比通过 PCIe 传输全部未命中专家，加速比超过 `--threshold`（默认值为 1.1）。
自动取回模式在启动时逐池测量实际搬运耗时，用本次服务的 CPU 线程和权重分别测量每种布局下单个专家被 1 至 8 行选中时的耗时。分工时按带宽档案中的比例估计两边同时工作的影响。旧档案若缺少 CPU 争用比例，CPU 单独和并行工作时用相同单价。

测量结果中的 `cpu_pool` 记录了运行专家线程池所用的 CPU 和工作线程数（`--cpu-threads`，在 `br serve` 中对应 `--moe-cpu-threads`）。
如果服务器使用的 CPU 池不同，且选择了 `--moe-backend auto` 或同时使用 `hybrid` 和 `--moe-hybrid-max-fetch -1`，服务器会发出警告，忽略已有结果并在启动时重新测量。
如果重新测量失败，`--moe-hybrid-max-fetch -1` 会将取回数量上限固定为 1。

## 视频生成预览

MiniMax-H3 和 Wan 2.1 默认关闭预览。先下载对应的[轻量解码器权重](../cli.md#progressive-video-preview)。以下命令每两次视频去噪更新尝试生成一次预览。

```bash
OMP_NUM_THREADS=4 br video --model /models/MiniMax-H3 --prompt "A pelican rides a bicycle" \
  --preview-decoder /models/taeh3.safetensors --preview latest.mp4 --preview-every 2 --output final.mp4
```

CPU 解码后会原子替换低分辨率无声文件 `latest.mp4`。重新打开即可查看最新预览。默认每次更新都尝试预览，两个主机缓冲区均忙时跳过。首次启用时，工作进程分配一个显存缓冲区和两个锁页内存缓冲区，每个默认 16 MiB，可用 `--preview-buffer-mib` 调整。潜变量超出容量时仍会生成最终视频。

在 `br serve --video` 中用 `--preview-decoder` 指定权重。向 `/v1/videos` 提交请求时设置随机且唯一的 `preview_id`（16 至 64 位英文字母、数字、下划线或连字符），可用 `preview_every` 设置间隔。并行轮询 `GET /v1/videos/{preview_id}/preview`。202 表示等待，200 返回最新 MP4 和 `X-Preview-Step`，404 表示未找到或已过期。请求成功后预览保留 30 秒。

### 异步视频任务

使用 `br serve --video` 时，向 `/v1/video-jobs` 提交同样的 POST 请求可立即获得任务 ID。
断开连接后任务继续运行。GET 列表或追加 `/{id}` 查询进度。已提交的更新数可能领先于 GPU。
对任务 PATCH `{"priority": 1}` 可提高排队优先级（默认 0，同级先进先出），DELETE 可取消。
运行中的任务在安全边界等待已提交的工作完成后取消。通过 `/v1/video-jobs/{id}/content` 下载结果。
客户端共享队列，请仅在本地使用。最多保留 32 个已结束任务和 512 MiB 结果，30 分钟后过期，
重启即清空。阻塞请求仍使用 `/v1/videos`。
即使队列已满，尺寸无效或缺少所需的预览解码器也会返回 HTTP 422。
收到 HTTP 429 时，先确认整批请求未超过配置的容量，再等队列有空位后重试。

异步任务设置 `"stop_after": 10` 可在第十次更新后暂停，取值须小于总更新数（H3 为步数减一）。
运行中可 POST `/v1/video-jobs/{id}/pause`，轮询至 `paused` 并查看 `paused_at`。
GPU 已排队的工作会延迟暂停，最后一次更新已提交时任务将完成。POST `/v1/video-jobs/{id}/resume`
继续原任务。从未暂停的任务请求恢复会返回 409。恢复后在排队或运行中重复请求不会重复入队。
成片响应头的指标只统计最后一次恢复后的执行。DELETE 丢弃检查点。
最多保留八个 128 MiB 的 CPU 检查点，暂停后释放工作线程，
30 分钟后过期。

### 比较候选视频

启动时指定 `--preview-decoder`，打开 `http://127.0.0.1:8000/video`。每行一个提示词，
种子用逗号分隔。服务依次运行所有组合，在指定更新后暂停。可以逐个继续，也可点
**Keep only this** 仅保留当前候选。刷新页面可重新连接队列。

四个候选需要 `--max-pending 4` 或更大。向 `/v1/video-groups` 提交
`{"prompts":["A pelican rides a bicycle"],"seeds":[41,42,43,44],"steps":50,"stop_after":10}`。
所有候选须同时满足队列、预览和检查点容量限制，最多八个。按提示词顺序再按种子顺序返回。
整组被拒绝时，队列与已有结果保持不变。通过 `GET /v1/video-jobs` 检查 `review_ready`，
用 `candidate.preview_id` 获取预览。恢复后再次暂停时，页面显示原预览并注明预览步数。
预览失败仍可继续。全部到达指定更新后，向 `/v1/video-groups/{group}/select` 提交
`{"keep":["JOB_ID"]}` 继续指定任务并丢弃其余任务。空列表丢弃整组。

## 环境变量

### 运行时

| 变量 | 说明 |
|---|---|
| `BIGRABBIT_HOST` | `br shell` 和 `br launch` 使用的默认服务器 URL |
| `BIGRABBIT_API_KEY` | 服务器实例的 API 密钥：`br serve` 在未传 `--api-key` 时接受它；`br launch`、`br ctl`、`br shell` 和守护进程向服务器发送它 |
| `BIGRABBIT_API_LOG_DIR` | 在此目录下按 JSON Lines 格式追加记录每个 API 请求 |
| `BIGRABBIT_SAFETY_CONFIG` | 指定方案路径或 `off`，在调用方省略 `--safety-config` 时生效 |
| `BIGRABBIT_BENCHBW_PATH` | 张量并行度为 1 时，`br serve` 读取的带宽测量结果文件路径 |
| `DEEPSEEK_SEARCH_API_KEY` | [DSH 网页搜索](#网页工具)的可选专用密钥 |
| `DEEPSEEK_SEARCH_BASE_URL` | 本次启动使用的搜索服务 Anthropic Messages API 基地址 |
| `BIGRABBIT_DAEMON_URL`、`BIGRABBIT_DAEMON_TOKEN`、`BIGRABBIT_DAEMON_DIR` | 守护进程的地址、共享密钥和状态目录 |
| `BIGRABBIT_ROW_STORE_SYNC` | 使用 `--host-table-backend disk` 时，可选 `auto`（默认）、`wait`（读取与 CUDA 图执行重叠）或 `gate`（每次启动 CUDA 图前读取） |
| `BIGRABBIT_ROW_STORE_IO_URING` | 设为 `0` 时，改用 pread 线程池读取磁盘上的表，停用 io_uring |
| `BIGRABBIT_ROW_STORE_READER_THREADS` | 读取磁盘表的线程数 |
| `BIGRABBIT_MAMBA_SSM_DTYPE` | 线性注意力状态的数据类型，可选 `float32`（默认）、`bfloat16`、`float16` |
| `BIGRABBIT_NOWAG_BACKEND` | NoWAG 专家内核，可选 `auto`（默认）或 `triton` |
| `BIGRABBIT_NVFP4_B12X_MIN_I` | 专家中间层维度达到此值时，`--nvfp4-backend auto` 选择 FlashInfer（默认值为 1024） |
| `BIGRABBIT_CPU_MOE_ISA` | 限制 CPU 专家内核可用的最高指令集级别，可选 `scalar`、`avx2`、`avx512` 或 `avx512bf16` |
| `BIGRABBIT_CPU_MOE_FLAG_SYNC` | 如果驱动在捕获 CUDA 图时拒绝流内存操作，请设为 `0` |
| `BIGRABBIT_FORWARD_UNKNOWN_TOOLS` | 是否转发对请求中未声明工具的调用（默认为 true） |
| `BIGRABBIT_DISABLE_OVERLAP_SCHEDULING` | 设为 `1` 时，调度和前向计算串行执行 |
| `BIGRABBIT_PYNCCL_MAX_BUFFER_SIZE` | PyNCCL 缓冲区大小上限（默认值为 1 GiB） |
| `BIGRABBIT_SHELL_MAX_TOKENS`、`BIGRABBIT_SHELL_TEMPERATURE`、`BIGRABBIT_SHELL_TOP_K`、`BIGRABBIT_SHELL_TOP_P` | `br shell` 的生成参数 |

### 内核

| 变量 | 说明 |
|---|---|
| `BIGRABBIT_KERNEL_CACHE_DIR` | 指定预编译内核目录，替代 `bigrabbit-kernel-cache` 包 |
| `BIGRABBIT_DISABLE_KERNEL_CACHE` | 忽略预编译内核，在首次使用时编译 |
| `BIGRABBIT_DISABLE_KERNEL_CACHE_VERSION_CHECK` | 加载为其他版本的大白兔编译的预编译内核 |
| `BIGRABBIT_DISABLE_JIT` | 禁止在运行时编译内核。缺少预编译内核时会报错。 |
| `BIGRABBIT_KERNEL_CACHE_JOBS` | 构建内核缓存时的并行任务数 |
| `BIGRABBIT_ALLOW_CUDA_MISMATCH` | 允许使用 CUDA 主版本与 torch 不同的 nvcc 编译内核 |
| `BIGRABBIT_MOE_CONFIG_DIR` | 存放 Triton MoE 内核配置的附加目录 |

### 诊断

以下变量可将单个组件切换到参考实现或旧实现，便于对比。提供服务时请保持未设置状态。

| 变量 | 效果 |
|---|---|
| `BIGRABBIT_FUSED_COPY=0` | 按存储区（bank）分别复制专家，关闭单次融合复制 |
| `BIGRABBIT_SKIP_FAST_INDEX_COPY=1` | 复制专家时跳过 gather 内核 |
| `BIGRABBIT_HYBRID_OVERLAP=0` | 使用 `hybrid` 时，先计算 CPU 上的专家，再执行 GPU 任务，二者不重叠 |
| `BIGRABBIT_HYBRID_FETCH=lowest_id` | 使用 `hybrid` 时，按专家 ID 从小到大取回，取代最近使用优先的顺序 |
| `BIGRABBIT_CPU_MOE_SCALAR=1`、`BIGRABBIT_CPU_MOE_NO_VNNI=1`、`BIGRABBIT_CPU_MOE_NO_AVX512VNNI=1` | 使用指令集要求更低的 CPU 专家内核 |
| `BIGRABBIT_CPU_MOE_PF_BLOCKS` | CPU 专家内核的预取距离 |
| `BIGRABBIT_CPU_MOE_SPIN=0` | CPU 工作线程等待时挂起，关闭自旋 |
| `BIGRABBIT_FORCE_E4M3_EMU=1` | 使用软件模拟 FP8 E4M3，绕过 GPU 的 FP8 单元 |
| `BIGRABBIT_FP8_ROWWISE_MM=0`/`1` | 强制关闭或开启按行计算的 `torch._scaled_mm` |
| `BIGRABBIT_DEBUG_FP8_REF=1`、`BIGRABBIT_DEBUG_DENSE_NVFP4_REF=1` | 对 FP8 和 NVFP4 稠密层使用 PyTorch 矩阵乘法参考实现 |
| `BIGRABBIT_QSA_TORCH_TOPK=1` | 在注意力计算中用 `torch.topk` 替换 Triton 分块 top-k |
| `BIGRABBIT_TRITON_CACHE_RESULTS=0` | 每次启动时重新运行 Triton 自动调优 |
| `BIGRABBIT_FLASHINFER_USE_TENSOR_CORES` | 强制开启或关闭 FlashInfer 的 Tensor Core 解码 |
| `BIGRABBIT_CONVERT_PROGRESS=1` | `br checkpoint` 向标准输出写入 `BRCONVERT <phase> <done> <total>`。 |
| `BIGRABBIT_BENCH_PROGRESS=1` | `br bench bw` 向标准输出写入 `BRBENCH <done> <total> <label>`，并用 `BRBENCH_OUT <path>` 报告结果文件路径。 |

### 混合后端的专家缓存策略

单卡使用自动取回和 LRFU 时，单请求可在两张 CUDA 图之间选择。一张让 CPU 和 GPU 分工，另一张把所有缺失专家取回 GPU，跳过 CPU 调度。
每个目标图形状先用 16 步预热，再为两张图各测 32 步，按 GPU 总耗时选较快的一张。每步只执行一次，两张图都占用显存。
选定后再运行 256 步就重新检查。若上轮选中全取回图，先用它计时 16 步，平均每步慢于上次混合图时才重试 CPU。
这样能避免周期性地等待繁忙的 CPU，但 GPU 耗时稳定时可能察觉不到 CPU 已恢复。连续完整比较选中同一张图时，间隔翻倍，最长为 1,024 步。

单卡自动取回且 CPU 与 GPU 重叠执行时，每层按行数分别记录 GPU 等待 CPU 结果的时间。
如果等待超过改为全部取回所需的额外搬运时间，下一次原本需要 CPU 的分配会在槽位允许的范围内尽量取回专家。
CPU 连续超时，调整持续的次数依次增至 3、7、15、31、32 次。本步仍会等齐所有结果。
短时搬运产生的争用可能小于带宽测试中的持续搬运。CPU 及时完成后，后续分工试用 CPU 独占时的单价，直到等待再次超过额外搬运时间。
显式上限、草稿和多卡执行不参与这两种调整。

`--moe-cache-policy lrfu` 根据随时间衰减的使用次数决定保留哪些专家。
目标模型每次解码用到的专家各计一次，同一专家只计一次，由 CPU 计算的专家也计入。
目标模型每完成 16 次前向计算，计数减半。专家被淘汰后仍保留计数。
常规 GPU 卸载解码仍按层间距离淘汰专家，记录的计数仅供下文所述的预填借用缓存时使用。

缓存优先填充可用的空槽位。
对于已被占用的槽位，只有当 CPU 计算的候选专家的计数严格高于当前专家时，才会将其换入。比较时计入本次使用。
即使有空槽位，候选专家也必须在此前 16 次前向计算中使用过才能进入缓存。
如果专家首次使用时未命中缓存且由 CPU 计算，这次使用只计数，不写入缓存。
本层没有即时拷贝时，即使 CPU 计算时间短于一次拷贝，自动分配的 LRFU 策略仍允许在后续层计算时补入一个重复使用的专家。
当前层正在读取的槽位和仍在复制新专家的槽位都受保护，不会被替换。

计算可放入缓存的专家数量上限时，从重复未命中的专家数中扣除所有已取回的未命中专家数。按最小 ID 优先取回时也采用这一规则。
常规混合解码和随常驻预填层组一起执行的目标模型解码都能让专家被认定为重复使用。
这 16 次前向计算只统计目标模型已完成的前向计算，包括混合前向计算。

预填只借用当前计算和实际预取所需的缓存空间。
它先使用空槽位，再复用本波预填已加载且已用完的页。只有所需空间继续增长时，才可以替换其他不常用的常驻专家。
LRFU 选择解码使用次数最少的专家，LRU 选择最久未使用的专家。遇到并列时按槽位 ID 决定。
初次查询命中的专家保留原有的页。两种策略都会将未被触及的原有常驻专家保留在原槽位中，预填结束时无需复制回去。
提示词的路由结果不计入解码历史。随预填一起执行的目标模型解码会计入，草稿模型的计算不计入。

`--moe-cache-policy lru` 沿用此前的解码淘汰和准入决策。限制预填工作集大小的修复对两种策略都生效。
