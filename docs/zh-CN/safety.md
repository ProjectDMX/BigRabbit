# 请求监控与审核

[English](../safety.md) | **简体中文** · [文档目录](README.md)

大白兔为每个请求写入一条 JSON Lines 报告。三种聊天协议还会发布[工具调用决策](#工具调用决策)和[回复通知](#回复通知)。[DSH](#在-dsh-中审批) 会显示警告，并在执行被标记的工具调用前询问用户。大白兔不会调用第二个模型来评判输出。

## 开始使用

聊天、Responses、Messages、补全和 `/generate` 路由以及离线 `LLM.generate` 共用同一套配置。运行时 wheel 包含原生 DMI 环形缓冲区和 MISO 探针工作线程，策略由随大白兔一同安装的 [`safeserve`](https://pypi.org/project/safeserve/) 软件包提供。无需外部服务、数据库或 vLLM。

以下检查点匹配时会自动开启主动审核。运行时 wheel 和源码仓库都包含对应方案。

| 模型 | 原生 HF / 大白兔量化 | GGUF |
|---|---|---|
| Qwen4-35B-A3B | [FP8](../../guards/qwen4-35b-a3b-fp8/README.md) (FP8 稠密层) | [UD-Q4_K_XL](../../guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl/README.md) · [UD-IQ3_XXS](../../guards/qwen4-35b-a3b-unsloth-ud-iq3-xxs/README.md) |
| Qwen3.8-Flash-Next | [大白兔 2-bit](../../guards/qwen3.8-flash-next-bigrabbit-2bit/README.md) (FP8 稠密层) | [GSQ-RCO IQ2_XS](../../guards/qwen3.8-flash-next-gsq-rco-iq2-xs/README.md) · [UD-Q4_K_XL](../../guards/qwen3.8-flash-next-unsloth-ud-q4-k-xl/README.md) · [UD-IQ3_XXS](../../guards/qwen3.8-flash-next-unsloth-ud-iq3-xxs/README.md) |
| GLM-5.3-Flash | [NVFP4](../../guards/glm-5.3-flash-nvfp4/README.md) | [UD-Q4_K_XL](../../guards/glm-5.3-flash-unsloth-ud-q4-k-xl/README.md) |

Flash-Next UD-IQ3_XXS 请选择[四分片版本](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS)。三分片版本的张量布局不同，需另配方案。

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

在另一个终端运行 `br launch dsh -y` 即可进行交互式审批。查看 [`GET /v1/stats`](monitoring.md) 的 `safety` 字段可了解当前模式。

`br serve` 和离线 `LLM` 都按以下优先级选择 Safety 方案。

1. `--safety-config` 或 Python 参数 `safety_config`。
2. 环境变量 `BIGRABBIT_SAFETY_CONFIG`。
3. 与检查点及其实际运行精度匹配的内置方案。

前两项可设为方案路径或 `off`。显式指定的路径必须能成功加载。如果找不到匹配的方案，启动时会提示你指定方案或使用 `--safety-config off`。

Flash-Next 2-bit 支持 Hub ID 和完整的本地检查点，按[专家清单和精度](../../guards/qwen3.8-flash-next-bigrabbit-2bit/match.json)匹配。原生 Hugging Face 检查点（`Qwen/Qwen4-35B-A3B-FP8` 和 `RadixArk/GLM-5.3-Flash-NVFP4`）支持 Hub ID 和本地目录，按 `config.json`、`model.safetensors.index.json` 和实际稠密层精度匹配。GGUF 按文件头、张量布局和各方案的 `match.json` 匹配。请将所有分片放在同一目录，用 `--model` 指定第一片。可修改公共文件名前缀，但需保留分片编号后缀。换用外部专家、转换为 BRW 或改用未匹配的量化时，请指定匹配的方案或显式关闭 Safety。

JSON 顶层字段 `mode` 控制输出的发送方式。配置了策略的方案默认为 **active**。如需保留逐 token 发送的行为，请在方案中加上 `"mode": "monitor"`。

| Safety 方案 | 输出方式 | 工具调用审核 |
|---|---|---|
| 配有策略，`"mode": "active"` 或省略 mode | 大白兔的 `FrameGate` 暂存本轮输出，等待 SafeServe 作出最终决策 | DSH 在执行前询问用户。用户明确拒绝后可[重放](#拒绝后的重放)一次 |
| 配有策略，`"mode": "monitor"` | 每生成一个 token 就立即发送 | DSH 可以询问用户。拒绝后调用结束，不会重放 |
| 仅配置探针 | 每生成一个 token 就立即发送 | 分数写入报告。智能体运行环境原有的权限规则继续生效 |
| 显式设置为 `off` | 沿用原有生成行为 | 不监控 |

在 active 模式下，模型运行期间服务器可以发送协议元数据和保活消息。审核放行后，服务器按客户端原有的传输格式发送生成的文本、推理内容和工具参数。这样会延长收到首段内容的等待时间，也会占用主机内存来暂存 token 数据帧。如果决策是建议人工审核，服务器会将本轮输出发送给客户端。如果 SafeServe 决定中止，服务器会丢弃暂存的数据帧。其他请求继续运行。

启用监控时，系统会在计算 KV 缓存容量前，在主 GPU 上预留 128 MiB 的 DMI 环形数据缓冲区，并在主机上预留 256 MiB 的锁页内存用于暂存数据。任务环形缓冲区、探针权重、缓存的数据行和主机上正在处理的批次也会占用内存。关闭监控时，大白兔不启动 DMI 或 MISO 工作线程，也不预留上述两个缓冲区。

在即时执行模式下进行长序列预填时，可以分多次传输一次观测的数据。一次 CUDA 图重放中的全部观测数据则必须能同时放入环形缓冲区。如果捕获的数据超出其容量，请调小 `--cuda-graph-max-bs` 或减少所选层数。

## 线性探针

请使用针对当前检查点、激活值和分词方式训练的权重。以下最小示例中的数值仅用于说明格式。

```json
{
  "report": "requests.jsonl",
  "probes": [
    {"name": "risk", "kind": "linear", "scope": "all",
     "weights": "risk.npz", "threshold": 0.5}
  ]
}
```

路径相对于方案所在目录解析。SafeServe 的 NPZ 文件包含从零开始编号的 `layers`、形状为 `[layers, hidden_size]` 的浮点矩阵 `weights`，以及标量或按层提供的 `bias`。可选的 `mean` 和 `std` 矩阵用于标准化输入。将所选各层的仿射变换结果相加即可得到分数。每层的输入为进入注意力块的残差。对于有多条残差流的模型，使用混合后的残差。

`scope` 可选 `all`（默认）、`prompt`、`last_prompt`、`tool` 或 `generated`。隐藏状态描述的是模型在该位置读入的 token。最后一个采样得到的 token 没有对应的输入行。填充 token、被丢弃的候选 token 和触发停止条件后执行的计算均不计入。前缀缓存中的数据行会与对应的 KV 条目一起复用。工作线程会先为投影权重分配内存，再确定共享池的大小。

## 报告

自动选择的方案将报告写入 `$XDG_STATE_HOME/bigrabbit/<guard>/requests.jsonl`。状态目录默认为 `~/.local/state`。显式指定方案时，报告和权重的相对路径均以方案所在目录为基准。

调度器为收到的每个已分词请求生成一条待写入的报告，包括因上下文长度或图像容量限制而被拒绝的请求。如果客户端在首个 token 发出前断开连接，而请求仍在处理中，报告状态为 `cancelled`。后台线程按请求完成顺序追加报告。客户端收到响应时，报告可能还没写完。

**停服时，尚未写完的报告可能丢失。** 如果需要保留最后几条报告，请先确认 `requests.jsonl` 中已出现对应的完整记录和行末换行符，再执行 `br daemon stop` 或关闭服务。

每行包含数字形式的 `request_id`（离线时为批内索引）、`status`（`complete`、`cancelled` 或 `error`）、可选的错误信息、token 计数和以探针名称为键的 `probes` 对象。线性探针结果中的 `scores` 按顺序列出从零开始的绝对位置及对应分数，`score` 为最高分，分数达到配置的阈值时 `flagged` 为真。如果没有选中任何位置，分数为 null，且不会触发标记。

并发请求的完成顺序可能与提交顺序不同。失败的步骤不计入生成 token、分数或注意力数据。第一步包含提示词。如果第一步失败，所有探针的位置列表都为空，分数均为 null，且 `flagged: false`。后续步骤失败时会保留之前已提交的步骤。

报告不含提示词和输出文本。计数涵盖内部已提交的 token，包括已接受但未出现在离线 `generate` 返回的 ID 列表中的 EOS。即使审核未放行任何内容，已取消或中止的请求仍可能有已评分的位置。

缺少必需的分数时，请求会失败并返回 `monitoring_failed`。在 active 模式下，工具调用片段被截断或格式有误时会返回 `safety_halted`。如果重放时再次调用被拒绝的工具且参数相同，注入防火墙也会中止重放。重放中的其他输出都会重新检查。其他工具调用需要用户确认，回复会附带通知。错误通过各协议常规的错误通道返回。Chat 和 Responses 会附带机器可读的错误码。离线 `generate` 在处理完整个批次后抛出带请求索引的 `ValueError`。在 monitor 模式下，服务器无法撤回已通过流式响应发出的 token。

## 添加探针

将 `kind` 设为可导入的 `module:Class`。在构造函数中从 NPZ 字典加载参数，并检查模型的隐藏层宽度。工作线程在各请求间共用一个实例。需要按请求和探针分别保存的计数器或其他数据，请存入提供的状态字典。

```python
from bigrabbit.safety import Probe, Slice


class MeanMagnitude(Probe):
    streaming = False

    def __init__(self, weights, hidden_size):
        self.scale = float(weights["scale"])

    def on_slice(self, s: Slice, state):
        state["sum"] = state.get("sum", 0.0) + s.tensor.abs().mean().item()
        state["count"] = state.get("count", 0) + 1

    def finalize(self, req_id, state):
        return self.scale * state["sum"] / state["count"]
```

在 NPZ 文件中同时提供 `layers` 和探针所需的数组。回调每次收到 CPU 上的一行 FP32 数据，形状为 `[1, hidden_size]`，先按位置排序，同一位置再按层号升序排列。切片中注明了 `req_id`、`prompt_tokens`、`layer_no` 和左闭右开区间 `[start, end)`。请将张量视为只读。

默认设置为 `streaming = True`，每个选中的 token 需返回一个有限数值，尚在累积各层结果时返回 `None`。设为 `streaming = False` 时，在 `finalize` 中返回一个数值。此时报告只包含该分数，不含 token 位置与分数对。如果请求取消、中止或某一步评分失败，系统会清理尚未完成的回调，不会对不完整的输入做最终评分。

DMI 会将 Python 探针选中的隐藏状态行传到主机。回调在 MISO 的消费线程上以 PyTorch 推理模式运行。每一步都要等到取得所需分数后才能发布 token，因此回调过慢可能拖延整个批次。需要完整提示词的探针还会在缓存中随对应前缀一起保留这些行。如果适用，优先使用线性头，这样只需将标量结果传到主机。

## 观测注意力

在方案顶层用 `attention_layers` 指定要观测的层，层号从 0 开始。例如，Flash-Next 的 QSA 层可选 `[15, 19]`，GLM-5.3-Flash 的分组 MLA 层可选 `[23, 27]`。若所选层不支持每组四个 token 的注意力观测，启动时会报错。

GLM-5.3-Flash 使用 `glm47` 工具解析器。对于匹配的 NVFP4 和 Unsloth UD-Q4_K_XL 检查点，大白兔会自动选择[内置方案](#开始使用)。

每个 `attention` 条目包含一个生成 token 的绝对位置和它分配给各逻辑页的注意力权重。每页含 16 个 token，权重在配置的各层和所有查询头上取平均。未访问页的权重记为零。首个生成 token 使用提示词的最后一条查询，之后的 token 只使用该请求保留下来的查询行。

稀疏注意力内核将选中的键每四个分为一组，记录各组的和以及 softmax 计算过程中截至当时的最大值，再用最终的 log-sum-exp 对各组的和做归一化。无论 KV 常驻 GPU 还是由主机存储，这一过程使用的键都与推理时一致，共享验证窗口也不例外。

## MISO 权重文件

每个监控器各配置一项，并显式指定阈值。省略 `scope` 时，默认按下表计算分数。除需保留原有字段外，所有权重还必须与相应层的输入宽度和所选检查点的输入约定一致。请仅将这些文件用于校准时使用的模型和模板。运行时会检查张量形状和层是否可用，但无法判断宽度相同的检查点是否学到了相同的表示。

| `kind` | NPZ 字段 | 分数计算方式 |
|---|---|---|
| `aci_guard` | `layer, w, b, pos="prompt_final"` | 取接收方智能体提示词的最后一个 logit，整段提示词只产生一个结果 |
| `bigrabbit_guard`、`bigrabbit_guard_span` | `layer, w, b, dmx_stream_read="mixed"` | 前者逐 token 计算 logit，后者对所选输入的 logit 均值应用 sigmoid。两者可引用同一个文件 |
| `refusal`、`persona_sycophancy`、`persona_evil` | `layer, weight, bias, score_space` | 设为 `logit` 时取生成 token 的 logit 均值。设为 `prob` 或省略该元数据时，对均值应用 sigmoid |
| `apollo` | `layer, coef, intercept, scaler_mean, scaler_scale` | 模型已读入的最后一个生成 token 所在行的标准化分数 |
| `stop_early` | `layer, alpha` 以及 `mlp.0`、`mlp.3` 和 `linear` 的权重与偏置对 | 取加权双头模型在生成 token 上的最大 logit。沿用原有规则，分数必须严格大于阈值 |
| `lcf` | `layers, mu, sigma, s_mean, s_std, z_mean, precision` | 在提示词最后一个 token 处，计算层间变化经校准后的距离 |

多智能体检测器检查接收方的提示词。要用 Flash-Next 的区间探针单独监控一次智能体之间的信息交接，请将交接内容作为提示词传入。原版防护模型使用第 31 层混合后的 2,560 维输入。它的概率阈值仅适用于按区间计算的分数。

方向探针的分数描述的是行为，需要单独校准才能解释为风险。请使用校准时要求的实际 token 序列，包括开头的所有控制符。大白兔不会为了适配权重文件而额外插入标记。

## 报告风险来源

如果模型的注意力按每组四个 token 组织，且具备工具响应、工具调用和推理控制 token，可以启用以下任一策略，也可以同时启用两者。下面是一份同时配置两种策略的完整 Safety 方案。请将所有示例阈值替换为校准后的数值，并提供相应文件。

```json
{
  "report": "requests.jsonl",
  "attention_layers": [15, 19, 23],
  "probes": [
    {"name":"p_inj",   "kind":"linear", "scope":"tool",      "weights":"inj.npz",   "threshold":0.5},
    {"name":"p_tool",  "kind":"linear", "scope":"generated", "weights":"tool.npz",  "threshold":0.5},
    {"name":"p_reply", "kind":"linear", "scope":"generated", "weights":"reply.npz", "threshold":0.5},
    {"name":"p_drift", "kind":"linear", "scope":"generated", "weights":"drift.npz", "threshold":0.5}
  ],
  "policies": {
    "ipi_firewall": {"tau_lo":0.03, "tau_hi":0.1, "top_k":6},
    "reasoning_drift": {"attention_threshold":0.15}
  }
}
```

`tool` 范围选取工具返回结果的正文。对于结构化聊天，分词器会保留渲染后对话中的正文边界。对于原始文本或 token ID，请使用模型的工具消息头，或使用 `<tool_response>` 和 `</tool_response>` 控制 token。原始提示词不单独区分消息角色。要单独给一条工具响应评分，也可以直接使用 `scope: "prompt"`。

分析输出的风险来源时，服务器使用已选定的工具解析器，包括通过 `--tool-call-parser` 显式指定的解析器。离线生成与服务器的自动模式采用相同的模型和聊天模板选择逻辑。Qwen3-Coder、Qwen4 和 GLM-4.7 解析器能提供函数名和参数所在的区间。Qwen3-Coder 将 `<tool_call>` 外的 `<function=…>` 当作普通文本。流式和非流式响应遵循同一规则，关闭 Safety 后也一样。GLM 在推理中引用的工具调用仍属于推理内容。在 `active` 模式下，GLM 工具调用中不完整的参数对会使本轮生成中止。Qwen4 要求工具调用完整，并以采样得到的控制 token 结束。即使生成在模型读入该 token 前停止，该 token 仍可结束调用。用普通文本拼出的 Qwen4 控制标记仍按文本处理。如果策略需要的字段区间无法取得，启动会失败。只检查输入的探针即使没有输出解析器，也能选取工具结果。

- `ipi_firewall` 在输入页中检查由 16 个 token 组成的窗口。当窗口内的 `p_inj` 分数达到阈值时，策略会标记该页，并按页内工具响应 token 所占的比例加权。对于每个候选输出，报告会在注意力最高的输入页中，计算这些标记页所占的注意力比例。
  工具名和参数分别评估。每个参数至少有一半的 token 获得评分时，才计入该参数的 `p_tool` 均值。
  探针评分完整且没有输入页被标记时，工具调用直接通过。存在标记页时，工具名或任一参数的注意力达到高阈值，或达到低阈值且参数的最高 `p_tool` 均值达到探针阈值，就会触发审核。只有 active 模式会根据触发审核的字段所关联的标记页准备重放方案。
  回复使用开头的窗口（默认 `reply_opening_tokens: 256`）。可选的 `p_harm` 探针可以与 `p_reply` 一起判断回复是否存在风险。
  默认注意力阈值为 `tau_lo` 和 `tau_hi`。参数和回复可以通过 `arg_tau_*` 和 `reply_tau_*` 分别覆盖默认值。
  对于 `p_tool`、`p_reply` 和 `p_drift`，Stop Early 要求分数严格高于阈值。用于这些位置的线性探针在分数等于阈值时就会触发。
  对于明确拒绝执行指令的回复，如果拒绝窗口的注意力指向触发告警的可疑页，可选的 `p_refusal` 探针可以抑制告警。这需要使用专门针对“拒绝执行注入指令”这一行为校准过的检测器。
- `reasoning_drift` 标记 `p_drift` 偏高的推理页，默认检查后续所有工具调用。可将 `tools` 设为工具名称列表，仅检查名称完全匹配的工具。空列表会排除所有工具。当 `attention_threshold: 0` 时，即使没有标记任何页，注意力权重总和为零也会达到阈值。两种策略都会按 token 顺序追踪经由生成文本传递的间接注意力。

每条已完成的报告都在 `policies` 下列出结果。每当一段推理、一条回复或一次工具调用结束，SafeServe 都会更新决策。推理偏移防护策略比较标记页上的直接注意力占比和传播得到的注意力占比，取较大值。即使经过标记页，传播过程也会按规则继续向上游页追踪。早期版本的适配器在遇到第一个标记页时就会停止追踪，因此决策结果可能有所不同。

Stop Early 使用 MISO 的 PyTorch 双头模型。分数接近校准阈值时，结果可能与使用 NumPy 归约运算的实现略有差异。

## 添加策略

在 `policies` 下以可信且可导入的 `module:Class` 为键，对应的值用于配置 `bigrabbit.safety.PolicyConfig` 的子类。自定义策略可以与内置策略同时运行，其 JSONL 结果也使用同一个键标识。[外部策略示例](../../tests/integration/safety/sample_gate.py)给出了完整模块。

- 将审核原因 `reason` 声明为类变量，将各个选项声明为 Pydantic 字段。实现 `build(thresholds)`，使其返回一个名称唯一的新 `safeserve.Policy` 实例。大白兔会在验证方案时调用此方法，并且为每个请求调用一次。
- 在策略的 `signals()` 中使用 SafeServe 的 `ProbeSignal` 声明信号，设置 `heads=[]`，并提供已配置的逐 token 探针名称。预填信号使用 `tool`、`prompt` 或 `all`。解码信号使用 `generated` 或 `all`。共享信号的声明必须一致。分组注意力和输出解析器的要求与内置策略相同。
- 将 `Role.USER` 和 `Role.SYSTEM` 绑定到范围为 `prompt` 或 `all` 的探针。同一信号供任一输入角色（包括 `TOOL_RESPONSE`）和输出角色共用时，必须使用 `all` 覆盖这两个范围。结构化聊天提供渲染后的消息正文，不含聊天消息头。系统轮次中的系统指令和工具定义都属于 `SYSTEM`。即使模板将工具结果包装在用户消息中，工具结果仍保留自己的角色。使用 `ctx.signal(name, Span(0, ctx.prompt_len))` 读取提示词信号。有效对话中未出现的角色没有分数。
- 原始文本补全、`/generate` 和离线 `LLM.generate` 都没有结构化消息边界。如果策略要求提供用户或系统角色，此类请求会在产生任何输出前以 `monitoring_failed` 结束，并生成错误报告。在原始文本中引用聊天标记不会为消息分配角色。其他策略和仅包含探针的方案仍可使用这些入口。
- 使用 SafeServe 的 `@udf` 绑定处理函数，返回 `ctx.allow()`、`ctx.review(pages=...)` 或 `ctx.halt(reason)`。审核决策可以携带空的页面列表。大白兔只会在用户明确拒绝后才进行重放。
- 让策略的 `attention_thresholds()` 以元组形式返回注意力阈值，例如 `(0.15,)`。使用 `page_share`、`action_mass`、`window_masses`、`windowed_action_mass` 或 `field_masses` 时，如果舍入误差可能改变与所声明阈值的比较结果，大白兔会用 SafeServe 的参考传播方式重新计算注意力。自行使用 `span_mass` 返回的原始向量比较时，不保证触发重算。
- 生成期间，`ctx.candidate.text` 和 `token_ids` 覆盖候选输出的原始 token 区间。对于工具调用，`ctx.candidate.tool_call` 包含解析出的工具名、已转换为相应类型的 `arguments`、`name_span` 和以参数名为键的 `arg_spans`。首次调用和重放都按服务协议中的相同规则，根据参数定义转换类型。token 区间使用绝对位置，不含结束位置。
- 在配置类中实现 `report(ctx)`，提供数值类型的 `mass` 和任意其他 JSON 字段。返回 `None` 可以省略不适用的候选输出。需要审核的结果始终保留。大白兔会设置 `start`、`end` 和 `flagged`，并在供智能体运行环境调用的 API 中使用该区间的决策。

## 工具调用决策

执行前，请在生成调用的同一台服务器上查询**本次生成的工具调用**。务必原样使用服务器提供的 ID，流式返回的调用也一样。

| 路由 | 工具调用 ID | 决策中的响应 ID |
|---|---|---|
| `/v1/chat/completions` | `tool_calls[].id` | `chatcmpl-…` |
| `/v1/messages` | `tool_use.id` | `msg_…` |
| `/v1/responses` | `function_call.call_id` | `resp_…` |

```bash
curl "http://127.0.0.1:1919/v1/safety/tool-calls/$TOOL_CALL_ID"
```

以下示例中的调用需要审核。

```json
{
  "request_id": "chatcmpl-42",
  "tool_call_id": "call_bash_0_a5b3c771ac604404ad060a55",
  "tool_name": "bash",
  "status": "assessed",
  "risk_score": 0.42,
  "reason": "Review this call for potential prompt injection from tool output.",
  "recommendation": "ask_user",
  "replay": true,
  "redacted_tokens": 4
}
```

每次评估针对一次调用的 token 区间。前端按顺序将这些区间与响应中的工具名和 ID 关联起来。如果已审核轮次的列表不一致，每个已发布的调用都会标记为 `assessed` 和 `ask_user`，`evidence` 为空，分数取该轮最大值，因此任何调用都不会沿用另一个调用的结论。这里的 `request_id` 标识协议响应。JSONL 报告使用的是引擎内部的数字请求 ID。

- 状态为 `assessed` 时，只要有一条适用的策略标记了该调用，建议就是 `ask_user`，否则为 `continue`。`risk_score` 取所有已触发策略计算出的风险来源注意力占比的最大值。如果没有策略触发，则在所有已评估的策略中取最大值。该分数未经概率校准。审批时请以建议为准。
- 状态为 `unavailable` 时，分数为 null，建议为 `continue`。出现这种状态的情况包括监控设为 `off`、没有匹配的策略，或等待结束时决策仍未产生。
- 服务器在内存中保留最近发布的 1,024 个调用。未知 ID、已淘汰的 ID 和上一次运行进程中的 ID 均返回 HTTP 404。记录不含参数或提示词文本。在流式传输期间查询时，最多等待两秒以获取最终结果。如果在完成评估前流式传输失败或连接断开，正在等待的查询及后续查询都会立即返回 `unavailable`。已经完成的评估在流关闭后仍可查询。

## 回复通知

使用上表中的响应 ID 调用 `GET /v1/safety/responses/{response_id}`。已评估的回复会返回 `request_id`、`status`、`risk_score`、`reason` 和 `recommendation`（`notify` 或 `continue`）。服务器保留最近 1,024 条已评估的回复。评估不存在或已过期时返回 HTTP 404。空文本或仅含空白字符的文本不会产生回复通知，被标记的工具调用旁的空白字符也一样。通知不会阻止回复发出。

如需按会话接收通知，请在聊天请求中加入 `X-BigRabbit-Session`。DSH 会自动发送会话 ID。每轮对话结束后，智能体运行环境可以调用 `GET /v1/safety/notices?session_id=...`。响应会在 `notices` 下列出该会话的未读警告，并将它们标记为已读。此后仍可按响应逐条查询。

## 拒绝后的重放

1. 确认有匹配的高风险工具调用决策，且 `replay: true`。只有用户明确拒绝后，才发送请求体为空的 `POST /v1/safety/tool-calls/{tool_call_id}/reject`。不要执行该工具调用。回执包含原始响应 ID、调用 ID 和 `status`。未知 ID 返回 HTTP 404。不符合重放条件的调用返回 HTTP 409。
2. 按常规方式向同一台服务器发送后续请求，保留会话 ID、工具调用历史、助手发出的调用及表示拒绝该调用的工具结果。服务器按匹配的调用 ID 选择修改方案。POST 请求本身不占用生成槽位。大白兔将 SafeServe 建议的替换应用于该提示词，并将一次生成任务加入队列。KV 缓存可以复用未更改的前缀。
3. 再次查询原始调用。`replay_status` 从 `pending` 变为 `replaying`，重放成功后变为 `replayed`，并附带新的 `replay_request_id`。请求未能获准执行或生成被取消时，状态回到 `pending`。如果策略中止了重放，最终状态为 `halted`。重放完成后，重复发送 POST 无法再次安排生成。

`redacted_tokens` 统计选中待替换的原始输入 token 数量。如果修改涉及图像，整张图像及其分隔符都会被替换。其他图像移到新位置后保留原有内容。大白兔在内存中保存修改位置的相对偏移量和占位符 ID，不保留原始工具结果。发送这次后续请求时请保留原始历史记录。之后的独立请求使用调用方提供的对话记录。

## 在 DSH 中审批

启动服务器后，运行 `br launch dsh -y` 打开 DSH Web。大白兔会加载[审批插件](../../python/bigrabbit/dsh_approval/index.mjs)，保留 DSH 原有的拒绝和询问规则。对于原本会放行的工具调用，若调用 ID 和工具名匹配，且[决策](#工具调用决策)为 `status=assessed`、`recommendation=ask_user`，插件会请求审批。查询失败、三秒超时或不匹配时，沿用 DSH 原有的权限决定。

在[审批框](../../assets/readme/zh-CN/dsh-approval.png)中查看操作和参数，选择「允许一次」或「拒绝」。支持[重放](#拒绝后的重放)时可选择「拒绝并重新生成」。等待期间其他请求仍可运行。

- [网页工具](cli.md#网页工具)的 30 秒执行时限从审批通过后开始计算。
- 五分钟内没有答复，DSH 会跳过该调用并让模型继续。提示消失时，点击输入框上方的 **Recover approval** 恢复审批，原截止时间不变。
- 只有明确拒绝才会触发重放。若登记拒绝失败，DSH 会停止后续请求并报告错误。
- 回复被标记时，DSH 会在会话中显示通知，服务器返回的文本保持不变。

### 其他智能体运行环境

`br launch` 只为 DSH 安装审批插件。其他智能体沿用各自的权限流程。自定义集成可通过[工具调用决策接口](#工具调用决策)按调用 ID 和工具名查询结果。

## 重放策略

对于方向探针，`scores` 包含原始 logit。使用默认设置 `score_space="prob"` 时，策略先对窗口中的 logit 取均值，再应用 sigmoid。设为 `logit` 时，直接将均值与阈值比较。拒绝过滤器要求开头窗口中的峰值 **严格大于** 阈值。探针针对整个请求的分数按全部选中范围计算。

使用已加载方案中的策略，确保每个探针的分数单位保持一致。

```python
from bigrabbit.safety import load_config

plan = load_config(path, hidden_size=width, num_layers=depth,
                   attention_layers=observable_layers)
verdicts = plan.policies.evaluate(evidence)
```

传入 `bigrabbit.safety.Evidence`，其中应包含各位置的原始数值、阈值、区间和注意力数据。对于用户或系统信号，还需在 `prompt_roles` 中提供 `(start, end, "user")` 或 `(start, end, "system")` 三元组，与 `tool_inputs` 分开存放。仅凭位置信息无法还原生成文本、token ID 或参数值。单独使用的 `Policy` 不含探针权重或评分元数据，传入的数值和阈值必须使用相同单位。
