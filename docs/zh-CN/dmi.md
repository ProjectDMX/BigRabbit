# 用 DMI 读取模型内部数据

[English](../dmi.md) | **简体中文** · [给编程助手的 DMI 扩展规范（英文）](../dmi-extensions.md)

[DMI（Deep Model Inspection）](https://github.com/ProjectDMX/DMI) 可以帮你看模型每层读到了什么、生成时关注了哪段输入，以及下一步倾向于输出哪个 token。

| 我想看什么 | 观测点 | 从哪里开始 |
| --- | --- | --- |
| 某一层的输入向量 | `resid_pre` | [读取隐藏状态](#读取隐藏状态) |
| 生成每个 token 时关注了哪些段落 | `qsa_pages` | [按页查看注意力](#按页查看注意力) |
| 几个候选词的下一步概率 | `final_logits` | [用 HTTP 打分](logit-readouts.md#给下一个-token-打分) |
| GPU 上这三种张量的原始值 | 以上三种 | [在 Python 里直接订阅](#在-python-里直接订阅) |
| 自己定义的指标 | 取决于所需输入 | [选择扩展接口](#选择扩展接口) |

每个推理进程共用一个 DMI 实例。打分插件直接在 GPU 上计算，只传回结果。Safety 通过同一个实例把选中的数据或 GPU 探针分数送入环形缓冲区，交给 CPU 上的 [MISO](safety.md#添加探针) 处理。关闭 Safety 后仍能读取 logits。两种方式都不需要另启 DMI 服务。

```mermaid
flowchart LR
    M["模型推理"] --> D["DMI"]
    D --> L["本地 GPU 监听"]
    D -->|最后一行 logits| H["HTTP 读数插件"]
    D -->|隐藏状态和注意力| P["探针与监测"]
    P --> R["观测报告"]
    P --> S["Safety 策略"]
```

> **要开发自己的观测功能？** 先选[扩展方式](../dmi-extensions.md#choose-the-extension-point)，再把[任务模板](../dmi-extensions.md#specify-the-inspection)交给编程助手。下文的[探针、配置和监听脚本](../examples/inspection/)可以直接复制。

## 读取隐藏状态

假设你想知道，模型读一句话时，**第 15 层输入向量的第 0 个分量**怎样随 token 变化。下面用 Qwen4 跑一个例子，同时记录这一层的注意力。层号和分量下标都从 0 开始。

请用包含 [DMI 接口](../engine.md#request-monitoring)的版本。在一个空目录中，把 `BR_MODEL` 改成 Qwen4-35B-A3B UD-Q4_K_XL 首个 GGUF 分片的绝对路径，两份分片放在一起。用 `br` 同一环境里的 Python 运行示例。若已复制[示例目录](../examples/inspection/)，在目录中运行第 2 步生成 NPZ 的命令即可，不必重写探针和配置。

```bash
export BR_MODEL="/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BR_PY="$(dirname "$(readlink -f "$(command -v br)")")/python"
```

### 1. 写一个探针

把下面的代码保存为 `layer_probe.py`。配置文件用可导入的 `模块名:类名` 指定探针。多个请求共用一个探针实例。某个请求独有的计数器或累计值应放在 `state` 中。

```python
from bigrabbit.safety import Probe, Slice


class Channel(Probe):
    def __init__(self, weights, hidden_size):
        self.channel = int(weights["channel"].item())
        if not 0 <= self.channel < hidden_size:
            raise ValueError("Channel outside hidden width")

    def on_slice(self, s: Slice, state):
        return s.tensor[0, self.channel].item()
```

在 `on_slice` 中，**`s.tensor` 就是隐藏向量**，形状为 `[1, hidden_size]`，位于 CPU 上，类型为 FP32。用 `s.req_id`、`s.layer_no` 和 `s.start` 可以分别找到请求、层号和从零开始的 token 位置。多残差流模型提供的是多路混合后进入注意力层的向量。

探针返回的标量会写入报告。请只读这个张量，如果要保留原始数据就先复制一份。回调会影响推理进度，避免在里面逐行写文件。

### 2. 选择层和 token

探针从 NPZ 文件读取层号和分量下标。这个例子不需要训练权重。

```bash
"$BR_PY" -c 'import numpy as np; np.savez("channel.npz", layers=[15], channel=0)'
```

保存为 `observe.json`。里面的文件路径都相对于这份配置文件。

```json
{
  "mode": "monitor",
  "report": "observations.jsonl",
  "attention_layers": [15],
  "probes": [
    {"name": "channel0", "kind": "layer_probe:Channel",
     "scope": "all", "weights": "channel.npz", "threshold": 0.0}
  ]
}
```

**本次启动会用这份只做观测的配置替换内置 Safety 方案。** 示例没有设置工具审批策略。如果需要保留原有防护，请把探针加到现有方案里，保留策略、模式、文件路径和策略要求的注意力层。

要读别的层，替换 NPZ 中的层号 `15`。用 `scope` 选择探针读取的范围，包括 `prompt`（提示词）、`last_prompt`（提示词末尾）、`generated`（已读入模型的生成内容）、`tool`（工具返回）或 `all`。只想读隐藏状态时，可以删掉本例中的 `attention_layers`。即使只想读注意力，Safety 方案也至少需要一个探针。

本例的流式探针必须为**每个选中的位置返回一个有限数值**。选择多层时，`on_slice` 会在每个位置按层号升序收到各行。前几层先返回 `None`，到最后一层再返回分数。若要分别记录各层的值，请为每层配置一个名称不同的探针。

### 3. 启动并读取结果

在上面三个文件所在目录启动服务，把当前目录加入 `PYTHONPATH`，让推理进程能导入 `layer_probe`。

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" br serve --model "$BR_MODEL" \
  --max-seq-len-override 16384 --safety-config observe.json
```

等服务就绪后，在第二个终端发一次**生成请求**。单纯打分不生成 token，也就没有生成阶段的注意力记录。

```bash
curl -sS http://127.0.0.1:1919/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","prompt":"The first train leaves at nine. The last train leaves at six. The first train leaves at","max_tokens":6,"temperature":0}'
```

服务端将探针分数和注意力异步追加到 JSONL 报告中，HTTP 补全响应不包含这些数据。在 `observe.json` 所在目录执行以下命令，查看最近一条完整记录。报告中的数字 `request_id` 和 HTTP 响应里的补全 ID 是两个不同的标识。跟做示例时，建议让服务只处理这一条请求。

```bash
tail -n 1 observations.jsonl | python3 -m json.tool
```

`probes.channel0.scores` 里每一项都是 `[输入位置, 分量值]`。本例中，`score` 取该请求所有分量值的最大值，`score >= threshold` 时 `flagged` 为 `true`。没有选中任何行时，`score` 为 `null`，`flagged` 为 `false`。

本次 Qwen4 实测输入 19 个 token，生成 6 个 token，一共得到 **24 行隐藏状态**（位置 0 到 23）。最后生成的 token 位于 24，没有再次送入模型，所以少一行。训练好[线性探针](safety.md#线性探针)后，还可以直接在 GPU 上投影，只传回标量。

## 按页查看注意力

同一份报告的 `attention` 里，每条记录对应一个生成 token 的位置和它对各页分配的注意力权重。每页 16 个 token，例如第 1 页覆盖位置 16 到 31。JSON 里的页号是字符串，未出现的页权重为零。

对照同一次请求里的两条记录，数值经过四舍五入。

| 报告字段 | 值 | 如何解读 |
| --- | --- | --- |
| `probes.channel0.scores[18]` | `[18, 0.1855]` | 最后一个输入 token 进入第 15 层时，向量第 0 个分量是 0.1855 |
| `attention[0]` | `[19, {"0": 0.891, "1": 0.109}]` | 位置 18 的输入预测位置 19 的第一个输出 token。约 89% 的注意力落在位置 0 到 15 |

本例生成了 6 个 token，因此有 6 条注意力记录，对应位置 19 到 24。

- 报告将所有查询头和 `attention_layers` 中所选层的权重取平均。要单看一层，就只选一层。报告中没有逐头的稠密注意力矩阵。
- 模型必须支持[分组注意力观测](safety.md#观测注意力)。如果层号不支持，启动时会列出可用的层。

## 机场快线

要复现[时刻表对照图](model-inspection.md)，先按[准备说明和第 1、2 步](#读取隐藏状态)配置探针，再按[第 3 步](#3-启动并读取结果)启动 Qwen4。我们用单张 RTX 4090 实测时，在启动命令中加了 `--max-running-requests 4 --prefix-cache-host-gib 2`。

另开一个终端，在仓库根目录运行下面的客户端。[示例数据](../examples/inspection/airport.json)包含中英文各两条输入、候选词和对应的 token ID。请保留英文候选词开头的空格。

```bash
python3 - <<'PY'
import json, math, urllib.request

def post(route, body):
    req = urllib.request.Request("http://127.0.0.1:1919/v1/" + route,
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as response:
        return json.load(response)

with open("docs/examples/inspection/airport.json", encoding="utf-8") as f:
    example = json.load(f)
for language in ("en", "zh-CN"):
    for row in example[language]:
        body, words = row["completion"], row["candidates"]
        word = post("completions", body)["choices"][0]["text"]
        scores = post("score", {"prompt": body["prompt"], "token_ids": [w["token_id"] for w in words]})
        values = scores["results"][0]["logprobs"]
        print(body["prompt"][-25:], word, {w["text"]: f'{math.exp(v["logprob"]):.1%}'
                                            for w, v in zip(words, values)})
PY
```

在 `observations.jsonl` 新增的记录里，找出 `completion_tokens` 为 1 的四条生成记录。我们选第 15 层看注意力，方便和前面的探针对照。示例数据里的 `channel_0` 就是这个探针在最后一个输入 token 上的读数。

中英文提示词都经过调整，让每条发车信息恰好占满一页（16 个 token）。在 `attention[0][1]` 中，第 `0` 页是首班车信息，第 `1` 页是末班车信息，第 `2` 页是待补全的半句话（5 个 token）。如果改了措辞或换了分词器，读图前请先确认每页对应的文字。

打分请求不生成文本。脚本把返回的对数概率换算成百分比。模型按整个词表计算概率，所以两个候选词的概率加起来可能不到 100%。

## 在 Python 里直接订阅

**从这里开始？** 请先按[读取隐藏状态](#读取隐藏状态)的说明设置 `BR_MODEL` 和 `BR_PY`，完成第 1、2 步，准备好 `layer_probe.py`、`channel.npz` 和 `observe.json`。无需启动 HTTP 服务。

如果已经做了第 3 步，回到第一个终端，按 Ctrl+C 停止演示服务，保留当前目录和环境变量。下面的脚本会在自己的进程里加载模型，直接用**该推理进程已有的 DMI 实例**。

这个底层接口适合调试。启动时，探针的 NPZ 文件在第 15 层启用 `resid_pre`，`attention_layers` 在同一层独立启用 `qsa_pages`。运行中临时订阅无法启用其他层。设置 `safety_config="off"` 后，三者中只有 `final_logits` 仍然可用。

CUDA Graph 回放时不会再次执行模型层内的 Python 回调，所以这个例子关闭了图和投机解码。普通探针、HTTP 打分和 `final_logits` 回调都能在开图时使用。

把 [inspect_model.py](../examples/inspection/inspect_model.py) 放在配置文件旁边，在该目录执行 `"$BR_PY" inspect_model.py`。要计算自己的指标，修改脚本中的 `inspect` 回调即可。按请求取行的写法如下。

```python
def inspect(event, tensor):
    layout = event.layout()
    for uid, offset, (lo, hi) in zip(
        layout.uids, layout.dim0_offsets, layout.token_ranges
    ):
        rows = tensor[offset:offset + hi - lo]
        print(event.name, event.layer, uid, (lo, hi), tuple(rows.shape))
```

这次 Qwen4 实测的前三行如下。

```text
resid_pre 15 0 (0, 5) (5, 2048)
qsa_pages 15 0 (4, 5) (1, 513, 2)
final_logits -1 0 (4, 5) (1, 248320)
```

模型读了 5 个输入 token，所以第 15 层有 5 行隐藏向量。预填结束时只需用位置 4 预测位置 5，因此另外两个观测点各给出 1 行。

每行依次打印观测点、层号（`-1` 表示模型输出）、请求 ID、输入位置区间和张量形状。`[lo, hi)` 是请求内的绝对位置区间，`offset` 是该请求在这次批量张量中的首行。按这个映射切片可以排除填充行。

| 观测点 | `rows` 中的数据 |
| --- | --- |
| `resid_pre` | 每个已观测输入位置的一条隐藏向量 |
| `qsa_pages` | 每四个键一组的起始位置和注意力权重。写入 JSON 报告时再合并为每页 16 个 token |
| `final_logits` | 采样前的整词表原始分数。位置 `i` 的行预测位置 `i+1` |

在当前 CUDA 流里使用这些张量，不要原地修改。回调尽量短，只复制需要保留的数据。前缀命中可能跳过一些位置，投机验证可能重复或丢弃候选位置。要分析最终保留的观测，请看报告。开图和投机后如果只想读 logits，可以用[专门的生成回调](logit-readouts.md#观察生成过程)。

### 订阅接口

先创建 `LLM`，再通过 `get_global_ctx().dmi` 取得会话。以下调用都发生在推理进程内。HTTP 客户端无法向已经运行的进程挂载 Python 回调。

| 调用 | 适用场景 |
| --- | --- |
| `with dmi.listen(name, layer, callback):` | 临时订阅，退出代码块就移除本次回调。回调出错后会停止接收数据，等生成结束、退出代码块时再抛出异常 |
| `event.layout()` | 取得当前张量的行与请求位置的对应关系。多个观测点复用同一个回调时，用 `event.name` 和 `event.layer` 区分数据 |

例如，要在 GPU 上计算每个 token 隐藏向量的均方根值，可以在上面的回调中判断 `event.name == "resid_pre"`，再对切出的行执行 `rows.float().square().mean(dim=-1).sqrt()`。如果需要在图回放时也能读取最终保留的位置，请用前面的 `on_slice`。

## 选择扩展接口

| 需求 | 写在哪里 |
| --- | --- |
| 计算隐藏向量的某个统计量 | 改上面的 `on_slice`。若每个请求只返回一个值，设为 `streaming = False`，在 [`finalize`](safety.md#添加探针) 中返回结果 |
| 结合已有分数和注意力作决策 | 注册[策略](safety.md#添加策略) |
| 从提示词最后一行 logits 计算新指标并提供 HTTP 接口 | 在 `pyproject.toml` 的 `bigrabbit.readouts` 入口组注册 [`LogitsReadout` 插件](logit-readouts.md#写一个插件)，安装到服务端环境后重启服务 |
| 获取尚未暴露的张量，例如专家路由 ID | 先说明缺少什么数据、每行对应什么，再提出引擎改动方案 |

### 缺少需要的信号时

已有观测点请直接使用上面的接口，无需改模型或调度器。引擎在绑定模型层和捕图前用 `dmi.subscribe` 为 [Safety](../../python/bigrabbit/safety/runtime.py) 等组件注册长期回调。应用在创建 `LLM` 后使用 `listen` 临时订阅。

仅订阅一个新名字拿不到**新的张量**。引擎需要在计算这个张量的位置提供观测点。一行一个 token 和一行一个专家的张量，不能套用同一份位置映射。

具体接法见 [DMI.bind 和 DMI.emit](../../python/bigrabbit/dmi.py)。[原生环形缓冲区](../../python/bigrabbit/engine/dmi_ring.py) 负责异步传输。新的观测点也需要标出每一行对应的请求和位置，处理填充行与被拒绝的草稿。位于 CUDA Graph 内部的观测还需要能被捕获和回放。
