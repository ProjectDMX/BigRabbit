# 构建质量回归门

**[English](../quality.md)** | **简体中文** · [量化评测结果（英文）](../quality.md#flash-next-quality-evaluation)

[评测什么](#评测什么) · [捕获参考](#捕获参考) · [运行门禁](#运行门禁) · [与人工评测的关系](#与人工评测的关系)

六项基准评测（见英文页）是人工的、阶段性的评估；两次评估之间，量化与内核改动
仍可能让质量静默漂移。质量回归门把「这个 build 变差了吗」变成可重复的检查：
用一份小型合成 golden 提示词集对一个参考 build 做 teacher forcing，之后的每个
build 都与该参考比较两个指标并给出通过/失败结论。

门实现在 `python/bigrabbit/quality/`（指标核心与 schema 为纯标准库），
golden 集在
[`benchmarks/quality_golden/`](../../benchmarks/quality_golden/prompts.json)。

## 评测什么

对每个 golden 位置（每条提示词续写的一个 token）：

- **top-1 一致率**：新 build 的最高分 token 与参考 build 相同的位置占比。
  平局取最小 token ID。
- **KL(REF‖RUN)**：参考分布在存储支撑集（参考 top-k 加续写 token）上归一化后，
  与新 build 在同一支撑集上的分布之间的 KL，按位置取平均。若新 build 给参考
  正权重的 token 赋零概率，该位置 KL 为无穷，门必然失败。

判定通过的条件：一致率 ≥ `thresholds.min_top1_agreement` 且平均 KL ≤
`thresholds.max_mean_kl`（边界值算通过）。两个阈值存在参考文件里；默认值
（0.95 / 0.10 nats）是起点——先在你检查点的首次真实捕获上校准，再相信 FAIL。

## 捕获参考

捕获需要检查点与 GPU，请在维护窗口的安静机器上运行。按
[CONTRIBUTING](../../CONTRIBUTING.md) 的要求写明 build、检查点、精度与硬件——
命令会把它们记入文件：

```bash
export PYTHONPATH="$PWD/python"
python -m bigrabbit.quality capture \
  --model "$BR_MODEL" --precision fp8 --hardware "1×RTX 4090" \
  --out benchmarks/quality_golden/reference-$(git rev-parse --short HEAD)-fp8.json
```

捕获通过引擎的 DMI logits（见英文页
[observe generation](../logit-readouts.md#observe-generation)）预填
提示词+续写，存储参考 top-1、top-k 支撑集与全部参考 logprob，并记录 HTTP
后端重放所需的、编解码稳定的前缀文本。参考文件带 schema 版本
（`schema_version: 1`）；`python -m bigrabbit.quality validate REF.json`
会拒绝其他版本或缺字段的文件。

## 运行门禁

对正在服务的 build（本机无需 GPU 与分词器——由服务器的 `/v1/score` 读出提供
logprob；此时 top-1 限制在存储的支撑集内）：

```bash
python -m bigrabbit.quality compare --reference REF.json \
  --url http://127.0.0.1:1919
```

需要精确的全词表 top-1（发布阻断结论）时，在 build 机器上用 engine 后端：

```bash
python -m bigrabbit.quality compare --reference REF.json \
  --backend engine --model "$BR_MODEL"
```

退出码：`0` 通过，`1` 门禁失败，`2` 环境或用法错误（参考文件损坏、服务器
不可达、分词器往返漂移）。`--json OUT` 输出机器可读结果；`--min-top1` /
`--max-kl` 覆盖存储的阈值。score 后端会核对服务器报告的 prompt token 数与
捕获时的记录，不一致会中止而不是猜测。

## 与人工评测的关系

门把人工评测做的事系统化：它不替代六项基准评测，而是在两次评估窗口之间捕捉
*意外* 的逐 build 漂移（量化内核、注意力改动、调度器修改等）。门禁通过是发布
的必要条件，不是充分条件。

门刻意不进 GPU-free CI 套件：它需要真实模型与真实硬件。未来的 CI 集成应属于
带 GPU runner 的定时维护任务，用本分支提交的参考比较候选 build；该设计注记
随本特性的 issue 跟踪。