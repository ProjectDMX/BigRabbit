# 运行时统计

[English](../monitoring.md) | **简体中文** · [文档目录](README.md)

```bash
br ctl stats --interval 1
br ctl stats --watch --interval 2
br ctl --json stats --interval 5
br ctl requests --since 0 --limit 100
curl http://127.0.0.1:1919/v1/stats
```

计数器按服务进程独立统计，重启后清零。健康检查、统计查询、缓存查询和 `/v1/messages/count_tokens` 都不计入[请求统计](#请求及其结果)。

后端进程报告致命异常时，`GET /health` 立即返回 `status: "error"` 和原因。
尚未发送响应头的生成请求返回 HTTP 503。已开始的流会保留原 HTTP 状态码，按对应协议发送错误事件后结束。
`/v1/responses` 发送 `response.failed` 事件，其中 `response.error.code` 为 `server_error`。

## `GET /v1/stats` 字段

字节数直接给出，不做单位换算。`*_ms` 的单位是毫秒，`*_tps` 的单位是 token/秒。除非表中另有说明，计数器均从服务启动时开始累加。
“就绪”表示模型已加载完成（`/health` 返回 `ok`）。就绪前，列表字段为 `[]`，内存池字段为 `null`，计数器为 0。

| 字段 | 类型 / 单位 | 含义 | 何时可用 |
|---|---|---|---|
| `instance_id` | 字符串 | 服务进程的随机 ID，重启后会变。 | 始终可用 |
| `sample_time_s` | 浮点数，秒 | 读取计数器时同步读取的服务端单调时钟。对同一 `instance_id` 的两次采样值做差，即可得到实际间隔。 | 始终可用 |
| `uptime_s` | 整数，秒 | 服务就绪以来的运行时间。 | 始终可用，加载时为 0 |
| `model.id` | 字符串 | 服务提供的模型名称。 | 始终可用 |
| `model.ctx` | 整数，token | 配置的单请求 token 上限（提示词与生成内容之和）。`/v1/models` 的 `context_length` 和 `max_model_len` 也返回这个值。 | 始终可用 |
| `model.attn` | `mha`、`hybrid_linear` 或 `hybrid_swa` | 模型的注意力结构。 | 始终可用 |
| `model.moe` | 布尔值 | 模型是否采用混合专家（MoE）架构。 | 始终可用 |
| `model.sampling` | 对象 | 检查点中 `generation_config.json` 推荐的 `temperature`、`top_k`、`top_p`。推荐贪心解码时为 `{"temperature": 0.0}`。 | 始终可用，检查点未提供推荐值时为 `{}` |
| `safety` | `off`、`monitor`、`active` 或 null | Safety 的输出模式。`off` 表示关闭（`--safety-config off`），`monitor` 表示边评分边流式输出，`active` 表示暂存本轮输出，等待判定结果，详见 [Safety](safety.md)。 | 就绪后，此前为 null |
| `kv` | 对象或 null | 固定大小的分页 KV 缓存池，包含 `used_pages`、`total_pages`、`page_size`（每页的 token 数，tokens = pages x page_size）。当前版本的所有引擎都把缓存放在共享运行时中，因而 `kv`、`mamba` 和 `swa` 均为 null，显存用量见 `shared_pool`。 | 首次收到生成回复后 |
| `mamba` | 对象或 null | `hybrid_linear` 模型的线性注意力状态池，包含 `used_slots`、`total_slots`，每个请求占用一个槽位。 | 仅限 `hybrid_linear`，首次回复后 |
| `swa` | 对象或 null | `hybrid_swa` 模型的滑动窗口缓存池，包含 `used_pages`、`total_pages`、`page_size`，结构与 `kv` 相同。 | 仅限 `hybrid_swa`，首次回复后 |
| `vram_bytes` | 整数，字节 | 最近一次回复时，张量并行（TP）rank 0 上 PyTorch 预留的显存池大小（`torch.cuda.memory_reserved`）。不包括 CUDA 上下文、库和共享运行时映射的显存块。服务进程实际占用的显存见 `/v1/telemetry` 的 `gpus[].server_process_bytes`。 | 首次回复后，此前为 0 |
| `shared_pool` | 对象或 null | 共享 GPU 运行时的物理显存用量，包括 `budget_bytes`、`held_bytes`、`used_bytes`、`waste_bytes`、`idle_bytes`、`free_bytes`，定义见[共享 GPU 显存统计](#共享-gpu-显存统计)。`components` 列出各组件占用的字节数，按运行时内存区域名称中第一个点之前的部分分组（`kv`、`gdn_conv`、`gdn_state`、`draft_kv`、`qsa_index`、`experts` 等），合计为 `held_bytes`。`host_used_bytes` 和 `host_budget_bytes` 分别是主机内存（CPU RAM）中前缀缓存的用量和预算，无此缓存层时均为 0；`host_evicted_bytes` 为主机缓存层驱逐累计回收的主机字节数——在每轮驱逐释放被逐节点后采样，因此计入随该释放而丢掉最后引用的主机副本（含延迟释放的部分），尚未发生驱逐时为 0。调度器工作期间（包括 Safety 暂存本轮输出时）约每秒随前缀缓存状态刷新一次，进入空闲时也会刷新。使用张量并行时，此处仅显示 TP rank 0 的池。各 rank 的运行时采用统一预算，取所有 rank 预算的最小值。各 rank 自身的统计见 `ranks[].runtime_bytes` 和 `ranks[].cache_bytes`。 | 仅限共享运行时。使用固定池时（见 `kv`、`mamba`、`swa`）或首次上报缓存状态前为 null |
| `gpus[]` | 列表 | 每个 TP rank 对应一条 `{index, name, uuid, total_bytes}`。 | 就绪后 |
| `ranks[]` | 列表 | 每个 TP rank 一条记录。引擎进入空闲、开始预填波次（Wave）、重建缓存或就绪时刷新，解码期间不刷新。字段包括 `rank`、`sample_time_s`（该 rank 的采样时间，与顶层 `sample_time_s` 使用同一时钟，两者之差表示采样距今多久）、`allocated_bytes` 和 `reserved_bytes`（PyTorch 已分配的张量和预留的显存池，均不含共享运行时映射的显存块）、`weights_bytes`、`expert_cache_bytes`、`expert_shared_bytes`、`cache_bytes`（按缓存组件统计）、`runtime_bytes`、`cuda_graph_bytes`、`workspace_bytes`、`precision`（`attention`、`dense_mlp`、`shared_experts` 和 `lm_head` 的运行精度。`gguf` 表示按 GGUF 文件中每个张量的存储类型运行，如 Q8_0、Q4_K 等）、`fp8_decode_gemv`。 | 就绪后 |
| `cuda_graph` | 对象 | 包含 `enabled`、各阶段（`target_decode`、`draft`、`verify`、`commit`）的图重放次数、`speculative_eager`（推测解码中未用图的前向计算次数）、`replay_shapes[]`（`phase`、`batch_size`、`query_tokens`、`physical_query_tokens`、`replays`）、`capture_seconds` 和捕获的图额外占用的 `extra_reserved_bytes`。 | 始终可用 |
| `gdn_replayssm` | 对象 | 实验性 ReplaySSM 草稿生成器的状态，包括 `active`、token 计数和刷新次数。 | 始终可用。仅显式指定 `--speculative-num-steps` 时 `active` 为 true，否则为 false，计数器为 0 |
| `execution.requested` | 对象 | 命令行请求的配置，包括 `batching_policy`、`speculative_method`、`speculative_num_steps`、`speculative_draft_model_path`、`mtp_experts`、`speculative_phase`、`dense_quant`、`embedding_placement`、`kv_dtype`、`kv_placement`。 | 始终可用 |
| `execution.effective` | 对象或 null | 工作进程实际采用的配置。包括 `moe_backend`（稠密模型为 null）、`moe_hybrid_fetch_fraction`（大量专家未命中时的分流比例）、`moe_hybrid_fetch_costs_us`（实测的固定耗时和每个专家的耗时，单位为 µs。通过 PCIe 调入对应 `c_pcie`/`t_pcie`，未命中后在 CPU 上计算对应 `c_cpu`/`t_cpu`。TP > 1 时取各 rank 的均值，所有 rank 共用）、`batching_policy`、`dense_quant`（GGUF 模型为 `gguf`，投影计算按文件中每个张量的存储类型运行，如 Q8_0、Q4_K 等）、`embedding_placement`、`kv_dtype`、`kv_placement`、`drafter`、`mtp_experts`（未用 MTP 生成草稿时为 null）、`speculative_num_steps`、`speculative_phase`（未启用推测解码时为 null）、`thinking_budget_ratio`（既无推理解析器也未使用分段回复时为 null）、`cuda_graph.batch_sizes`、`cuda_graph.speculative`。 | 就绪后，此前为 null |
| `cuda_graph.hybrid_replay[]` | 列表 | 每种可选图的单请求目标形状一项。`phase` 是阶段，`rows` 是实际图行数，`comparisons` 是已完成的比较次数。`selected` 为最近一次选中的 `mixed` 或 `fetch_all`，首次决定前为 `measuring`。 | 就绪后 |
| `execution.effective.speculative_max_requests` | 整数或 null | 同时解码的请求数超过此值时停止起草。null 表示没有单独的起草并发上限，或投机已关闭，可通过 `speculative.enabled` 区分。 | 就绪后 |
| `execution.effective.cuda_graph.speculative_max_bs` | 整数 | 投机 CUDA 图能覆盖的最大批量，0 表示未捕获投机图。超出图覆盖范围仍可直接起草和验证。 | 就绪后 |
| `execution.effective.moe_hybrid_fetch_costs_us` | 对象 | `by_pool` 依次给出并行时的 PCIe 固定成本、单价、CPU 固定成本和单价。`standalone_by_pool` 为两边独占单价，`t_cpu_by_rows_by_pool` 为 1 至 8 行的 CPU 单价。多种布局共享一个池时，池级数据为首种布局，`by_layout` 分列各布局的价格和层号。 | 有实测价格的 hybrid |
| `execution.fallback_reasons[]` | 列表 | 每项未能按请求配置执行而自动回退的功能对应一条 `{feature, reason, detail}`。 | 始终可用，无回退时为 `[]` |
| `execution.resources` | 对象或 null | 当前占用的缓冲区，包括 `host_tables`（`rank`、`requested_backend`、`effective_backend`、`fallback_reason`、`resident_value_bytes`、`tables[]`）、`speculative_graph_reserved_bytes`、`cuda_graph_device_bytes`、`cpu_executor_pinned_io_bytes`、`expert_kernels`（专家内核未上报时为 null）。 | 就绪后 |
| `speculative.enabled` | 布尔值 | 是否启用推测解码（`execution.effective.speculative_num_steps > 0`）。 | 始终可用 |
| `speculative.max_draft_steps` | 整数 | 每步提出的草稿 token 数。 | 始终可用，关闭时为 0 |
| `speculative.drafter`、`.phase` | 字符串 | 实际使用的草稿生成器和生效阶段（`inwave`/`outwave`/`all`）。 | 就绪后 |
| `speculative.draft_tokens`、`.accepted_draft_tokens`、`.emitted_tokens` | 整数，token | 分别为提出的草稿 token 数、接受的草稿 token 数和推测解码步输出的 token 数。 | 始终可用 |
| `speculative.verify_steps`、`.verify_positions`、`.verify_physical_positions` | 整数 | 分别为验证阶段的前向计算次数、验证的位置数和填充后实际执行的位置数。 | 始终可用 |
| `speculative.verify_rounds`、`.verify_requests` | 对象 | 分 `inwave` 和 `outwave` 统计验证轮数及覆盖的请求数。 | 始终可用 |
| `speculative.fallback_requests` | 对象 | 从推测解码回退到自回归解码的请求数，按原因统计。 | 始终可用 |
| `speculative.clipped_requests` | 对象 | 推测解码时缩短了草稿的请求数，按原因分类。`tail` 表示接近输出上限，`capacity` 表示资源不足，`thinking_budget` 表示即将达到思考预算，需要判断是否转入正文。 | 就绪后 |
| `speculative.state_slot_stops` | 整数 | 因缺少线性注意力状态槽位而停止的推测解码步数。 | 就绪后 |
| `speculative.windows` | 对象 | 按批大小划分的解码统计窗口，每个窗口分别汇总 `ar` 和 `draft` 的耗时（`gpu_ms`、`wall_ms`、`completion_ms`）、行数、token 数和 MoE 专家行数。专家指标包括 `expert_active`、`expert_misses`、`expert_fetched`（在 GEMM 矩阵乘法前通过 PCIe 拷入）和 `expert_admitted`（先在 CPU 上计算，再拷入供下一步使用）。`expert_supplied` 等于 `expert_misses`。混合模式的诊断计数器 `expert_replaced_recent` 和 `expert_missed_again` 见下文。 | 始终可用 |
| `speculative.draft_length_histogram[]` | 整数列表 | 下标 `n` 处的值表示单个请求在一轮中提出了 `n` 个草稿 token 的次数，不论是否被接受。列表长度为 `max_draft_steps + 1`。 | 始终可用 |
| `scheduling` | 对象或 null | 包括 `policy.requested`/`policy.effective`、已完成的波次数 `waves`、加入波次的解码请求组数 `rides`、最近一个波次的规模 `last_wave` 以及下列计数器。 | 启用 `wave` 组批、并发策略或提前预填时可用（默认配置），否则为 null |
| `scheduling.prefetch_attempts`、`.prefetch_successes`、`.prefetch_skipped_capacity` | 整数 | 每次切换专家组计一次预取尝试，与分块数无关。另统计预取成功次数，以及因无法同时容纳两组专家而跳过预取的次数。 | 按波次组批时 |
| `scheduling.last_wave.prefetch` | 布尔值 | 本波次一旦成功预取过至少一个后续专家组，即为 true。 | 首个波次开始后 |
| `scheduling.concurrency.aimd` | 对象 | AIMD 策略的 `target`、`origin`（已定的上限，尝试获胜时被替换，只在尝试期间与 `target` 不同；在 `history` 中为尝试之前实际运行的请求数）、`phase`（`probe`、`climb` 或 `fixed`）、`rounds`、`halvings`、`paused`、`history`（最近 32 次尝试 `{phase, origin, tried, before, tokens_per_s, after, won}` 及事件 `{event, target, next}`）。详见[并发控制](cli.md#并发控制)。 | `--concurrency-control aimd` |
| `scheduling.concurrency.learn` | 对象 | 学习器的 `phase`（`start`、`follow`）、`rounds`、`target`、`paused`、`reason`、`beyond_tolerance`、`deviations`、`last_round`、`prices`（`miss_ms`、`read_ms`）、`alpha`、`beta`、`samples`、`base`、`ms_per_token`。 | `--concurrency-control learn` |
| `scheduling.concurrency.prefill_ahead` | 对象 | `asks`、`prefetched`（已暂存到主机内存的提示词数）、`prefetch_restored`、`prefetch_lost`、`parked`（当前暂存数）、`last_park_s`。 | `--prefill-ahead on` |
| `scheduling.concurrency.switched` | 列表 | 每个被 AIMD 替换的策略对应一条 `{from, to, reason}`。 | 发生策略替换后 |
| `engine` | 对象或 null | 调度器上报的引擎累计计数器，工作时约每秒上报一次，进入空闲时再上报一次，详见[引擎输出与各阶段速率](#引擎输出与各阶段速率)。同一份报告也会刷新 `speculative`、`cuda_graph`、`gdn_replayssm`、`shared_pool` 和 `vram_bytes`。除这份报告外，只有生成回复会刷新这些字段，因此即使 Safety 暂存输出，这些字段仍会持续更新。字段包括 `sample_time_s`（与顶层 `sample_time_s` 使用同一单调时钟）、`sample_age_s`（顶层 `sample_time_s` 减去引擎采样时间）、`output_tokens_total`、`held_tokens`（当前仍在运行的请求中，引擎已保留、Safety 尚未放行的输出量。该值不累加，没有生效的 Safety 方案时为 0）、`wave_prefill_rows_total`、`wave_seconds_total`、`decode_tokens_total`、`rider_tokens_total`、`decode_seconds_total`。未启用 Safety 方案时 `safety` 为 null，否则记录监控器每次提交占用调度器的时间：`commits_total`、`commit_ms_total` 及其各阶段 `drain_ms_total`（送达并分发观测行）、`rows_ms_total`（组装各请求的行）、`attention_ms_total`（按页汇总注意力）、`score_ms_total`（探针打分）和 `policy_ms_total`（策略与报告）。用某个计数器的增量除以 `commits_total` 的增量，即得每轮耗时。 | 在服务端收到首份引擎报告前为 null（表示缺少数据，不能按 0 解读）。首份报告可能到第一次生成请求时才到达 |
| `throughput.window_s` | 浮点数，秒 | 计算下列平均速率时向前回看的窗口长度（5 秒）。 | 始终可用 |
| `throughput.wave_prefill_tps` | 浮点数或 null，token/秒 | `engine_counts.wave_prefill_rows / engine_counts.wave_seconds`。 | 始终可用，窗口内没有完成的波次时为 null |
| `throughput.effective_decode_tps` | 浮点数或 null，token/秒 | `(engine_counts.decode_tokens + engine_counts.rider_tokens) / engine_counts.decode_seconds`。 | 始终可用，窗口内没有完成的纯解码步时为 null |
| `throughput.engine_output_tps` | 浮点数或 null，token/秒 | `engine_counts.output_tokens / window_s`。 | 始终可用，首份引擎报告到达前为 null |
| `throughput.engine_counts` | 对象 | 窗口内上报的引擎计数器增量，键名去掉 `_total` 后缀，包括 `output_tokens`、`wave_prefill_rows`、`wave_seconds`、`decode_tokens`、`rider_tokens`、`decode_seconds`。按引擎报告中的 `sample_time_s` 判断它是否落在窗口内。 | 始终可用，空闲时各项为 0 |
| `throughput.prefill_tps` | 浮点数，token/秒 | 窗口内新接纳的完整输入量（含缓存命中）除以 `window_s`。 | 始终可用，空闲时为 0 |
| `throughput.prefill_compute_tps` | 浮点数，token/秒 | 窗口内完成计算的输入行数除以窗口时长，不含缓存命中行，供诊断使用。 | 始终可用，空闲时为 0 |
| `throughput.decode_tps` | 浮点数，token/秒 | 窗口内生成并放行的输出 token 数除以 `window_s`。 | 始终可用，空闲时为 0 |
| `latency.ttft_ms`、`latency.e2e_ms` | 对象，毫秒 | 最近 512 条已结束的 HTTP 请求记录的 `count`、`mean`、`p50`、`p95`、`p99`，详见[延迟](#延迟)。 | 始终可用，无记录时各项为 0 |
| `requests.active` | 整数 | 已提交到引擎且仍在等待最终回复的请求数（`running + queued`）。 | 始终可用 |
| `requests.running` | 整数 | 可运行或正在执行的引擎请求数。 | 始终可用 |
| `requests.queued` | 整数 | 正在分词、等待或暂停的请求数。 | 始终可用 |
| `requests.completed` | 整数 | 已结束的生成、打分和插件 HTTP 请求数，包含所有结果。 | 始终可用 |
| `requests.successful`、`.rejected`、`.failed`、`.cancelled` | 整数 | 各类 HTTP 请求结果的计数，详见[请求及其结果](#请求及其结果)。 | 始终可用 |
| `requests.p95_ms` | 整数，毫秒 | 与 `latency.e2e_ms.p95` 相同。 | 始终可用 |
| `requests.ttft_mean_ms` | 整数，毫秒 | `latency.ttft_ms.mean` 四舍五入到整数。 | 始终可用 |
| `requests.prompt_tokens_total` | 整数，token | 首次进入预填时接纳的完整输入 token 数，含缓存命中。 | 始终可用 |
| `requests.cached_prompt_tokens_total` | 整数，token | 已接纳的输入中复用前缀缓存的 token 数。 | 始终可用 |
| `requests.prefill_tokens_total` | 整数，token | 已完成前向计算的输入 token 行数，含重算。不计缓存命中行和推测验证。 | 始终可用 |
| `requests.completion_tokens_total` | 整数，token | 已放行的输出量。生成的 token 到达 HTTP 前端时计数，含推理 token 和已接受的推测输出。Safety 暂存的输出在放行时计入。 | 始终可用 |
| `requests.engine_output_tokens_total` | 整数或 null，token | 与 `engine.output_tokens_total` 相同，统计引擎保留的输出，在 Safety 决定是否放行之前计数。 | 就绪后，首份引擎报告到达前为 null |

`br ctl stats` 会用自己两次采样之间算出的速率替换 `throughput`，详见[服务整体速率](#服务整体速率)。

## 共享 GPU 显存统计

`ranks[].runtime_bytes` 表示共享池中的物理显存总量。自动分配卸载专家的槽位时，池中除了 KV 缓存、循环状态和草稿状态，还包含专家槽位。此时 `expert_cache_bytes` 表示其中专家占用的部分。
如果显式指定了专家缓存大小，`expert_cache_bytes` 会单独分配，不计入 `runtime_bytes`。同一格式共用的缓冲区计入 `expert_shared_bytes`。全常驻专家计入 `weights_bytes`。

使用共享运行时时，`br ctl cache` 和交互式终端的 `/cache` 会显示以下物理显存用量。

```text
  shared held 13.9 GiB/14.5 GiB  used 13.6 GiB  idle 0.4 GiB  free 0.2 GiB
  experts 8.9 GiB  kv 3.9 GiB  gdn_state 0.5 GiB  other 120.0 MiB  host 2.0 GiB/32.0 GiB
```

第二行按占用字节数从大到小列出各组件。占预算不足 1% 的组件合并为 `other`。如果主机内存中还有一层前缀缓存，行末会显示该层的内存用量和预算。
共享运行时的调度日志用 `shared held: <held>/<budget> GiB` 替代固定池的 `#token` 和 `token usage`，取最近一次公布的缓存状态（调度器工作时约每秒更新一次）。

`GET /v1/cache/status` 返回的 `prefix_cache.runtime` 中，`budget_bytes` 包含所有组件，满足
`held_bytes + idle_bytes + free_bytes = budget_bytes` 和
`used_bytes + waste_bytes = held_bytes`。各组件的计数器也沿用这些定义。`protected_bytes` 是空闲显存中仍需等待 GPU 完成操作的部分。

`expert_owned_slots`/`expert_owned_bytes` 表示固定保留的槽位及字节数，包括执行所需的最少槽位，以及配置预填内存区时为其留出的 `prefill_reserved_slots`。
`expert_lent_slots`/`expert_lent_bytes` 表示在此基础上当前额外借给专家的槽位和字节数。
当前可用的专家槽位数为 `expert_owned_slots + expert_lent_slots - prefill_claimed_slots`，占用字节数同理，也要扣除 `prefill_claimed_bytes`。
`expert_address_slots` 只表示预留的地址容量，不能据此判断物理显存中的常驻量。要跟踪常驻量的变化，请查看这些计数器和各 rank 的快照。`geometry.experts` 只记录启动或重建时的状态。

在放不下整个模型的 GPU 上使用 `--dense-split auto` 时，这里改为报告前馈层：`weight_layers` 是总层数，`weight_lent_layers` 是当前完全在 GPU 上的层数，`weight_lent_bytes` 是它们占用的显存。
`weight_loans` 和 `weight_recalls` 分别统计放回和让出的次数，一次可能涉及多层。

在 `prefix_cache.runtime.components` 下，`page_table` 和 `token_pool` 分别用 `address_bytes` 和 `held_bytes` 报告预留的虚拟地址空间大小和占用的物理块大小。
上下文长度为一百万个 token（1,048,576）时，每个活跃行在每张表中占 4 MiB。没有请求时，按 2 MiB 的块粒度分配，两条固定行在每张表中共占 8 MiB。
已释放的块可能仍保持映射，计入 `idle_bytes`，直到其他组件需要它们。
运行时的 `context_floor_bytes` 是按当前 KV 放置方式容纳一个完整上下文至少需要的共享 GPU 显存，包含填充行和固定临时槽位，不含专家槽位和执行缓冲区。

混合模式的专家计数器按每次层调用中去重后的专家数统计，同一专家接收多次 token 路由也只算一次。
`expert_supplied` 统计未命中后通过调入或 CPU 计算补上的专家数，等于 `expert_misses`。
`expert_replaced_recent` 统计被逐出且近期用过的专家数。“近期”指此前的若干次缓存调用，次数等于模型层数。其中也包括前一层已完成计算后安全复用槽位的情况。
`expert_missed_again` 统计本次未命中且在同一时间范围内被逐出过的专家数。这两个诊断指标不能说明仍在读取或尚未拷贝完成的槽位被覆写，这些槽位受保护。
每个批大小对应的窗口及其 `ar` 和 `draft` 分组中都有这些计数器。两次快照相减即可得到区间增量。

缓存的累计计数器 `prefill_h2d_bytes_total` 记录预填期间从主机向 GPU 传输的字节数。预填波次结束时不会把专家拷回。
会话结束或取消时，预填借用的槽位会清空。常规路由预填则在等待前向计算完成的同步点清空。
一组专家处理完成后，这块区域会留给后续专家组。初次查询命中且位于区域外的专家仍保留其物理槽位，历史计数也会保留。
要测量传输量，请启用统计，等缓存准备和拷贝操作（ensure/copy）完成、系统空闲后读取累计值。该值包含常规路由的混合模式预填，不含混合模式解码。
若计划仅完成了准备工作，尚未执行拷贝便被放弃，就不能用这个时刻作为传输量的测量起点或终点。

## Token 与吞吐量

默认的**预填吞吐量包含缓存命中的输入**。`prefill_tps` 衡量全部有效输入，包括复用前缀缓存的部分。
`prefill_compute_tps` 单独统计实际计算量，标为诊断指标。缓存复用不会计为新增计算量。

上表定义了四个 `requests.*_tokens_total` 计数器。长提示词在接纳时只计一次输入量，计算量则在各分块完成时逐块计入。
因此，在请求仍在处理、已取消或需要重算被逐出的状态时，输入总量和计算总量可能不同。推测解码中未被接受的草稿不会增加输出 token 数。

### 引擎输出与各阶段速率

**引擎输出**统计引擎应用停止规则、决定接受哪些草稿并回滚失败步骤后保留的 token，在 Safety 决定是否放行之前计数。
它包含每个请求的首个 token，不含被拒绝的草稿和填充内容。混合批次和张量并行的输出都只计一次。
**已放行输出**（`completion_tokens_total`）在 token 到达 HTTP 前端时计数。
暂存的输出放行时不会重复计入引擎输出。被 Safety 中止的一轮生成可能有引擎输出，但放行的 token 数为 0。

实时指标优先显示以下两个**阶段速率**。两者都在同一统计区间内分别累加数量和耗时，再用总量除以总耗时。分母均不含空闲时间，也不使用轮询间隔。

| 速率 | 分子 | 分母 |
|---|---|---|
| `wave_prefill_tps` | `wave_prefill_rows` 为已完成的预填波次实际计算的提示词行数，排除前缀缓存命中行和所有解码输出 | `wave_seconds` 为这些波次从开始到结束的墙钟时间，包含搭预填便车的解码请求所用的时间 |
| `effective_decode_tps` | `decode_tokens`（纯解码步保留的 token 数）+ `rider_tokens`（搭预填便车的解码请求保留的 token 数，简称搭车 token，含已接受的推测输出） | `decode_seconds` 只计纯解码步耗时，重叠部分只算一次。推测解码步包含草稿生成、验证和提交。预填波次、混合预填和空闲时间均不计入 |

已完成波次的行数和秒数在首次提交输出时计入。有搭车请求时以搭车输出为准，否则以预填输出为准。
这些数据与该波次的搭车 token 在同一份报告中上报，因此不会被拆到不同的统计区间。
搭车 token 计入有效解码速率的分子，但不增加解码耗时。因此，只有预填波次的区间可以有搭车 token，`effective_decode_tps` 仍为 null。
在覆盖这个区间的更长统计区间里，这些搭车 token 仍会计入。
预填时采样出的首个 token 只计入引擎输出，不计入任一阶段的速率。直接处理的短提示词和波次外混合前向计算的输出也只计入引擎输出。

例如，在 2 秒内，一个预填波次用 1 秒计算了 4,096 行提示词，保留 8 个搭车 token 和 1 个首 token。
随后纯解码步在 0.5 秒内保留 120 个 token，引擎再空闲 0.5 秒。
此时 `wave_prefill_tps` = 4096 / 1 = 4096，`effective_decode_tps` = (120 + 8) / 0.5 = 256。
引擎总输出为 129 个 token，按 2 秒墙钟时间计算，平均每秒输出 64.5 个 token。

要测量某个区间，请取同一 `instance_id` 的两份 `engine` 快照，对 `*_total` 计数器做差，再按上表相除。
两份快照的 `engine.sample_time_s` 之差即为引擎采样间隔。
引擎约每秒上报一次快照，工作时 `sample_age_s` 在约 1 秒以内属正常现象。请求运行期间若超过这一范围，说明调度器正在执行耗时较长的一步。

### 服务整体速率

每份 HTTP 快照都含有 `sample_time_s`，即服务端读取计数器时同步采集的单调时间戳。对比同一 `instance_id` 的两份快照即可计算吞吐量。

```text
elapsed = second.sample_time_s - first.sample_time_s
output throughput = (second.completion_tokens_total - first.completion_tokens_total) / elapsed
```

用 `requests.prompt_tokens_total` 计算完整输入吞吐量，**包含缓存命中的输入**。
用 `requests.prefill_tokens_total` 计算已完成的预填计算吞吐量，**不含缓存命中的输入**。
两者使用相同的墙钟时间间隔。读取统计不会清零计数器，也不会改变其他采集器的采样间隔。

`br ctl stats --interval SECONDS` 采集这两份快照，默认中间等待 1 秒。文本和 `--json` 输出都用 `throughput.window_s` 报告服务端两次采样的实际间隔，同时给出
`input_tokens`、`prefill_tokens`、`decode_tokens` 及对应的速率 `prefill_tps`（含缓存命中）、`prefill_compute_tps`（只计实际计算）和 `decode_tps`（已放行输出）。
命令中指定的间隔只控制采样前的等待时间，计算速率时用实际间隔作分母。若两次采样之间服务发生重启，命令会报错。

CLI 的 `throughput` 还根据这两份快照给出 `engine_counts`（两次快照间 `engine` 计数器的增量，键名与 `/v1/stats` 相同）、
`engine_output_tps`（`engine_counts.output_tokens / window_s`，与其他服务整体速率一样，分母取服务端实际间隔）、
`wave_prefill_tps` 和 `effective_decode_tps`（各自以该阶段的工作时间为分母），以及 `draft_tokens`/`accepted_draft_tokens`（服务端采样区间内提出和接受的草稿 token 数）。
任一快照缺少 `engine` 报告时，引擎相关字段均为 null。
引擎报告通常会比服务端时钟滞后最多约 1 秒（`engine.sample_age_s`）。采样间隔很短时，部分引擎输出可能计入下一个区间。拉长间隔可以减小这种影响。

`br ctl stats --watch --interval 2` 每个采样区间打印一份报告，按 Ctrl-C 结束。
使用 `--json` 时，每个区间打印一份 JSON 文档，内容是替换了 `throughput` 的第二份快照。窗口终点为 `sample_time_s`，起点为 `sample_time_s - throughput.window_s`。
上一个区间的结束快照就是下一个区间的起始快照，因此相邻窗口连续无间隙。
若 `instance_id` 发生变化，命令会向标准错误输出 `server restarted; the next interval starts now`，并从新服务的快照开始新的窗口。
若采样失败（例如服务正在重启，拒绝连接），命令会向标准错误输出 `no snapshot: <reason>`，当前区间延长至下一次成功采样。未指定 `--watch` 时，采样失败会报错。

文本报告先显示主要指标，再列出前文介绍的计数器。

```text
2.0s  active 8  running 5  queued 3  aimd target 5  Safety active
Phase tok/s    Wave prefill 4096 (4096 / 1.00s)    effective decode 256 (128 / 0.50s)
Service tok/s  engine output 64.5    released 0    drafts accepted 70/100 (70%)
GPU 2  process 21.8 GiB  torch allocated 5.1 GiB  reserved 5.9 GiB
       shared held 13.9 GiB/14.5 GiB  used 13.6 GiB  idle 0.4 GiB  free 0.2 GiB
       experts 8.9 GiB  kv 3.9 GiB  gdn_state 0.5 GiB  other 120.0 MiB
```

第一行显示服务端采样间隔、各类请求数、各并发策略的目标值和 Safety 输出模式（`safety`）。
`Phase tok/s` 给出各阶段速率及其分子和分母（速率为 null 时显示 `—`）。
`engine output` 表示每秒引擎输出量，`released` 表示每秒放行量，两者都按服务端的实际采样间隔计算。仅在提出过草稿时显示草稿统计。

每个 TP rank 对应一行 `GPU`，随后列出共享运行时的显存用量。
`process` 取自 `/v1/telemetry` 的 `gpus[].server_process_bytes`，每份报告读取一次。该字段为 null 或 `/v1/telemetry` 未响应时，显示 `process unavailable`。
PyTorch 的显存数据取自 `ranks[]`，各 rank 在空闲和波次开始时刷新，因此行尾会显示上次采样距今多久（`(as of N s ago)`）。
JSON 报告还会在 `telemetry` 中附上这份 `/v1/telemetry` 响应，接口未响应时为 null。

供仪表盘使用时，单次 `GET /v1/stats` 也会返回最近一个窗口的速率。
`throughput.window_s=5`，服务整体速率按最近 5 秒观察到的相应 token 数除以 5 计算，空闲后会逐渐降至 0。
这个窗口与 CLI 两次采样之间的窗口不同。比较不同引擎时，应先统一采样间隔和 token 计数口径，避免直接比较各自的默认显示值。

波次外的每个预填批次都记录一行日志。每个波次完成时也会记录一行，即使整个波次都在处理中间分块、没有产生输出。
波次日志在处理完输出后打印，所以 `#running-req` 包含刚完成预填、将继续解码的请求。

```text
Prefill batch, #new-seq: 5, #new-token: 3075, #cached-token: 0, shared held: 9.86/10.00 GiB, #running-req: 6, #queue-req: 0, prefill throughput (admitted, includes cache, token/s): 277.55, diagnostic prefill compute throughput (token/s): 277.55, Wave prefill 290.6 (3075 / 10.58s)
```

波次日志以本波次的速率（`Wave prefill <rate> (<rows> / <s>s)`）结尾。即使后续解码步数不足以触发解码日志，也能看到该波次的速率。
如果同一次前向计算还包含解码行，行首会从 `Prefill batch` 变为 `Mixed batch`。
`#new-seq` 是首次接纳的提示词数，`#new-token` 是实际计算的提示词行数（不含缓存命中），`#cached-token` 是由前缀缓存提供的行数。
随后是显存读数、运行中和排队中的请求数。共享运行时显示 `shared held: <held>/<budget> GiB`，固定池显示 `#token`/`token usage`，有相应固定池时还会显示 `#swa-token`/`#mamba-slot`。
两项预填吞吐量分别用新接纳的完整输入量（含缓存命中）和实际计算行数，除以上一条预填日志以来经过的时间，其中可能包含空闲时间。
继续处理同一提示词的后续分块时，没有新接纳的完整输入，因此即使仍在计算，输入接纳速率也可能为 0。

每执行 `--decode-log-interval` 次解码前向计算（默认 40 次），就会打印一条解码日志。

```text
Decode batch, phase tok/s: Wave prefill — (0 / 0.00s)    effective decode 389.2 (627 / 1.61s), #running-req: 6, shared held: 9.97/10.00 GiB, #queue-req: 0
```

解码日志开头显示自上一条解码日志以来的阶段速率，首条日志从启动时算起。`—` 表示速率为 null。
两个分母都不计空闲时间，所以即使中间停了一段时间，下一条日志中的速率也不会因此降低。显存读数与预填日志相同。

交互式终端（`br shell`）不会把流式响应的片段数当作 token 数，也不会拿服务整体计数推算当前轮次的用量。
在流结束、收到本轮用量前，状态栏中的输入、输出和速度均显示 `—`。
之后，输入和输出取自本轮用量，速度取自该响应在 `/v1/requests` 中最终确定的记录（`decode_tps`，与每轮结束时打印的摘要相同。记录无此值时显示 `—`）。
在首次收到输出前，状态栏显示 `prefill`。若 `safety` 为 `active`，则显示 `waiting for first delta`，因为暂存的输出可能在预填结束很久后才送达。
对于 MoE 模型，状态栏显示与 `/cache` 和 `br monitor` 相同的专家常驻率（`expert residency <percent> (<slots> slots)`）。
状态栏还显示共享运行时的显存占用量和预算，以及 PyTorch 的预留显存池（`torch`）。

## `GET /v1/telemetry` 硬件读数

收到查询时，API 进程通过 NVML 对服务使用的 GPU 采样，通过 `/proc` 对主机采样。每秒最多采样一次，距上次采样不足 1 秒时直接返回上次结果。
调度器无需等待采样完成。驱动或硬件无法提供的读数一律为 null，不会填 0。

| 字段 | 类型 / 单位 | 含义 |
|---|---|---|
| `sample_time_s` | 浮点数，秒 | 采样时的单调时钟读数，与 `/v1/stats` 使用同一时钟。 |
| `gpus[]` | 列表 | 服务使用的每块 GPU 对应一条记录，顺序与 `/v1/stats` 的 `gpus[]` 一致，就绪前为空。包含 `uuid` 和 `available`（NVML 无法打开设备时为 false，此时无其他字段）。`pci_bus_id` 是显卡的 PCI 地址，如 `00000000:62:00.0`，服务端 CUDA 设备重新编号后仍可据此在主机上识别显卡。`utilization_pct` 为上一个 NVML 采样周期内有内核运行的时间占比。`temperature_c` 为温度。`power_w` 和 `power_limit_w` 分别为实际功耗和生效的功耗上限，单位为 W。`pcie_generation` 和 `pcie_width` 表示当前链路代际和宽度。`pcie_rx_bytes_per_s`（传入 GPU）和 `pcie_tx_bytes_per_s`（传出 GPU）来自 NVML 约 20 毫秒的吞吐量采样。`server_process_bytes` 为 NVML 统计的本服务工作进程在该 GPU 上占用的显存，除 PyTorch 显存池外还包括 CUDA 上下文和库。由 API 进程读取，调度器无需等待 NVML。若 NVML 列出的进程中没有任何一个工作进程的 PID（例如服务在容器内运行），则为 null。`memory_used_bytes` 和 `memory_total_bytes` 统计整块卡上所有进程的显存用量及显存总量。`used` 按 NVML 的总量减可用量计算，因此包含驱动预留的显存（`nvidia-smi` 将其单列为 “Reserved”）。 |
| `host.logical_cpus`、`host.physical_cores` | 整数 | 主机的 CPU 线程数和物理核心数。 |
| `host.ram_total_bytes`、`host.ram_used_bytes` | 整数，字节 | 分别为 `MemTotal` 和 `MemTotal - MemAvailable`。 |
| `host.rate_window_s` | 浮点数或 null，秒 | 距上一次采样的时间，首次采样为 null。 |
| `host.cpu_utilization_pct` | 浮点数或 null，百分比 | `rate_window_s` 内所有 CPU 的繁忙时间占比，排除空闲和 I/O 等待时间。 |
| `host.disk_read_bytes_per_s`、`host.disk_write_bytes_per_s` | 浮点数或 null，字节/秒 | `rate_window_s` 内物理磁盘的读写速率。只计存在 `/sys/block/*/device` 的设备，不重复统计分区、loop 设备、RAID 和 device-mapper 卷。 |

项目已声明依赖 `nvidia-ml-py` 和 `textual`（供 `br monitor` 使用）。若 NVML 驱动无法工作，所有 GPU 都会显示 `available: false`。

## `br monitor`

`br monitor` 默认跟随当前托管的模型，未托管时使用本机 1919。要固定地址，请运行 `br monitor --base-url http://127.0.0.1:1919`。切换服务后，Monitor 和 `br ctl stats --watch` 会重新采样。断开连接时，界面会标出数据已过期。

DSH 占用当前终端时，请另开一个终端。若找不到 `br`，请按[安装指南](install.md#安装选项)设置当前终端的 PATH。
从源码安装后，可在项目目录运行 `uv run --no-sync br monitor`。

`br monitor [--base-url URL] [--interval SECONDS]` 打开只读的全屏监控界面，默认每秒轮询一次
`/v1/stats`、`/v1/cache/status`、`/v1/requests` 和 `/v1/telemetry`。按 `q` 退出监控，服务继续运行。按 `1` 至 `3` 可切换以下视图。

- **概览（Overview）** 的首行以 `/health` 提供的状态标签开头。
  状态为 `error` 时显示 `error: <message>`，为 `loading` 时显示 `loading (<phase>)`。
  状态为 `ok` 但处于相应的 `maintenance` 状态时，会显示 `rebuilding the cache`、`cache rebuild failed, restart required` 或 `stopping`。以上状态均不接受生成请求。
  正常服务期间，若 `safety` 为 `active` 且 `engine.held_tokens` 大于 0，显示 `held by Safety`。其余情况下，有活跃请求时显示 `busy`，否则显示 `idle`。
  紧接着显示引擎上次报告距今多久（`engine report N s old`）和 Safety 模式，窄终端也能看到。有活跃请求且报告已超过 3 秒未更新时，界面会高亮提示，避免把过期数据误读成零。
  随后是模型、上下文长度（如 `1M`、`256K`，长度非 1,024 的整数倍时显示精确 token 数）和服务 URL。
  下一行显示各类请求数、最近窗口内出现过的阶段（`Wave`、`decode` 或 `none`，不显示实时阶段）和各并发目标。
  指标卡显示最近窗口内的 `wave_prefill_tps` 和 `effective_decode_tps`、每秒引擎输出和已放行输出的 token 数（图表绘制引擎输出速率，副标题显示暂存的 token 数），以及上次刷新以来的草稿接受率（下方为累计接受率）。
  再往下，每块 GPU 占一行（负载、显存、温度、功耗、PCIe），主机占一行（CPU、内存、磁盘），各项均带近期历史曲线。
  下方并列显示前缀缓存命中率和 MoE 专家常驻率，随后用条形图显示共享运行时各组件、主机前缀缓存层及系统内存的用量，最后列出最近的请求。
- **请求（Requests）** 会载入监控启动时 `/v1/requests` 仍保留的记录（最多 512 条），再持续加入后续记录。按完成时间从早到晚排序，最多保留最近 4,096 条。
  新记录追加到末尾，滚动位置和行光标保持不变。最旧的记录被移除时，光标仍指向原请求，视图仍停留在原来的行。
  对于 `engine_pending` 为 true 的记录，每次轮询都会从最早的这类记录起重新读取，直到该字段变为 false 或记录移出服务端保留的 512 条。收到报告后，界面会补全该行。
  概览中的表格只显示最近 30 条，最新的排在最前。服务重启（`instance_id` 改变）后，两个表格和指标卡中的图表都会从新服务开始重新统计。
- **硬件（Hardware）** 先显示与概览相同的 GPU 和主机指标卡，然后每块 GPU 占一行，列出 `/v1/telemetry` 的全部读数（含 PCI 总线）、服务进程的显存用量，以及对应 rank 的 PyTorch 显存用量和采样时间（`torch as of`）。

请求时间显示的是完成时间（收到请求的时间 `ts` 加上 `duration_ms`），使用运行监控程序的机器所在的本地时区。
如果某次轮询中 `/v1/telemetry` 未响应（例如超时），该次刷新时硬件指标卡会显示不可用。终端太小、无法显示全部内容时，可滚动查看概览。

## 请求及其结果

`requests.active` 统计已提交到引擎、正在等待最终回复的请求。
`running` 统计可运行或正在执行的请求，`queued` 包含正在分词、等待或暂停的请求。
每份统计快照都满足 `active = running + queued`。状态以工作进程的最新报告为准。

服务端在每个 HTTP 响应结束时记录一次结果，校验失败也计入统计。

- `successful` 表示响应正常结束，未发生错误。
- `rejected` 表示 HTTP 4xx，或请求尚未提交到引擎就返回 503（例如模型仍在加载）。
- `failed` 表示发生生成错误、流式传输错误、服务端错误或工作进程故障。被 Safety 中止的轮次一律计为 `failed`，无论是流式（先返回 HTTP 200，再发出错误事件）还是非流式（HTTP 400），其 `error` 均以 `safety_halted` 开头。
- `cancelled` 表示客户端断开连接或请求被中止。
- `completed` 是以上四类结果的总数，包含未成功的请求。

统计覆盖 `/v1/chat/completions`、`/v1/completions`、`/v1/messages`、`/v1/responses`、`/generate` 以及[打分和插件接口](#打分和插件)。
前四个接口支持流式和非流式响应，`/generate` 始终使用流式响应，打分和插件只返回非流式 JSON。
非流式 Completions、打分和插件请求都可以包含多条提示词。它们的 token 数合并到一条 HTTP 记录里，只计一次结果，而 `active`、`queued`、`running` 按引擎请求数统计。流式 Completions 只接收一条提示词。

`GET /v1/requests?since=0&limit=100` 返回 `instance_id`（与 `/v1/stats` 相同）、`entries` 和 `next_cursor`。
用返回的游标继续轮询即可读取后续记录。内存中只保留最近 512 条，游标和各类结果的累计计数器会继续增长。
`br ctl --json requests` 原样输出这份文档，只对键排序并添加缩进。每条记录都包含下表全部字段，只有 `engine` 是嵌套对象。

| 字段 | 含义 |
|---|---|
| `ts` | 请求到达时的 UTC 时间，格式为 `YYYY-MM-DDTHH:MM:SSZ`。 |
| `method`、`path` | HTTP 方法和接口路径。 |
| `status` | HTTP 状态码，未发送响应头时为 null。 |
| `model` | 服务提供的模型名称。 |
| `stream` | 响应是否为事件流。 |
| `outcome`、`error` | 结果分类见上文。`error` 记录生成错误，或 4xx/5xx 错误响应体中的消息（最多 200 个字符，校验失败时为校验详情）。无错误时为 null。 |
| `duration_ms`、`ttft_ms` | 单位为毫秒，取整数，详见[延迟](#延迟)。没有输出时 `ttft_ms` 为 null。 |
| `decode_ms`、`decode_tps`、`prefill_tokens`、`prefill_ms`、`prefill_tps`、`prefill_compute_tps` | 各阶段的耗时、处理量和速率，详见[单个请求的处理速度](#单个请求的处理速度)。 |
| `id` | 响应体的 `id`，分别为 `chatcmpl-…`（Chat）、`cmpl-…`（Completions）、`msg_…`（Messages）、`resp_…`（Responses）。`/generate`、打分、插件和分配 ID 前就被拒绝的请求为 null。ID 在同一个 `instance_id` 内唯一。 |
| `engine_pending` | 只有仍可能收到 `engine` 报告时才为 true，即本次请求至少有一个生成任务已到达引擎，但最终回复尚未到达，例如已取消但尚未收到取消确认。所有最终回复都已到达时为 false（`engine` 已填入，分词器出错或后端退出时可能为 null）。从未到达引擎的请求（被拒绝，或交给引擎前已取消）也为 false。`engine_pending` 为 false 后，记录不再变化。 |
| `client_id` | 客户端为请求指定的 ID，取自 Chat Completions 请求顶层的可选字符串 `bigrabbit_client_id`，其余情况为 null。`br launch dsh` 会在智能体的每一步发送一个 ID，详见 [DSH 中的指标](cli.md#dsh)。 |
| `prompt_tokens` | 已接纳的完整输入，含缓存命中。 |
| `cached_prompt_tokens` | 复用前缀缓存的输入量，与 MoE 专家常驻率无关。 |
| `completion_tokens` | 已放行的输出，即已到达 HTTP 前端的 token 数。 |
| `engine` | 到达调度器的每个请求最终都会收到引擎报告，结果可能是生成完成（满足停止条件或达到长度上限）、Safety 中止、调度失败或确认取消。取消确认通常晚于记录首次出现，收到后会补填该条记录的 `engine`。因此，已取消请求的 `engine` 只在报告到达前为 null（通常不到 1 秒）。到达调度器前就被拒绝的请求也为 null。报告汇总本次响应的各个生成任务。`output_tokens` 是引擎在 Safety 放行前保留的 token 数，即使本轮被中止、放行量为 0，也可能有值。`computed_tokens` 统计预填批次实际计算的提示词行数，不含前缀缓存命中行，但含暂停后的重算。记录中的 `prefill_tokens` 只统计初始提示词阶段的行数。`first_token_ms` 是从服务端收到请求到引擎保留首个 token 的时间，未保留任何 token 时为 null。`draft_tokens` 和 `accepted_draft_tokens` 分别统计推测解码中提出和接受的草稿 token 数。`graph_steps` 和 `eager_steps` 分别统计目标模型前向计算重放 CUDA 图和未用图的纯解码步数，搭预填便车的解码请求不计入这两项。`paused`、`restored`、`recompute` 分别统计请求因显存压力而暂停、拷回和通过预填重算的次数。`controller` 和 `target` 是请求结束时的并发策略及目标值。多个生成任务取最后结束的那个。默认策略为 AIMD，指定 `--concurrency-control off` 时两项均为 null。若未发生暂停、重算或分块中止，`computed_tokens` 等于 `prompt_tokens - cached_prompt_tokens`。 |

单条请求的记录中没有上下文上限。该值由 `/v1/stats` 的 `model.ctx` 和 `/v1/models` 的 `context_length` 给出，限制每个请求的提示词与生成内容的 token 总数。
`prompt_tokens` 只表示本次请求的提示词长度。`br ctl stats` 的 `ctx=` 和 `br monitor` 的页头都会显示上下文上限。

以下计时都从服务端收到请求时开始。`engine.first_token_ms` 计到引擎保留首个 token，
`ttft_ms` 计到 HTTP 前端收到首个 token（Safety 可能将其暂存到本轮放行），`duration_ms` 计到整个请求结束。
客户端还需等到首个增量片段送达，才会记录自己的首片段延迟。

每个纳入统计的响应结束时，服务端都会打印一行日志，内容与 `br ctl requests` 输出的单条记录相同。

```text
request chatcmpl-12 successful status 200  input 76492  cached 76224 (99.65%)  computed 268  output engine 2089 released 2089  |  prefill 173 ms 1551 computed tok/s  decode 17562 ms 119 tok/s  |  first engine 950 ms  first frontend 18433 ms  total 18457 ms  |  aimd target 5  |  paused 0 restored 0 recompute 0  graph 2050 eager 0  drafts accepted 70/100
```

`—` 表示该记录没有相应的值（null）。只有启用并发策略时才显示控制器信息，只有提出过草稿时才显示草稿统计。

HTTP 状态码和请求结果分别记录。流式响应可能先发出 HTTP 200，随后失败或被取消。未发送响应头时，状态码为 null。
已取消的记录保留 HTTP 响应结束前观察到的 token 处理量，此后只补填 `engine` 报告。
后续上报的工作量仍会增加全局计数器，因此将最近的请求记录相加，结果未必等于服务启动以来的累计值。

## 打分和插件

[`POST /v1/score`](logit-readouts.md#给下一个-token-打分) 和已注册的[插件接口](logit-readouts.md#写一个插件)（默认为 `POST /v1/readouts/{name}`）只处理提示词，不生成 token。

- 在 `/v1/requests` 中按 `path` 查找记录，用 `duration_ms` 查看总耗时。请求成功时，`prompt_tokens` 表示输入 token 总数，`cached_prompt_tokens` 表示[复用的前缀](logit-readouts.md#复用前缀缓存) token 数，`prefill_tokens` 表示实际计算的行数。`completion_tokens` 为 0。
- 首 token 延迟（`ttft_ms`）、`engine.first_token_ms` 以及单条请求的预填和解码耗时、速率均为 null。这些请求计入 `latency.e2e_ms`，不计入 `latency.ttft_ms`。

[比较分数](logit-readouts.md#复现打分结果)时，请在启动服务或调整缓存大小后，查看 `GET /v1/cache/status` 返回的 `prefix_cache.runtime.readout_tile_tokens`。它是打分和插件请求每次预填的 token 上限，可能小于普通生成的 `prefill_tile_tokens`。未命中的部分超过上限时会分块处理。

```bash
curl -sS http://127.0.0.1:1919/v1/cache/status |
  python3 -c '
import json, sys
runtime = json.load(sys.stdin)["prefix_cache"]["runtime"]
for key in ("readout_tile_tokens", "prefill_tile_tokens"):
    print(key, runtime[key])'
```

## 单个请求的处理速度

请求记录用单调时间戳分别测量引擎各阶段的耗时。计算速率时，各阶段使用自身耗时作分母，排除 HTTP 响应中其他阶段的时间。

| 字段 | 含义 |
|---|---|
| `decode_ms` | 从生成首个输出 token 到生成最后一个输出 token 的时间，不含首个 token 之前的等待。 |
| `decode_tps` | 全部 `completion_tokens`（含首个输出 token）除以 `decode_ms / 1000`。 |
| `prefill_tokens` | 初始提示词实际计算的行数，不含缓存命中行。 |
| `prefill_ms` | 从首次接纳提示词到生成首个 token 的时间。不含此前的排队和分词时间，包含分块间的等待和数据传输时间。 |
| `prefill_tps` | 完整的 `prompt_tokens`（含缓存复用）除以 `prefill_ms / 1000`。 |
| `prefill_compute_tps` | 实际计算的 `prefill_tokens`（不含缓存复用）除以同一个 `prefill_ms / 1000`。 |

预填字段只描述初始提示词阶段。此阶段的重复计算计入计算量。生成开始后的重算计入服务整体的 `prefill_tokens_total`，不计入初始提示词的处理速度。

MTP 一次生成的多个 token 共用同一个观测时间。若只输出一个 token 或同一批 token，就没有可测的解码时长，速度为 null。
同理，初始提示词尚未处理完时也没有完整的预填速率，无法获取计算量时该计数为 null。被拒绝的请求不填速率。
这些时长衡量引擎各阶段实际经过的时间，包含阶段内 GPU 内核执行以外的耗时。

非流式请求若提交了多条提示词，HTTP 记录会按阶段分别累加每条提示词的耗时和 token 数。每条提示词的预填时间都从解码时间中排除。
计算某项速率所需的任一阶段尚未完成或没有可测时长时，该速率为 null。耗时保留毫秒的小数部分，速率保留一位小数。

## 响应用量中的缓存命中数

默认启用 `--enable-cache-report`。下表中的生成接口返回用量时，会明确给出前缀缓存命中的 token 数，即使命中数为 0 也会显示。

| 接口 | 开启（默认） | 关闭（`--no-enable-cache-report`） |
|---|---|---|
| `/v1/chat/completions`、`/v1/completions` | `usage.prompt_tokens` 为完整输入量，含缓存命中。`usage.prompt_tokens_details.cached_tokens` 为命中数 | 不返回 `prompt_tokens_details` |
| `/v1/responses` | `usage.input_tokens` 为完整输入量。`usage.input_tokens_details.cached_tokens` 为命中数 | `input_tokens_details.cached_tokens` 为 0 |
| `/v1/messages` | `usage.input_tokens` 为未命中的输入量。`usage.cache_read_input_tokens` 为命中数 | `input_tokens` 为完整输入量，不返回 `cache_read_input_tokens` |

[打分和插件](#打分和插件)请求成功时，用量中只有 `usage.prompt_tokens` 和 `usage.total_tokens`，两者都等于所有提示词的输入 token 总数，不受缓存报告开关影响。

流式响应只在结束时发送一次用量。
Chat 和 Completions 仅在请求设置了 `stream_options.include_usage: true` 时才发送，放在 `choices` 为空的最后一个分块中。
Responses 在 `response.completed`（或 `response.incomplete`）中发送。
Messages 在 `message_stop` 前的 `message_delta` 事件中发送（`message_start` 中各项计数均为 0）。

流开始后若发生错误，响应不再报告用量。Chat 和 Completions 以错误分块和 `[DONE]` 结束，Responses 的 `response.failed` 中 `usage` 为 null，Messages 以 `error` 事件结束。

该开关只影响响应中报告的内容，不影响前缀复用。`/v1/requests` 始终记录 `cached_prompt_tokens`。

## 延迟

`latency.ttft_ms` 和 `latency.e2e_ms` 分别统计最近 512 条已结束的 HTTP 请求记录，都包含 `count`、`mean`、`p50`、`p95` 和 `p99`，延迟单位为毫秒。
百分位数采用最近秩法（nearest rank），均值四舍五入到一位小数。

- `ttft_ms` 是从服务端收到请求到 HTTP 前端观察到首个生成 token 的时间，包括排队和分词时间。流式和非流式请求都参与统计。
  推理 token 和特殊 token 也计入，因此客户端可能稍后才看到文本。未产生任何 token 的请求不参与统计。
- `e2e_ms` 是整个 HTTP 响应的端到端耗时，失败、被拒绝和被取消的请求也参与统计。

没有样本时，计数和各项统计值均为 0。这里按最近的请求统计，不受 5 秒窗口限制。
已有的 `requests.p95_ms` 与端到端耗时的 p95 相同，`requests.ttft_mean_ms` 是首 token 平均延迟四舍五入到整数后的值。

缓存、每块 GPU 的显存和推测解码统计仍可通过 `/v1/stats` 和 `/v1/cache/status` 查看。
`BIGRABBIT_API_LOG_DIR` 保存收到的请求体，不会持久化这些已结束的请求记录。

自动分配专家槽位时，预填临时区与专家共用一组固定槽位。启动时，服务会用一个完整的预填分块测量分配器实际占用的整段显存。
匹配前缀后，服务会为未命中的输入、同批解码、KV 和请求状态一起申请空间。
使用 `kv-hybrid` 时，固定区不够就先用统一池的空闲块，再优先释放超过读者额度且已有主机副本的历史页，
然后收回借给专家缓存的额外槽位。空间仍不够时，可淘汰冷前缀、释放额度内已有备份的页，也可缩小预填分块重试。
即使还有请求排队，已完成的批次也会归还不再使用的块。各专家池都保留执行所需的最低容量。

`GET /v1/cache/status` 的 `prefix_cache.runtime` 分开报告这两部分。

- `oom_requeued` 累计统计预填显存不足后重新排队的解码请求数。一次故障可能计入多条请求，后续重建失败或取消也保留计数。
- `prefill_reserved_slots` 表示固定临时区可用的槽位数。`prefill_claimed_slots`、`prefill_claimed_per_pool`
  和 `prefill_claimed_bytes` 分别记录当前占用的总槽位数、各池槽位数和字节数。`prefill_claims` 和 `prefill_returns` 统计借用和归还次数。
- `prefill_borrowed_bytes` 和 `prefill_borrowed_peak_bytes` 只统计**额外借用**的当前字节数和峰值。
  这部分计入 `components.prefill_activations`，可能改变 `map_count` 和 `unmap_count`。归还后即使仍有映射，其他组件也可以复用这些空闲块。

## `GET /metrics`（Prometheus）

`/v1/stats` 和 `/v1/requests` 已以 JSON 暴露的同一批数据的 Prometheus 文本 exposition 格式（0.0.4）——
没有新增采集，该端点只是导出。计数器自服务启动起累计，重启即清零；每个样本都带 `model_name` 标签（所服务的模型）。
指标名使用 `bigrabbit_` 前缀，计数器以 `_total` 结尾。

访问跟随 API key 配置：未配置 key 时端点开放；配置了 key 时，它与其他受保护路由要求同一个 key
（`Authorization: Bearer <key>` 或 `x-api-key`），否则返回 `401`。指标属于运维数据，一旦配置了 key 就不允许匿名读取。

```bash
curl http://127.0.0.1:1919/metrics                  # 未配置 key 的服务
curl -H "Authorization: Bearer $KEY" http://127.0.0.1:1919/metrics   # 配置了 key 的服务
```

抓取不是生成请求：`/metrics` 从不进入请求环，也从不影响它导出的请求计数。

| 指标族 | 类型 | 含义 |
|---|---|---|
| `bigrabbit_requests_completed_total` | counter | 启动以来记录的生成请求数。 |
| `bigrabbit_requests_total{outcome}` | counter | 同一批请求按结果分类：`successful`、`rejected`、`failed`、`cancelled`。 |
| `bigrabbit_prompt_tokens_total` | counter | 各请求看到的 prompt token 数。 |
| `bigrabbit_generation_tokens_total` | counter | 各请求生成的 token 数。 |
| `bigrabbit_prefix_cache_queries_total` | counter | 在前缀缓存中查找的 prompt token 数。 |
| `bigrabbit_prefix_cache_hits_total` | counter | 前缀缓存已持有的 prompt token 数。 |
| `bigrabbit_prefix_cache_hit_ratio` | gauge | hits / queries；出现第一个 prompt token 之前不存在。 |
| `bigrabbit_requests_running` | gauge | 当前正在生成或读取的请求数。 |
| `bigrabbit_requests_waiting` | gauge | 已准入、等待轮到的请求数。 |
| `bigrabbit_kv_cache_usage_perc` | gauge | 固定 KV 池占用率（1 = 满）；共享运行时下不存在——该场景请看 `bigrabbit_shared_pool_usage_perc`。 |
| `bigrabbit_shared_pool_usage_perc` | gauge | 共享 GPU 运行时占用率（used / budget）。 |
| `bigrabbit_host_kv_used_bytes` / `bigrabbit_host_kv_budget_bytes` | gauge | 主机（CPU 内存）KV 层已用 / 预算。 |
| `bigrabbit_host_kv_evicted_bytes_total` | counter | 淘汰累计回收的主机 KV 字节数。 |
| `bigrabbit_engine_pause_events_total` | counter | 引擎为缓解内存压力（OOM 缓解信号）而暂停的请求数。 |
| `bigrabbit_engine_restore_events_total` | counter | 从主机层恢复的已暂停请求数。 |
| `bigrabbit_engine_recompute_events_total` | counter | KV 被淘汰后重新计算的请求数。 |
| `bigrabbit_uptime_seconds` | gauge | 服务就绪以来的秒数。 |
| `bigrabbit_request_duration_milliseconds` | summary | 请求环最近请求窗口内的端到端耗时：0.5 / 0.95 / 0.99 分位数加观测计数（与 `latency.e2e_ms` 同一窗口，非全时段）。 |
| `bigrabbit_time_to_first_token_milliseconds` | summary | 同一窗口的首 token 延迟；观察到首个 token 之前不存在。 |

服务端没有的读数（共享运行时没有 KV 页总数、没有主机层、延迟窗口为空）对应指标族不导出样本，
而不是编造一个零，因此看板应把「族缺失」理解为「未知」而非「零」。Prometheus 抓取配置示例：

```yaml
scrape_configs:
  - job_name: bigrabbit
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:1919"]
    # authorization:
    #   credentials: <api-key>   # 服务配置了 key 时
```
