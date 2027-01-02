# Runtime statistics

**English** | [简体中文](zh-CN/monitoring.md)

```bash
br ctl stats --interval 1
br ctl stats --watch --interval 2
br ctl --json stats --interval 5
br ctl requests --since 0 --limit 100
curl http://127.0.0.1:1919/v1/stats
```

Counters belong to one server process and reset on restart. Health, statistics,
cache queries and `/v1/messages/count_tokens` are excluded from [request counts](#requests-and-outcomes).

On a fatal worker error, `GET /health` reports `status: "error"` with the cause
as soon as the worker reports it. Pending generation requests receive HTTP 503.
An open stream keeps its HTTP status and ends with the protocol's error event.
For `/v1/responses`, that event is `response.failed` with
`response.error.code` set to `server_error`.

## `GET /v1/stats` fields

Bytes are plain bytes, `*_ms` milliseconds, `*_tps` tokens per second. Counters are
cumulative since the server started unless a row says otherwise. "Ready" means the model
has finished loading (`/health` reports `ok`); before that, list fields are `[]`, pool
fields are `null` and counters are 0.

| Field | Type / unit | Meaning | When present |
|---|---|---|---|
| `instance_id` | string | Random id of this server process; changes on restart. | Always |
| `sample_time_s` | float, seconds | Monotonic server clock read together with the counters. Subtract two samples of the same `instance_id` for an elapsed interval. | Always |
| `uptime_s` | int, seconds | Time since the server became ready. | Always; 0 while loading |
| `model.id` | string | Served model name. | Always |
| `model.ctx` | int, tokens | Configured maximum tokens per request (prompt + generation), also reported by `/v1/models` `context_length` and `max_model_len`. | Always |
| `model.attn` | `mha`, `hybrid_linear` or `hybrid_swa` | Attention layout of the model. | Always |
| `model.moe` | bool | Whether the model is a mixture of experts. | Always |
| `model.sampling` | object | Recommended `temperature`, `top_k`, `top_p` from the checkpoint's `generation_config.json`; `{"temperature": 0.0}` when it recommends greedy decoding. | Always; `{}` when the checkpoint ships none |
| `safety` | `off`, `monitor`, `active` or null | Safety's delivery: `off` (`--safety-config off`), `monitor` (output streams as it is scored), `active` (a turn is held until its verdict, see [Safety](safety.md)). | Ready; null before |
| `kv` | object or null | Fixed paged KV pool (in this release every engine places its caches on the shared runtime, so `kv`, `mamba` and `swa` are null and `shared_pool` reports the memory): `used_pages`, `total_pages`, `page_size` (tokens per page; tokens = pages x page_size). | After the first generation reply |
| `mamba` | object or null | Linear-attention state pool of `hybrid_linear` models: `used_slots`, `total_slots`, one slot per request. | `hybrid_linear` only, after the first reply |
| `swa` | object or null | Sliding-window pool of `hybrid_swa` models: `used_pages`, `total_pages`, `page_size`, same shape as `kv`. | `hybrid_swa` only, after the first reply |
| `vram_bytes` | int, bytes | PyTorch's reserved pool on TP rank 0 as of the latest reply (`torch.cuda.memory_reserved`). It excludes the CUDA context, libraries and a shared runtime's mapped blocks; see `/v1/telemetry` `gpus[].server_process_bytes` for what the server's processes hold. | After the first reply; 0 before |
| `shared_pool` | object or null | Physical bytes of the shared GPU runtime: `budget_bytes`, `held_bytes`, `used_bytes`, `waste_bytes`, `idle_bytes`, `free_bytes` (as defined under [Shared GPU memory accounting](#shared-gpu-memory-accounting)); `components` maps each component to its held bytes, with runtime regions grouped by the name before their first dot (`kv`, `gdn_conv`, `gdn_state`, `draft_kv`, `qsa_index`, `experts`, ...); the components' held bytes sum to `held_bytes`. `host_used_bytes`, `host_budget_bytes`: the host (CPU RAM) prefix tier, 0 without one; `host_evicted_bytes`: the cumulative host bytes host-tier eviction has reclaimed -- sampled once an eviction cycle has released the evicted nodes, so it counts the host copies whose last references go with that release (including deferred ones), 0 until eviction happens. Refreshed with the prefix-cache status about once a second while the scheduler works (also while Safety holds a turn) and at idle. Under tensor parallelism it is TP rank 0's pool, not a sum over ranks: every rank sizes its runtime to the same budget (the minimum across ranks), and each rank's own totals are in `ranks[].runtime_bytes` and `ranks[].cache_bytes`. | Shared runtime only; null for fixed pools (see `kv`, `mamba`, `swa`) and before the first cache status |
| `gpus[]` | list | One `{index, name, uuid, total_bytes}` per TP rank. | Ready |
| `ranks[]` | list | One entry per TP rank, refreshed when the engine goes idle, opens a wave, rebuilds or becomes ready (not while it decodes): `rank`, `sample_time_s` (when the rank took it, on the clock of the top-level `sample_time_s`; their difference is its age), `allocated_bytes` and `reserved_bytes` (PyTorch's allocated tensors and reserved pool; a shared runtime's blocks are mapped outside both), `weights_bytes`, `expert_cache_bytes`, `expert_shared_bytes`, `cache_bytes` (per cache component), `runtime_bytes`, `cuda_graph_bytes`, `workspace_bytes`, `precision` (what `attention`, `dense_mlp`, `shared_experts` and `lm_head` run as; `gguf` = in the types the GGUF file stores per tensor, Q8_0, Q4_K, ...), `fp8_decode_gemv`. | Ready |
| `cuda_graph` | object | `enabled`; replays per graph phase (`target_decode`, `draft`, `verify`, `commit`); `speculative_eager` counts of speculative forwards that ran without a graph; `replay_shapes[]` (`phase`, `batch_size`, `query_tokens`, `physical_query_tokens`, `replays`); `capture_seconds`; `extra_reserved_bytes` held by the captured graphs. | Always |
| `gdn_replayssm` | object | Experimental ReplaySSM drafter state: `active` plus token and flush counters. | Always; `active` is true only when `--speculative-num-steps` is given explicitly, otherwise false with counters at 0 |
| `execution.requested` | object | What the command line asked for: `batching_policy`, `speculative_method`, `speculative_num_steps`, `speculative_draft_model_path`, `mtp_experts`, `speculative_phase`, `dense_quant`, `embedding_placement`, `kv_dtype`, `kv_placement`. | Always |
| `execution.effective` | object or null | What the worker resolved: `moe_backend` (null for dense models), `moe_hybrid_fetch_fraction` (the split of many misses), `moe_hybrid_fetch_costs_us` (the benched fixed and per-expert µs of a fetch, `c_pcie`/`t_pcie`, and of a CPU miss, `c_cpu`/`t_cpu`; at TP > 1 the mean over the ranks, which all use it), `batching_policy`, `dense_quant` (`gguf` for a GGUF model: the projections run in the types the file stores per tensor, Q8_0, Q4_K, ...), `embedding_placement`, `kv_dtype`, `kv_placement`, `drafter`, `mtp_experts` (null unless MTP drafts), `speculative_num_steps`, `speculative_phase` (null without speculation), `thinking_budget_ratio` (null without a reasoning parser or segmented replies), `cuda_graph.batch_sizes`, `cuda_graph.speculative`. | Ready; null before |
| `cuda_graph.hybrid_replay[]` | list | One entry per eligible single-request target graph. `phase` and `rows` identify it. `comparisons` counts completed trials. `selected` gives the last winner (`mixed` or `fetch_all`) or `measuring` before the first decision. | Ready |
| `execution.effective.speculative_max_requests` | int or null | Stop drafting above this many simultaneous decode requests. Null means no separate limit or drafting is off. Check `speculative.enabled` to distinguish them. | Ready |
| `execution.effective.cuda_graph.speculative_max_bs` | int | Largest batch covered by speculative CUDA graphs. Zero means no speculative graphs. Larger batches can still draft and verify without graphs. | Ready |
| `execution.effective.moe_hybrid_fetch_costs_us` | object | `by_pool` lists PCIe fixed, PCIe per expert, CPU fixed and CPU per expert costs during overlap. `standalone_by_pool` lists the two standalone unit costs. `t_cpu_by_rows_by_pool` covers 1–8 rows per expert. When layouts share a pool, the pool shows its first layout and `by_layout` gives the prices and layer IDs for each. | Priced hybrid |
| `execution.fallback_reasons[]` | list | One `{feature, reason, detail}` per automatic choice that fell back from the requested setting. | Always; `[]` when nothing fell back |
| `execution.resources.dense_stream` | object | With `--stream-layers`, reports the streamed layer count (`layers`), pinned bytes (`host_bytes`, staging buffers only for the disk backend) and GPU slot bytes (`device_bytes`). | Ready |
| `execution.resources.dense_split` | object | With part of the feed-forwards in host memory (`--dense-split`): groups of 256 channels per feed-forward (`groups`), of them copied to the GPU in each step (`copy`) and computed by the CPU (`cpu`), the tokens per step from which all are copied (`copy_rows`), what the start was short of (`short_bytes`, 0 for a split set by hand), the context in use (`context_tokens`) and the model's own limit (`model_context_tokens`), pinned bytes (`host_bytes`), GPU slot bytes (`device_bytes`) and the measured `speeds` in GB/s. | Ready |
| `execution.resources` | object or null | Buffers held now: `host_tables` (`rank`, `requested_backend`, `effective_backend`, `fallback_reason`, `resident_value_bytes`, `tables[]`), `speculative_graph_reserved_bytes`, `cuda_graph_device_bytes`, `cpu_executor_pinned_io_bytes`, `expert_kernels` (null unless the expert kernel reports). | Ready |
| `speculative.enabled` | bool | Whether speculative decoding is on (`execution.effective.speculative_num_steps > 0`). | Always |
| `speculative.max_draft_steps` | int | Draft tokens proposed per step. | Always; 0 when off |
| `speculative.drafter`, `.phase` | string | Resolved drafter and `inwave`/`outwave`/`all` phase. | Ready |
| `speculative.draft_tokens`, `.accepted_draft_tokens`, `.emitted_tokens` | int, tokens | Proposed drafts, drafts accepted, output tokens emitted by speculative steps. | Always |
| `speculative.verify_steps`, `.verify_positions`, `.verify_physical_positions` | int | Verification forwards, verified positions, and the padded positions they ran as. | Always |
| `speculative.verify_rounds`, `.verify_requests` | object | `inwave`/`outwave` counts of verification rounds and of requests they covered. | Always |
| `speculative.fallback_requests` | object | Decode requests that ran autoregressively instead of speculating, by reason. | Always |
| `speculative.clipped_requests` | object | Counts of shorter drafts by cause. `tail` means the output cap, `capacity` a resource limit and `thinking_budget` the point where the model may need to switch to its answer. | Ready |
| `speculative.state_slot_stops` | int | Speculative steps stopped for lack of a linear-attention state slot. | Ready |
| `speculative.windows` | object | Decode windows by batch size, each with `ar` and `draft` subtotals: timing (`gpu_ms`, `wall_ms`, `completion_ms`), rows and tokens, and MoE expert rows `expert_active`, `expert_misses`, `expert_fetched` (copied over PCIe before the GEMM) and `expert_admitted` (computed on the CPU, then copied in for the next step). `expert_supplied` equals `expert_misses`; hybrid diagnostic counters `expert_replaced_recent` and `expert_missed_again` are defined below. | Always |
| `speculative.draft_length_histogram[]` | list of int | Index `n` counts the rounds of single requests that proposed `n` drafts, accepted or not; length `max_draft_steps + 1`. | Always |
| `scheduling` | object or null | Includes `policy.requested`/`policy.effective`, `waves` completed, `rides` (decode groups that joined a wave), `last_wave` shape, and the counters below. | `wave` batching, a concurrency strategy or prefill ahead (the defaults); null otherwise |
| `scheduling.prefetch_attempts`, `.prefetch_successes`, `.prefetch_skipped_capacity` | int | One attempt per transition between expert groups, regardless of tile count. Counts successful prefetches and transitions where the two groups could not fit together. | Wave batching |
| `scheduling.last_wave.prefetch` | bool | True once at least one next group has been prefetched in this wave. | After the first wave opens |
| `scheduling.concurrency.aimd` | object | AIMD: `target`, `origin` (the settled limit, which a try that wins replaces; differs from `target` only during a try; in `history`, what ran before the try), `phase` (`probe`, `climb` or `fixed`), `rounds`, `halvings`, `paused`, `history` (the last 32 tries `{phase, origin, tried, before, tokens_per_s, after, won}` and events `{event, target, next}`). See [concurrency control](cli.md). | `--concurrency-control aimd` |
| `scheduling.concurrency.learn` | object | The learner: `phase` (`start`, `follow`), `rounds`, `target`, `paused`, `reason`, `beyond_tolerance`, `deviations`, `last_round`, `prices` (`miss_ms`, `read_ms`), `alpha`, `beta`, `samples`, `base`, `ms_per_token`. | `--concurrency-control learn` |
| `scheduling.concurrency.prefill_ahead` | object | `asks`, `prefetched` (prompts parked on the host), `prefetch_restored`, `prefetch_lost`, `parked` (parked now), `last_park_s`. | `--prefill-ahead on` |
| `scheduling.concurrency.switched` | list | `{from, to, reason}` for each strategy AIMD replaced. | After a replacement |
| `engine` | object or null | The scheduler's cumulative engine counters, sent about once a second while it works and once when it goes idle; see [Engine output and phase rates](#engine-output-and-phase-rates). The same report refreshes `speculative`, `cuda_graph`, `gdn_replayssm`, `shared_pool` and `vram_bytes`, which otherwise move only with generation replies, so they keep moving while Safety holds a turn. `sample_time_s` (same monotonic clock as the top-level `sample_time_s`), `sample_age_s` (top-level `sample_time_s` minus it), `output_tokens_total`, `held_tokens` (not cumulative: output the delivery gate holds back right now from requests still running, retained but not yet released; 0 without an active Safety policy), `wave_prefill_rows_total`, `wave_seconds_total`, `decode_tokens_total`, `rider_tokens_total`, `decode_seconds_total`. `safety` is null without a Safety plan, else what the monitor's commits cost the scheduler: `commits_total`, `commit_ms_total` and its phases `drain_ms_total` (delivering and routing the observed rows), `rows_ms_total`, `attention_ms_total` (page masses), `score_ms_total` (probes) and `policy_ms_total` (policies and reports). Divide a counter's growth by the growth of `commits_total` for the time per round. | Null (missing, not zero) until the first engine report reaches the server, which can be as late as the first generation request |
| `throughput.window_s` | float, seconds | Length of the trailing window the rates below are averaged over (5). | Always |
| `throughput.wave_prefill_tps` | float or null, tokens/s | `engine_counts.wave_prefill_rows / engine_counts.wave_seconds`. | Always; null when no wave completed in the window |
| `throughput.effective_decode_tps` | float or null, tokens/s | `(engine_counts.decode_tokens + engine_counts.rider_tokens) / engine_counts.decode_seconds`. | Always; null when no standalone decode step completed in the window |
| `throughput.engine_output_tps` | float or null, tokens/s | `engine_counts.output_tokens / window_s`. | Always; null before the first engine report |
| `throughput.engine_counts` | object | Growth of the engine counters reported in the window, without the `_total` suffix: `output_tokens`, `wave_prefill_rows`, `wave_seconds`, `decode_tokens`, `rider_tokens`, `decode_seconds`. A report counts in the window by its engine `sample_time_s`. | Always; zeros when idle |
| `throughput.prefill_tps` | float, tokens/s | Full input admitted in the window, including cached input, divided by `window_s`. | Always; 0 when idle |
| `throughput.prefill_compute_tps` | float, tokens/s | Input rows whose computation finished in the window, excluding cached rows; a diagnostic. | Always; 0 when idle |
| `throughput.decode_tps` | float, tokens/s | Output tokens generated in the window divided by `window_s`. | Always; 0 when idle |
| `latency.ttft_ms`, `latency.e2e_ms` | object, ms | `count`, `mean`, `p50`, `p95`, `p99` over the latest 512 terminal HTTP records; see [Latency](#latency). | Always; zeros when empty |
| `requests.active` | int | Submitted engine requests awaiting a terminal reply (`running + queued`). | Always |
| `requests.running` | int | Runnable or executing engine requests. | Always |
| `requests.queued` | int | Requests tokenizing, waiting or paused. | Always |
| `requests.completed` | int | Completed HTTP requests for generation, scoring and plugins, all outcomes. | Always |
| `requests.successful`, `.rejected`, `.failed`, `.cancelled` | int | HTTP outcomes; see [Requests and outcomes](#requests-and-outcomes). | Always |
| `requests.p95_ms` | int, ms | Same value as `latency.e2e_ms.p95`. | Always |
| `requests.ttft_mean_ms` | int, ms | `latency.ttft_ms.mean` rounded to an integer. | Always |
| `requests.prompt_tokens_total` | int, tokens | Full input tokens admitted to their first prefill, including cached input. | Always |
| `requests.cached_prompt_tokens_total` | int, tokens | Admitted input tokens reused from the prefix cache. | Always |
| `requests.prefill_tokens_total` | int, tokens | Input token rows whose forward computation finished, including recomputation. Excludes cached rows and speculative verification. | Always |
| `requests.completion_tokens_total` | int, tokens | Released output: generated tokens as they reach the HTTP frontend, including reasoning and accepted speculative output. Output Safety holds back is counted when it is released. | Always |
| `requests.engine_output_tokens_total` | int or null, tokens | Same value as `engine.output_tokens_total`: output retained by the engine, counted before Safety's delivery gate. | Ready; null before the first engine report |

`br ctl stats` replaces `throughput` with rates computed between its own two snapshots;
see [Service-wide rates](#service-wide-rates).

## Shared GPU memory accounting

`ranks[].runtime_bytes` is the total physical memory in the shared pool. With automatic
offloaded experts, it includes expert slots as well as KV, recurrent state and draft
state. In that mode `expert_cache_bytes` measures the expert portion of the pool.
With an explicit expert cache size, `expert_cache_bytes` is allocated separately from
`runtime_bytes`. Format-shared buffers are reported in `expert_shared_bytes`. Fully
resident experts are counted in `weights_bytes`.

`br ctl cache` and the shell's `/cache` print these physical bytes for a shared runtime:

```text
  shared held 13.9 GiB/14.5 GiB  used 13.6 GiB  idle 0.4 GiB  free 0.2 GiB
  experts 8.9 GiB  kv 3.9 GiB  gdn_state 0.5 GiB  other 120.0 MiB  host 2.0 GiB/32.0 GiB
```

The second line lists components by held bytes, largest first; those under 1% of the
budget are summed as `other`. When a host prefix tier exists, its used/budget host RAM
follows. Scheduler log lines report `shared held: <held>/<budget> GiB` for
a shared runtime in place of the fixed pool's `#token` and `token usage`, as of the latest
published cache status (about once a second while the scheduler works).

`GET /v1/cache/status` exposes `prefix_cache.runtime`: its `budget_bytes` includes
all components, with `held_bytes + idle_bytes + free_bytes = budget_bytes` and
`used_bytes + waste_bytes = held_bytes`. Per-component counters follow the same
definitions; `protected_bytes` is a subset of idle memory still awaiting GPU completion.

`map_count` and `unmap_count` count virtual address changes. A physical block can
keep its previous address mapped while another component owns it. Use `held_bytes`
to measure physical occupancy. Subtracting the mapping counters can overcount it.

`expert_owned_slots`/`expert_owned_bytes` describe the pinned slots: the execution
minimum plus, with a prefill arena, the `prefill_reserved_slots` set aside for it.
`expert_lent_slots`/`expert_lent_bytes` describe current loans above them. Currently
usable expert slots are `expert_owned_slots + expert_lent_slots - prefill_claimed_slots`,
and held bytes likewise less `prefill_claimed_bytes`. `expert_address_slots` is reserved
address capacity, not physical residency. Use these counters and the rank snapshots
for changing residency; `geometry.experts` is a startup/rebuild snapshot.

With `--dense-split auto` on a GPU too small for the model, these fields describe the
feed-forwards instead: `weight_layers` is their number, `weight_lent_layers` how many are
completely on the GPU now and `weight_lent_bytes` the memory this takes. `weight_loans` and
`weight_recalls` count how often layers returned or left. One such event can move several layers.

In `prefix_cache.runtime.components`, `page_table` and `token_pool` report reserved
virtual addresses in `address_bytes` and physical blocks in `held_bytes`. At one million
tokens (1,048,576), each active row takes 4 MiB per table. With no requests, the two
fixed rows hold 8 MiB per table at 2 MiB block granularity. Released blocks may stay
mapped as `idle_bytes` until another component needs them. The runtime's
`context_floor_bytes` gives the minimum shared GPU storage for a single full context
under the configured KV placement, including the padding row and any fixed scratch
slots. It excludes expert slots and execution buffers.

Hybrid expert counters count distinct experts per layer call, rather than token
routes. `expert_supplied` counts absent experts supplied by a fetch or CPU
computation and equals `expert_misses`. `expert_replaced_recent` counts evicted
owners used within the preceding model-depth number of cache calls; it includes
safe reuse after an earlier layer's computation has completed. `expert_missed_again`
counts missing experts evicted within that same interval. These two diagnostics
do not mean a live reader or unfinished copy was overwritten: those slots are
protected. The counters are available in each batch-size window and its `ar`
and `draft` groups; subtract snapshots to measure an interval.

The cache's cumulative `prefill_h2d_bytes_total` reports prefill transfers.
Prefill does not copy experts back when its wave closes.
Its borrowed slots become empty at session close/cancel, or at the completed-forward
join for ordinary routed prefill. Completing a group retains the area for later groups;
original query hits outside that area keep their physical slots. Count history remains.
Read the total at completed idle ensure/copy boundaries with statistics enabled;
it includes ordinary routed hybrid prefill and excludes hybrid decode. Abandoned
staged plans that were never copied are not valid transfer-measurement boundaries.

## Tokens and throughput

The default **prefill throughput includes cached input**: `prefill_tps` measures
full useful input, including prefix-cache reuse. `prefill_compute_tps` separately
reports actual computation and is labelled as a diagnostic metric. Cache reuse is
never counted as newly computed work.

The four `requests.*_tokens_total` counters are defined in the table above.
An admitted long prompt is counted once; its computation is counted as chunks
finish. Consequently, input and computed totals can differ while work is in
flight, after cancellation, or when requests must recompute evicted state.
Speculative proposals that are not accepted do not increase output tokens.

### Engine output and phase rates

**Engine output** counts tokens the engine retains after stop rules, speculative
acceptance and the rollback of a failed step, before Safety's delivery gate. It
includes each request's first token, excludes rejected drafts and padding, and counts
mixed batches and tensor-parallel output once. **Released output**
(`completion_tokens_total`) counts tokens as they reach the HTTP frontend. A release
of held output does not add engine output again; a turn Safety halts can have engine
output and no released tokens.

The two **phase rates** lead live metrics. Both sum counts and times over the same
interval and then divide; neither denominator contains idle time or the polling interval.

| Rate | Numerator | Denominator |
|---|---|---|
| `wave_prefill_tps` | `wave_prefill_rows`: prompt rows computed by waves that completed, excluding prefix-cache hits and all decode output | `wave_seconds`: those waves' open-to-close wall time, including the decode work that rode them |
| `effective_decode_tps` | `decode_tokens` (retained by standalone decode steps) + `rider_tokens` (retained by requests riding waves, accepted speculative output included) | `decode_seconds`: standalone decode steps' elapsed time, overlaps counted once; speculative steps include drafting, verification and commit; excludes waves, mixed prefill and idle |

A completed wave's rows and seconds are counted when its first output commits (its riders'
output when any rode, else its prefill output), in the same report as its riders' tokens, so
no interval splits them. Rider tokens are credited at zero decode time, so an interval with only waves has rider
tokens and a null `effective_decode_tps`; the rider tokens still count in any longer
interval that includes them. A first token sampled by prefill counts in neither phase,
only in engine output. Short prompts run directly and mixed forwards outside waves count
in engine output only.

Example: in a 2 s interval a 1 s wave computes 4,096 prompt rows and retains 8 rider
tokens and one first token; standalone decode then retains 120 tokens in 0.5 s and the
engine idles 0.5 s. `wave_prefill_tps` = 4096 / 1 = 4096, `effective_decode_tps` =
(120 + 8) / 0.5 = 256, engine output = 129 tokens, 64.5 tokens/s over 2 s.

To measure an interval, subtract two `engine` snapshots with the same `instance_id`
(`*_total` counters) and divide as above; the elapsed interval is the difference of their
`engine.sample_time_s`. Snapshots arrive about once a second, so `sample_age_s` up to
about a second is normal while the engine works; a larger age while requests run means
the scheduler is inside a long step.

### Service-wide rates

Each HTTP snapshot includes `sample_time_s`, a monotonic server timestamp sampled
with its counters. Compare two snapshots from the same `instance_id`:

```text
elapsed = second.sample_time_s - first.sample_time_s
output throughput = (second.completion_tokens_total - first.completion_tokens_total) / elapsed
```

Use `requests.prompt_tokens_total` for full-input throughput **including cached
input**, and `requests.prefill_tokens_total` for completed-computation throughput
**excluding cached input**. Both use the same elapsed interval. Reading statistics
does not reset counters or change another collector's sampling interval.

`br ctl stats --interval SECONDS` takes these two snapshots, waiting one second by
default. Both text and `--json` output report `throughput.window_s` as the actual
server interval, alongside `input_tokens`, `prefill_tokens`, `decode_tokens` and
their `prefill_tps` (including cache), `prefill_compute_tps` (computed only),
and `decode_tps` (released output) rates. The requested interval is a
sampling delay, not the denominator. A restart between samples is an error.

Over the same two snapshots the CLI's `throughput` also reports `engine_counts` (growth of
the `engine` counters between the snapshots, keys as in `/v1/stats`), `engine_output_tps`
(`engine_counts.output_tokens / window_s`, the server interval, like every service rate),
`wave_prefill_tps` and `effective_decode_tps` (their own busy-time denominators), and
`draft_tokens`/`accepted_draft_tokens` (speculative drafts proposed and accepted in the
server interval). The engine fields are null when either snapshot has no `engine` report.
Engine reports trail the server's clock by up to about a second (`engine.sample_age_s`),
so a short interval's engine output can shift into the next one; longer intervals even it
out.

`br ctl stats --watch --interval 2` prints one report per interval until Ctrl-C (`--json`
prints one JSON document per interval: the interval's second snapshot with `throughput`
replaced, so `sample_time_s` is the window's end and `sample_time_s - throughput.window_s`
its start). Each interval starts at the snapshot that ended
the previous one, so consecutive windows are contiguous. When `instance_id` changes, it
writes `server restarted; the next interval starts now` to standard error and starts a
new window from the new server's snapshot. A snapshot that fails (a restarting server
refuses connections) prints `no snapshot: <reason>` to standard error; the interval then
continues to the next snapshot that succeeds. Without `--watch` a failed snapshot is an
error.

The text report leads with the headline lines, then the earlier counters:

```text
2.0s  active 8  running 5  queued 3  aimd target 5  Safety active
Phase tok/s    Wave prefill 4096 (4096 / 1.00s)    effective decode 256 (128 / 0.50s)
Service tok/s  engine output 64.5    released 0    drafts accepted 70/100 (70%)
GPU 2  process 21.8 GiB  torch allocated 5.1 GiB  reserved 5.9 GiB
       shared held 13.9 GiB/14.5 GiB  used 13.6 GiB  idle 0.4 GiB  free 0.2 GiB
       experts 8.9 GiB  kv 3.9 GiB  gdn_state 0.5 GiB  other 120.0 MiB
```

The first line is the server interval and request counts, with each concurrency
strategy's target and Safety's delivery mode (`safety`). `Phase tok/s` shows each rate with its numerator and denominator
(`—` for a null rate). Both `engine output` and `released` use the server interval.
The drafts section appears when drafts were proposed. One `GPU` line per TP rank
(`process` is `/v1/telemetry` `gpus[].server_process_bytes`, read once per report; `process unavailable` when it is null or `/v1/telemetry` did not answer; the PyTorch bytes come from `ranks[]`, which the ranks refresh at idle and wave open, so the line ends with their age, `(as of N s ago)`), then the shared runtime's bytes. The JSON report adds that `/v1/telemetry` document as `telemetry` (null when it did not answer).

A single `GET /v1/stats` also supplies trailing-window rates for dashboards:
`throughput.window_s=5` and the respective token counts observed in the last five
seconds divided by five. They decay to zero when idle. These are a different
observation window from the CLI's two samples. Compare engines with the same
sampling interval and token definition, rather than equating their default displays.

Each prefill batch outside a wave logs one line, and every wave logs one line as it
completes, including a wave of intermediate chunks that produces no output. A wave's line
follows the processing of its outputs, so `#running-req` counts the requests it just
prefilled that go on decoding:

```text
Prefill batch, #new-seq: 5, #new-token: 3075, #cached-token: 0, shared held: 9.86/10.00 GiB, #running-req: 6, #queue-req: 0, prefill throughput (admitted, includes cache, token/s): 277.55, diagnostic prefill compute throughput (token/s): 277.55, Wave prefill 290.6 (3075 / 10.58s)
```

A wave's line ends with that wave's own rate (`Wave prefill <rate> (<rows> / <s>s)`), so a
wave is reported even when too few decode steps follow for a decode line.
`Mixed batch` replaces `Prefill batch` when decode rows share the forward. `#new-seq`:
prompts admitted for the first time; `#new-token`: prompt rows computed (cache hits
excluded); `#cached-token`: rows served from the prefix cache; then the memory reading
(`shared held: <held>/<budget> GiB` under a shared runtime, else `#token`/`token usage`
for a fixed pool, plus `#swa-token`/`#mamba-slot` where those fixed pools exist); running
and queued requests. The two rates divide the newly admitted full input (cache included)
and the computed rows by the time since the previous prefill line, which can include
idle time. A continuation chunk admits no new full input, so its admission rate can be
zero while computation continues.

Every `--decode-log-interval` decode forwards (40 by default) a decode line follows:

```text
Decode batch, phase tok/s: Wave prefill — (0 / 0.00s)    effective decode 389.2 (627 / 1.61s), #running-req: 6, shared held: 9.97/10.00 GiB, #queue-req: 0
```

It starts with the phase rates over the counts since the previous decode line (the first
line: since start); `—` is a null rate. Idle time is in neither denominator, so a line
after an idle gap is not diluted by it. The memory reading is as in the prefill line.

The shell (`br shell`) never counts stream fragments as tokens and never reads service
totals for its own turn. Its status bar shows `—` for input, output and speed until the
turn's usage arrives at the end of the stream, then the usage's counts and the speed from
that response's settled `/v1/requests` record (`decode_tps`, the same value as the summary
line it prints after each turn; `—` when the record has none). Until the first output
arrives it shows `prefill`, or `waiting for first delta` when `safety` is `active` (the
held output can arrive long after prefill). On MoE models it shows the expert residency
that `/cache` and `br monitor` show (`expert residency <percent> (<slots> slots)`). It also
shows the shared runtime's held/budget bytes and PyTorch's reserved pool (`torch`).

## `GET /v1/telemetry` hardware readings

The API process samples the server's GPUs through NVML and the host through `/proc` when
asked, at most once a second (a request within a second of the last sample returns that
sample). The scheduler never waits for it. Any reading the driver or hardware does not
give is null, never 0.

| Field | Type / unit | Meaning |
|---|---|---|
| `sample_time_s` | float, seconds | Monotonic clock of the sample (same clock as `/v1/stats`). |
| `gpus[]` | list | One entry per server GPU, in `/v1/stats` `gpus[]` order (empty before ready): `uuid`; `available` (false when NVML cannot open the device, and then no other field); `pci_bus_id` (the card's PCI address, e.g. `00000000:62:00.0`, which names it on the host when the server's CUDA indices are renumbered); `utilization_pct` (percent of the last NVML sample period a kernel ran); `temperature_c`; `power_w` and `power_limit_w` (draw and enforced limit, W); `pcie_generation`, `pcie_width` (current link); `pcie_rx_bytes_per_s` (into the GPU) and `pcie_tx_bytes_per_s` (out of it), NVML's ~20 ms throughput sample; `server_process_bytes` (device memory NVML charges this server's worker processes on that GPU, CUDA contexts and libraries included, not just PyTorch's pool; read here, in the API process, so the scheduler never waits on NVML; null when NVML lists none of their PIDs, e.g. a server inside a container); `memory_used_bytes`, `memory_total_bytes` (whole device, every process; `used` is NVML's total minus free, so it includes the memory the driver reserves, which `nvidia-smi` lists apart as "Reserved"). |
| `host.logical_cpus`, `host.physical_cores` | int | CPU threads and physical cores of the host. |
| `host.ram_total_bytes`, `host.ram_used_bytes` | int, bytes | `MemTotal` and `MemTotal - MemAvailable`. |
| `host.rate_window_s` | float or null, seconds | Time since the previous sample; null on the first. |
| `host.cpu_utilization_pct` | float or null, percent | Busy time of all CPUs (not idle or iowait) over `rate_window_s`. |
| `host.disk_read_bytes_per_s`, `host.disk_write_bytes_per_s` | float or null, bytes/s | Physical disks (devices with `/sys/block/*/device`; partitions, loop, RAID and device-mapper volumes are not counted again) over `rate_window_s`. |

`nvidia-ml-py` and `textual` (for `br monitor`) are declared dependencies. Without a working
NVML driver every GPU reads `available: false`.

## `br monitor`

By default, Monitor follows the daemon-managed model and uses localhost port 1919
when no model is managed. Use `br monitor --base-url http://127.0.0.1:1919` to pin a
server. Monitor and `br ctl stats --watch` reset their sampling windows when the
server changes. A disconnected view marks readings as stale.

If DSH is using the first terminal, open another one. If it cannot find `br`,
follow the [PATH instructions](install.md#installer-options). From a source
checkout, use `uv run --no-sync br monitor` in the project directory.

`br monitor [--base-url URL] [--interval SECONDS]` is a read-only full-screen view that
polls `/v1/stats`, `/v1/cache/status`, `/v1/requests` and `/v1/telemetry` (default every
second); `q` quits and leaves the server running. Keys `1` to `3` switch views:

- **Overview**: a header that starts with a state badge from `/health`: `error: <message>`
  (status `error`), `loading (<phase>)` (status `loading`), `rebuilding the cache`,
  `cache rebuild failed, restart required` or `stopping` (status `ok` with that
  `maintenance`; none of them accepts generation); while serving, `held by Safety` when
  `safety` is `active` and `engine.held_tokens` is above 0, `busy` with requests active,
  else `idle`. Then the engine report's age (`engine report N s old`, highlighted when
  above 3 s while requests are active, so stale numbers are not read as zeros) and
  Safety's mode, so a narrow terminal still shows them; then the model, its context length
  (`1M`, `256K`, or the exact token count when it is not a multiple of 1,024) and the
  server URL. The next line has the request counts, the phases seen in the trailing window
  (`Wave`, `decode` or `none`; there is no live phase) and each concurrency target. Tiles show the
  trailing-window `wave_prefill_tps` and `effective_decode_tps`; engine output / released
  output in tokens/s (its chart is the engine output rate; held tokens appear in its
  subtitle); and the share of drafts accepted since the last refresh (the cumulative share
  below it). Then one tile row per GPU
  (load, VRAM, temperature and power, PCIe) and one for the host (CPU, RAM, disk), each
  with its recent history; the prefix-cache hit rate next to MoE expert residency; bars
  for the shared runtime by component, the host prefix tier and system RAM; and the recent
  requests.
- **Requests**: the records `/v1/requests` still holds when the monitor starts (up to 512)
  and every later one, oldest first in completion order, up to the latest 4,096; new
  records are appended, so scrolling and the row cursor stay where they are; when the
  oldest rows go, the cursor stays on its request and the view on its rows. A record
  listed with `engine_pending` true is re-read every poll, from the oldest such record,
  until it turns false or leaves the server's 512; its row is then filled in. The overview's table shows the latest 30, newest first. After a restart (a new
  `instance_id`) both tables and the tiles' charts start over from the new server.
- **Hardware**: the same GPU and host tiles, then one row per GPU with every
  `/v1/telemetry` reading (PCI bus included), the server's process memory, and the rank's
  PyTorch memory with its age (`torch as of`).

Request times are finish times (receipt `ts` plus `duration_ms`) in the local time zone of
the machine running the monitor. When `/v1/telemetry` does not answer a poll (a timeout,
say), the hardware tiles show as unavailable for that poll. The overview scrolls when the
terminal is too small for all of it.

## Requests and outcomes

`requests.active` counts submitted engine requests awaiting a terminal reply.
`running` counts runnable or executing work; `queued` includes tokenization,
waiting and paused requests. Every statistics snapshot satisfies
`active = running + queued`. State follows the latest worker report.

The server counts each HTTP response once when it ends, including validation failures.

- `successful`: the response completed without error.
- `rejected`: HTTP 4xx, or a 503 before engine submission, such as loading.
- `failed`: a generation/stream error, a server error or a failed worker. A turn Safety
  halts is `failed` whether it streamed (HTTP 200, then an error event) or not (HTTP 400);
  its `error` starts with `safety_halted`.
- `cancelled`: the client disconnected or the request was aborted.
- `completed`: the sum of these four terminal outcomes; it is not a success count.

This covers `/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
`/v1/responses`, `/generate` and [scoring and plugin routes](#scoring-and-plugins).
The first four support streaming and non-streaming responses. `/generate`
always streams. Scoring and plugins return non-streaming JSON.
Non-streaming completions, scoring and plugins can take multiple prompts.
Their tokens are summed into one HTTP record and outcome, while `active`, `queued`
and `running` count engine requests. Streaming completions accept only one prompt.

`GET /v1/requests?since=0&limit=100` returns `instance_id` (as in `/v1/stats`),
`entries` and `next_cursor`. Poll with the returned cursor for subsequent records.
Only the latest 512 records remain in memory; the cursor and cumulative outcome
counters continue increasing. `br ctl --json requests` prints this document unchanged
(keys sorted, indented). Every entry is a flat object with these keys, all present; only
`engine` nests:

| Field | Meaning |
|---|---|
| `ts` | UTC time the request arrived, `YYYY-MM-DDTHH:MM:SSZ`. |
| `method`, `path` | HTTP method and endpoint. |
| `status` | HTTP status, null if no response headers were sent. |
| `model` | Served model name. |
| `stream` | Whether the response was an event stream. |
| `outcome`, `error` | See the outcome list above. `error` is the generation error, or for a 4xx/5xx response the message of its error body (at most 200 characters; for a request that fails validation, the validation detail); null without one. |
| `duration_ms`, `ttft_ms` | Integer ms; see [Latency](#latency). `ttft_ms` is null without output. |
| `decode_ms`, `decode_tps`, `prefill_tokens`, `prefill_ms`, `prefill_tps`, `prefill_compute_tps` | The stage spans of [Per-request processing speed](#per-request-processing-speed). |
| `id` | The `id` of the response body: `chatcmpl-…` (Chat), `cmpl-…` (Completions), `msg_…` (Messages), `resp_…` (Responses); null for `/generate`, scoring, plugins and requests rejected before an id was assigned. Unique within one `instance_id`. |
| `engine_pending` | True only while an `engine` report can still arrive: a generation of the request reached the engine and its terminal reply has not come yet, as for a cancellation before its acknowledgement. False once every terminal reply came (with `engine` filled, or null after a tokenizer error or a dead backend) and for requests that never reached the engine (rejected, or cancelled before hand-off). A record with `engine_pending` false no longer changes. |
| `client_id` | The client's own id for the request: a Chat Completions request's optional top-level string `bigrabbit_client_id`, null otherwise. `br launch dsh` sends one per agent step (see [Metrics in DSH](cli.md#dsh)). |
| `prompt_tokens` | Full input admitted, cached input included. |
| `cached_prompt_tokens` | Input reused from the prefix cache (not MoE expert residency). |
| `completion_tokens` | Released output: tokens that reached the HTTP frontend. |
| `engine` | Every request that reached the scheduler ends with an engine report: completion (stop or length), a Safety halt, a scheduler failure or a cancellation's acknowledgement. A cancellation's acknowledgement usually arrives after the record was listed: it then fills `engine` in the listed record, so a cancelled record shows `engine` null only until that report arrives (normally within a second). Null for a request rejected before it reached the scheduler. Summed over the response's generations: `output_tokens` (retained by the engine, before Safety's delivery gate; a halted turn can have these with zero released tokens), `computed_tokens` (prompt rows its prefill batches computed, excluding prefix-cache hits and including recomputation after a pause; the record's `prefill_tokens` keeps the initial prompt's rows only), `first_token_ms` (server receipt to the first retained token, null when none was retained), `draft_tokens` and `accepted_draft_tokens` (speculative drafts proposed and accepted), `graph_steps` and `eager_steps` (standalone decode steps whose target forward replayed a CUDA graph or ran without one; wave riders count in neither), `paused`, `restored`, `recompute` (times the request was paused under memory pressure, copied back, or recomputed through prefill), `controller` and `target` (the concurrency strategy and its target when the request finished, the last-ending generation's when it has several; AIMD by default, both null with `--concurrency-control off`). Without pauses, recomputation or an aborted chunk, `computed_tokens` equals `prompt_tokens - cached_prompt_tokens`. |

The context limit is not a request field: it is `/v1/stats` `model.ctx` (also `/v1/models`
`context_length`), prompt plus generation per request; `prompt_tokens` is this request's
prompt size. `br ctl stats` (`ctx=`) and `br monitor` (header) show the limit.

Timings from receipt: `engine.first_token_ms` (first retained token), `ttft_ms` (first
token at the frontend; Safety can hold this until the turn is released) and
`duration_ms` (end to end). A client's own first-delta time comes after these.

When each tracked response ends, the server logs the same summary as `br ctl requests`.

```text
request chatcmpl-12 successful status 200  input 76492  cached 76224 (99.65%)  computed 268  output engine 2089 released 2089  |  prefill 173 ms 1551 computed tok/s  decode 17562 ms 119 tok/s  |  first engine 950 ms  first frontend 18433 ms  total 18457 ms  |  aimd target 5  |  paused 0 restored 0 recompute 0  graph 2050 eager 0  drafts accepted 70/100
```

`—` marks a value the record does not have (null). The controller part appears only
with a concurrency strategy, the drafts part only when drafts were proposed.

HTTP status and outcome are separate: a stream can send HTTP 200 before failing
or being cancelled. Status is null if no response headers were sent. A cancelled
record retains the token work observed before its HTTP response ended; only its `engine`
report is added later. Work reported later still increases the global counters, so summing recent request
records does not necessarily reproduce lifetime totals.

## Scoring and plugins

[`POST /v1/score`](logit-readouts.md#score-the-next-token) and registered [plugin routes](logit-readouts.md#write-a-plugin)
(default `POST /v1/readouts/{name}`) process the prompt without generating tokens.

- In `/v1/requests`, use `path` to find the record and `duration_ms` for elapsed time. For successful requests, `prompt_tokens` counts all input tokens, `cached_prompt_tokens` counts [reused prefix tokens](logit-readouts.md#reuse-a-cached-prefix) and `prefill_tokens` counts the rows computed. `completion_tokens` is 0.
- The time to first token (`ttft_ms`), `engine.first_token_ms` and all per-request prefill and decode durations and rates are null. These requests contribute to `latency.e2e_ms` only, with no sample for `latency.ttft_ms`.

To [compare scores](logit-readouts.md#verify-repeatability), check `prefix_cache.runtime.readout_tile_tokens` in `GET /v1/cache/status` after startup or a cache resize. It limits tokens per prefill chunk for scoring and plugins. The limit can be lower than `prefill_tile_tokens` for ordinary generation. Longer uncached suffixes span multiple chunks.

```bash
curl -sS http://127.0.0.1:1919/v1/cache/status |
  python3 -c '
import json, sys
runtime = json.load(sys.stdin)["prefix_cache"]["runtime"]
for key in ("readout_tile_tokens", "prefill_tile_tokens"):
    print(key, runtime[key])'
```

## Per-request processing speed

Request records separately expose the engine's processing spans, measured with
monotonic timestamps. They do not divide by the complete HTTP response duration.

| Field | Meaning |
|---|---|
| `decode_ms` | First to last generated output token; excludes the wait before the first token. |
| `decode_tps` | All `completion_tokens`, including the first output, divided by `decode_ms / 1000`. |
| `prefill_tokens` | Rows actually computed for the initial prompt, excluding cached rows. |
| `prefill_ms` | First prompt admission to first generated token; excludes earlier queueing/tokenization, includes waits between chunks and transfers. |
| `prefill_tps` | Full `prompt_tokens`, including cache reuse, divided by `prefill_ms / 1000`. |
| `prefill_compute_tps` | Actual `prefill_tokens`, excluding cache reuse, divided by the same `prefill_ms / 1000`. |

The prefill fields describe the initial prompt stage. Repeated work during that
stage counts as computation; recomputation after generation begins belongs to
the service-wide `prefill_tokens_total`, not the initial-prompt speed.

Tokens produced together by MTP share one observation time. A single token or
one output cohort has no measurable decode span, so its speed is null. An
unfinished initial prompt similarly has no completed prefill speed; its computed
count is null when unavailable. Rejected requests do not fabricate a rate.
These are elapsed engine-stage spans, not isolated GPU kernel timings.

For a non-streaming list of prompts, the HTTP record sums each prompt's separate
stage durations and token counts. Each prompt's prefill is excluded from decode
time. A rate is null if a required constituent stage is incomplete or has no
measurable span. Durations retain fractional milliseconds and rates use one
decimal place.

## Cache hits in response usage

For the generation endpoints below, `--enable-cache-report` includes the prefix-cache
hit count (even 0) whenever the response reports usage. This is the default.

| Endpoint | On (default) | Off (`--no-enable-cache-report`) |
|---|---|---|
| `/v1/chat/completions`, `/v1/completions` | `usage.prompt_tokens` is the full input, cache hits included; `usage.prompt_tokens_details.cached_tokens` the hit | `prompt_tokens_details` absent |
| `/v1/responses` | `usage.input_tokens` is the full input; `usage.input_tokens_details.cached_tokens` the hit | `input_tokens_details.cached_tokens` is 0 |
| `/v1/messages` | `usage.input_tokens` is the uncached input; `usage.cache_read_input_tokens` the hit | `input_tokens` is the full input; `cache_read_input_tokens` absent |

Successful [scoring and plugin](#scoring-and-plugins) responses report only `usage.prompt_tokens` and `usage.total_tokens` in their usage block. Both equal the full input count across all prompts, regardless of the cache reporting flag.

In streaming responses the usage arrives once, at the end: Chat and Completions send it in
a final chunk with empty `choices` only when the request sets
`stream_options.include_usage: true`; Responses in `response.completed` (or
`response.incomplete`); Messages in the `message_delta` event before `message_stop`
(`message_start` carries zero counts). A stream that fails after it started reports no
usage: Chat and Completions end with the error chunk and `[DONE]`, Responses'
`response.failed` has `usage` null and Messages ends with its `error` event.

The switch changes only what responses report; prefix reuse is the same with or without
it. `/v1/requests` always records `cached_prompt_tokens`.

## Latency

`latency.ttft_ms` and `latency.e2e_ms` each contain `count`, `mean`, `p50`, `p95`
and `p99`, in milliseconds, over the latest 512 terminal HTTP records.
Percentiles use nearest rank; the mean is rounded to one decimal place.

- `ttft_ms`: server receipt to the first generated token observed by the frontend,
  including queueing and tokenization. Both streaming and non-streaming requests
  contribute. Reasoning and special tokens count; a client may see text later.
  Requests producing no token are excluded.
- `e2e_ms`: the full HTTP response lifetime, including failed, rejected and
  cancelled requests.

An empty summary has count and values zero. These are recent-request summaries,
not a five-second window. Existing `requests.p95_ms` is the same overall-duration
p95; `requests.ttft_mean_ms` is the integer-rounded first-token mean.

Cache, per-GPU memory and speculative-decoding statistics remain available in
`/v1/stats` and `/v1/cache/status`. `BIGRABBIT_API_LOG_DIR` saves inbound request
bodies; it is not a durable store of these completion records.

With automatic expert slots, prefill shares a fixed set of slots with experts.
At startup a full tile measures whole allocator segments. After matching the
prompt prefix, admission reserves space for the uncached rows, any concurrent
decode rows, KV and request state together. With `kv-hybrid`, the allocator uses
idle blocks, then reclaims backed history beyond the readers' allowances before
recalling extra expert slots. If space is still short it can evict cold prefixes
and release backed pages within the allowances. Admission can retry with a
smaller chunk. Completed batches release unused blocks even when
another prompt is waiting. Each expert pool keeps its execution minimum.

`GET /v1/cache/status` reports both in `prefix_cache.runtime`.

- `oom_requeued` counts decoding requests queued for recomputation after a prefill OOM. A single failed wave can add several requests. The count includes replays that later fail or are cancelled.
- `prefill_reserved_slots` counts slots available to the fixed arena.
  `prefill_claimed_slots`, `prefill_claimed_per_pool` and `prefill_claimed_bytes`
  track current use. `prefill_claims` and `prefill_returns` count handovers.
- `prefill_borrowed_bytes` and `prefill_borrowed_peak_bytes` measure current and
  peak **additional** block reservations. These appear under
  `components.prefill_activations` and can change `map_count` and `unmap_count`.
  Once released, idle blocks are reusable even if they remain mapped.

## `GET /metrics` (Prometheus)

Prometheus text exposition format 0.0.4 of the same numbers `/v1/stats` and
`/v1/requests` already expose as JSON — nothing new is collected, the endpoint
is the export. Counters are cumulative since the server started and reset on
restart; every sample carries a `model_name` label (the served model). Metric
names use a `bigrabbit_` prefix, counters end in `_total`.

Access follows the API-key configuration: with no key configured the endpoint
is open; with a key configured it requires the same key as the other protected
routes (`Authorization: Bearer <key>` or `x-api-key`), answering `401`
otherwise. Metrics are operational data and are not readable anonymously once
a key exists.

```bash
curl http://127.0.0.1:1919/metrics                  # open server
curl -H "Authorization: Bearer $KEY" http://127.0.0.1:1919/metrics   # keyed server
```

A scrape is not a generation request: `/metrics` never enters the request ring
and never affects the request counters it exports.

| Family | Type | Meaning |
|---|---|---|
| `bigrabbit_requests_completed_total` | counter | Generation requests recorded since start. |
| `bigrabbit_requests_total{outcome}` | counter | Same requests by outcome: `successful`, `rejected`, `failed`, `cancelled`. |
| `bigrabbit_prompt_tokens_total` | counter | Prompt tokens seen across requests. |
| `bigrabbit_generation_tokens_total` | counter | Tokens generated across requests. |
| `bigrabbit_prefix_cache_queries_total` | counter | Prompt tokens looked up in the prefix cache. |
| `bigrabbit_prefix_cache_hits_total` | counter | Prompt tokens the prefix cache already held. |
| `bigrabbit_prefix_cache_hit_ratio` | gauge | hits / queries; absent until the first prompt token. |
| `bigrabbit_requests_running` | gauge | Requests generating or reading now. |
| `bigrabbit_requests_waiting` | gauge | Admitted requests waiting for their turn. |
| `bigrabbit_kv_cache_usage_perc` | gauge | Fixed KV pool occupancy (1 = full); absent for a shared runtime — use `bigrabbit_shared_pool_usage_perc` there. |
| `bigrabbit_shared_pool_usage_perc` | gauge | Shared GPU runtime occupancy (used / budget). |
| `bigrabbit_host_kv_used_bytes` / `bigrabbit_host_kv_budget_bytes` | gauge | Host (CPU RAM) KV tier in use / budget. |
| `bigrabbit_host_kv_evicted_bytes_total` | counter | Cumulative host KV bytes eviction has reclaimed. |
| `bigrabbit_engine_pause_events_total` | counter | Requests the engine paused to relieve memory pressure (its OOM-relief signal). |
| `bigrabbit_engine_restore_events_total` | counter | Paused requests restored from the host tier. |
| `bigrabbit_engine_recompute_events_total` | counter | Requests recomputed after their KV was evicted. |
| `bigrabbit_uptime_seconds` | gauge | Seconds since the server became ready. |
| `bigrabbit_request_duration_milliseconds` | summary | Request duration over the ring's recent-request window: quantiles 0.5 / 0.95 / 0.99 plus the observation count (the same window as `latency.e2e_ms`, not all-time). |
| `bigrabbit_time_to_first_token_milliseconds` | summary | Same window for time to the first token; absent until a token is observed. |

A reading the server does not have (no KV totals for a shared runtime, no host
tier, an empty latency window) exports no sample for its family rather than a
fabricated zero, so dashboards should treat an absent family as "unknown", not
"zero". A Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: bigrabbit
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:1919"]
    # authorization:
    #   credentials: <api-key>   # when the server has a key configured
```
