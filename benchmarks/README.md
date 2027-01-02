# Benchmarks

Run scripts by path from the repository root in the environment where you built
the `bigrabbit` package. For a source checkout, set `export PYTHONPATH="$PWD/python"`.
Use a dedicated GPU or an idle server for measurements.

A model with a matching [bundled Safety plan](../docs/safety.md#start) uses it
automatically. For other checkpoints, set `BIGRABBIT_SAFETY_CONFIG` to the
path of a calibrated plan, or to `off` for a run without monitoring. Record the
setting with your results.

| Directory | Entry points |
| --- | --- |
| [cache](cache/) | `cache_routes.py` and `cache_policy_oracle.py` check routing and eviction. `cache_prefill_wave.py` records a trace for `cache_prefill_wave_oracle.py`. `replay_recorded_routes.py` replays recorded expert routes on CUDA. |
| [FP8](fp8/) | `fp8_numeric.py` compares outputs against FP64 references. `fp8_triton_cold.py` measures first-call latency. |
| [host](host/) | `host_copy_segments.py` checks segmented CPU copies. `host_copy_segments_gpu.py` checks CUDA transfers and `copy_bandwidth.py` measures throughput. `host_restore_bytes.py` needs a server with host prefix caching. |
| [serving](serving/) | `engine_roles.py` runs offline batches. `engine_http.py` and `engine_shared_prefix.py` exercise a running server. `concurrency_control_http.py` launches servers and records per-case reports. |
| [quality_golden](quality_golden/) | The committed golden prompt set for the build regression gate. Capture references and run the gate with `python -m bigrabbit.quality` — see [quality](../docs/quality.md#automated-build-regression-gate). |

Use a **disposable checkout** for `concurrency_control_http.py`.
Some cases register test strategies by editing files under `--tree`. Use absolute
paths for `--tree`, `--model` and `--out`. Only `learn_lrfu` requires `--readonly-profile`. Pass `--cores` to pin the server to a CPU set.

## Serving workloads

[Reproduce the Qwen4 results](serving/throughput/) with the pinned datasets, streaming client and launch commands.

Use the [serving clients](serving/) with a running server. The
[workloads](serving/workloads/) include short coding tasks and long prompts.
See [performance](../docs/performance.md) for the definitions of end-to-end
output, prefill and decode rates.

For a single-GPU example, see [Qwen4 Q4 on an RTX 4070](serving/qwen4-rtx4070.md).
It compares BigRabbit and Strata at 1, 8 and 16 clients with distinct prompts, including BigRabbit's default AIMD concurrency against fixed slots.

### Compare MTP and DFlash2

Start [Flash-Next](../docs/models.md#complete-hugging-face-checkpoints) with
its default MTP settings. Run this command from the repository root.

```bash
python benchmarks/serving/bench_dflash2_serving.py \
  --base-url http://127.0.0.1:1919 --label mtp --output mtp.json \
  --prompts-json benchmarks/serving/workloads/coding8.json \
  --concurrency 1 4 8 --rounds 2 --warmup-per-concurrency \
  --max-tokens 1024 --temperature 0
```

Restart the same target model with [DFlash2](../docs/models.md#dflash2).
Repeat the command with `--label dflash2 --output dflash2.json`. Keep the prompt
set, cache budget, GPU and Safety settings fixed. Compare output tokens per
second and time to first token at each concurrency.

For longer prompts use `bench_context_tradeoff.py`. To measure throughput
over a fixed time window use `bench_unified_hbm_serving.py`. The
[MTP prefill client](serving/mtp_prefill_http.py) provides `fixture`, `capture`
and `compare` commands for comparing the same requests across servers.

## HTTP arrivals

Set `BASE_URL` to the server root without `/v1` and `MODEL` to the served model name.
The [CPU self-check](serving/http_churn_async/) can run without a model.

```bash
python benchmarks/serving/http_prefill_churn.py --base-url "$BASE_URL" \
  --model "$MODEL" --stats-url "$BASE_URL/v1/stats" > arrivals.jsonl
python benchmarks/serving/http_churn_validate.py arrivals.jsonl
python benchmarks/serving/http_churn_summary.py arrivals.jsonl --output summary.json
```

For route replay, `route_cohorts_http.py` records the boundaries of parallel
requests. `capture_c16_routes.py` takes a client command as a JSON array and
uses `--collector-directory benchmarks/serving`. Pass its boundary file to
`replay_recorded_routes.py` with `--cohorts FILE --cohort-key prose-c16` and
provide the corresponding route arrays as the positional trace argument.
