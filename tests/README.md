# Testing BigRabbit

Follow the [source installation guide](../docs/install.md#install-from-source) through virtual environment creation.
Install the `dev` extra alongside `accel` to include pytest.
Tests are grouped by subsystem. GPU and checkpoint cases have additional requirements.

```bash
source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[accel,dev]"
python -m pytest
python -m pytest tests/scheduler -m "not slow"
```

[CI](../.github/workflows/ci.yml) runs the CPU selection and the Safety suite.
The [integration suites](integration/README.md) have their own prerequisites and run
by explicit path. For example, to run Safety alone with the checkout on the import path:

```bash
PYTHONPATH=python python -m pytest tests/integration/safety
```

| Where to look | What to run |
| --- | --- |
| [Video](video/) | `br video` arguments and the video extra install hint |
| [Engine](engine/), [scheduler](scheduler/), [weight streaming](weight_streaming/) | Execution, batching, admission and offloading |
| [KV cache](kvcache/), [experts](moe/), [kernels](kernels/) | Memory management, routing, quantization and native operations |
| [Server](server/), [daemon](daemon/), [tokenizers](tokenizer/) | Protocols, lifecycle, templates and responses |
| [End to end](e2e/) | Model-backed generation and cache rebuilds |
| [Integration](integration/README.md) | Explicit component, model, HTTP and Safety suites |
| [Release checks](release/README.md) | Checkpoint contents, model loading, monitoring and throughput |
| [Benchmarks](../benchmarks/README.md) | Standalone tools for measuring performance and comparing implementations |

## Running with local weights

The `needs_weights` marker identifies tests that need a local checkpoint.
Set the relevant variables before running the suite. Cases requiring CUDA skip
on CPU-only hosts. Marlin NVFP4 tests also require vLLM in a separate environment.

| env var                    | used by |
|----------------------------|---------|
| `BIGRABBIT_TEST_MODEL`     | `e2e/test_aime.py` — local model directory |
| `BIGRABBIT_AIME_SERIES`    | `e2e/test_aime.py` — `aime24` \| `aime25` \| `aime26` (default `aime25`) |
| `BIGRABBIT_AIME{24,25,26}_JSONL` | `e2e/test_aime.py` — jsonl for the selected series |
| `BIGRABBIT_AIME_REQ`       | `e2e/test_aime.py` — 1-based problem id, comma list (`1,3,7`), or `all` (default `1`) |
| `BIGRABBIT_AIME_MAX_TOKENS`| `e2e/test_aime.py` — per-sample token budget (default `16384`) |
| `BIGRABBIT_AIME_SAMPLES`   | `e2e/test_aime.py` — pass@N sample count when sampling (default `3`) |
| `BIGRABBIT_AIME_MIN_FREE_GIB` | `e2e/test_aime.py` — required free GPU memory (default `70`) |
| `BIGRABBIT_TEST_MOE_CACHE_SIZE` | `e2e/test_aime.py` — >0 switches to the offload MoE backend with this cache size |
| `BIGRABBIT_TEST_MEM_RATIO` | `e2e/test_aime.py` — offload-mode memory_ratio (default `0.9`) |
| `BIGRABBIT_REBUILD_TEST_MODEL` | `e2e/test_cache_rebuild.py` — a small dense local model dir; boots a real server (falls back to `BIGRABBIT_TEST_MODEL`) |
| `BIGRABBIT_GEMMA4_GGUF_GLOB` | `models/test_gemma4_gguf_rope.py` — glob matching a local gemma-4 GGUF file |

`test_aime.py` takes its sampling protocol from the checkpoint's own
`generation_config.json` (pass@N at the recommended temperature, or a single greedy
sample when the checkpoint recommends greedy). To run an FP8 / offload checkpoint,
point `BIGRABBIT_TEST_MODEL` at the FP8 dir and set `BIGRABBIT_TEST_MOE_CACHE_SIZE=8192`.
`BIGRABBIT_AIME_REQ=2 BIGRABBIT_AIME_MAX_TOKENS=32768` is the offload recipe (req 2 with
a 32k budget).

For weight streaming, `BIGRABBIT_TEST_QWEN35_MODEL` points to a Qwen3.5-0.8B
checkpoint, `BIGRABBIT_TEST_FLASH_MODEL` to the first Flash-Next GGUF shard and
`BIGRABBIT_TEST_QWEN4_GGUF` to the first Qwen4 GGUF shard. Set
`BIGRABBIT_TEST_WAVE_CORPUS_DIR` to a directory containing `code.txt`, `en.txt`
and `zh.txt` for the Wave corpus cases. Keep machine-specific paths in your shell.

## Continuous safety tests

Use the checkout's activated development environment and a recent `uv`.
The CPU command hides CUDA and runs Ruff, SafeServe package checks, tool
decisions, safety integration, 200 differential schedules, and both A60 cases.
The live command also needs the native extensions built in this checkout, the
CUDA dependencies, and a local hybrid MoE checkpoint with an automatic guard.

```bash
scripts/run_continuous_tests.sh --cpu-only
SAFESERVE_FUZZ_SEEDS=2000 SAFESERVE_FUZZ_START=$(date -u +%Y%m%d) \
  scripts/run_continuous_tests.sh --gpu 2 --model /models/Flash-Next-NoWAG --port 18765
```

The runner checks the physical GPU with `nvidia-smi`, rejects GPU 1 and any
card using 500 MiB or more, and binds by UUID. Keep both the specified port and
the next port free. The worker begins with two OpenBLAS threads so its startup
log must confirm the clamp to one. The suite checks active mode and the selected
guard, exercises three benign requests and three untrusted overrides, and
never executes a tool. Detection requires an assessed `ask_user` decision with
matching value-conflict evidence. A model that fails to propose the expected
call fails the run. The rates cover these fixed regression cases.

Active mode holds generated frames through the final review. The suite tracks
both delivered content gaps and internal commit gaps. The suite first warms
multi-request prefill with three distinct build queries and records those
timings separately. It then submits three peers during a request with at least 16,000 prompt and 512 generated tokens. Each
peer must finish before the long request and within 30 seconds. Both gaps
must stay below three seconds and policy evaluation below 1.5 seconds.
The p95 is the nearest rank across the four concurrent requests.

Each run writes `report.json`, `report.md`, test results and logs under a new
UTC directory in `/tmp/bigrabbit-continuous-reports` or `--report-dir`.
Reuse the reported seed count and starting seed to reproduce a run. Any gate
failure returns a nonzero exit code. Set PATH explicitly for cron.

The optional GPU workflow runs on the default branch only when repository
variable `ENABLE_SELF_HOSTED_GPU_CI` is `true`. Set `SAFETY_GPU` and
`SAFETY_MODEL` to the physical index and absolute checkpoint path. Provision
the Linux runner labeled `gpu` with the development and CUDA dependencies,
a compatible compiler, and `TORCH_CUDA_ARCH_LIST` for its GPU. The workflow
builds native extensions before running the suite and uploads only the two
summary files.

To check that Safety keeps its throughput under concurrent load, compare a server
without it against monitor and active mode. The command fails when the engine's
decode rate falls below `--min-ratio` (0.90) of Safety off at any concurrency.
`tests/integration/safety/test_commit_throughput.py` guards the CPU cost of a
24-request commit in the ordinary suite.

```bash
PYTHONPATH=python python -m scripts.safety_throughput --gpu 2 --concurrency 8 16 24 \
  --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --guard guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl --out throughput.json
```
