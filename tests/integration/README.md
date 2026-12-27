# Integration tests

Run one suite at a time from the repository root. These checks exercise public
interfaces. Some need a dedicated server, a model or a GPU. They are excluded
from the default [regression run](../README.md).

| Suite | Entry point | Requirements |
| --- | --- | --- |
| [Components](component_contracts/README.md) | `python -m pytest tests/integration/component_contracts` | PyTorch, Triton and native extensions |
| [Qwen4](qwen4_a3b/README.md) | `python tests/integration/qwen4_a3b/accept.py --help` | HTTP server for generation |
| [ReplaySSM](replayssm_default/README.md) | `python tests/integration/replayssm_default/numerical.py --help` | CUDA for numerical comparisons |
| [Batch recovery](#batch-recovery-after-gpu-memory-exhaustion) | [HTTP checks](request_memory/test_oom_recovery.py) | Dedicated 24 GiB GPU and Qwen4 |
| [Safety](safety/) | `python -m pytest tests/integration/safety` | CPU subset in CI, additional GPU and model cases |
| [Serving metrics](serving_metrics/) | `python -m pytest tests/integration/serving_metrics` | Dedicated server or local checkpoint |
| [Static images](static_images/README.md) | `python -m pytest tests/integration/static_images/api_cases.py` | Vision-capable server, Pillow and requests |

## Serving metrics

For an existing server, specify the configurations you have started. The suite
uses only the supplied servers if any URL is set. For example, to check a server
with cache reporting enabled and Safety off:

```bash
BR_METRICS_URL_REPORT=http://127.0.0.1:1919 python -m pytest tests/integration/serving_metrics
```

For automatic startup, use a local Qwen4-35B-A3B checkpoint and select a free GPU.
`BR_METRICS_GPU` indexes the visible devices. For example, with `CUDA_VISIBLE_DEVICES=2`
the first visible device has index 0.

```bash
BR_METRICS_MODEL=/path/to/checkpoint BR_METRICS_GPU=0 python -m pytest tests/integration/serving_metrics
```

Set `BR_METRICS_PACKAGE` and `BR_METRICS_PYTHON` to test another checkout's Python source
directory and interpreter. See the [configuration options](serving_metrics/conftest.py)
and [metric definitions](../../docs/monitoring.md).

## Safety

See the [Safety guide](../../docs/safety.md) for plans and policies.
For interactive checks, see [DSH Web](safety/DSH_WEB.md) and
[streaming decisions](safety/STREAM_DECISIONS.md).

## Batch recovery after GPU memory exhaustion

Use a dedicated 24 GiB GPU and a local Qwen4-35B-A3B UD-Q4_K_XL checkpoint.
The client arms a single allocation failure. The test server asks its active
allocator for 64 GiB instead of the selected tensor. The fixture runs only
when its directory is on the server's Python path and the marker is configured.

From the repository root, set these variables in both terminals. Use a fresh
marker path outside the checkout.

```bash
export BIGRABBIT_URL=http://127.0.0.1:1919
export BIGRABBIT_OOM_FLAG="${TMPDIR:-/tmp}/bigrabbit-oom-$USER"
```

Start the server in the first terminal. Set `MODEL` to the first GGUF shard
and `MMPROJ` to the BF16 projector. The 64th large allocation interrupts an
active prefill after earlier layers have run.

```bash
BIGRABBIT_OOM_NTH=64 PYTHONPATH="$PWD/tests/integration/request_memory/fixture:$PWD/python" \
python -m bigrabbit.cli serve --model-path "$MODEL" --mmproj "$MMPROJ" \
  --safety-config off --moe-backend hybrid --speculative-method mtp \
  --speculative-num-steps 3 --max-running-requests 16 --kv-placement overflow \
  --max-seq-len-override 1048576 --prefill-layer-group-size 1 \
  --prefix-cache-policy continuation --prefix-cache-host-gib 32 --enable-special-token-ckpt
```

Run the HTTP checks in the second terminal. Each failed generation
must return an explicit error. The original server must release the prefill
memory and serve a retry.

```bash
cd tests/integration/request_memory
python -m pytest -q test_oom_recovery.py
```

Repeat the HTTP checks with `BIGRABBIT_OOM_TVM=1` on the server command to
exercise allocation through TVM FFI. This compiles a small C++ test module at
startup. It requests the same 64 GiB through the allocator used by native
operators, which can surface a different Python exception.

For an interruption during decode, restart the server with the options below
in place of the corresponding options above. A captured graph can finish the
entire response without calling the allocator. Eager decode lets the client
trigger a failure after it receives tokens and observes a second request waiting.

```bash
--batching-policy legacy --speculative-method none --speculative-num-steps 0 \
--cuda-graph-max-bs 0 --max-running-requests 1 --concurrency-control off \
--prefill-ahead off --kv-placement tiered --max-seq-len-override 131072 --max-prefill-length 2048
```

From the same client directory, run `python decode_oom.py --queued-peer`.
The queued request and a fresh attempt at the interrupted request must both succeed.
