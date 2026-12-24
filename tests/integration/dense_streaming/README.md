# Dense layer streaming

Black-box checks of `--stream-layers N` / `LLM(stream_layers=N)`: greedy tokens equal the
resident run (N = 0), `/v1/stats` reports `execution.resources.dense_stream` with the sizes the
checkpoint implies, unsupported settings fail before the weights load, and N = 0 matches the
build before the feature. The CPU cases (config field, flag, negative values) are in the default
suite at [`tests/weight_streaming/test_dense_stream_config.py`](../../weight_streaming/test_dense_stream_config.py).

Every model case runs in a fresh process on the GPU named by `BIGRABBIT_TEST_GPU` (an
`nvidia-smi` index); without it, and without the checkpoint a case needs, the case skips.
Expected sizes are computed from the checkpoint's safetensors headers.

| Variable | Checkpoint |
| --- | --- |
| `BIGRABBIT_TEST_QWEN35_MODEL` | Qwen3.5-0.8B BF16 Hugging Face directory (24 layers) |
| `BIGRABBIT_DS_4B` | Qwen3.5-4B BF16 Hugging Face directory (32 layers, two shards) |
| `BIGRABBIT_DS_27B` | Qwen3.5-27B BF16 Hugging Face directory (64 layers) |
| `BIGRABBIT_DS_BRW` | Qwen3.5-0.8B BRW directory, for the rejection case |
| `BIGRABBIT_DS_MOE_MODEL` | A supported MoE checkpoint (for example the Qwen3.8-Flash-Next GGUF first shard), for the rejection case |
| `BIGRABBIT_DS_BASELINE_PYTHON` | `python/` of a built checkout of the commit before the feature, for `test_ds_default.py` |
| `BIGRABBIT_DS_TP_GPUS` | Two free GPUs, e.g. `0,1`, for the tensor-parallel rejection |

```bash
export PYTHONPATH=python BIGRABBIT_TEST_GPU=0 BIGRABBIT_TEST_QWEN35_MODEL=... BIGRABBIT_DS_4B=...
python -m pytest tests/integration/dense_streaming --ignore=tests/integration/dense_streaming/test_ds_27b.py
BIGRABBIT_DS_27B=... python -m pytest tests/integration/dense_streaming/test_ds_27b.py
```

| File | Needs | Covers |
| --- | --- | --- |
| `test_ds_dense_stream.py` | GPU | `DenseStream` directly: views, shape checks, sizes, repeated passes, a raising layer |
| `test_ds_parity_08b.py` | 0.8B, ~4 GiB | Token parity for N = 1, 2, 5, 24; memory freed at N = 24; N = 25 rejected |
| `test_ds_parity_4b.py` | 4B, ~12 GiB | Cross-shard N = 8 and all-streamed N = 32: chunked prefill, long decode, two requests, images, Safety |
| `test_ds_rejections.py` | 4B, BRW, MoE | Each unsupported setting fails with its reason before the weights load |
| `test_ds_server.py` | 0.8B, 4B | `br serve`: `dense_stream` statistics, unchanged settings, parity across a client disconnect |
| `test_ds_shell.py` | 0.8B, ~3 GiB | `br shell --model` and `br serve --shell-mode`: start and answer with N = 5 and graphs off, refuse graphs left on; N = 0 unchanged |
| `test_ds_default.py` | 0.8B, baseline | N = 0 tokens and device memory equal the base build |
| `test_ds_27b.py` | 27B, 24 GiB GPU, ~75 GiB RAM | The 52-layer target command serves real requests |
