# Integration tests

Run one suite at a time from the repository root. These checks exercise public
interfaces. Some need a dedicated server, a model or a GPU. They are excluded
from the default [regression run](../README.md).

| Suite | Entry point | Requirements |
| --- | --- | --- |
| [MiniMax H3 video](#minimax-h3-video) | `python -m pytest tests/integration/minimax_h3` | `bigrabbit[video]`, local MiniMax-H3 snapshot, one GPU |
| [Components](component_contracts/README.md) | `python -m pytest tests/integration/component_contracts` | PyTorch, Triton and native extensions |
| [Dense streaming](dense_streaming/README.md) | `python -m pytest tests/integration/dense_streaming` | GPU and Qwen3.5 checkpoints |
| [Qwen4](qwen4_a3b/README.md) | `python tests/integration/qwen4_a3b/accept.py --help` | HTTP server for generation |
| [ReplaySSM](replayssm_default/README.md) | `python tests/integration/replayssm_default/numerical.py --help` | CUDA for numerical comparisons |
| [Safety](safety/) | `python -m pytest tests/integration/safety` | CPU subset in CI, additional GPU and model cases |
| [Serving metrics](serving_metrics/) | `python -m pytest tests/integration/serving_metrics` | Dedicated server or local checkpoint |
| [Static images](static_images/README.md) | `python -m pytest tests/integration/static_images/api_cases.py` | Vision-capable server, Pillow and requests |

## MiniMax H3 video

`br video` against the real snapshot: generation at 2 and 50 steps checked with
PyAV, missing component directories and shards, and incomplete tokenizers. The
model is used through a symlink view, so nothing is copied or modified. Run in
this order; each generation writes its MP4 and a JSON of GPU memory, host
memory and total time to `BR_VIDEO_RESULTS_DIR`.

```bash
export BR_VIDEO_PYTHON=/path/to/video-env/bin/python BR_VIDEO_MODEL=/path/to/MiniMax-H3 BR_VIDEO_GPU=0
export BR_VIDEO_RESULTS_DIR=/path/to/results
python -m pytest tests/integration/minimax_h3 -k two_steps
python -m pytest tests/integration/minimax_h3 -k "components or tokenizer"
python -m pytest tests/integration/minimax_h3 -k fifty
```

`BR_VIDEO_GPU` is an `nvidia-smi` index. The CPU cases (arguments and the
missing-extra hint) live in [tests/video](../video/) and run in the default
regression; set `BR_VIDEO_PYTHON` there too to include the cases that need the
extra.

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
