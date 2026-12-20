# Integration tests

Run one suite at a time from the repository root. These checks exercise public
interfaces. Some need a dedicated server, a model or a GPU. They are excluded
from the default [regression run](../README.md).

| Suite | Entry point | Requirements |
| --- | --- | --- |
| [Components](component_contracts/README.md) | `python -m pytest tests/integration/component_contracts` | PyTorch, Triton and native extensions |
| [Qwen4](qwen4_a3b/README.md) | `python tests/integration/qwen4_a3b/accept.py --help` | HTTP server for generation |
| [ReplaySSM](replayssm_default/README.md) | `python tests/integration/replayssm_default/numerical.py --help` | CUDA for numerical comparisons |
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
