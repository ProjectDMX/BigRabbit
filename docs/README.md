# BigRabbit documentation

**English** | [简体中文](zh-CN/README.md)

## Run a server

| Task | Guide |
| --- | --- |
| Install the CLI or build from source | [Installation](install.md) |
| Run on Windows 11 with an NVIDIA GPU | [PowerShell and WSL2](windows.md) |
| Start a server and send your first request | [Quick start](quickstart.md) |
| Choose a checkpoint or serve images | [Models](models.md) · [GGUF memory requirements](gguf-memory.md) |
| Generate video locally | [Sample, benchmarks and commands](video.md) |
| See what the model pays attention to | [Model Inspection](model-inspection.md) |
| Read hidden states, attention and logits | [DMI guide](dmi.md) · [Scoring and plugins](logit-readouts.md) |
| Build a custom model inspection | [DMI extension contract](dmi-extensions.md) · [Probe and listener](examples/inspection/) · [HTTP plugin](examples/topk/) |
| Configure probes, policies and tool approval | [Safety](safety.md) |
| Connect a coding agent | [Launch an agent](cli.md#br-launch) · [DSH Web](cli.md#dsh) · [Web search](cli.md#web-tools) |
| Inspect latency, throughput and memory | [Monitoring](monitoring.md) · [CLI reference](cli.md) |

## Performance and quality

- [Agent workloads](performance.md#agent-workloads) covers concurrent coding sessions and an eight-agent replay.
- [Serving performance](performance.md#sustained-throughput) compares concurrent throughput and single-request speeds.
- [Quantization quality](quality.md) compares expert memory use and scores across six benchmarks, and documents the [automated build regression gate](quality.md#automated-build-regression-gate).

## Development

- [How a request runs](engine.md) · [ReplaySSM](replayssm.md) · [Runtime source](../python/bigrabbit/)
- [Build precompiled kernels](../packages/kernel-cache/README.md)
- [Run tests](../tests/README.md) · [Measure performance](../benchmarks/README.md)
