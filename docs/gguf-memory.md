# GGUF checkpoints & hardware

**English** | [简体中文](zh-CN/gguf-memory.md)

Choose a checkpoint by available **host RAM and per-GPU VRAM**. They serve different
purposes: expert weights stay in host RAM, while the GPU holds working weights,
expert caches and request state. Adding VRAM does not subtract the same amount from RAM.

## Checkpoints

All sizes are **GiB (2³⁰ bytes)**. These calculations use the actual tensor types and
shapes in each checkpoint, including mixed precision within a quantization variant.

| Model | GGUF checkpoint | Download | Model-data RAM floor | RAM with fully merged expert layouts |
|---|---|---:|---:|---:|
| Qwen3.8-Flash-Next | [GSQ-RCO IQ2_XS](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ2_XS) | 63.35 | **33.27** | 35.08 |
| Qwen3.8-Flash-Next | [UD-IQ3_XXS, three shards](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f4286609079916ed607e9516f511070ab987430d/UD-IQ3_XXS) | 76.33 | **45.73** | 54.57 |
| Qwen3.8-Flash-Next | [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL) | 103.69 | **72.57** | 92.28 |
| GLM-5.3-Flash | [UD-Q4_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-Q4_K_XL) | 185.99 | **174.59** | 209.44 |

For the [bundled Flash-Next IQ3 Safety plan](safety.md#start), download the
[four-shard version](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS) (77.88 GiB).
The memory estimates here apply only to the three-shard IQ3 version.

The RAM floor counts the padded expert banks and retained loading buffer, with
different expert layouts kept separate. Sharing one cache across layouts requires
wider storage slots and can increase host RAM to the last column. The cache plan
determines the actual allocation.

These are **model-data lower bounds**, before loading peaks, the runtime and the OS.
The calculation assumes one GPU, MTP off (`--speculative-method none`), input
embeddings on the GPU, no host prefix cache (its budget is set by `--prefix-cache-host-gib`, see
[cli.md](cli.md)), and
Flash-Next's per-layer embedding tables on SSD (`--host-table-backend disk`). Keeping
those tables in pinned RAM adds **26.82 GiB** for each listed Qwen checkpoint. Host prefix
caching adds its configured budget. The download includes all shards; Qwen's
optional Q8_0 MTP sidecar adds **2.60 GiB** of disk space, and the Q2_0-expert copy made from it
on the first start adds **0.76 GiB**. GLM's MTP weights are
already included in its download.

Download every shard of the chosen variant into the same directory, then pass the
first shard to BigRabbit; no conversion is needed. See [GGUF loading](models.md#gguf).

## Minimum VRAM

There is a theoretical requirement for each configuration:

```text
VRAM ≥ resident weights + expert cache + request state
       + execution workspace + CUDA graphs + driver/library allocations
```

MTP adds draft-model weights and state. Longer contexts and more simultaneous
requests add request state; startup and calibration peaks must also fit.

For one GPU with MTP off, the smallest wave expert cache holds one layer's expert
count in a shared pool. Its weight-and-cache components are:

| Checkpoint | Resident weights, at least | Expert cache | Subtotal, at least | Matching model-data RAM |
|---|---:|---:|---:|---:|
| Qwen GSQ-RCO IQ2_XS | 3.50 | 0.73 | **4.22** | 35.08 |
| Qwen UD-IQ3_XXS (three shards) | 4.07 | 1.13 | **5.19** | 54.57 |
| Qwen UD-Q4_K_XL | 4.98 | 1.91 | **6.89** | 92.28 |
| GLM UD-Q4_K_XL | 9.08 | 4.94 | **14.02** | 209.44 |

These subtotals exclude request state and execution costs, so they are **not
minimum GPU capacities for a running server**. The RAM column uses the same merged
layout as the small GPU cache. Moving input embeddings to host RAM reduces these
GPU subtotals by approximately 0.31 / 0.49 / 0.63 / 0.63 GiB respectively and adds that
amount to host RAM.

Automatic startup reserves a larger expert cache to overlap work, so the default
command needs more than the small-cache configuration above. Multi-GPU capacity
is assessed per device because some allocations are replicated.

**Validated capacity examples:** Qwen GGUF on an RTX 4090 (24 GB), and GLM GGUF on
an RTX A6000 (48 GB). These establish working configurations, not the smallest
possible devices. A full startup-and-generation minimum has not been measured.

## Supported GPUs

**Linux x86_64, NVIDIA Ampere or newer, CUDA 13 and driver r580+.** The host CPU
needs AVX2; AVX-512 is optional. See [installation requirements](install.md#requirements).

| Architecture | Build target | GPU families / examples |
|---|---|---|
| Ampere | `sm_80`, `sm_86` | GeForce RTX 30; RTX A6000/A5000/A4000; A100/A30/A10/A40 |
| Ada Lovelace | `sm_89` | GeForce RTX 40; RTX 6000 Ada; L4/L40/L40S |
| Hopper | `sm_90` | H100/H200 |
| Blackwell | `sm_100`, `sm_120` | GeForce RTX 50; RTX PRO Blackwell; B200 |

These are architecture build targets; release validation covers RTX 4090 and RTX
A6000. A card also needs enough VRAM for the selected configuration. RTX 20 and T4
are outside this release's support range. Architecture names and compute
capabilities follow [NVIDIA's GPU table](https://developer.nvidia.com/cuda/gpus).

## Calculation details

The [byte counts](data/gguf-memory.csv) use the tensor types and shapes in
each GGUF header. Host estimates include slot alignment, page rounding and the
reader buffer. GPU estimates include expanded tensors at BF16 or higher precision
and aligned expert slots before device allocation rounding.

These are estimates for the listed files. The ISTA IQ2_XS row is the GGUF
baseline in the [quality comparison](quality.md).
