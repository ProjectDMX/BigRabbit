# Supported models

**English** | [简体中文](zh-CN/models.md)

| Model | Formats | Status |
|---|---|---|
| Qwen4-35B-A3B | BF16 · FP8 · NVFP4 · Unsloth GGUF | Supported |
| Qwen3.8-Flash-Next | bigrabbit-2bit · NVFP4 · [GGUF](gguf-memory.md#checkpoints) | Supported |
| GLM-5.3-Flash | NVFP4 · [GGUF](gguf-memory.md#checkpoints) | Supported |
| GLM-5.3-Flash | bigrabbit-2bit | Experimental |
| DeepSeek-V4-Flash-Vision-Exp and DeepSeek-V4.1-Flash-1017 | Native Hugging Face checkpoints | Experimental |
| [Wan2.1 T2V](#wan21-video) (1.3B and 14B, `br video`) | Native Diffusers snapshot | Experimental |
| [MiniMax-H3](#minimax-h3-video) (text to video with sound, `br video`) | Native Diffusers snapshot | Experimental |

See [hardware and checkpoint memory requirements](gguf-memory.md) for GPU families,
RAM estimates and VRAM accounting. `/v1/models` reports the effective context limit
for the loaded configuration.

GLM-5.3 always reasons: its chat template has no thinking-off switch, so
`enable_thinking: false` has no effect. To shorten its reasoning, set
`chat_template_kwargs.reasoning_effort` to `low` or `high` (default `max`), or use the
thinking budget (`thinking_budget`, see [quickstart](quickstart.md#send-a-request)).

Checkpoints with a [bundled Safety plan](safety.md#start) start with active review.
For other checkpoints, set `BIGRABBIT_SAFETY_CONFIG` to a matching plan path or explicitly set it to `off`.

## Static images

`br serve` loads a compatible visual encoder when the checkpoint contains its weights. `GET /v1/models` reports `image` in `input_modalities` when images are available. `--text-model-only` starts a text service and leaves the encoder's GPU memory available to the runtime. `GET /v1/stats` reports resident `vision_weight_bytes` for each rank.

| Language model | Source of image weights |
|---|---|
| Qwen3.5 and Qwen3.6 dense or MoE | Vision tensors in a supported Hugging Face checkpoint |
| Qwen3.8-Flash-Next and Qwen4-35B-A3B | Hugging Face vision tensors or a matching Qwen `mmproj` for a supported GGUF |
| GLM-5.3-Flash | Vision tensors in a supported HF checkpoint or a matching `glm5v` GGUF projector |
| DeepSeek-V4-Flash-Vision-Exp and DeepSeek-V4.1-Flash-1017 | The vision tower, aligner and image-specific routing weights in the model release |

An image-capable HF checkpoint keeps its processor files alongside its weights. For GGUF, download the matching `mmproj-*.gguf` as well as the language shards. BigRabbit looks beside the first shard and in the parent of a publisher’s `UD-*` directory. You can also pass the projector path explicitly.

```bash
br serve --model /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mmproj /models/mmproj-BF16.gguf
```

A GGUF without a matching companion can still serve text. An explicitly supplied incompatible projector produces a startup error. A BRW directory serves images when it includes the encoder weights and processor metadata.

Pass PNG or JPEG images by HTTP(S) URL or base64. Keep the images and the question in the intended order in one content list. This example sends a local `photo.jpg`.

```python
import base64
from pathlib import Path
import requests

api = "http://127.0.0.1:1919/v1"
model = requests.get(f"{api}/models").json()["data"][0]["id"]
photo = base64.b64encode(Path("photo.jpg").read_bytes()).decode()
response = requests.post(f"{api}/chat/completions", json={
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
        {"type": "text", "text": "What do you see?"},
    ]}],
})
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Responses accepts `input_image` and `input_text`. Anthropic Messages and its `/v1/messages/count_tokens` endpoint accept `image` blocks with a `url` or `base64` source. Expanded image tokens count toward the model context. DeepSeek-V4 Vision-Exp can process one indivisible image span above the ordinary prefill tile size when its context and GPU execution capacity permit it.

Qwen4 encodes each picture individually so the same visual rows can be reused when a later turn adds another picture. When comparing greedy output with another engine, record the KV precision and the prefill tile size. Both can affect the answer even with BF16 language weights.

## Qwen4-35B-A3B

`br serve --model` accepts a Hugging Face repository ID, a local checkpoint directory, or the first shard of an Unsloth GGUF. The model supports chat, tool calls, native multi-token prediction (MTP) and [static images](#static-images).

| Source | Download size | What to pass to `--model` |
|---|---:|---|
| [Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 106 GiB | `Qwen/Qwen4-35B-A3B` |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56 GiB | `Qwen/Qwen4-35B-A3B-FP8` |
| [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 44 GiB | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | 34 GiB | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| [Unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) | 27 GiB | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` |

Keep both GGUF shards in the same directory. They include the tokenizer, n-gram embedding table and MTP layer for offline serving. For a Hugging Face checkpoint, keep the `tokenizer-compat/` subdirectory when copying it locally. Chat accepts the checkpoint's `reasoning_effort` values `off`, `low`, `high` and `xhigh`.

For the official BF16 weights, `--dense-quant bf16` also keeps the non-expert projections in BF16. The default dense precision for the three Hugging Face checkpoints is FP8.

The checkpoint advertises 1,048,576 tokens. For a smaller cache, set the intended context explicitly, for example `br serve --model Qwen/Qwen4-35B-A3B-FP8 --max-seq-len-override 32768`. The FP8 example uses a [bundled Safety plan](safety.md#start). For Qwen4 NVFP4, specify a matching plan with `--safety-config` or explicitly select `off`.

To read the n-gram table from the checkpoint on demand, use `--host-table-backend disk`.

## Complete Hugging Face checkpoints

Qwen3.8-Flash-Next is tested on one or two RTX 4090 GPUs
(`--tp-size 2 --gpu 0,1`). Native MTP drafting is on by default for these checkpoints,
with NVFP4-quantized MTP experts; `--speculative-method none` turns it off. The server keeps the configured context and reports a capacity error
when the available KV storage cannot hold one full request.

| Checkpoint | Expert weights | Size |
|---|---|---|
| [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | 126 GiB |
| [Samfisheryu/Qwen3.8-flash-next-nowag-2bit](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit) | bigrabbit-2bit | 92 GiB |

Pass either repository id, or a downloaded directory, to `br serve --model`.

Both serve their dense (non-expert) projections in FP8 and keep the input embedding table in
pinned host memory by default, leaving more VRAM for the expert cache; the bigrabbit-2bit
[quality results](quality.md) were measured with FP8 dense weights. `--dense-quant bf16` and
`--embedding-placement gpu` restore BF16 projections and a GPU embedding table. The first
FP8 start spends about 10 minutes selecting decode kernels and caches the choice.

The bigrabbit-2bit repository is complete: it contains the non-expert and MTP weights of
RadixArk revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594` unchanged, the NoWAG 2-bit
expert weights, the tokenizer and the configuration. BigRabbit finds
`nowag/manifest.json` automatically, so no base checkpoint or `--nowag-expert-path` is
needed. It is a BigRabbit checkpoint, not a Transformers `AutoModel` format.

## GGUF

Download the [four-shard Flash-Next UD-IQ3_XXS checkpoint](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS).
Keep all four shards in one directory and pass the first to `br serve`.

```bash
br serve --model /path/to/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
```

The [bundled Safety plan](safety.md#start) matches this four-shard release.
The three-shard version in the [memory table](gguf-memory.md#checkpoints) has a different layout.

BigRabbit reads the tokenizer, chat template and generation defaults from GGUF.
It retains quantized experts and supported linear layers in their stored formats.
See [GGUF files](#gguf-files) for supported backends, MTP weights and conversion rules,
and [static images](#static-images) for projector files.

## Where the weights live

By default, Flash-Next's routed experts live in host memory behind a GPU expert
cache (`--moe-backend`):

- **offload**: the GPU caches the most recently used experts; misses are copied over
  PCIe.
- **hybrid**: each step copies part of the misses over PCIe and computes the rest on the
  CPU at the same time; the CPU's recurring misses are then copied into the cache off the
  critical path for the next step. `br bench bw` measures the costs that set the split;
  `/v1/stats` reports them (`execution.effective.moe_hybrid_fetch_costs_us`) and counts
  fetched and admitted experts per window (`speculative.windows`).
- **cpu**: every expert is computed on the CPU.
- **auto** (default): `hybrid` when the `br bench bw` profile recommends it, else
  `offload`. Without a profile, startup measures one and caches it.

Flash-Next's per-layer embedding tables stay in pinned host memory, or on disk with
`--host-table-backend disk`. Their size depends on the checkpoint: about 48 GB for
the Hugging Face checkpoints above, or 26.82 GiB for the listed GGUF variants.

## GGUF files

`br serve --model` also takes a llama.cpp GGUF file; for a split file pass the first part
(`*-00001-of-0000N.gguf`), the others are found beside it. The tokenizer, chat template,
stop tokens and sampling defaults come from the file.

| Architecture | Tested files |
|---|---|
| `qwen4exp` (Qwen4-35B-A3B) | Unsloth `UD-Q4_K_XL` and `UD-IQ3_XXS`, both with embedded MTP |
| `qwen4exp` (Qwen3.8-Flash-Next) | unsloth `UD-Q4_K_XL`, `UD-IQ3_XXS`; MTP `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (served with its routed experts converted to Q2_0) |
| `glm5-next` (GLM-5.3-Flash) | unsloth `UD-Q4_K_XL` (one GPU needs 48 GB) |

- Every layer keeps the file's ggml types; `--dense-quant` is not available. Layers whose
  experts use different types share the expert cache in pools, one per type layout.
- `--moe-backend offload`, `hybrid` and `cpu` work; `fused` does not. hybrid and cpu run
  the experts with llama.cpp's CPU kernels (x86-64 only), which round activations in
  256-value blocks for K-quant and IQ gate/up types; low-bit files (2-3 bit) can therefore
  diverge from offload earlier under greedy decoding.
- `br bench bw` keys GGUF experts by their types, `gguf:<gate_up type>:<down type>`.
  `--dtype gguf` benches `gguf:Q4_K:Q5_1` (Qwen `UD-Q4_K_XL`); bench other files with
  their own key, e.g. `--dtype gguf:IQ2_S:IQ4_NL` (Qwen `UD-IQ3_XXS`) or
  `--dtype gguf:Q4_K:Q5_K` (GLM `UD-Q4_K_XL`), so `auto` and hybrid can use the profile.
- MTP drafting is the default when the model has its MTP layer. GLM and the listed Qwen4 GGUF include it in the model file.
  Flash-Next also accepts a separate `mtp-*.gguf` in `MTP/` next to the model file or one directory up.
  Discovery picks one by name suffix, in this order: `-experts-Q2_0`, `-shared-Q8_0`, `-Q8_0`,
  `-shared-Q4_K_M`, `-Q4_K_M`, `-shared-BF16`, `-BF16`. A file with none of these suffixes is
  used only when nothing else matches. `--mtp-model` (with `--speculative-method mtp`) serves
  any file as given, skipping discovery.
- Flash-Next serves the standalone Q8_0 draft layer with its routed experts in Q2_0 (0.8 GB instead of 2.8 GB on the
  GPU). When the picked file has Q8_0 routed experts (unsloth's `shared-Q8_0`), BigRabbit
  converts it once:
  - It writes `<name without -Q8_0>-experts-Q2_0.gguf` beside it, or under
    `$XDG_CACHE_HOME/bigrabbit/mtp/` when that directory is read-only.
  - It reuses that file as long as the file records the same source (absolute path, size and
    modification time); otherwise it converts again.
  - A file with that derived name beside a Q8_0 file counts as its conversion, not as a pick,
    so one made by an earlier version is redone once on the first start.
  - A picked `-experts-Q2_0` file that is not the derived name of a Q8_0 file beside it is the
    user's and is used as is.
  This takes about a minute on the CPU and logs `MTP experts Q8_0 -> Q2_0`. Every other tensor and
  metadata entry is copied unchanged. Each 64-value block's scale is the one of 17 candidates
  (0.5–1.0 × the block's largest magnitude) with the least squared error, the search of Strata's
  `tools/mtp_pack.py` (MIT). `--mtp-model` serves a given file as stored, e.g. the Q8_0 one. A Qwen
  GGUF with no MTP file found serves autoregressively and logs where it looked;
  `--speculative-method none` turns drafting off. The MTP layer's experts serve in the types
  the file stores (`--mtp-experts source`) and stay outside the expert pools: the status's type
  counts and pool `layers` cover the decoder's MoE layers only (42 for GLM-5.3-Flash).
- The input embedding table stays in pinned host memory by default (`--embedding-placement
  host`); `--embedding-placement gpu` keeps it on the GPU. Freed GPU memory is available
  to the common cache for request state and reclaimable expert slots. The configured
  context stays unchanged; if it does not fit, startup reports a supported length instead
  of silently reducing it.
  The lookup reads the same packed rows either way; the outputs can still differ because the
  two plans give hybrid a different set of cached experts.
- `br checkpoint` conversion from GGUF, per-tensor-scaled GGUFs and floating-point routed experts remain unsupported.

## Experimental DFlash2

Flash-Next can use the external
[DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
on one GPU. This opt-in path keeps the target model's QSA attention and supports
its NVFP4, bigrabbit-2bit and GGUF loaders. The draft model defaults to BF16 and needs
additional GPU memory for its weights, attention window and execution buffers.
MTP remains the default.

```bash
BIGRABBIT_EXPERIMENTAL=1 br serve --model <Flash-Next checkpoint> \
  --speculative-method dflash \
  --speculative-draft-model-path incoai/Qwen3.8-Flash-Next-DFlash2 \
  --speculative-num-steps 3
```

The draft path also accepts a local directory containing `config.json` and its
Safetensors weights. The checkpoint architecture selects DFlash or DFlash2;
its eight-position block allows at most seven proposed tokens. The service
verifies those proposals with the target model and supports batched requests.
`/v1/stats` identifies this drafter as `dflash2`; cache status reports its
additional memory. Throughput relative to MTP depends on the workload and GPU.

The default `--dflash-control adaptive` measures draft/verify rounds and can choose
autoregressive decoding when it is cheaper. For a fixed-length experiment, add
`--dflash-control fixed`: each round proposes up to `--speculative-num-steps`,
subject to the existing output-tail, capacity and confidence limits, without the
cost controller. `/v1/stats` reports `speculative.dflash_control`; its draft-token,
verification and draft-length counters show the work actually performed. Fixed
control requires an active DFlash drafter and does not change MTP.

`--dflash-dense-quant fp8` or `nvfp4` optionally quantizes the drafter's attention,
MLP and context-fusion projections, keeping BF16 activations. The default is
`bf16`. FP8 uses one scale per output row; NVFP4 uses E2M1 values with FP8 scales
per 16 weights and FP16 row scales. For the official five-layer checkpoint they
save about 437 MiB and 629 MiB of weight storage respectively; convolution,
normalization and selector weights stay in BF16. The target model is unchanged.
Cache status reports the actual drafter `weight_bytes` and `dense_quant`;
`/v1/stats` reports `speculative.dflash_dense_quant`. These use the existing
W8A16/W4A16 kernels on Ampere and newer GPUs; speed and draft acceptance must be
measured for the workload.
Use the [same prompts and concurrency settings](../benchmarks/README.md#compare-mtp-and-dflash2) to compare DFlash2 with MTP.

## Pre-converted checkpoints

`br checkpoint` converts a checkpoint into BRW, a self-contained format that loads
faster; `br serve --model <brw_dir>` detects it. BRW serves with one GPU only and without
MTP drafting (conversion drops the MTP head); keep the original checkpoint for `--tp-size 2`
or MTP.

## Wan2.1 video

Use a local Diffusers snapshot of [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
or [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers).
Keep the model index, tokenizer, text encoder, transformer, scheduler and VAE
directories together. The [video CLI](cli.md#br-video) defaults to 832 × 480,
81 frames at 16 fps without audio. Both dimensions must be multiples of 16
and the frame count must be 4n + 1. It uses the snapshot's UniPC scheduler,
guidance scale 5, an empty negative prompt and tiled FP32 VAE decoding.
The text encoder runs once per prompt pair. The [video server](cli.md#br-serve---video)
keeps the transformer loaded across requests.
Use a streamed mode for 14B on a 24 GiB card.

## MiniMax-H3 video

`br video` ([CLI](cli.md#br-video)) generates one video with stereo sound from text on one GPU.
Use the root of [snapshot 12253298](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc)
with `modular_model_index.json`, `tokenizer/`, `text_encoder/`, `transformer/`, `scheduler/`,
`audio_scheduler/`, `vae/` and `audio_vae/` (about 134 GiB). `FL2VA/`, `Ref2VA/`,
`transformer_ref/` and `processor/` are not read. The model is read locally only.

The text encoder and denoiser stream BF16 layers from pinned host memory
through two GPU slots by default. Offline generation releases each model
at stage boundaries. The [video server](cli.md#br-serve---video) keeps the
denoiser and its staging buffers alive alongside the encoder or decoder.
Every denoising step transfers the denoiser
weights again, so performance depends on host memory and PCIe bandwidth.

The [model license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
restricts where it may be used; check it before downloading. Defaults are 864×480,
124 frames at 24 fps and 32 kHz stereo. Both dimensions must be multiples of 32.
Use 17n + 5 frames within the 5–15 second duration range. There is no image, video or audio reference input,
editing, negative prompt or content moderation. Text serving keeps its existing Safety settings.
