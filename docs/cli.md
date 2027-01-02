# CLI reference

**English** | [简体中文](zh-CN/cli.md)

```
br <command> [args]
```

| Command | Purpose |
|---|---|
| [`br start`](#br-start) | Choose a model, start a local server and open DSH Web |
| `br serve` | Start the API server (OpenAI `/v1/*`, Anthropic `/v1/messages`, Responses) |
| `br prepare-dense` | Prepare FP8 dense kernels using serving options, then exit; [cache reuse](install.md#install-from-source) |
| `br shell` | Chat with a server in the terminal |
| `br ctl` | Query and manage a running server over HTTP |
| `br monitor` | Watch a running server in a read-only full-screen view; see [monitoring](monitoring.md#br-monitor) |
| `br daemon` | Keep a `br serve` process running under a lightweight supervisor |
| `br launch` | Configure and launch a coding agent against a server |
| `br checkpoint` | Convert a Hugging Face checkpoint to the BRW fast-load format |
| `br bench bw` | Measure CPU vs PCIe bandwidth to choose the MoE backend |
| `br serve --video` | Keep a single-GPU video worker running for repeated HTTP requests |
| `br video`, `br generate` | Generate MP4 or WebM with Wan2.1 or MiniMax-H3 on one GPU |

`br --version` prints the installed version. Every command supports `--help`.

## br start

Use `br start --plan` to preview a model without disabling Safety. Before startup, BigRabbit
checks visible GPUs, driver and GPU support, and space for downloads. File size is a guide
to host memory use. Weights can live in RAM, and VRAM use varies with context and concurrency.

Reserve two consecutive ports for a new server. With `--port 1919`, the API uses 1919 and
the engine uses 1920 for communication. The daemon uses 1900 by default.

After an upgrade or a change to GPU visibility, the launcher refreshes only its own idle
local daemon. If you started the daemon manually, restart it in its original terminal
once all work is done. `br daemon stop` stops the model and leaves the daemon running.
If BigRabbit cannot verify an older model's launch settings, it leaves the process
running and asks you to restart it before reconnecting.

Choose a model and press **Enter** to see its versions. Local weights come first.
Press **Enter** again to start the highlighted version. **Esc** goes back one
level. The picker follows the terminal’s foreground and background colors,
including changes while it is open.

For example, Qwen4 FP8 shows **On** because it has a bundled Safety plan.

- **S** toggles Safety for the highlighted version. Matching checkpoints use
  [bundled Safety](safety.md#start) by default. If you see **No matching plan**,
  you can still preview with `--plan`. Before starting, press **Tab** to supply
  a plan or **S** to explicitly disable Safety.
- **Tab** opens advanced settings. **Esc** applies them and returns to the list.
- **Local files or Hub ID** accepts a local directory, a first GGUF shard or
  a Hugging Face checkpoint ID. Paths used successfully are remembered.

Keep the original GGUF filenames in `--model-dir` or its quantization
subdirectory, such as `UD-Q4_K_XL/`. The picker also checks the Hugging Face
cache. It combines shards from the same release and downloads only the missing
ones. If shards are spread across directories, the launcher links them under
`.bigrabbit/` in the cache and reuses local projectors and MTP files.
The list shows estimates. Use `--plan` to check the remaining download.

```bash
br start --plan                            # preview the download and hardware
br start --choose --plan                   # browse without downloading or serving
br start --no-dsh                          # serve only, without Node or DSH
br start --choose                          # choose a different model or settings
br start --model ./weights --safety-config ./plan.json --yes
br daemon status
br daemon stop
```

| Option | Effect |
|---|---|
| `--plan` | Print the plan without fetching weights or starting processes. Online previews query Hub metadata. |
| `-y`, `--yes` | Accept downloads without prompting. Uses the saved selection or the recommended model on first use. |
| `--model-dir DIR` | Store Hub downloads in this cache directory. Pass an existing checkpoint to `--model` instead. |
| `--gpu 0,1` | Use both GPUs in the specified order. One index or GPU UUID selects a single card. |
| `--context N`, `--kv-dtype auto/bf16/int8` | Override the model's context limit or the automatic KV format. |
| `--port N` | Local API port, default 1919. |
| `--no-open` | Start DSH Web and print the local link without opening a browser. |

The launcher saves the last successful selection to `~/.bigrabbit/start.json`
under `BIGRABBIT_HOME`. It reuses the same [daemon](#br-daemon) and matching
server. Stop the running model before changing its settings. Leaving DSH keeps
the server available to other clients. Use `br daemon logs` to inspect loading
or startup failures. To attach to a separately started `br serve`, use
`br launch dsh`.

## br serve

```bash
br serve --model <path-or-hf-id> [options]
```

Precision, attention backend, MoE backend, expert
cache size, KV capacity, CUDA-graph sizes, batching policy and the tool-call/reasoning
parsers all resolve from the checkpoint and the GPU. What was requested and what was
resolved, with the reason for any fallback, appears under `execution` in `GET /v1/stats`;
see [runtime statistics](monitoring.md) for every field. See [API behaviour](#api-behaviour)
for supported request options.

Flash-Next 2-bit uses [bundled Safety](safety.md#start) at the default precision.
Flash-Next NVFP4 and BRW have no bundled plan. Replace `./plan.json` with the path to a plan for your checkpoint and precision.
Use `--safety-config off` only if you want to disable Safety monitoring and review.

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit --speculative-method none
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config ./plan.json
```

### Model

| Flag | Default | Meaning |
|---|---|---|
| `--model`, `--model-path` | required | Local directory, Hugging Face repo id, a BRW directory (detected automatically), or a GGUF file (the first part of a split file; see [models.md](models.md#gguf-files)) |
| `--safety-config FILE or off` | `BIGRABBIT_SAFETY_CONFIG`, then a matching bundled plan | Select a [Safety plan](safety.md#start) or disable monitoring. Startup stops if no plan matches. |
| `--served-model-name` | basename of `--model` | Model id reported by `/v1/models` |
| `--model-source` | huggingface | Where a repo id is downloaded from: `huggingface` or `modelscope` |
| `--dtype` | auto | Activation and weight dtype: `auto`, `bfloat16`, `float16`, `float32`. Native MTP needs `bfloat16`: with another resolved dtype (also `auto` on an FP16 checkpoint) startup fails until you pass `--dtype bfloat16` or `--speculative-method none` |
| `--stream-backend {pinned,disk}` | pinned | Source for streamed layers. The disk backend reads the selected matrices from safetensors each forward and requires a positive `--stream-layers`. |
| `--stream-layers N` | 0 | Stream the last N dense Qwen3.5 decoder layers on each forward. Requires a single GPU, unquantized BF16 safetensors, BF16 compute, `--dense-quant auto`, speculative decoding off and `--cuda-graph-max-bs 0`. See [dense streaming](engine.md#dense-layer-streaming). |
| `--dense-split` | auto | Run a dense GGUF model on a GPU too small for it: part of every feed-forward stays in pinned host memory. `COPY+CPU`, for example `5+10`, counts groups of 256 channels per feed-forward: each step copies COPY groups to the GPU and has the CPU compute CPU groups. Steps with many tokens copy all of them; the row count comes from the CPU and PCIe speeds, measured at startup in about 5 s. `auto` moves only what the start is short of and nothing when the model fits. What it moves is on the GPU as well while requests leave room for it: whole layers leave when requests need the memory and return when it is free. A split set by hand stays in host memory. `0+0` turns it off. Requires a single GPU. Supported: [Muse Glimmer 1.5 GGUF](models.md#muse-glimmer-15-30b) |
| `--dense-quant` | auto | Dense (non-expert) projections: `auto` is `fp8` for BF16 projections whose checkpoint reader applies the dense plan (the Qwen4-35B-A3B and Qwen3.8-Flash-Next Hugging Face checkpoints), else it follows the checkpoint (a BRW's recorded precision, a GGUF's file types); `bf16` keeps BF16, `fp8` stores FP8 E4M3 with a per-output-row scale and runs W8A16. Independent of the expert format. Run `br prepare-dense` before serving to compile and select kernels; `br serve` automatically prepares any missing choices ([install](install.md)) |
| `--embedding-placement` | host when supported, else gpu | `host` keeps the input embedding table as its exact rows (BF16, or a GGUF's packed rows) in pinned host memory; the GPU still performs the lookup. It needs an ordinary BF16 or GGUF token embedding and an output head that is not tied to it; without one the default is gpu |
| `--host-table-backend` | pinned | Qwen4 and Flash-Next per-layer embedding tables. `pinned` keeps rows in host memory. `disk` reads the rows each batch needs from the checkpoint |
| `--text-model-only` | off | Load only language weights and reject image requests. When enabled, the visual tower consumes no GPU memory. |
| `--mmproj FILE` | discover a compatible companion | Select a local GGUF visual encoder. Hugging Face models use their own vision weights. With limited GPU memory the server may accept only text. Check for `image` in `GET /v1/models` → `input_modalities` before sending [images](models.md#static-images). |
| `--nowag-expert-path` | from `--model` | Directory of NoWAG experts exported separately from the base checkpoint. The complete NoWAG checkpoint bundles its experts and does not need this flag |
| `--expert-load` | auto | How expert weights are read into host memory: `parallel` (fast), `serial` (low peak memory), `auto` picks parallel when free memory allows |
| `--dummy-weight` | off | Random weights, for testing without a checkpoint |

### Server and runtime

| Flag | Default | Meaning |
|---|---|---|
| `--host` | 127.0.0.1 | Bind address |
| `--port` | 1919 | Bind port |
| `--api-key` | none (auth off) | Require this key on protected routes (`Authorization: Bearer <key>` or `x-api-key`). Repeat the flag, or comma-separate values, for several keys; defaults to `$BIGRABBIT_API_KEY` when the flag is absent. See [API key authentication](#api-key-authentication) |
| `--gpu` | first GPU | GPU(s), comma-separated, one per TP rank: a UUID from `nvidia-smi -L` (a unique prefix is enough) or an `nvidia-smi` index |
| `--tp-size`, `--tensor-parallel-size` | 1 | Tensor-parallel size. Qwen4-35B-A3B, Flash-Next and Muse Glimmer 1.5 support 1 and 2 |
| `--disable-pynccl` | PyNCCL on | Use torch's NCCL path for tensor-parallel communication |
| `--max-running-requests` | auto | Independent ceiling for concurrent requests and their execution buffers. The automatic ceiling is what memory allows, at most 64; room beyond it serves as prefix cache. Startup can lower the ceiling, an explicit one too, when memory cannot hold that many requests beside the CUDA graphs and prefill; the log gives the number. It stays fixed during serving |
| `--max-output-tokens` | 32768 | Output budget for requests that omit one |
| `--max-seq-len-override` | from checkpoint | Maximum sequence length, kept unchanged. Startup fails with a supported-length suggestion if the configured GPU/host cache cannot hold one full request. Without this option, a model that does not fit at its own limit even with `--dense-split auto` gets the longest context that fits |
| `--max-prefill-length`, `--max-extend-length` | 8192 | Maximum prompt tokens processed at once. Startup may use smaller chunks. With recurrent state caching, allow 64 tokens or the longest prompt if shorter (context length minus one token for the reply). A chunk must fit at least one KV page. If startup reports a minimum, use that value or higher. |
| `--num-tokenizer`, `--tokenizer-count` | 0 | Tokenizer processes; 0 shares the detokenizer process |
| `--cuda-graph-max-bs`, `--graph` | max running requests | Largest decode batch captured as a CUDA graph. Speculative graphs are also limited by `--speculative-max-requests` and available GPU memory. Set to 0 to disable graphs |
| `--decode-log-interval` | 40 | Print a scheduler status line every N decode steps |
| `--cors-origins` | local Tauri/Vite origins | Comma-separated CORS allow-list; `''` disables, `*` allows any |
| `--shell-mode` | off | Set by `br shell --model`; not needed directly |

#### API key authentication

The server does not authenticate by default. With `--api-key` (or the
`BIGRABBIT_API_KEY` environment variable; the flag wins), protected routes
require the key: send it as `Authorization: Bearer <key>`, or the `x-api-key`
header. Repeat the flag, or comma-separate values, to accept several keys —
any one of them authenticates.

These stay open even with a key set: `GET /health` (the lifecycle probe) and
the read-only metrics endpoints (`GET /v1/stats`, `GET /v1/telemetry`,
`GET /v1/requests`) — they hold no prompt text and generate nothing, so every
client can poll them before it knows a key. Everything else — the whole
`/v1/*` surface (chat, completions, messages, responses, models, cache
control, safety, admin) and `/generate` — answers HTTP 401 with the usual
`{"error": {...}}` body when the key is missing or wrong. Comparison is
constant-time, and the server never logs the keys.

A server started with a key needs its co-located clients to carry it:
`br launch` reads `BIGRABBIT_API_KEY` and hands the same key to the agent it
configures (and to its own model discovery); `br ctl`, `br shell` and the
daemon send it too. With no key configured anywhere, everything behaves
exactly as before — and a keyless server binding a non-loopback `--host`
logs one startup warning (warn, never refuse).

All of those clients resolve the credential through one shared connection
module (`bigrabbit/connection.py`), so a new client needs no auth code of its
own. The daemon binds the credential to each server instance it manages: the
key a serve starts with (its own `--api-key`, else the environment at that
moment) is captured with the instance, and stop/restart/switch and daemon
re-adoption keep using that instance's key — a later change to the daemon's
environment cannot retarget it. DSH's Safety and Metrics plugins get the same
connection settings as the chat provider (base URL, instance binding and
credential, by environment reference). `br launch --dry-run` masks every
credential — including keys embedded in serialized agent config — so its
output is safe to share for troubleshooting.

#### Choosing a GPU

```console
$ nvidia-smi -L
GPU 0: NVIDIA GeForce RTX 3060 Ti (UUID: GPU-2f3a9b1c-8d7e-4a05-b6c1-0e5f9a3d7b42)
GPU 1: NVIDIA GeForce RTX 4090 (UUID: GPU-9e8d7c6b-5a49-4f13-8207-c1b0a4e6d3f5)
```

```bash
br serve --model ... --gpu 1                  # by nvidia-smi index
br serve --model ... --gpu GPU-9e8d7c6b       # the same card by UUID prefix
br serve --model ... --tp-size 2 --gpu 0,1    # entry i is TP rank i
```

### Batching and speculative decoding

| Flag | Default | Meaning |
|---|---|---|
| `--batching-policy` | auto | `wave` runs every pending prompt as one wave through groups of resident expert layers; requests already generating ride along and decode together between waves. `legacy` runs each prompt before decode. `auto` picks `wave` when the expert backend supports it, else `legacy` |
| `--prefill-layer-group-size` | 2 | Decoder layers per wave group, capped by what the expert cache holds |
| `--speculative-method` | Adaptive [DFlash2](models.md#dflash2) when available on Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5. Otherwise `mtp` where available or off | `mtp` uses the checkpoint's native MTP layer on the GPU. `dflash` uses an external drafter. `none` disables drafting and skips the automatic download. Draft weights and state buffers count toward memory requirements. `/v1/models` reports the configured context limit |
| `--speculative-draft-model-path` | Automatic for default DFlash2 | Required with explicit `--speculative-method dflash`. Pass a Hugging Face ID, a local safetensors directory or a DFlash GGUF file. Startup fails if the requested drafter cannot run |
| `--dflash-control` | `adaptive` | Chooses the draft length by measured cost, including zero. [`fixed`](models.md#dflash2) requires both `--speculative-method dflash` and `--speculative-draft-model-path`, even on Glimmer |
| `--model-dir` | Hugging Face cache | Where to look for and download companion weights |
| `--local-files-only` | off | Use only local or cached drafter weights. For an offline launch, set `HF_HUB_OFFLINE=1`. |
| `--speculative-num-steps` | 2 with MTP. With DFlash2, 4 if experts are offloaded, otherwise the drafter's block size minus one (up to 15). Without drafting, 0 | Maximum draft tokens per round, 1–8 or up to 15 with DFlash2. Set to 0 to disable drafting and skip the automatic download |
| `--speculative-max-requests` | No separate limit for adaptive DFlash2, fixed DFlash2 on Glimmer or MTP with explicit `--speculative-num-steps`. Otherwise 16 with offloaded experts and 32 with resident experts | When more than this many requests decode together, the whole batch skips drafting until the count falls back within the limit |
| `--speculative-phase` | outwave | With `wave`: `outwave` decodes autoregressively beside a prompt wave and speculates otherwise, `all` speculates in both, `inwave` only beside a wave. `legacy` accepts only `outwave` |
| `--speculative-draft-vocab` | 151936 | MTP drafts over the first N token ids; verification still scores the whole vocabulary, so outputs are unchanged. Single GPU only |
| `--mtp-experts` | `nvfp4` when supported, otherwise `source` | The Hugging Face draft can use `nvfp4`, `bf16`, or `source` to keep its stored expert precision. The official Qwen4 FP8 draft stores block-FP8 experts. GGUF drafts use `source` to keep the file’s packed weights. |
| `--mtp-model` | none | The MTP layer's weights, served as given (any file). Without it, a GGUF model's MTP file is found in `MTP/` next to the model file or one directory up, by name suffix: `-experts-Q2_0`, then `-shared-Q8_0`, `-Q8_0`, `-shared-Q4_K_M`, `-Q4_K_M`, `-shared-BF16`, `-BF16`; a file with none of these is used only when nothing else matches. A picked Q8_0 file is converted to Q2_0 once (see [models.md](models.md)) |

DFlash2 requires one GPU, BF16 activations and FlashInfer. The server looks for the [matching GGUF drafter](models.md#dflash2) beside the target model, then in the Hugging Face cache. If missing, it downloads only that file when online.

On Qwen4-35B-A3B and Qwen3.8-Flash-Next, use `--speculative-method mtp` to select native MTP. If you omit the method, a positive `--speculative-num-steps` or an MTP-specific option also selects MTP.
MTP and DFlash2 are supported without an experimental flag. Self-drafting still requires `BIGRABBIT_EXPERIMENTAL=1`.

On supported GatedDeltaNet models, active speculative decoding also enables [ReplaySSM](replayssm.md), including when the MTP step count is omitted.

### Concurrency control

| Flag | Default | Meaning |
|---|---|---|
| `--concurrency-control` | `off` on Glimmer, `aimd` otherwise | How many requests decode together. With offloaded experts `aimd` searches the target from decode throughput alone, without them the target is fixed; `learn` fits a miss law of the expert cache and picks the target it predicts fastest (it gives way to AIMD with speculative decoding on, or when its expert prices cannot be measured); `off` keeps the default admission plan. With `aimd` or `learn` and no `--max-running-requests`, the request rows widen to what the shared runtime holds with 8K tokens of history each (at most 64), and every target is a captured CUDA graph batch size. Requests above the target wait in the queue or pause on the host; none is rejected |
| `--prefill-ahead` | on | While prompts queue past the target, prefill some of them now, send their first token and park their state on the host, so they come back by a copy instead of a prefill. Prompts are tried for a park in arrival order: when the host refuses the first one's park, the prompts behind it are not tried in that pass. A park takes its host room when tried and never evicts a session's resume point; with the host full nothing is parked |

Without offloaded experts `aimd` keeps the largest graph batch size within the request rows as its target and tries no other; requests can still pause when memory runs short. Each component reports under `scheduling.concurrency` in [runtime statistics](monitoring.md). A strategy is a class registered in `bigrabbit.concurrency.TARGETS`; its name becomes a value of `--concurrency-control`.

### Memory and caches

| Flag | Default | Meaning |
|---|---|---|
| `--memory-ratio` | 0.9 | Share of free GPU memory to use for resident weights and caches, measured before loading the model. Total usage can exceed this share because CUDA graphs, workspaces and prompt processing also need memory. |
| `--runtime-cache-gib` | auto | With automatic offloaded experts, cap the total common GPU cache per worker, including experts, KV, page and token tables, recurrent states/records and drafter history. By default the cache uses the available budget after reserving execution space. With an explicit expert cache, this limits request state beside those experts. |
| `--page-size` | 1 | KV page size; Flash-Next's attention resolves it to 64 |
| `--kv-dtype` | auto | KV encoding: `auto` is `int8` where the model's KV pool stores it (Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5) and the native format otherwise (GLM-5.3: BF16); `bf16`, or `int8` with one BF16 scale per token and KV head |
| `--kv-placement` | auto | Selects `kv-hybrid` for pools that support it with a nonzero host budget, otherwise `gpu`. All three `kv-*` modes require host KV support and a nonzero budget. |
| `--kv-soft-limit` | 16384 | Preferred GPU KV tokens per active request, rounded up to a page. Applies only when the effective placement is `kv-hybrid`. |
| `--attention-backend`, `--attn` | auto | Leave on `auto`; Flash-Next uses `qsa_sparse` |
| `--cache-type` | radix | `radix` reuses shared prompt prefixes (including linear-attention states); `naive` disables reuse |
| `--prefix-cache-host-gib` | auto: min(40% of the host memory available once weights, experts and host tables are loaded, 25% of the RAM, 64 GiB), computed for the whole host and divided by the TP workers sharing it (the smallest over TP ranks; inside a container, clamped to the cgroup memory limit). An explicit value is per worker, used as given, never clamped | Pinned host GiB per worker shared by cached prefixes, paused requests and active host KV. Set to 0 to disable the host tier. |
| `--prefix-cache-policy` | baseline | Where linear-attention states are kept: `baseline` near each prompt end, `continuation` at each round's prompt and committed ends and at observed fork points |
| `--enable-special-token-ckpt` | off | Keep a reuse point right after the tool-call opener token, so a client that rewrites a tool call only invalidates the call body |

With automatic expert caching, startup reserves enough GPU memory for one full
context or a batch of short requests, whichever needs more. If the host cache
cannot hold a complete paused request, more of its history must fit on the GPU.
This can reduce speculative CUDA graph coverage, the prefill tile size or the
number of expert layers staged together. Requests can reclaim idle expert blocks.
`--max-running-requests` controls the admission ceiling independently, so a larger pool
does not automatically enlarge captured graphs or execution buffers. See
[memory accounting](monitoring.md#shared-gpu-memory-accounting) for physical occupancy and
expert residency.

The host tier's automatic budget uses one formula on every machine: the smaller of
40% of the memory free once the model is loaded, a quarter of the machine's RAM and
64 GiB. Host memory is shared by the engine's workers, so the formula sizes the host
as a whole and each TP worker on it gets its share — a 128 GiB machine with 50 GiB
free after loading budgets 20 GiB for the host and 5 GiB per worker over four
workers — and the smallest value over TP ranks wins, so every rank keeps the same
data. An explicit `--prefix-cache-host-gib` is per worker, always wins and is used as
given, never clamped; the engine logs the effective budget once the host cache is
initialized. In containers, BigRabbit checks cgroup v2 first and falls back to
cgroup v1. The budget uses the smaller of host and container memory for both
total and available RAM. `br bench bw` uses the same headroom estimate to size
its CPU memory bandwidth test buffer. To restore the historical budget, pass
10% of the memory available after loading, capped at 32 GiB. Set `0` to
disable the tier entirely.

Automatic memory sizing never shortens a context set with `--max-seq-len-override`. It
shortens the checkpoint's own only for a model that `--dense-split auto` cannot fit
otherwise, and logs the length it chose. With a given `--runtime-cache-gib` nothing is
shortened: if the budget does not hold the checkpoint's own length, the start ends with an
error that names the longest context that fits. The configured budgets must hold a complete
request, including the draft history and window needed to pause it. Capacity errors
report the supported length.

With `--kv-placement gpu`, requests take memory in a fixed order: first from experts or
feed-forward layers that are on the GPU only while there is room, then from cached prefixes
no request uses, then by pausing the newest request. With `--prefix-cache-host-gib 0`, cached
prefixes stay on the GPU and can keep feed-forward layers away until later requests replace them.

On a single GPU, a recoverable prefill OOM fails the prompts in that batch.
In wave mode, streams that joined the batch to decode stay connected. The
engine rebuilds their state one at a time from cached prefixes and committed
tokens, then resumes generation without sending previous tokens again.
A long history can cause a noticeable pause. If a rebuild also runs out of
memory, only that request fails.

A failed request receives HTTP 503 or a terminal error event if streaming
has started. Discard its partial output. Decode-only batches retain their
existing batch-level failure behavior.

Qwen4 and Qwen3.8-Flash-Next use `kv-hybrid` by default when host KV is
available. Concurrent requests can keep complete pages on the GPU. Under pressure
the pool prefers to release backed pages above the per-request allowance before
recalling memory lent to experts. A shared page stays protected as long as any
reader needs it within its allowance. Even protected pages can leave the GPU
when space runs out. The allowance reserves no memory and limits no context.

Use `--kv-placement kv-gpu-first` to restore active history to the GPU. Requests
may wait or pause. A single request that outgrows the GPU can read host history.
Use `--kv-placement kv-cpu-offload` to release backed pages when a second
reader joins or memory runs short. Host reads can cost decode throughput.
The GPU still computes attention. Indexes and writable tails stay on the device.

Use `--kv-placement gpu` to require all active KV to fit on the device.
All placements preserve the host prefix cache when enabled. To migrate a launch
command, replace `overflow` with `kv-gpu-first`, `tiered` with `kv-cpu-offload`,
and the development value `soft` with `kv-hybrid`. Old values are rejected.

`/v1/cache/status` reports the rounded allowance in
`prefix_cache.runtime.kv_soft_limit_pages` for `kv-hybrid`.
`/v1/stats` reports requested and effective `kv_placement`. For a host-capable pool,
`prefix_cache.runtime.kv_host_reader` reports whether any active request has history
on the host. The change in `kv_host_read_bytes` measures the actual logical KV bytes
read by that worker. Prefix hits alone do not identify where the payload lives.

### MoE experts

| Flag | Default | Meaning |
|---|---|---|
| `--moe-backend` | auto | `offload` keeps experts in host memory behind a GPU expert cache and streams misses over PCIe; `hybrid` also computes some misses on the CPU; `cpu` computes all experts on the CPU; `fused` keeps every expert on the GPU. `auto` picks `hybrid` when the `br bench bw` profile recommends it (measured at startup when missing), else `offload` |
| `--nvfp4-backend` | native weights | Uses grouped CUDA where supported, otherwise Triton. `auto` also considers Marlin and FlashInfer by GPU and model shape. Set `triton`, `marlin`, or `flashinfer` to force one backend. CPU expert execution and NVFP4 MTP require native weights. A BRW checkpoint fixes the weight layout. |
| `--moe-cache-auto` | on | Share the common physical cache with request state. Requests can reclaim additional expert slots |
| `--moe-cache-size` | — | Fixed number of expert slots, for experiments that need a fixed cache geometry |
| `--moe-cache-rate` | — | Fixed fraction of all experts to cache |
| `--moe-cache-policy` | lrfu | Hybrid expert cache policy: decayed use counts (`lrfu`) or legacy recency (`lru`) |
| `--moe-cpu-threads` | physical cores | CPU threads for `cpu` and `hybrid` |
| `--moe-cpu-layers` | none | With `offload`: MoE layers that decode on the CPU (`3,7,11`, a count, or a fraction) |
| `--moe-hybrid-max-fetch` | -1 (auto) | Maximum expert fetches per layer and step. Automatic mode uses measured costs and [runtime feedback](#hybrid-expert-cache-policy). Zero runs all misses on the CPU. A recurring CPU miss may still enter the GPU cache for the next step. |
| `--disable-moe-hybrid-prefill-cpu` | CPU prefill on | With `hybrid` and benched costs: copy every expert a short prefill chunk routes to. By default the missing experts that few of the chunk's rows pick run on the CPU beside the copy of the rest; outputs then differ slightly from the copy-everything path. Only expert formats whose prefill kernels write zero for skipped routes split (currently GGUF); the others always copy |
| `--moe-prefill-hit-d2d` | off | Accepted for existing launch configurations; both settings reuse cached experts in place and copy only misses |
| `--disable-moe-prefill-overlap` | overlap on | Disable overlapping expert copies with prefill compute; `wave` requires overlap |

### API behaviour

| Flag | Default | Meaning |
|---|---|---|
| `--sampling-defaults` | model | Fill unspecified sampling parameters from the checkpoint's `generation_config.json`; `none` uses framework defaults |
| `--tool-call-parser` | auto | Tool-call format; Flash-Next resolves to `qwen3_coder` |
| `--reasoning-parser` | auto | Splits reasoning into `reasoning_content`; Flash-Next resolves to `qwen3`; `off` disables. Muse Glimmer 1.5 accepts only `auto` and `off`, and `off` omits its reasoning from replies |
| `--thinking-budget-ratio` | 0.75 | [Muse Glimmer 1.5](models.md#reasoning-and-tool-calls) applies this share to all output caps, including short replies. The transition to the answer uses six tokens from the remaining space. Other models reserve 25% by default at caps of 2,048 or more, 512 tokens at 1,024–2,047 and nothing below 1,024. Set the ratio to 0 to disable automatic limits. A chat or completion request can override the ratio with `thinking_budget` in tokens. |
| `--enable-cache-report` / `--no-enable-cache-report` | on | Report prefix-cache hits (including 0) in [usage](monitoring.md#cache-hits-in-response-usage) for Chat Completions, Completions, Responses and Messages. With reporting on, Messages excludes hits from `input_tokens`. This flag has no effect on cache reuse, scoring or plugin responses. |

The server returns HTTP 400 and names the parameter for these unsupported options.

- Nonzero `presence_penalty` or `frequency_penalty` in Chat Completions and Completions.
- Forced tool calls, including `tool_choice: "required"` or a named function in Chat Completions and Responses, and `{"type":"any"}` or `{"type":"tool"}` in Messages. Use `auto` or `none`.
- `parallel_tool_calls: false` in Chat Completions and Responses, or `tool_choice.disable_parallel_tool_use: true` in Messages.

### Score the next token

BigRabbit's local `POST /v1/score` extension compares candidates for the same next token without generating a reply. A running text server needs no DMI client or extra flags.

```bash
curl -sS http://127.0.0.1:1919/v1/score \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A = billing. B = delivery.\nTicket: I was charged twice.\nAnswer with A or B.\n","token_ids":[32,33]}'
```

Here 32 and 33 encode A and B on Qwen4. [Check the IDs](logit-readouts.md#find-the-right-token-ids) with the served tokenizer. Send the exact text to score, including any chat template. Each entry in `results[0].logprobs` contains a `token_id` and its natural `logprob` over the **full vocabulary**, in the order supplied. Repeated IDs are preserved. Usage counts input tokens only.

For a batch, send `"prompt":["first","second"],"token_ids":[[32,33],[42]]`. Supply 1–64 nonempty text prompts and 1–256 IDs per prompt.

To add a custom calculation, [install a plugin](logit-readouts.md#write-a-plugin) in the Python environment that runs `br` and restart the server. Its default route is `POST /v1/readouts/{name}`, where `name` is the plugin's `bigrabbit.readouts` entry point name.

Scoring and plugins [reuse prefixes](logit-readouts.md#reuse-a-cached-prefix) cached by generation in the same `cache_group` (default `""`) without adding new ones. [Compare scores](logit-readouts.md#verify-repeatability) with the same input, server configuration and cached prefix state. Check [`prefix_cache.runtime.readout_tile_tokens`](monitoring.md#scoring-and-plugins) in `GET /v1/cache/status` for the effective chunk size limit.

[DMI guide](dmi.md) · [AnyJev adapter](logit-readouts.md#use-an-anyjev-backend) · [Coding assistant templates](dmi-extensions.md)

## br shell

```bash
br shell                                              # attach to a running server
br shell --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit    # serve and chat in one process
```

`--server URL` selects the server (default `$BIGRABBIT_HOST`, else
`http://127.0.0.1:1919`). With `--model`, any `br serve` flag may follow. Inside the shell,
`/help` lists the commands.

## br ctl

`br ctl` and `br monitor` use the model currently managed by the daemon, falling back to
localhost port 1919 if none is running. Monitor and `br ctl stats --watch` follow model
switches on each refresh. Use `--base-url` to stay on a specific server.
The default timeout is 120 seconds for `generate` and 10 seconds for other commands.
Pass `--timeout` to override it.

```bash
br ctl [--base-url URL] [--timeout SECONDS] [--json] <subcommand>
```

| Subcommand | Endpoint | Purpose |
|---|---|---|
| `health` | `GET /health` | Server status, model, load progress |
| `stats [--interval SECONDS] [--watch]` | `GET /v1/stats` | Phase rates, service rates and memory between two snapshots (default one second apart); `--watch` repeats with contiguous windows until Ctrl-C. See [monitoring](monitoring.md#service-wide-rates) |
| `generate [prompt] [--max-tokens N] [--ignore-eos]` | `POST /generate` | Raw completion without a chat template; see below |
| `cache` | `GET /v1/cache/status` | Cache pool table |
| `cache --moe N [--wait 300]` | `POST /v1/cache/rebuild` | Resize an explicitly sized expert cache while idle |
| `requests [--since N] [--limit N]` | `GET /v1/requests` | One summary line per recent request; `--json` prints the endpoint's document |

`generate` posts `{"prompt": ..., "max_tokens": N, "ignore_eos": false}` to `/generate`
(defaults: `Hello`, 16, off). The endpoint takes no sampling fields: decoding is greedy,
and the prompt is tokenized as-is, without a chat template. The reply is a server-sent
event stream of `data: {"text": ...}` chunks ending in `data: [DONE]`; a failure sends
`data: {"error": ...}` instead. `br ctl generate` concatenates the chunks and prints the text.

The automatic common cache adjusts expert residency through lending and reclamation.
Changing its total limit or admission ceiling requires restarting with the corresponding
serve flags; its expert/state partition is not resized through `/v1/cache/rebuild`.

For a server using an explicit expert-cache size alongside shared request-state storage,
the idle-only HTTP API can resize the request-state budget:

```bash
curl http://127.0.0.1:1919/v1/cache/rebuild \
  -H 'Content-Type: application/json' -d '{"runtime_cache_gib": 4}'
```

## br daemon

`br daemon` runs a persistent supervisor for `br serve` (control port 1900). Client verbs
such as `br daemon status`, `br daemon start <model> --port 1919` and `br daemon logs`
control a running daemon. See the [daemon guide](../python/bigrabbit/daemon/README.md).

## br launch

```bash
br launch {claude,codex,dsh,hermes,openclaw,opencode} [options] [-- <agent args>]
```

The launcher reads `/v1/models`, configures the agent and installs its CLI if needed.
Pass `-y` to approve installation without an interactive terminal. The launcher
removes cloud chat keys such as `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` from the
agent's environment. [DSH web search](#web-tools) uses a separate key.
If the server was started with an API key, export the same key as
`BIGRABBIT_API_KEY` before running `br launch`: the launcher hands it to the
agent and uses it for model discovery. Unset, the agent keeps sending the
placeholder key, which a server without auth ignores.

| Flag | Meaning |
|---|---|
| `--server URL` | Server to point the agent at (default `$BIGRABBIT_HOST`, else `http://127.0.0.1:1919`) |
| `--dry-run` | Print the planned changes and command; change nothing |
| `-y`, `--yes` | Approve install and configuration prompts |
| `--config` | Configure without launching |
| `--install-only` | Install the agent CLI and exit; needs no server |
| `--force-reinstall` | Run the agent installer again |
| `-- <args>` | Passed to the agent unchanged |

### DSH

Each server and model pair gets its own DSH configuration. Opening another model keeps
chat, Safety and metrics in the original window connected to its server. Select your
project in **Choose workspace** before referring to files by relative path.

If another model takes over the same address or the BigRabbit server restarts, the
old window pauses before sending your next message. Run `br launch dsh --server URL`
with the address shown in the window to reconnect.

DSH Web tries port `3080` first. If it’s busy, `br start` and `br launch dsh`
try `3081`, `3082`, and so on. Existing windows stay open. Use the full link
printed by DSH to sign in. Over SSH, forward the port in that link.

To request a specific Web port, run `br launch dsh -y -- --port 3090`.
If that port is busy, the command stops and tells you how to choose another.
`br start --port` sets the model API port.

`br launch dsh -y` opens the Web UI with [tool approval](safety.md#approval-in-dsh)
configured for the selected BigRabbit server. It uses Node.js 22.19 or later
and the tested `@deepseek-ai/dsh@0.1.5-rc.3`. If the pinned CLI is missing,
npm installs a private copy under `${DSH_HOME:-~/.dsh}/bigrabbit`. Global DSH
versions and the user's `settings.yaml` are left intact. Use
`br launch dsh --install-only -y` to install before loading a model.
Serving and offline generation require neither Node.js nor an agent CLI.

Safety reviews expire after five minutes. If the prompt is missing, use
**Recover approval** above the chat input. A timeout skips the tool and
lets the model continue. With an active policy the plugin registers an
explicit rejection before the next model call. See
[replay after rejection](safety.md#replay-after-rejection)
for the HTTP contract and the behavior of `mode: "monitor"`.

**Metrics in DSH.** Click **BigRabbit** beside an answer to inspect a turn.
Click the bar below the composer for session totals.

- **Per-request engine** counts the last successful attempt of each step.
  It shows input tokens and cache hits. Prefill and decode rates exclude time
  spent waiting for tools. Retries and failures appear separately.
- **Server-wide when this turn ended** includes all sessions active in that
  window. Use [`br monitor`](monitoring.md#br-monitor) for live rates.
- **DSH client** measures time to the first chunk received. Safety can hold
  output, so this may differ from the engine's first-token latency.

The server keeps the latest 512 request records. **Partial turn** means that
some records have expired. With cache reporting disabled, the hit rate reads
**unreported**. See [request statistics](monitoring.md#requests-and-outcomes).

#### Web tools

Chat stays on your BigRabbit server. DSH can fetch a public URL with
`web_fetch` without a search key. To enable `web_search`, set
`DEEPSEEK_SEARCH_API_KEY` before running `br start` or `br launch dsh`.
A chat key alone does not enable search.

DSH sends the query and search key to the selected service. To use a compatible
provider, set `DEEPSEEK_SEARCH_BASE_URL` to its Anthropic Messages API base,
without the final `/messages`. This overrides the address for that launch.
Without an override, DSH uses the address saved in Web Search settings.
If neither address is set, DSH uses DeepSeek.

If search returns HTTP 401, check that the key belongs to the selected service
and relaunch DSH. Each web tool gets 30 seconds after approval. On timeout,
the model can continue without the result. **Stop** cancels the turn.
DSH ignores late results.

## br checkpoint

```bash
br checkpoint --model <hf_dir> --out <brw_dir> [--dense-quant fp8] [--nowag-expert-path <dir>]
```

Converts a Hugging Face safetensors checkpoint to BRW, a self-contained format that loads faster.
BRW does not inherit the original checkpoint's bundled Safety plan. To serve the output directory
with a matching plan, run `br serve --model ./brw --safety-config ./plan.json` with your paths.
Use `--safety-config off` only to disable monitoring and review.

Other flags include `--dtype`, `--moe-backend`
(`offload`, the default, packs experts for the expert cache), `--shard-gib` (default 8) and
`--gpu`. With `--nowag-expert-path`, the BRW stores the NoWAG experts and serves without
that directory.

For a BRW with FP8 dense projections, run `br prepare-dense --model <brw_dir>`
after conversion, using the same GPU and serving options as `br serve`.

Python callers can import `BRWReader` and `BRWWriter` from `bigrabbit.checkpoint`.

## br bench bw

```bash
br bench bw                       # once per GPU
br bench bw --dtype nvfp4,nowag   # only the expert formats you serve
br bench bw --dtype gguf:IQ2_S:IQ4_NL   # a GGUF file's experts: gguf:<gate_up type>:<down type>
br bench bw --gpu 1               # a specific GPU (UUID or index)
```

Measures host-memory and PCIe bandwidth with the real CPU and offload expert kernels and
writes `~/.cache/bigrabbit/benchbw/<gpu-uuid>.json` (TP N on a GPU set:
`benchbw/tp<N>/<gpu-uuid>.json`). `br serve --moe-backend auto` and
`--moe-hybrid-max-fetch -1` read it; it recommends `hybrid` when computing some misses on
the CPU beats streaming them all over PCIe by more than `--threshold` (default 1.1). When
hybrid uses automatic fetching, startup times the model's own copies in each
expert pool and measures the active CPU workers on each weight layout for
1–8 rows per expert. The split uses the measured bandwidth ratios from the
profile to account for contention. Without a measured CPU contention ratio in
the profile, the CPU price is the same for both cases.
The profile also records its `cpu_pool`, the CPUs the expert pool ran
on and the worker count (`--cpu-threads`, which `br serve` reads as `--moe-cpu-threads`). A
server with another CPU pool ignores the profile with a warning and measures again at
startup, for `--moe-backend auto` and for `hybrid` with `--moe-hybrid-max-fetch -1`. If that
measurement fails, `--moe-hybrid-max-fetch -1` uses a fixed cap of 1.

## br serve --video

Install the [video extra](install.md#video-generation) and point the server at
one local Wan2.1 or MiniMax-H3 snapshot. BigRabbit checks the component files
and weight shards before starting the GPU worker. Put `--video` directly after
`serve`. The example keeps up to two CUDA graphs for alternating layouts.

```bash
br serve --video --model /models/MiniMax-H3 --gpu 0 \
  --execution streamed-graph --graph-cache-size 2 --port 8000
```

From another terminal, send a request and save the MP4 and response headers.

```bash
curl --fail -D headers.txt -o clip.mp4 http://127.0.0.1:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Rain falls on a tin roof.","width":832,"height":480,"frames":124,"steps":50,"seed":42}'
```

The JSON body accepts a required prompt and optional dimensions, frames,
steps and seed with the same defaults as `br video`. Supply width and height
together. Select `"output_format": "webm"` to receive `video/webm`. The default
is `"mp4"` and `video/mp4`. Set `--vae-dtype`, `--disable-tf32`, `--noise-file`
and `--validate-schedule` on the server command line only. These options apply
to every request on that worker. Keep the reference files unchanged for its
lifetime. See [persistent comparisons](../benchmarks/video/README.md#compare-persistent-requests-with-shared-inputs).

Use `GET /health` to see the number of pending requests. The server
runs one request at a time. `--max-pending` defaults to two including the
running request. Further requests receive HTTP 429. If a client disconnects
while waiting, the server drops its queued request. A running request keeps
its slot until generation finishes. Keep the default `--host 127.0.0.1` for local access.

Use `--execution streamed-disk` for a checkpoint larger than host RAM.
For Wan and H3, the worker streams both the DiT and text encoder from
safetensors through two pinned buffers. It frees the two GPU slots before
decoding.
Mechanical hard drives can work, but slower reads may stall the GPU.
Linux uses direct reads when the filesystem and tensor dtypes allow them.
Other paths use buffered reads. To reuse DiT weights across steps and
requests, set `BR_VIDEO_CACHE_MIB` before starting the worker. The default
is 0. For example, 8192 reserves up to 8 GiB of additional pinned host
memory per worker. The cache favors the first block, then spreads its
remaining space across the stack. For checkpoints that require conversion,
such as FP32 Wan weights loaded as BF16, the cache holds the converted
values. A partial tensor hit skips conversion of the cached prefix. Fully
cached tensors need no further reads. Leave room for staging, decoding and
the operating system. Keep the checkpoint unchanged while serving.
This mode does not replay CUDA graphs. Wan encodes the prompt and the empty
guidance prompt in one pass. Legacy Wan text encoders
stored as PyTorch `.bin` files still load in full on the GPU.

**Choosing a mode.** Start with `streamed-cyclic` (default) for changing
resolutions, frame counts or prompt lengths. It avoids graph warmup and capture
delay on each new layout. Try `streamed-graph` for repeated layouts and check
the `X-BigRabbit-Metrics` response header for `graph_cache_hit`, `graph_captures`
and `graph_replays`. `--graph-cache-size` defaults to one. Larger caches can
reduce evictions at the cost of VRAM. `streamed-eager` disables cross-forward
prefetch. See [cache behavior](engine.md#persistent-video-serving).

Both video commands compile diffusion transformer (DiT) blocks with
dynamic shapes by default. Set `--compile-mode` when starting the worker.
The first request can take longer, and new shapes may trigger recompilation.

| Mode | PyTorch setting | Behavior |
|---|---|---|
| `dynamic` (default) | `dynamic=True` | Try to reuse kernels across shapes from the first call. |
| `static` | `dynamic=False` | Specialize kernels for each shape. |
| `auto` | `dynamic=None` | Let PyTorch generalize after shape changes. This can change repeated outputs after switching resolutions. |

`--no-compile-dit` disables compilation regardless of mode. Metrics report
`compile_dit` and the active `compile_mode` (null when disabled). CUDA graph
replay is independent.

## br video

`br generate` is an alias. Install the [video extra](install.md#video-generation)
and supply a local [Wan2.1](models.md#wan21-video) or
[MiniMax-H3](models.md#minimax-h3-video) snapshot. Each command runs offline,
writes one MP4 or WebM file and prints its absolute path.

```bash
br generate --model /models/Wan2.1-T2V-14B-Diffusers --prompt "A red car follows a lake road" \
  --width 832 --height 480 --frames 81 --steps 50 --seed 42 --dtype bf16 \
  --execution streamed-graph --metrics run.json --output lake.mp4

br video --model /models/MiniMax-H3 --gpu 0 --prompt "Rain falls on a tin roof beside a quiet lake." \
  --seed 42 --steps 50 --output rain.mp4
```

| Flag | Meaning |
|---|---|
| `--model` | Local snapshot directory (required) |
| `--prompt` | Non-empty text (required) |
| `--output` | File ending in `.mp4` or `.webm` in an existing directory (required) |
| `--gpu` | One GPU UUID or `nvidia-smi` index, defaulting to the first visible GPU |
| `--seed` | Noise seed, default 42 |
| `--steps` | At least 2, default 50. H3 includes the endpoint. Wan uses two predictions per step for guidance. |
| `--width`, `--height` | Pass both or neither. Defaults and alignment depend on the model. |
| `--frames` | Defaults to 81 for Wan and 124 for H3 |
| `--dtype` | BF16 with model-specific precision exceptions |
| `--compile-mode` | DiT shape policy. Choose `dynamic` (default), `static` or `auto`. |
| `--compile-dit` / `--no-compile-dit` | Compile DiT blocks with PyTorch (default on). Fused operations can change rounding. |
| `--vae-dtype` | Override decoder precision with `bf16` or `fp32`. Defaults to BF16 for H3 and FP32 for Wan. |
| `--disable-tf32` | Disable TF32 for CUDA matrix multiplication and cuDNN convolutions |
| `--noise-file` | Initial noise from a [NumPy archive](../benchmarks/video/README.md#compare-with-shared-inputs) |
| `--validate-schedule` | Compare sigma values with a reference NumPy archive before denoising |
| `--execution` | Defaults to `streamed-cyclic`. See the [execution modes](../benchmarks/video/README.md). |
| `--metrics` | Optional separate JSON file with stage timings, memory peaks, actual model call count and fallback details |

A failed stage exits nonzero. Graph fallback emits a warning and records the
actual mode.

### Progressive video preview

Previews are off by default. To see motion while denoising, download the matching
decoder once, [TAEH3 for MiniMax-H3](https://huggingface.co/OzzyGT/taeh3/blob/main/taeh3.safetensors)
or [TAEW2.1 for Wan 2.1](https://github.com/madebyollin/taehv/blob/9055eee0391548d1787938d040a161cbe396bf98/taew2_1.pth).
Use a new preview path for each request. Reopen it for each update.

```bash
OMP_NUM_THREADS=4 br video --model /models/MiniMax-H3 --prompt "A pelican rides a bicycle" \
  --preview-decoder /models/taeh3.safetensors --preview latest.mp4 --preview-every 2 --output final.mp4
```

The CPU decodes a rough prediction into a silent, low-resolution MP4 and replaces
the preview file atomically. The final video still uses the full decoder.
`--preview-every` counts video updates (default 1, H3 has 49 updates at 50 steps).
If both CPU slots are busy, the worker skips the update. The request waits for
accepted previews to finish. Set `OMP_NUM_THREADS` to suit your CPU.

For `br serve --video`, configure `--preview-decoder` on the server. Opt in on
each POST to `/v1/videos` with a fresh random `preview_id` (16–64 letters,
digits, underscores or hyphens) and optionally `preview_every`. While the POST
runs, poll `GET /v1/videos/{preview_id}/preview`. A 202 means pending, a 200
returns the latest MP4 and `X-Preview-Step`, and a 404 means unknown or expired.
The POST returns the final video as usual. IDs expire 30 seconds after success
or immediately on error or disconnect. Duplicate live IDs return 409. The
server retains up to twice `--max-pending` entries, each at most 4 MiB.

Both commands accept `--preview-buffer-mib` (default 16 per slot). The first
preview allocates one GPU slot and two pinned host slots for the worker lifetime.
The CPU decoder and its working memory are additional. If the latent exceeds a
slot, generation continues without previews. Check the `preview` field in
metrics for counts and errors.

### Asynchronous video jobs

With `br serve --video`, POST the same request to `/v1/video-jobs` to receive
a job ID immediately. Disconnecting leaves the job running. GET that path to
list jobs or append `/{id}` for status. Submitted updates can be ahead of the GPU.
PATCH the job with `{"priority": 1}` to move it ahead of queued jobs with lower
priority (default 0, FIFO for ties). DELETE cancels it. Active cancellation waits
for a safe boundary and outstanding GPU work. GET `/{id}/content` under the same
path to download the result. Keep the service local. Clients share the queue.
The worker retains up to 32 terminal jobs and 512 MiB of results for 30 minutes.
A restart clears jobs. Blocking requests still use `/v1/videos`.
Invalid dimensions or a missing required preview decoder return HTTP 422 even
when the queue is full. For HTTP 429, check that the batch fits the configured
capacity before retrying when space frees up.

Set `"stop_after": 10` on an async job to pause after exactly ten updates.
Choose a value below the total (H3 uses steps minus one). For a live pause,
POST `/v1/video-jobs/{id}/pause`. Poll until `paused` and check `paused_at`.
Work already queued on the GPU can delay a live pause. If the last update
has already been submitted, the job finishes. POST `/v1/video-jobs/{id}/resume`
to enqueue the remaining updates with the original inputs. A job that has
never paused returns 409 on resume. Repeating a successful resume while the
job is queued or running does not enqueue it twice. The metrics header covers
only the final run after a pause. DELETE discards the checkpoint.
The server reserves up to eight 128 MiB CPU slots. A paused
job expires after 30 minutes and frees the worker immediately.

### Compare video candidates

Start the server with `--preview-decoder` and open `http://127.0.0.1:8000/video`.
Use one prompt per line and comma-separated seeds. The worker runs each
combination serially and keeps the noisy state on CPU while you compare
silent previews. Resume individual takes or choose **Keep only this** to
discard the other candidates. Refreshing the page reconnects to the queue.

For four takes use `--max-pending 4` or higher. For example, POST to
`/v1/video-groups` with the following JSON.

```json
{"prompts":["A pelican rides a bicycle"],"seeds":[41,42,43,44],"steps":50,"stop_after":10}
```

The response contains the group ID and jobs in prompt order, then seed order.
The whole group must fit the available queue, preview and checkpoint slots
(up to eight takes). Rejected groups leave the queue and existing results intact.
Poll `GET /v1/video-jobs` until each take is paused at
the selected update. Check `review_ready` before fetching the MP4 with
`candidate.preview_id`. A failed preview leaves the checkpoint resumable.
If you pause a take again later, the page shows the original preview and its update number.
POST `{"keep":["JOB_ID"]}` to `/v1/video-groups/{group}/select` to resume
the listed jobs and discard the rest. An empty list discards the entire group.

## Environment variables

### Runtime

| Variable | Meaning |
|---|---|
| `BIGRABBIT_HOST` | Default server URL for `br shell` and `br launch` |
| `BIGRABBIT_API_KEY` | The server instance's API key: `br serve` accepts it when `--api-key` is absent; `br launch`, `br ctl`, `br shell` and the daemon send it |
| `BIGRABBIT_API_LOG_DIR` | Append every API request as JSON lines under this directory |
| `BIGRABBIT_SAFETY_CONFIG` | Plan path or `off` when the caller omits `--safety-config` |
| `BIGRABBIT_BENCHBW_PATH` | Bandwidth profile path for `br serve` at TP 1 |
| `DEEPSEEK_SEARCH_API_KEY` | Optional key for [DSH web search](#web-tools) |
| `DEEPSEEK_SEARCH_BASE_URL` | Search provider's Anthropic Messages API base for this launch |
| `BIGRABBIT_DAEMON_URL`, `BIGRABBIT_DAEMON_TOKEN`, `BIGRABBIT_DAEMON_DIR` | Daemon address, shared secret and state directory |
| `BIGRABBIT_ROW_STORE_SYNC` | `--host-table-backend disk`: `auto` (default), `wait` (overlap reads with the CUDA graph) or `gate` (read before each launch) |
| `BIGRABBIT_ROW_STORE_IO_URING` | `0` reads the disk table with a pread pool instead of io_uring |
| `BIGRABBIT_ROW_STORE_READER_THREADS` | Reader threads for the disk table |
| `BIGRABBIT_MAMBA_SSM_DTYPE` | Linear-attention state dtype: `float32` (default), `bfloat16`, `float16` |
| `BIGRABBIT_NOWAG_BACKEND` | NoWAG expert kernels: `auto` (default) or `triton` |
| `BIGRABBIT_NVFP4_B12X_MIN_I` | Expert intermediate size from which `--nvfp4-backend auto` picks FlashInfer (default 1024) |
| `BIGRABBIT_CPU_MOE_ISA` | Cap the CPU expert kernels at `scalar`, `avx2`, `avx512` or `avx512bf16` |
| `BIGRABBIT_CPU_MOE_FLAG_SYNC` | `0` when the driver rejects stream memory operations during CUDA graph capture |
| `BIGRABBIT_FORWARD_UNKNOWN_TOOLS` | Forward tool calls to tools the request did not declare (default true) |
| `BIGRABBIT_DISABLE_OVERLAP_SCHEDULING` | `1` runs scheduling and the forward pass serially |
| `BIGRABBIT_PYNCCL_MAX_BUFFER_SIZE` | Largest PyNCCL buffer (default 1 GiB) |
| `BIGRABBIT_SHELL_MAX_TOKENS`, `BIGRABBIT_SHELL_TEMPERATURE`, `BIGRABBIT_SHELL_TOP_K`, `BIGRABBIT_SHELL_TOP_P` | `br shell` generation settings |

### Kernels

| Variable | Meaning |
|---|---|
| `BIGRABBIT_KERNEL_CACHE_DIR` | Directory of prebuilt kernels used instead of the `bigrabbit-kernel-cache` package |
| `BIGRABBIT_DISABLE_KERNEL_CACHE` | Ignore prebuilt kernels and compile on first use |
| `BIGRABBIT_DISABLE_KERNEL_CACHE_VERSION_CHECK` | Load prebuilt kernels built for another BigRabbit version |
| `BIGRABBIT_DISABLE_JIT` | Never compile kernels at runtime; missing prebuilt kernels are an error |
| `BIGRABBIT_KERNEL_CACHE_JOBS` | Parallel jobs when building the kernel cache |
| `BIGRABBIT_ALLOW_CUDA_MISMATCH` | Allow compiling kernels with an nvcc whose CUDA major differs from torch's |
| `BIGRABBIT_MOE_CONFIG_DIR` | Extra directory of Triton MoE kernel configurations |

### Diagnostics

These switch a single component to a reference or older path for comparison; leave them
unset for serving.

| Variable | Effect |
|---|---|
| `BIGRABBIT_FUSED_COPY=0` | Per-bank expert copies instead of one fused copy |
| `BIGRABBIT_SKIP_FAST_INDEX_COPY=1` | Skip the gather kernel for expert copies |
| `BIGRABBIT_HYBRID_OVERLAP=0` | `hybrid`: run the CPU experts before, not beside, the GPU work |
| `BIGRABBIT_HYBRID_FETCH=lowest_id` | `hybrid`: fetch the lowest expert ids instead of the most recently used |
| `BIGRABBIT_CPU_MOE_SCALAR=1`, `BIGRABBIT_CPU_MOE_NO_VNNI=1`, `BIGRABBIT_CPU_MOE_NO_AVX512VNNI=1` | Narrower CPU expert kernels |
| `BIGRABBIT_CPU_MOE_PF_BLOCKS` | Prefetch distance of the CPU expert kernel |
| `BIGRABBIT_CPU_MOE_SPIN=0` | CPU worker threads park instead of spinning |
| `BIGRABBIT_FORCE_E4M3_EMU=1` | Emulate FP8 E4M3 instead of using the GPU's FP8 unit |
| `BIGRABBIT_FP8_ROWWISE_MM=0`/`1` | Force whether row-wise `torch._scaled_mm` is used |
| `BIGRABBIT_DEBUG_FP8_REF=1`, `BIGRABBIT_DEBUG_DENSE_NVFP4_REF=1` | PyTorch reference matmuls for FP8 and NVFP4 dense layers |
| `BIGRABBIT_QSA_TORCH_TOPK=1` | `torch.topk` instead of the Triton block top-k in attention |
| `BIGRABBIT_TRITON_CACHE_RESULTS=0` | Re-run Triton autotuning every start |
| `BIGRABBIT_FLASHINFER_USE_TENSOR_CORES` | Force FlashInfer's tensor-core decode on or off |
| `BIGRABBIT_CONVERT_PROGRESS=1` | `br checkpoint` prints `BRCONVERT <phase> <done> <total>` to stdout. |
| `BIGRABBIT_BENCH_PROGRESS=1` | `br bench bw` prints `BRBENCH <done> <total> <label>` to stdout and reports the saved profile as `BRBENCH_OUT <path>`. |

### Hybrid expert cache policy

With automatic fetching and LRFU, a single GPU can replay either of two graphs
for a single request. One splits work between the CPU and GPU. The other
fetches all misses and bypasses CPU dispatch. Each target shape uses its first
16 real steps to warm the cache, then compares total GPU time over 32 steps
per graph. Each step runs once. After 256 more steps, the runner checks
again. If the GPU-only graph won, it first measures 16 steps on that graph.
It retries CPU work only when those steps are slower on average than the
previous mixed result. This avoids periodic CPU stalls but can miss a CPU
recovery when GPU performance stays stable. Repeated wins in full comparisons
double the interval up to 1,024 steps. Both graphs occupy device memory.

On one GPU with automatic fetching and overlapped CPU dispatch, each layer
tracks how long the GPU waits for CPU results, separately for each row count.
When the wait exceeds the estimated extra time to fetch all misses, the next
split that would use the CPU fetches as many misses as fit. Repeated delays
extend this to 3, 7, 15, 31 and finally 32 eligible splits. A timely CPU
result ends the backoff. Because brief copies may contend less than a
sustained transfer, the next splits use the standalone CPU price until
waiting again costs more than the extra transfer. The current step always
waits for its own results.
Explicit caps, drafts and multi-GPU execution skip these two adjustments.

`--moe-cache-policy lrfu` retains experts by their decayed use count. Each
distinct expert used by target decode adds one, including CPU-served experts;
counts halve every 16 completed target forwards and survive eviction. Ordinary
GPU offload decode keeps its layer-distance eviction and records counts only
for the prefill borrow below. Empty
usable slots are filled first. An occupied slot receives a CPU-served admission
only when the candidate has a strictly higher count, including this call's use.
Admission also requires use within the preceding 16 forwards, even for an empty
slot; a first-use CPU miss is counted but is not admitted. Current-layer readers
and unfinished admission copies remain protected. When no demand copy uses
the link, automatic LRFU can copy one recurring miss alongside later layers
even if this layer's CPU work lasts less than one copy.
The admission cap subtracts all fetched misses from the number of recurring
misses, including with lowest-ID fetching. Both ordinary hybrid decode and
target decode inside a resident prefill group establish recurrence. The
16-forward history uses completed target forwards, including mixed forwards.

Prefill borrows only its current and actually prefetched working footprint.
It takes empty slots first, then reuses pages this wave loaded and finished;
only while that footprint grows may it replace another cold resident. LRFU
chooses the lowest decode count; LRU chooses the oldest usage, with slot-ID ties.
Original query hits keep their pages. Both policies preserve untouched original
residents in their original slots, with no end-prefill copy-back.
Prompt routes do not enter decode history; target decode riders do, drafts do not.

`--moe-cache-policy lru` retains the previous decode eviction and admission
decisions. The bounded prefill working-set fix applies to both policies.
