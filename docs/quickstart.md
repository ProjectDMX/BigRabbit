# Quick start

**English** | [简体中文](zh-CN/quickstart.md)

After [installation](install.md#install-with-installsh), run [`br start`](cli.md#br-start)
to choose a model and open DSH Web. Use `br start --no-dsh` for a background API
server or `br daemon stop` to release the model. The commands below show how to
run a foreground server directly.

## Launch a server

The complete Flash-Next BigRabbit 2-bit checkpoint automatically selects
the [bundled Safety plan](safety.md#start).

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

It includes the base model's remaining weights, PLE tables, MTP weights, tokenizer
and configuration. No separate base checkpoint or `--nowag-expert-path` is needed.
Allow approximately 92 GiB of disk space for NoWAG or 126 GiB for NVFP4, plus
runtime caches. These sizes are downloads, not GPU-memory requirements.

Several Flash-Next GGUF variants also have [bundled plans](safety.md#start).
For Flash-Next NVFP4, specify a plan calibrated for that checkpoint. Use
`--safety-config off` to run without monitoring.

```bash
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config /path/to/plan.json
```

To download the 2-bit checkpoint once and use a local directory:

```bash
hf download Samfisheryu/Qwen3.8-flash-next-nowag-2bit --local-dir ./flash-next-nowag
br prepare-dense --model ./flash-next-nowag
br serve --model ./flash-next-nowag
```

`prepare-dense` compiles and selects FP8 dense kernels, then exits. Use the same
serving options and cache directories for both commands; see [preparation](install.md#install-from-source).

Pass `--tp-size 2 --gpu 0,1` to split the model across two GPUs. Native MTP drafting
is on by default for both checkpoints; `--speculative-method none` turns it off.
The checkpoint's context limit is kept unchanged. If the configured cache cannot hold
one full request, startup reports the supported length; set
`--max-seq-len-override <tokens>` explicitly or increase cache memory.
`/v1/models` reports that configured limit. With host KV available, Qwen4 defaults
to `overflow`, keeping active KV on the GPU unless a single request outgrows it.
For concurrent long contexts, use `--kv-placement tiered` to let multiple requests
read host KV. This is the default for Qwen3.8-Flash-Next when host KV is available.
Use `--kv-placement gpu` to keep all active KV on the GPU.
Only `--prefix-cache-host-gib 0` disables the entire host tier.

Everything else — dtype, attention and MoE backends, cache sizes, batching,
tool-call and reasoning parsers — resolves from the checkpoint and the GPU; see
[cli.md](cli.md) for the flags. The server is ready when the log reaches
`API server is ready to serve on 127.0.0.1:1919`; generation requests sent
earlier return 503.

## Send a request

In a second terminal, check the model ID.

```bash
curl http://127.0.0.1:1919/v1/models
```

`data[0].context_length` (and `max_model_len`) is the longest request the server
accepts, prompt plus output; `br launch` configures agents from it.

This example uses the 2-bit model above. If `data[0].id` differs, use the
returned ID for `model`.

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-flash-next-nowag-2bit",
    "messages": [{"role": "user", "content": "What is a Mixture-of-Experts model?"}],
    "max_tokens": 256,
    "stream": true
  }'
```

BigRabbit serves the OpenAI API (`/v1/chat/completions`, `/v1/responses`,
`/v1/models`) and the Anthropic API (`/v1/messages`,
`/v1/messages/count_tokens`), so a client library for either works by pointing
its base URL at the server. `POST /generate` takes a raw prompt without a chat
template (`{"prompt": ..., "max_tokens": N, "ignore_eos": false}`, greedy decoding)
and streams `data: {"text": ...}` events; `br ctl generate` wraps it. See [API behaviour](cli.md#api-behaviour)
for request options and limits.

## Chat in the terminal

A simple TUI to interact with the server:

```bash
br shell                                    # attach to the server above
br shell --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit   # start an engine and chat, one process
```

`/help` lists the in-shell commands. Attach mode needs no GPU, so it also drives
a server on another machine (`--server URL`).

## Use a coding agent

```bash
br launch dsh   # dsh / claude / codex / hermes / openclaw / opencode
```

Writes that agent's provider config, installs its CLI if missing (pass `-y` when
there is no interactive terminal, or the install is cancelled), and starts it
against your server. `--dry-run` previews the changes.

DSH can open a public URL without a key. For [web search](cli.md#web-tools),
set `DEEPSEEK_SEARCH_API_KEY` before launching DSH.

DSH opens its Web UI with the bundled [approval plugin](safety.md#approval-in-dsh).
It uses the [pinned DSH release](cli.md#dsh) and asks before executing a
tool call that a matching policy flags. An interactive rejection triggers a
[replay](safety.md#replay-after-rejection) on the next matching request.
Plans with policies buffer each turn by default. Set `"mode": "monitor"` in
the plan for immediate streaming without replay. The other agents keep
their existing permission workflows.
