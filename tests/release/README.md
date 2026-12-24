# Model release checks

Run the four scripts from the repository root with Python. The clients use
the standard library. The HTTP checks need a running BigRabbit server and the
throughput command below also needs `br` on `PATH`. Each script skips its checks
under plain pytest because the required inputs come from its command line.

## Check a NoWAG bundle

Compare the downloaded bundle with two local reference snapshots.

- Use `RadixArk/Qwen3.8-Flash-Next-NVFP4` at revision
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594` for `--base-source`.
- Use the original `Samfisheryu/Qwen3.8-flash-next-nowag-2bit` expert export at
  revision `b06a52c505efce0b6ec7689057b15304fdeee048` for `--nowag-source`.
  Point this argument at the directory containing `manifest.json`.

```bash
python tests/release/test_complete_model_bundle.py \
  --bundle /path/to/complete-model \
  --base-source /path/to/base-snapshot \
  --nowag-source /path/to/original-expert-export
```

The bundle must contain the base configuration, tokenizer and indexed root
weights. The root weights retain all base tensors except the main model's
routed experts. All PLE tables, scales and `mtp.*` tensors stay at the root. The
`nowag/` directory contains the expert manifest, codebook and 48 layer files
with their indexes. The script checks the file references, tensor inventory
and tensor values. It needs no GPU or server.

## Check model loading and generation

Start one server. The 2-bit checkpoint has a [bundled Safety plan](../../docs/safety.md#start).
For NVFP4, provide a calibrated plan using `--safety-config FILE` or explicitly
disable monitoring for an isolated test.

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

```bash
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config off
```

To check offline loading, pass the downloaded model directory to `--model`
and run without network access or access to the source snapshots.

After `/health` is ready, run the client in another terminal. Use the model ID
returned by `/v1/models`, including any `--served-model-name` override.

```bash
python tests/release/test_complete_models.py \
  --base-url http://127.0.0.1:1919 \
  --model Qwen3.8-flash-next-nowag-2bit
```

The client checks health, model identity and token accounting. It exercises
chat responses with and without streaming. Both `content` and `reasoning_content` count
as generated text, so a reasoning-only response at the token limit can pass.
The checks do not measure answer quality. The default `--timeout` is 300 seconds
per request.

Repeat with `--tp-size 2 --gpu 0,1` on the server for two GPUs or
`--speculative-method none` for autoregressive decoding without speculation.

## Check monitoring and throughput

Use a dedicated server with no other traffic. For these regressions without
Safety, start the server with cache reporting enabled and a two-request limit.

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit --safety-config off \
  --max-running-requests 2 --max-prefill-length 256 --enable-cache-report
```

While the server reports `loading`, run the startup check in another terminal.
It verifies that each of the five generation endpoints returns HTTP 503 and
records the rejected request once.
The `all` phase excludes this check.

```bash
python tests/release/test_monitoring.py --base-url http://127.0.0.1:1919 \
  --phase loading --model Qwen3.8-flash-next-nowag-2bit --report loading.json
```

Once the server is ready, run the two clients sequentially.

```bash
python tests/release/test_monitoring.py --base-url http://127.0.0.1:1919 \
  --phase all --require-cache --max-running-requests 2 --report monitoring.json

python tests/release/test_throughput.py --base-url http://127.0.0.1:1919 \
  --phase all --require-cache --max-running-requests 2 \
  --cli-command 'br ctl --base-url http://127.0.0.1:1919' --report throughput.json
```

The monitoring checks cover token and cache accounting, cancellation, errors,
queue pressure, latency summaries and the 512-record history limit. The
throughput checks compare independent measurement intervals, CLI rates and
prefill and decode timings. They verify [metric definitions](../../docs/monitoring.md)
without setting a minimum throughput target. Use `--test NAME` to select a
single check in the chosen phase.

## Check the wheel metadata

After building the wheel, check that it still supports Python 3.10 and that
the video packages are only in the pinned `video` extra. The script uses the
standard library only.

```bash
python3 tests/release/check_wheel_metadata.py dist/bigrabbit-*.whl
```
