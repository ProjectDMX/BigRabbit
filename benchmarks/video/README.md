# Video benchmarks

## Offline requests

Use a dedicated GPU and a local snapshot. Run from the checkout with the
[video extra](../../docs/install.md#video-generation). Choose a new results
directory for each model, shape and configuration.

```bash
python benchmarks/video/run.py --results /tmp/wan-small --repeats 3 -- \
  --model "$WAN_SMALL" --prompt "Rain falling on a still lake" --gpu 0 \
  --seed 42 --steps 50 --width 832 --height 480 --frames 81

python benchmarks/video/run.py --results /tmp/wan-large --repeats 3 \
  --modes streamed-sync streamed-eager streamed-cyclic streamed-graph -- \
  --model "$WAN_LARGE" --prompt "Rain falling on a still lake" --gpu 0 \
  --seed 42 --steps 50 --width 832 --height 480 --frames 81
```

| Mode | What it measures |
|---|---|
| `resident-eager` | All DiT weights in VRAM |
| `resident-graph` | Resident execution with one complete forward per graph |
| `streamed-sync` | Copy each block on the compute stream before running it |
| `streamed-eager` | Prefetch the next block during compute |
| `streamed-cyclic` | Also prefetch block zero across forward boundaries for even depth |
| `streamed-graph` | Capture copies and compute together, including cyclic prefetch when supported |

The runner interleaves modes. Every trial starts a new process. Trial zero
includes process startup and initial file access for that mode. The OS page
cache may already be warm. Repeats reuse the OS cache, never model objects.
The summary reports medians of process times and medians of per-trial forward
times after the first call. Use at least three repeats for comparisons.
One-forward requests cannot measure steady state. Check per-trial logs and
JSON before interpreting a comparison. Failed and fallback trials are excluded.

The overhead fraction uses streamed graph time divided by the same model's
resident graph time minus one. Graph break-even divides setup time by the
savings over cyclic eager and rounds up. A null break-even means no savings.
Compare it to actual forwards. H3 with two sampling points has only one forward.
Stage times include model loading. Decode includes file writing. The report
also lists nested timings separately. Pinned bytes and H2D counts cover packed
DiT blocks and exclude the encoder and capture warmup.

Profile a separate run. Check graph nodes and copy overlap on the CUDA timeline.
Do not infer exposed copy stalls by summing simultaneous transfers and kernels.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --export=sqlite -o /tmp/wan-trace br generate --model "$WAN_SMALL" --steps 4 \
  --execution streamed-graph --prompt "Rain falling on a still lake" --output /tmp/trace.mp4
```

Run `python benchmarks/video/trace.py /tmp/wan-trace.sqlite` on a single-process,
single-GPU trace. For each launch the tool computes wall time covered by H2D
copies, their intersection with kernels, and time covered by neither. This last
value describes gaps in the traced graph. Other device activity may occupy them.
H2D GB/s uses the union of transfer intervals. Inspect the timeline for event
dependencies before attributing stalls to PCIe.

### Compare with shared inputs

Choose the container on the runner. Put generation flags after `--`, just as
you would for `br video`. By default the runner writes MP4, keeps the current
TF32 settings, draws seeded noise, and uses BF16 decoders for H3 and FP32 for
Wan. The decoder setting leaves the transformer and text encoder unchanged.

```bash
python benchmarks/video/run.py --results /tmp/h3-reference --repeats 3 \
  --modes streamed-cyclic --output-format webm -- \
  --model "$H3" --prompt "Rain falling on a still lake" --gpu 0 \
  --steps 50 --width 832 --height 480 --frames 124 \
  --vae-dtype fp32 --disable-tf32 --noise-file noise.npz \
  --validate-schedule sigmas.npz
```

Each option is independent. For a direct CLI call, select the container with
the suffix of `--output` (`.mp4` or `.webm`). WebM uses PyAV with VP9 and, for
H3, stereo Opus at 48 kHz. The offline and HTTP paths use the same VP9
settings for faster encoding (CRF 30, CPU-used 5, four threads, row
multithreading, no lookahead and a two-second maximum keyframe interval).
The `write_s` metric includes compression and container output.

Both reference files are NumPy archives of finite float32 arrays. Save the
initial Gaussian draws before patching or scaling and the sigma arrays,
including the final zero. For example, given the four NumPy arrays from an H3 run:

```python
np.savez("noise.npz", video=video_noise, audio=audio_rows)
np.savez("sigmas.npz", video=video_sigmas, audio=audio_sigmas)
```

- H3 at the shape above takes `video` of shape `(1, 24, 37, 30, 52)` and
  `audio` of shape `(414, 32)`, with the left channel's rows first. Each
  schedule has `steps` elements.
- Wan takes only `video` in each archive. The noise shape is
  `(1, 16, (frames - 1) // 4 + 1, height // 8, width // 8)` for Wan2.1.
  UniPC uses `steps + 1` sigmas.

Supplied noise replaces seeded initial draws. Schedule validation checks
exact equality before the first denoising forward. A mismatch fails the trial
and excludes it from the summary. See per-trial JSON for the effective decoder
dtype, TF32 settings, output format and validated schedules.

## Persistent requests

Start a fresh [video server](../../docs/cli.md#br-serve---video) with
`--execution streamed-graph --graph-cache-size 2`. For H3, run

```bash
python benchmarks/video/serve.py --results graph.jsonl --repeat 3 \
  --width 832 --height 480 --frames 124 --steps 50 --alternate-width 864
```

Restart with `--execution streamed-cyclic` and repeat with `--results cyclic.jsonl`.
For Wan, use a compatible frame count such as 81. The client measures each HTTP
request through receipt of the video, excluding server startup. It records one
JSON line per response, including SHA-256 and server timings. Repeated identical
requests must return identical bytes. Compare hashes between modes on the same
machine and software stack.

Compare repeats separately from the first request, which includes transformer
loading. With an alternate width the client also measures a new shape, a return
to the original shape and a changed seed. Set `--switch-steps` to shorten those
three trials. Compare only trials with matching settings. A one-entry cache
should evict the original layout when the width changes. Check captures,
replays and fallback before attributing any speedup to graph reuse. Missing
counters are zero. `steady_forward_ms` is the median after the first forward.

### Compare persistent requests with shared inputs

Configure precision and reference files once when starting the worker. The
client checks the effective settings and SHA-256 digests in the response
headers. It reads its own local copies and sends only ordinary generation
parameters and the requested container. File paths never cross the API.

```bash
br serve --video --model "$H3" --gpu 0 --execution streamed-cyclic \
  --vae-dtype fp32 --disable-tf32 --noise-file noise.npz --validate-schedule sigmas.npz
```

In another terminal:

```bash
python benchmarks/video/serve.py --results h3.jsonl --repeat 3 \
  --width 832 --height 480 --frames 124 --steps 50 --output-format webm \
  --vae-dtype fp32 --disable-tf32 --noise-file noise.npz --validate-schedule sigmas.npz
```

Use one shape with fixed noise and one step count with a fixed schedule.
For shape changes or new seeds, start a server without fixed noise and omit
the noise option on the client. A fixed reference file must be supplied to
both the server and client. Mismatches fail the benchmark.
