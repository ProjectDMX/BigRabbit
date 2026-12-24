# Offline video benchmarks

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
