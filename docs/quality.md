# Flash-Next quality evaluation

In October 2026 we evaluated three Qwen3.8-Flash-Next configurations on
**881 questions across six benchmarks**, with 1,001 answers per configuration.
The [README chart](../assets/readme/quality-delta.svg) highlights the five
benchmarks where bigrabbit-2bit improved on GGUF IQ2_XS. On LiveCodeBench,
GGUF IQ2_XS solved one more problem. We compute the differences in percentage
points from [unrounded scores](data/flash-next-quality.csv). Each checkpoint ran on its
[recorded engine](#models-and-settings), so the comparison includes runtime differences.

## Effective expert weight precision

The bigrabbit-2bit routed experts occupy **4.10 GiB less** than GGUF IQ2_XS,
a 12.4% reduction including quantization overhead. Each checkpoint stores the
same **120,795,955,200 expert parameters** across 48 layers, 512 experts per
layer and three 2560 × 640 projections per expert. [Exact bit-width data](data/flash-next-expert-bpw.csv)

| Model | Stored expert payload (bytes) | Effective bits / weight |
|---|---:|---:|
| NVFP4 | 67,948,314,624 | 4.500039 |
| GGUF IQ2_XS | 35,454,976,000 | 2.348090 |
| bigrabbit-2bit | 31,048,384,512 | 2.056253 |

Effective bits per weight is `8 × stored expert payload bytes / expert parameters`.
The count includes packed weights or assignments, stored codebooks, normalizers,
scales and tensor padding. MTP, shared experts, non-expert tensors and file headers
are outside this comparison. It measures expert compression rather than the size
of the complete model download.

The values were calculated from the tensor headers of the evaluated checkpoint
formats. bigrabbit-2bit includes its shared codebook, packed assignments with
padding, and trained normalizers. NVFP4 includes the packed weights and all stored
scale tensors. The evaluated GGUF IQ2_XS uses a mixture of Q2_0, IQ2_S, IQ2_XXS and
IQ1_M expert tensors, so its effective precision is calculated from those tensors
rather than inferred from the checkpoint name.

## Average on-GPU expert size

The [README chart](../assets/readme/quality-delta.svg) compares bytes per cached
routed expert on one GPU. We use the average across 48 layers with 512 experts
each. The calculation uses the tensor layouts in BigRabbit’s GPU cache.

| Flash-Next format | Bytes per expert | Layout |
|---|---:|---|
| GGUF IQ2_XS | 1,442,810.67 | [Aligned expert banks](data/gguf-memory.csv) with a separate pool per layout, 35,458,514,944 bytes divided by 24,576 experts |
| bigrabbit-2bit | 1,263,360 | Assignments and normalizers, excluding the 49,152-byte codebook shared across the model |
| NVFP4 | 2,764,800 | Marlin layout with two weights per byte and one scale per 16 weights |

The chart uses decimal MB. The BigRabbit representation is 12.4% smaller per
expert than GGUF IQ2_XS and 54.3% smaller than NVFP4. Actual VRAM use also
depends on how many experts are resident, pool sharing and page alignment.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/quality-comparison-dark.svg">
  <img src="../assets/readme/quality-comparison-light.svg" width="900" alt="Stored bits per expert weight and the six benchmark scores for each checkpoint. Exact results follow.">
</picture>

| Benchmark | Questions | NVFP4 | bigrabbit-2bit | GGUF IQ2_XS | Weight |
|---|---:|---:|---:|---:|---:|
| ARC-AGI-2, whole-task pass@2 | 120 | 31/120 · 25.83% | 20/120 · 16.67% | 6/120 · 5.00% | 30 |
| HMMT February 2026 | 33 | 31/33 · 93.94% | 28/33 · 84.85% | 24/33 · 72.73% | 20 |
| LiveCodeBench | 200 | 138/200 · 69.00% | 125/200 · 62.50% | 126/200 · 63.00% | 20 |
| GPQA Diamond | 198 | 174/198 · 87.88% | 161/198 · 81.31% | 151/198 · 76.26% | 15 |
| AIME 2026 | 30 | 28/30 · 93.33% | 28/30 · 93.33% | 23/30 · 76.67% | 5 |
| IFBench, strict | 300 | 205/300 · 68.33% | 197/300 · 65.67% | 168/300 · 56.00% | 5 |
| **Weighted score / 100** | | **64.85** | **57.49** | **49.18** | **95 total** |

The weighted score is `sum(weight × accuracy_percent) / 95`, using exact fractions
before rounding. It is a project-defined aggregate. All six benchmark scores have
full planned coverage for these three configurations.

ARC has two independently generated answers per question; a task passes if at
least one answer solves all its test grids. IFBench uses strict prompt-level
accuracy. Four AutomationBench workflows are excluded from the figure for all
models; the bigrabbit-2bit and IQ2_XS workflow runs ended with errors.

## Models and settings

| Configuration | Model | Recorded runtime |
|---|---|---|
| NVFP4 | [RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) | vLLM 0.32.0, H100, TP2, native FP4/Marlin, FP8 KV |
| bigrabbit-2bit | [Complete bigrabbit-2bit checkpoint](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit/tree/d76a9b24c48e1f6dd737cd7815e647020de01191) | Experimental FreeToken fork on A100, FP8 dense weights, INT8 KV |
| GGUF IQ2_XS | [ISTA-DASLab GGUF checkpoint](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ2_XS) | Strata on A100 |

The complete bigrabbit-2bit release includes the same 49 expert-weight files used
in this evaluation. The 2-bit encoding applies to routed experts. Codebooks and
normalizers use additional storage. The source non-expert and native MTP weights are included.

All models received the same frozen questions, with a 262,144-token context and up
to 65,536 output tokens including reasoning. Non-ARC requests used temperature 0;
ARC used temperature 1 and top-p 0.95. The FreeToken adapter used in this evaluation ignored
per-request seeds. The engines and concurrency levels varied across runs,
so the scores reflect the full serving configurations.

## Automated build regression gate

The benchmark above is a manual, point-in-time evaluation. Between evaluation
windows, quantization and kernel changes can still drift silently. The quality
gate turns the "did the build get worse?" question into a repeatable check:
a small committed golden prompt set is teacher-forced through one reference
build, and every later build is compared against that capture with two metrics
and a pass/fail verdict.

The gate lives in `python/bigrabbit/quality/` (metric core and schema are pure
standard library) and uses the golden set in
[`benchmarks/quality_golden/`](../benchmarks/quality_golden/prompts.json).

### What it measures

For every golden position (one token of each prompt's continuation):

- **Top-1 agreement** — the fraction of positions where the build's highest-scoring
  token equals the reference build's. Ties resolve to the lowest token ID.
- **KL(REF‖RUN)** — the reference distribution renormalized over the stored
  support (reference top-k plus the continuation token) against the same
  support under the new build, averaged over positions. A position where the
  new build gives zero probability to a token the reference weights positively
  contributes an infinite KL, so the gate fails.

The verdict passes when agreement is at least `thresholds.min_top1_agreement`
and the mean KL is at most `thresholds.max_mean_kl` (boundaries pass). Both
thresholds are stored in the reference file; the shipped defaults
(0.95 / 0.10 nats) are starting points — calibrate them on the first real
captures of your checkpoint before trusting a FAIL.

### Capture a reference

Capture needs the checkpoint and a GPU; run it in a maintenance window on a
quiet machine. Per [CONTRIBUTING](../CONTRIBUTING.md), name the build,
checkpoint, precision and hardware — the command records them in the file:

```bash
export PYTHONPATH="$PWD/python"
python -m bigrabbit.quality capture \
  --model "$BR_MODEL" --precision fp8 --hardware "1×RTX 4090" \
  --out benchmarks/quality_golden/reference-$(git rev-parse --short HEAD)-fp8.json
```

The capture prefills prompt + continuation through the engine's DMI logits
([observe generation](logit-readouts.md#observe-generation)), stores the
reference top-1, the top-k support and every reference logprob, and records
the decode-stable prefix texts the HTTP backend replays. Reference files are
schema-versioned (`schema_version: 1`); `python -m bigrabbit.quality validate
REF.json` rejects files from other versions or with missing fields.

### Run the gate

Against a serving build (no local GPU, no tokenizer needed — the server's
`/v1/score` readout supplies the logprobs; top-1 is then restricted to the
stored support):

```bash
python -m bigrabbit.quality compare --reference REF.json \
  --url http://127.0.0.1:1919
```

For an exact full-vocabulary top-1 (release-blocking verdicts), use the engine
backend on the build machine:

```bash
python -m bigrabbit.quality compare --reference REF.json \
  --backend engine --model "$BR_MODEL"
```

Exit codes: `0` pass, `1` gate fail, `2` environment or usage error (bad
reference, unreachable server, tokenizer round-trip drift). Add `--json OUT`
for machine-readable results and `--min-top1` / `--max-kl` to override the
stored thresholds. The score backend verifies the server's prompt-token counts
against what capture recorded; a mismatch aborts instead of guessing.

### Relationship to the manual evaluation

The gate systematizes what the benchmark above does by hand: it does not
replace six-benchmark evaluation, it catches *unintended* per-build drift
(quantization kernels, attention changes, scheduler edits) between evaluation
windows. A passing gate is necessary, not sufficient, for a release.

The gate is deliberately not part of the GPU-free CI suite: it needs the real
model on real hardware. A future CI integration would belong in a scheduled
maintenance job with a GPU runner, comparing the candidate build against the
reference committed on this branch; that design note is tracked with the issue
for this feature.

## Benchmark sources

| Dataset | Frozen revision and selection |
|---|---|
| [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) | `f3283f727488ad98fe575ea6a5ac981e4a188e49`, all 120 evaluation tasks |
| [HMMT February 2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026) | `02fba4f74d8e68e73e66a02d540fd979c05c274c`, all 33 questions |
| [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, latest 200 by contest date / platform-question ID across `test.jsonl` through `test6.jsonl` |
| [GPQA Diamond](https://huggingface.co/datasets/idavidrein/gpqa) | `56686c06f5e19865c153de0fdb11be3890014df7`, all 198 questions, seed-zero choice permutation |
| [AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026) | `d2de22f3c656b4f56cf8981212186377d1e23bc3`, all 30 questions |
| [IFBench](https://huggingface.co/datasets/allenai/IFBench_test) | `2e8a48de45ff3bf41242f927254ca81b59ca3ae2`, all 300 prompts |

The quantization method builds on [NoWag-VQ](https://openreview.net/forum?id=EfTuzTijDo)
([original implementation](https://github.com/LawrenceRLiu/NoWag)). BigRabbit supplies
the expert inference kernels and serving integration.
