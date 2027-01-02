# Quality golden set

`prompts.json` is the small synthetic prompt set for the build regression gate
(see [docs/quality.md](../../docs/quality.md#automated-build-regression-gate)).
It is committed data: plain texts, no token IDs, no model artifacts. Captured
reference files are written next to it by
`python -m bigrabbit.quality capture` in a maintenance window.

## Categories and why

| Category | Count | What a regression here means |
| --- | --- | --- |
| `arithmetic` | 3 | Exact multi-digit continuations with one unambiguous answer. Quantized-kernel numerical drift (FP8/INT8/2-bit expert paths) shows up first as argmax flips on low-entropy numeric tokens. |
| `code` | 3 | Function-body continuations from signatures. Structural syntax drift; the expected tokens are high-confidence, so a flip is a real signal rather than sampling noise. |
| `needle` | 2 | A fact embedded in ~1K tokens of filler, then asked back. Attention, KV-cache and chunked-prefill correctness at length — the same regression class the dense-streaming parity suite guards. |

Continuations stay short (≤ 6 tokens) so capture and gate runs are cheap. Keep
a leading space or newline at the prompt/continuation boundary: capture refuses
prompts whose tokenization merges across the boundary.

## Adding a prompt

Add an entry with a unique `id`, one of the three categories (or justify a new
one in the PR), `prompt` and `continuation`. Then re-capture the reference on
the pinned build and commit both files together — a prompt change invalidates
old references.