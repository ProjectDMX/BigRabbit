# ReplaySSM tests

Use a source checkout with PyTorch, Triton and CUDA. Run from the repository
root and select a GPU with `CUDA_VISIBLE_DEVICES`.

## Compare recurrent states and outputs

```bash
export PYTHONPATH="$PWD/python"
T=tests/integration/replayssm_default
OUT=$(mktemp -d)
REV=$(git rev-parse HEAD)
python "$T/numerical.py" --candidate-commit "$REV" --output "$OUT/numerical.json"
python "$T/precision_checks.py" --candidate-commit "$REV" --output "$OUT/precision.json"
```

The [CPU reference](reference.py) uses FP64. The reports compare state and
output errors across repeated updates, speculative decoding and batch reordering.
See [ReplaySSM](../../../docs/replayssm.md) for precision and memory use.

## Check configuration and allocation

Set the three model variables to local checkpoint directories. Configuration
uses checkpoint metadata. Allocation checks require a GPU.

```bash
python "$T/public_checks.py" --candidate-commit "$REV" \
  --gdn-model "$GDN_MODEL" --plain-model "$PLAIN_MODEL" --small-gdn-model "$SMALL_GDN_MODEL" \
  --output "$OUT/public.json"
```

Use Qwen3.8-Flash-Next-NVFP4 for `GDN_MODEL`, Qwen3-30B-A3B for `PLAIN_MODEL`
and Qwen3.5-0.8B for `SMALL_GDN_MODEL`.

## Check a running server

Set `URL` to the server root and `MODEL_ID` to the ID from `/v1/models`.
Use an idle server with MTP and Replay enabled.

```bash
python "$T/http_acceptance.py" --base-url "$URL" --model "$MODEL_ID" --output "$OUT/http.json"
```

The client sends a single request, four concurrent requests and a repeat of the
first. Exit status 2 means the server returned incomplete counters.
