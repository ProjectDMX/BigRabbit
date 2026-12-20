# Qwen4 HTTP tests

The client uses the Python standard library and reads the served model ID from
`/v1/models`. Run it from the repository root against an idle server. Match
`--tp` and `--speculation` to the server settings.

```bash
T=tests/integration/qwen4_a3b
python "$T/accept.py" --suite core --tp 1 --speculation none
```

Prompt counts use the [Qwen4 tokenizer at the reference revision](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md).
The core suite checks completions, streaming, batching and stop strings. The
full suite also checks reasoning history, tools and error responses. Use
`--suite flash-next` for Qwen3.8-Flash-Next.

## Long prompts and context limits

Set `Q4_FIRST_SPLIT` to the first Qwen4 UD-Q4_K_XL shard and keep both files
in the same directory. The matching checkpoint uses [bundled Safety](../../../docs/safety.md#start).

```bash
br serve --model "$Q4_FIRST_SPLIT" --max-seq-len-override 4096 --speculative-method mtp
```

In another terminal, run the long lookup against that server.

```bash
python tests/integration/qwen4_a3b/accept.py --suite full --speculation mtp --long-lookup
```

Use `--context-boundary N` with the configured context limit to check an exact
fit, an oversized request and recovery. Set `--url` for a nondefault server.

## Compare outputs

Use the same checkpoint and quantization for both engines. To collect reference
prefixes from an independent server that supports completion log probabilities,
set `REFERENCE_URL` to its root URL. The second command queries BigRabbit.

```bash
python "$T/accept.py" --url "$REFERENCE_URL" --capture-reference /tmp/qwen4-reference.json
python "$T/accept.py" --suite core --speculation none --reference /tmp/qwen4-reference.json
```

For a local BF16 checkpoint, [capture_bf16.py](capture_bf16.py) can generate
a reference on a CPU host with enough memory for all weights.

```bash
python "$T/capture_bf16.py" "$QWEN4_BF16" /tmp/qwen4-bf16.json
```

For Qwen3.6 FP8 weight compatibility, run
`python "$T/check_qwen36_fp8.py" "$QWEN36_FP8"` with a local checkpoint directory.
