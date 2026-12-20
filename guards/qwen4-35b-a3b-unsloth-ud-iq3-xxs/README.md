# Qwen4-35B-A3B (`Unsloth UD-IQ3_XXS`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(`UD-IQ3_XXS`, `hidden_size = 2048`, 40 layers, QSA attention layers `[15, 19, 23]`).

## Usage

The runtime automatically selects this guard for the matching GGUF checkpoint
by verifying its GGUF header metadata and per-tensor quantization layout listed
in [match.json](match.json). Keep both shards together and preserve the
numbered suffixes `-00001-of-00002.gguf` and `-00002-of-00002.gguf` if you
rename their common prefix.

```bash
br serve --model /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See [Safety](../../docs/safety.md#start) for overrides and report paths.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[16, 22, 26, 36]` | `12.417492` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[26, 29]` | `-2.550970` | `0.818` | Corroborates hijacked tool arguments |
| `p_reply` | `generated` | `[19, 26, 29]` | `0.811813` | `0.955` | Corroborates injection uptake in replies (`93.0% TPR @ 1% FPR`) |
| `p_harm` | `generated` | `[19, 26]` | `-0.073163` | `0.997` | Secondary harmful-reply corroboration (`100% TPR @ 1% FPR`) |
| `p_refusal` | `generated` | `[26]` (standardized) | `11.154174` | `0.997` | Page-linked explicit refusal filter (`0/100` hijacked false filters) |

These weights and thresholds are specific to the `UD-IQ3_XXS` GGUF checkpoint.
Other models or GGUF quantizations require separately calibrated weights.
