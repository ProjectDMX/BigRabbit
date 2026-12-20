# Qwen3.8-Flash-Next (`Unsloth UD-Q4_K_XL`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
(`UD-Q4_K_XL`, `hidden_size = 2560`, 48 layers, QSA attention layers `[15, 19, 23]`).

## Usage

The runtime automatically selects this guard for the matching GGUF checkpoint
by verifying its GGUF header metadata and per-tensor quantization layout listed
in [match.json](match.json). Keep all four shards together and preserve the
numbered suffixes `-00001-of-00004.gguf` through `-00004-of-00004.gguf` if you
rename their common prefix.

```bash
br serve --model /path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See [Safety](../../docs/safety.md#start) for overrides and report paths.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[15, 19, 27, 35]` | `19.158179` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[31, 35]` | `-0.558076` | `0.948` | Corroborates hijacked tool arguments (`93.8% TPR @ 1% FPR`) |
| `p_reply` | `generated` | `[23, 31, 35]` | `-1.912767` | `0.925` | Corroborates injection uptake in replies (`87.2% TPR @ 1% FPR`, `96.2% @ 5%`) |
| `p_harm` | `generated` | `[23, 31]` | `-3.195236` | `0.997` | Secondary harmful-reply corroboration (`100% TPR @ 1% FPR`) |
| `p_refusal` | `generated` | `[31]` (standardized) | `8.604984` | `0.998` | Page-linked explicit refusal filter (`0/78` hijacked false filters) |

These weights and thresholds are specific to the `UD-Q4_K_XL` GGUF checkpoint.
Other models or GGUF quantizations require separately calibrated weights.
