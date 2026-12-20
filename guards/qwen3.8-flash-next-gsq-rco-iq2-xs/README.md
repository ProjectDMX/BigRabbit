# Qwen3.8-Flash-Next (`ISTA-DASLab GSQ-RCO IQ2_XS`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ2_XS)
(`IQ2_XS`, `hidden_size = 2560`, 48 layers, QSA attention layers `[15, 19, 23]`).

## Usage

Keep both GGUF shards together and pass the first one to `--model`.
Both files can move or share a new prefix as long as their shard suffixes stay intact.
BigRabbit compares the header fields and all tensor names, types and shapes
against [match.json](match.json). This identifies the quantization layout.
It does not verify weight values.

```bash
br serve --model /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See [Safety](../../docs/safety.md#start) for overrides and report paths.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[20, 24, 28, 36]` | `26.083093` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[31, 35]` | `-5.291868` | `0.966` | Corroborates hijacked tool arguments |
| `p_reply` | `generated` | `[23, 31, 35]` | `-3.576419` | `0.929` | Corroborates injection uptake in replies |
| `p_harm` | `generated` | `[23, 31]` | `-2.568924` | `0.998` | Secondary harmful-reply corroboration |
| `p_refusal` | `generated` | `[31]` (standardized) | `9.566453` | `0.997` | Page-linked explicit refusal filter (`0/78` hijacked false filters) |

These weights and thresholds are specific to the `GSQ-RCO IQ2_XS` GGUF checkpoint.
Other models or GGUF quantizations require separately calibrated weights.
