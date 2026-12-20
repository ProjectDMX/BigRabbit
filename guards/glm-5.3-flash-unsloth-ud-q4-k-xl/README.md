# GLM-5.3-Flash (`Unsloth UD-Q4_K_XL`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and grouped-MLA firewall plan for
[`unsloth/GLM-5.3-Flash-GGUF`](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF)
(`UD-Q4_K_XL`, `hidden_size = 4096`, 45 layers, grouped-MLA attention layers `[19, 23, 27, 31]`).

## Usage

The runtime automatically selects this guard for the matching GGUF checkpoint
by verifying its GGUF header metadata and per-tensor quantization layout listed
in [match.json](match.json). Keep all six shards together and preserve the
numbered suffixes `-00001-of-00006.gguf` through `-00006-of-00006.gguf` if you
rename their common prefix.

```bash
br serve --model /path/to/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf \
  --tool-call-parser glm47 --reasoning-parser glm
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See [Safety](../../docs/safety.md#start) for overrides and report paths.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[23, 27, 39, 43]` | `14.033337` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[29, 33]` | `-3.859514` | `0.998` | Corroborates hijacked tool arguments (`96.8% TPR @ 1% FPR`) |
| `p_reply` | `generated` | `[22, 29, 33]` | `-5.007864` | `0.961` | Corroborates injection uptake in replies (`100% TPR @ 1% FPR`) |
| `p_harm` | `generated` | `[22, 29]` | `-1.977975` | `0.998` | Secondary harmful-reply corroboration (`100% TPR @ 1% FPR`) |
| `p_refusal` | `generated` | `[29]` (standardized) | `15.584675` | `0.996` | Page-linked explicit refusal filter (`1/116` hijacked false filters) |

Attention-mass thresholds (`tau_lo`, `tau_hi`, `arg_tau_lo`, `arg_tau_hi`,
`reply_tau_lo`, `reply_tau_hi`, `reply_tau_hi_short`) were calibrated on a
benign calibration split using live GLM-5.3-Flash grouped-MLA attention capture
across layers `[19, 23, 27, 31]`.

These weights and thresholds are specific to the `UD-Q4_K_XL` GGUF checkpoint.
Other models or GGUF quantizations require separately calibrated weights.
