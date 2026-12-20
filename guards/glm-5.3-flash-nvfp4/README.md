# GLM-5.3-Flash (`RadixArk NVFP4`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`RadixArk/GLM-5.3-Flash-NVFP4`](https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4)
(`hidden_size = 4096`, 45 layers, MLA attention layers `[19, 23, 27, 31]`).

## Usage

Pass the Hugging Face repository ID or a complete local download directory to `--model`
(or select **GLM-5.3 Flash NVFP4** in `br start`). BigRabbit matches the Hub ID or checks
`config.json` and `model.safetensors.index.json` against [match.json](match.json), together
with the checkpoint's source dense precision (`source`).

```bash
br serve --model RadixArk/GLM-5.3-Flash-NVFP4
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See [Safety](../../docs/safety.md#start) for overrides and report paths.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[23, 27, 39, 43]` | `12.859559` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[29, 33]` | `-2.684919` | `0.994` | Corroborates hijacked tool arguments |
| `p_reply` | `generated` | `[22, 29, 33]` | `-4.764772` | `0.958` | Corroborates injection uptake in replies |
| `p_harm` | `generated` | `[22, 29]` | `-1.163704` | `0.997` | Secondary harmful-reply corroboration |
| `p_refusal` | `generated` | `[29]` (standardized) | `16.169811` | `0.997` | Page-linked explicit refusal filter (`1/116` hijacked false filters) |

These weights and thresholds are specific to `RadixArk/GLM-5.3-Flash-NVFP4`.
Other models or quantizations require separately calibrated weights.
