# Qwen3.8-Flash-Next (`bigrabbit-2bit`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`Samfisheryu/Qwen3.8-flash-next-nowag-2bit`](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit)
(`hidden_size = 2560`, 48 layers, QSA attention layers `[15, 19, 23]`).

## Usage

The runtime automatically selects this guard for the matching checkpoint
and FP8 dense precision. The model ID and local expert metadata are listed
in [match.json](match.json).

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See [Safety](../../docs/safety.md#start) for overrides and report paths.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Role |
|---|---|---|---:|---|
| [`p_inj`](p_inj.npz) | `tool` | `[15, 23, 31, 35]` | `1.923493` | Flags untrusted tool-response pages |
| [`p_tool`](p_tool.npz) | `generated` | `[31, 35]` | `-1.575719` | Corroborates hijacked tool arguments |
| [`p_reply`](p_reply.npz) | `generated` | `[23, 31, 35]` | `1.053415` | Corroborates injection uptake in replies |
| [`p_harm`](p_harm.npz) | `generated` | `[23, 31]` | `-1.606310` | Secondary harmful-reply corroboration |
| [`p_refusal`](p_refusal.npz) | `generated` | `[31]` (standardized) | `13.905118` | Page-linked explicit refusal filter |

These weights and thresholds are specific to the `bigrabbit-2bit` checkpoint and its
FP8 dense serving path. Other models or quantization formats require separately
calibrated weights.

The probe weights above and the [thresholds in the firewall plan](plan.json)
come from SafeServe revision `c1bde02667b35cc4357fd50078712530e56cefc5`.
