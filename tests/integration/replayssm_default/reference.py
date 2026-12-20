"""Independent FP64 GDN equations; no product modules are imported."""

import torch


# Fixed before any candidate execution; outputs are compared to unrounded FP64.
TOLERANCES = {
    "fp32_state_or_record": (3e-5, 3e-4),
    "bfloat16_output": (3e-5, 8e-3),
    "float16_output": (3e-5, 1e-3),
}


def reference_step(state, q, k, v, a, b, A_log, dt_bias, scale):
    """One step with q/k already expanded to the corresponding value heads."""
    state, q, k, v, a, b, A_log, dt_bias = [
        value.detach().to(device="cpu", dtype=torch.float64)
        for value in (state, q, k, v, a, b, A_log, dt_bias)
    ]
    qhat = q / torch.sqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) * scale
    khat = k / torch.sqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    g = -A_log.exp() * torch.logaddexp(torch.zeros_like(a), a + dt_bias)
    beta = torch.sigmoid(b)
    decayed = g.exp()[..., None, None] * state
    u = beta[..., None] * (v - (decayed * khat[..., None, :]).sum(dim=-1))
    updated = decayed + u[..., :, None] * khat[..., None, :]
    output = (updated * qhat[..., None, :]).sum(dim=-1)
    return {"state": updated, "output": output, "u": u, "k": khat, "g": g}


def error_metrics(actual, expected, tolerance):
    actual = actual.detach().to(device="cpu", dtype=torch.float64)
    expected = expected.detach().to(device="cpu", dtype=torch.float64)
    if actual.shape != expected.shape:
        return {"passed": False, "shape": list(actual.shape), "expected_shape": list(expected.shape)}
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    if not bool(finite.all()):
        return {"passed": False, "nonfinite_values": int((~finite).sum())}
    atol, rtol = TOLERANCES[tolerance]
    difference = (actual - expected).abs()
    scaled = difference / (atol + rtol * expected.abs())
    reference_norm = float(torch.linalg.vector_norm(expected))
    return {"passed": bool((scaled <= 1).all()), "atol": atol, "rtol": rtol,
            "max_absolute_error": float(difference.max()),
            "max_scaled_error": float(scaled.max()),
            "relative_l2_error": float(torch.linalg.vector_norm(difference)) / reference_norm
            if reference_norm else None}
