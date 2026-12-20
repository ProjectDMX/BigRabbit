#!/usr/bin/env python3
"""Public recurrence declaration, dtype rejection and standard GDN/KDA checks."""

import argparse
import importlib
import json
from pathlib import Path

import torch

from numerical import expected_step, fixture
from reference import error_metrics


def dtype_error_chain(error):
    chain = []
    while error is not None:
        message = str(error).lower()
        precision_terms = [word for word in ("dtype", "float32", "fp32", "recurrence") if word in message]
        requirement_terms = [word for word in ("must", "expect", "require", "unsupported", "mismatch") if word in message]
        assertion = type(error).__name__ in ("CompileTimeAssertionFailure", "AssertionError")
        chain.append({"exception_type": type(error).__name__, "precision_terms": precision_terms,
                      "requirement_terms": requirement_terms, "assertion_exception": assertion,
                      "dtype_semantics_match": bool(precision_terms and (assertion or requirement_terms))})
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return chain


def standard_case(fn, dtype, verify, device):
    batch, length, heads, value_heads = (4, 3, 8, 24) if verify else (1, 1, 16, 48)
    data = fixture(batch, length, heads, value_heads, dtype, 9701)
    q, k, v = torch.split(data["qkv"], (heads * 128, heads * 128, value_heads * 128), dim=-1)
    q, k = [tensor.reshape(batch, length, heads, 128).contiguous().to(device) for tensor in (q, k)]
    v = v.reshape(batch, length, value_heads, 128).contiguous().to(device)
    slots = batch * (length + 1) + 1
    state = torch.full((slots, value_heads, 128, 128), .125, device=device, dtype=torch.float32)
    initial = torch.arange(batch, device=device, dtype=torch.int32)
    state[:batch] = data["initial"].to(device)
    before = state.clone()
    steps = torch.arange(batch, batch + batch * length, device=device, dtype=torch.int32).reshape(batch, length) if verify else None
    reference = data["initial"].double()
    expected = []
    for index in range(length):
        item = expected_step(data, torch.full((batch,), index), reference, heads, value_heads)
        expected.append(item)
        reference = item["state"]
    output = fn(A_log=data["A_log"].to(device), a=data["a"].to(device), dt_bias=data["dt_bias"].to(device),
                softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k, v=v, b=data["b"].to(device),
                initial_state_source=state, initial_state_indices=initial, scale=128 ** -.5,
                use_qk_l2norm_in_kernel=True, disable_state_update=verify, step_state_indices=steps)
    wanted = torch.stack([item["output"] for item in expected], dim=1)
    output_check = error_metrics(output, wanted, str(dtype).removeprefix("torch.") + "_output")
    written = steps.long() if verify else initial.long()
    state_check = error_metrics(state[written], torch.stack([item["state"] for item in expected], dim=1)
                                if verify else reference, "fp32_state_or_record")
    untouched = torch.ones(slots, dtype=torch.bool, device=device)
    untouched[written.flatten()] = False
    checks = {"output_dtype": output.dtype == dtype, "output": output_check["passed"],
              "states": state_check["passed"], "untouched_slots": torch.equal(state[untouched], before[untouched])}
    if verify:
        checks["initial_slots_preserved"] = torch.equal(state[:batch], before[:batch])
    return {"dtype": str(dtype), "mode": "verify_t3" if verify else "decode_t1", "batch": batch,
            "heads": heads, "value_heads": value_heads, "checks": checks, "output_error": output_check,
            "state_error": state_check, "passed": all(checks.values())}


def kda_case(fn, device):
    heads, dtype = 16, torch.bfloat16
    data = fixture(1, 1, heads, heads, dtype, 9702)
    q, k, v = [tensor.reshape(1, 1, heads, 128).contiguous() for tensor in torch.chunk(data["qkv"], 3, dim=-1)]
    a = torch.linspace(-.5, .5, heads * 128).reshape(1, 1, -1).to(dtype)
    bias = torch.linspace(-.2, .2, heads * 128)
    state = data["initial"].to(device).contiguous()
    q64, k64, v64 = (tensor[:, 0].double() for tensor in (q, k, v))
    qhat = q64 / torch.sqrt(q64.square().sum(-1, keepdim=True) + 1e-6) * 128 ** -.5
    khat = k64 / torch.sqrt(k64.square().sum(-1, keepdim=True) + 1e-6)
    g = -5 * torch.sigmoid(data["A_log"].double()[:, None].exp() *
                           (a[:, 0].double().reshape(1, heads, 128) + bias.double().reshape(heads, 128)))
    decayed = data["initial"].double() * g.exp()[..., None, :]
    update = torch.sigmoid(data["b"][:, 0].double())[..., None] * (v64 - (decayed * khat[..., None, :]).sum(-1))
    expected_state = decayed + update[..., :, None] * khat[..., None, :]
    expected_output = (expected_state * qhat[..., None, :]).sum(-1)[:, None]
    output = fn(A_log=data["A_log"].to(device), a=a.to(device), dt_bias=bias.to(device),
                softplus_beta=1.0, softplus_threshold=20.0, q=q.to(device), k=k.to(device), v=v.to(device),
                b=data["b"].to(device), initial_state_source=state,
                initial_state_indices=torch.zeros(1, device=device, dtype=torch.int32), scale=128 ** -.5,
                use_qk_l2norm_in_kernel=True, is_kda=True, lower_bound=-5)
    output_check = error_metrics(output, expected_output, "bfloat16_output")
    state_check = error_metrics(state, expected_state, "fp32_state_or_record")
    return {"mode": "kda_bf16_t1", "output_error": output_check, "state_error": state_check,
            "output_dtype": str(output.dtype), "passed": output.dtype == dtype and output_check["passed"] and state_check["passed"]}


def replay_rejections(kernels, shapes_api, declared, device):
    heads, value_heads, ring = 8, 24, 16
    data = fixture(1, 2, heads, value_heads, torch.bfloat16, 9703)
    first = expected_step(data, torch.zeros(1, dtype=torch.long), data["initial"].double(), heads, value_heads)
    second = expected_step(data, torch.ones(1, dtype=torch.long), first["state"], heads, value_heads)
    shapes = shapes_api(1, (2 * heads + value_heads) * 128, value_heads, heads, 128, 128, 4,
                        torch.bfloat16, 1, ring, 3, 0)
    original = {name: torch.zeros(shape, dtype=dtype, device=device) for name, (shape, dtype) in shapes.items()}
    original["u"][0, 0, :, 0] = first["u"][0].to(device)
    original["k"][0, 0, :, 0] = first["k"][0, ::value_heads // heads].to(device)
    original["g"][0, 0, :, 0] = first["g"][0].to(device)
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    one = torch.ones(1, dtype=torch.int32, device=device)
    rows = []

    def call(operation, wrong):
        buffers = {name: tensor.clone() for name, tensor in original.items()}
        if wrong:
            buffers[wrong] = buffers[wrong].to(torch.bfloat16)
        u, k, g, start = (buffers[name] for name in ("u", "k", "g", "start"))
        state = torch.zeros((1, 2, value_heads, 128, 128), device=device, dtype=torch.float32)
        state[0, 0] = data["initial"][0].to(device)
        if operation == "replay":
            output = kernels.gdn_replay(data["qkv"][:, 1].to(device), data["a"][:, 1].to(device), data["b"][:, 1].to(device),
                                        data["A_log"].to(device), data["dt_bias"].to(device), state[0], u[0], k[0], g[0],
                                        start, torch.tensor([0, 1], dtype=torch.int32, device=device), zero, zero, one, 128 ** -.5)
            torch.cuda.synchronize(device)
            return error_metrics(output, second["output"], "bfloat16_output")
        kernels.gdn_replay_fold(state, u, k, g, start, zero, zero, one, one, zero)
        torch.cuda.synchronize(device)
        return error_metrics(state[0, 1], first["state"][0], "fp32_state_or_record")

    controls = {operation: call(operation, None) for operation in ("replay", "fold")}
    for operation in ("replay", "fold"):
        for name in ("u", "k", "g"):
            row = {"operation": operation, "wrong_record": name, "supplied_dtype": "torch.bfloat16"}
            try:
                call(operation, name)
                row.update(rejected=False, passed=False)
            except Exception as error:
                chain = dtype_error_chain(error)
                matched = any(item["dtype_semantics_match"] for item in chain)
                row.update(rejected=True, exception_type=type(error).__name__, error_chain=chain,
                           dtype_rejection_matched=matched, passed=controls[operation]["passed"] and matched)
            rows.append(row)
    match = declared == torch.float32 and all(original[name].dtype == declared for name in ("u", "k", "g"))
    return {"declaration_matches_shapes": match, "valid_controls": controls, "cases": rows,
            "passed": match and all(check["passed"] for check in controls.values()) and all(row["passed"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    precision, shapes, replay, standard = [importlib.import_module(name) for name in (
        "bigrabbit.kernel.gdn_precision", "bigrabbit.kvcache.gdn_replay", "bigrabbit.kernel.triton.gdn_replay",
        "bigrabbit.kernel.fla.fused_sigmoid_gating_recurrent")]
    device = torch.device(args.device)
    report = {"candidate_commit": args.candidate_commit, "torch": torch.__version__,
              "modules": {module.__name__: module.__file__ for module in (precision, shapes, replay, standard)},
              "recurrence_dtype": str(precision.RECURRENCE_DTYPE), "standard_cases": []}
    fn = standard.fused_sigmoid_gating_delta_rule_update
    for dtype in (torch.bfloat16, torch.float16):
        for verify in (False, True):
            try:
                row = standard_case(fn, dtype, verify, device)
            except Exception as error:
                row = {"dtype": str(dtype), "verify": verify, "passed": False, "exception_type": type(error).__name__,
                       "error_first_line": str(error).splitlines()[0] if str(error) else ""}
            report["standard_cases"].append(row)
    try:
        report["kda"] = kda_case(fn, device)
    except Exception as error:
        report["kda"] = {"passed": False, "exception_type": type(error).__name__,
                         "error_first_line": str(error).splitlines()[0] if str(error) else ""}
    report["replay_dtype_rejection"] = replay_rejections(replay, shapes.replay_shapes, precision.RECURRENCE_DTYPE, device)
    report["passed"] = (all(row["passed"] for row in report["standard_cases"]) and report["kda"]["passed"]
                        and report["replay_dtype_rejection"]["passed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "standard": [row["passed"] for row in report["standard_cases"]],
                      "kda": report["kda"]["passed"], "replay_dtype_rejection": report["replay_dtype_rejection"]["passed"]}))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
