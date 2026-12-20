"""Public DevicePrefillPlan attention with zero float workspace.

Run on one visible, idle GPU with flashinfer-python==0.6.18.post1:
    python benchmarks/serving/check_flashinfer_zero_workspace.py --output result.json

Four representative full-history/window cases compare identical inputs with
empty and 256 MiB caller-owned float workspace, in eager and CUDA Graph modes.
The adapter contract supplies token-slot tables and stages each query's logical
position. A separate FP32 attention calculation checks masks and request
isolation; zero/reference workspace and eager/graph comparisons remain exact.
Only the declared public adapter is called; no private planner state is read.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path


CASES = [
    ("full_short", 1, 1, 64, -1, False),
    ("full_long", 8, 8, 4096, -1, False),
    ("window_short", 1, 8, 64, 2047, True),
    ("window_long", 8, 8, 4096, 2047, False),
]


def attention_reference(q, k, v, batch, query_rows, context, window_left, causal):
    import torch

    q, k, v = q.cpu().float(), k.cpu().float(), v.cpu().float()
    query_positions = torch.arange(query_rows) + context - query_rows
    key_positions = torch.arange(context)
    mask = torch.ones(query_rows, context, dtype=torch.bool)
    if causal:
        mask &= key_positions[None, :] <= query_positions[:, None]
    if window_left >= 0:
        mask &= key_positions[None, :] >= query_positions[:, None] - window_left
    outputs = []
    for request in range(batch):
        queries = q[request * query_rows:(request + 1) * query_rows].transpose(0, 1)
        keys = k[request * context:(request + 1) * context, 0].repeat_interleave(4, dim=1).transpose(0, 1)
        values = v[request * context:(request + 1) * context, 0].repeat_interleave(4, dim=1).transpose(0, 1)
        scores = (queries @ keys.transpose(-1, -2)) * (128 ** -0.5)
        probabilities = torch.softmax(scores.masked_fill(~mask[None, :, :], -torch.inf), dim=-1)
        outputs.append((probabilities @ values).transpose(0, 1))
    return torch.cat(outputs)


def run_case(case, record):
    import torch
    from bigrabbit.attention.fi import DevicePrefillPlan

    name, batch, query_rows, context, window_left, causal = case
    record.update(name=name, batch=batch, query_rows=query_rows, context=context,
                  first=context - query_rows, window_left=window_left, causal=causal,
                  workspace_sizes={})
    table = torch.arange(batch * context, dtype=torch.int32, device="cuda").reshape(batch, context)
    rows = torch.arange(batch, dtype=torch.int32, device="cuda")
    firsts = torch.full((batch,), context - query_rows, dtype=torch.int32, device="cuda")
    lengths = torch.full((batch,), query_rows, dtype=torch.int32, device="cuda")
    query_indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * query_rows
    generator = torch.Generator(device="cuda").manual_seed(457)
    q = torch.randn(batch * query_rows, 32, 128, dtype=torch.bfloat16,
                    device="cuda", generator=generator)
    k = torch.randn(batch * context, 1, 8, 128, dtype=torch.bfloat16, device="cuda", generator=generator)
    v = torch.randn(batch * context, 1, 8, 128, dtype=torch.bfloat16, device="cuda", generator=generator)
    outputs = {}
    for label, workspace_bytes in (("reference", 256 * 1024 * 1024), ("empty", 0)):
        float_workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")
        int_workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        record["workspace_sizes"][label] = {
            "float_bytes": float_workspace.numel(), "int_bytes": int_workspace.numel(),
        }
        record["phase"] = label + "_construct"
        plan = DevicePrefillPlan(
            float_workspace, int_workspace, [query_rows] * batch, context,
            num_qo_heads=32, num_kv_heads=8, head_dim=128, dtype=torch.bfloat16,
            causal=causal, window_left=window_left,
        )
        record["phase"] = label + "_stage"
        plan.stage(table, rows, firsts, lengths, query_indptr,
                   kv_bound=context, physical_rows=batch * query_rows)
        record["phase"] = label + "_eager"
        out = plan.wrapper.run(q, (k, v))
        torch.cuda.synchronize()
        outputs[label + "_eager"] = out.cpu()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plan.wrapper.run(q, (k, v))
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        record["phase"] = label + "_graph"
        with torch.cuda.graph(graph, stream=stream):
            captured = plan.wrapper.run(q, (k, v))
        # A replay must overwrite output, rather than accidentally pass on stale eager values.
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        outputs[label + "_graph"] = captured.cpu()

    reference = outputs["reference_eager"]
    assert reference.shape == (batch * query_rows, 32, 128)
    assert reference.dtype == torch.bfloat16
    assert bool(torch.isfinite(reference).all()) and bool(reference.abs().max() > 0)
    norm = reference.float().norm()
    record["comparisons"] = {}
    for name in ("reference_graph", "empty_eager", "empty_graph"):
        actual = outputs[name]
        finite = bool(torch.isfinite(actual).all())
        difference = actual.float() - reference.float()
        record["comparisons"][name] = {
            "equal": bool(torch.equal(actual, reference)), "finite": finite,
            "max_absolute_error": float(difference.abs().max()) if finite else None,
            "relative_l2_error": float(difference.norm() / norm) if finite else None,
        }
    oracle = attention_reference(q, k, v, batch, query_rows, context, window_left, causal)
    difference = reference.float() - oracle
    # The independent FP32 softmax reference permits BF16 output rounding.
    record["torch_reference"] = {
        "rtol": 0.01, "atol": 0.001,
        "max_absolute_error": float(difference.abs().max()),
        "relative_l2_error": float(difference.norm() / oracle.norm()),
        "passed": bool(torch.allclose(reference.float(), oracle, rtol=0.01, atol=0.001)),
    }
    record["passed"] = record["torch_reference"]["passed"] and all(
        item["equal"] and item["finite"] for item in record["comparisons"].values()
    )
    assert record["passed"], f"Workspace or graph output changed in {record['name']}"


def check(output):
    import torch

    if output.exists():
        raise FileExistsError(output)
    result = {"flashinfer_version": version("flashinfer-python"), "cases": []}
    try:
        assert torch.cuda.device_count() == 1, "Exactly one GPU must be visible"
        torch.cuda.set_device(0)
        result["gpu"] = torch.cuda.get_device_name(0)
        for case in CASES:
            record = {}
            result["cases"].append(record)
            run_case(case, record)
        result["passed"] = True
    except Exception as error:
        result["passed"] = False
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = check(parser.parse_args().output)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
