#!/usr/bin/env python3
"""Direct public ReplaySSM calls against the predeclared FP64 equations."""

import argparse
import importlib
import json
from pathlib import Path

import torch

from reference import error_metrics, reference_step


def fixture(batch, length, heads, value_heads, dtype, seed):
    rng = torch.Generator().manual_seed(seed)
    def sample(shape):
        return (torch.rand(shape, generator=rng) - 0.5).to(dtype)
    return {"qkv": sample((batch, length, (2 * heads + value_heads) * 128)),
            "a": sample((batch, length, value_heads)), "b": sample((batch, length, value_heads)),
            "A_log": torch.linspace(-2, -1, value_heads), "dt_bias": torch.linspace(-.3, .3, value_heads),
            "initial": (torch.rand((batch, value_heads, 128, 128), generator=rng) - .5) * .1}


def expected_step(data, indices, state, heads, value_heads):
    qkv = data["qkv"][torch.arange(len(indices)), indices]
    q, k, v = torch.split(qkv, (heads * 128, heads * 128, value_heads * 128), dim=-1)
    repeat = value_heads // heads
    q = q.reshape(-1, heads, 128).repeat_interleave(repeat, dim=1)
    k = k.reshape(-1, heads, 128).repeat_interleave(repeat, dim=1)
    return reference_step(state, q, k, v.reshape(-1, value_heads, 128),
                          data["a"][torch.arange(len(indices)), indices],
                          data["b"][torch.arange(len(indices)), indices],
                          data["A_log"], data["dt_bias"], 128 ** -.5)


def trajectory(case, partitions, kernels, shapes_api, device):
    batch, heads, value_heads, ring = (case[key] for key in ("batch", "heads", "value_heads", "ring"))
    dtype = getattr(torch, case["dtype"])
    length = 3 * ring + 13
    data = fixture(batch, length, heads, value_heads, dtype, 20261103)
    original = fixture(batch, length, heads, value_heads, dtype, 20261104)
    shapes = shapes_api(1, (2 * heads + value_heads) * 128, value_heads, heads, 128, 128,
                        4, dtype, batch + 1, ring, 3, batch + 1)
    buffers = {name: torch.zeros(shape, dtype=kind, device=device) for name, (shape, kind) in shapes.items()}
    u, k, g, start, stats = (buffers[name] for name in ("u", "k", "g", "start", "stats"))
    state = torch.zeros((1, 2 * batch + 1, value_heads, 128, 128), dtype=torch.float32, device=device)
    state[0, :batch] = data["initial"].to(device)
    state[0, 2 * batch].fill_(.125)
    for tensor in (u, k, g):
        tensor[:, batch].fill_(.375)
    checks = {}
    cursor = torch.zeros(batch, dtype=torch.int32)
    checkpoint_positions = torch.zeros(batch + 1, dtype=torch.int32)
    expected_stats = torch.zeros(2, dtype=torch.int64)
    reference = data["initial"].double()
    call_index = 0

    def note(name, result):
        entry = checks.setdefault(name, {"checks": 0, "passed": True, "worst_max_scaled_error": 0.0})
        entry["checks"] += 1
        entry["passed"] &= result["passed"]
        if result.get("max_scaled_error", 0) >= entry["worst_max_scaled_error"]:
            entry["worst_max_scaled_error"] = result.get("max_scaled_error", 0)
            entry["worst_metrics"] = result
        if not result["passed"] and "first_failure" not in entry:
            entry["first_failure"] = {"call": call_index, "positions": cursor.tolist(), **result}

    def exact(name, condition):
        note(name, {"passed": bool(condition)})

    def numeric(name, actual, expected, tolerance="fp32_state_or_record"):
        note(name, error_metrics(actual, expected, tolerance))

    for name, tensor in (("u", u), ("k", k), ("g", g), ("checkpoint", state)):
        exact(name + "_fp32", tensor.dtype == torch.float32)

    def call(width, source):
        nonlocal cursor, reference, call_index
        order = torch.arange(batch).roll(call_index % batch) if case.get("reorder") else torch.arange(batch)
        rows = order.to(device=device, dtype=torch.int32)
        ends = cursor[order].to(device)
        widths = torch.full((batch,), width, device=device, dtype=torch.int32)
        before_start = start.clone()
        records_before = [tensor.clone() for tensor in (u, k, g)]
        kernels.gdn_replay_fold(state, u, k, g, start, rows, rows, rows, ends, widths)
        folding = cursor + width - checkpoint_positions[:batch] > ring
        for row in torch.nonzero(folding).flatten().tolist():
            numeric("fold_state", state[0, row], reference[row])
        exact("fold_preserves_positions", torch.equal(start, before_start))
        exact("fold_preserves_records", all(torch.equal(a, b) for a, b in zip((u, k, g), records_before)))
        expected_stats[0] += int(folding.sum())
        expected_stats[1] += int((cursor - checkpoint_positions[:batch])[folding].sum())
        checkpoint_positions[:batch][folding] = cursor[folding]
        kernels.gdn_replay_advance(start, stats, rows, ends, widths, ring)
        exact("advance_positions", torch.equal(start.cpu(), checkpoint_positions))
        exact("advance_stats", torch.equal(stats.cpu(), expected_stats))
        expected = []
        for offset in range(width):
            item = expected_step(source, cursor.long() + offset, reference, heads, value_heads)
            reference = item["state"]
            expected.append(item)
        chunks = {name: [source[name][row, int(cursor[row]):int(cursor[row]) + width].to(device)
                         for row in order.tolist()] for name in ("qkv", "a", "b")}
        positions = [torch.arange(int(cursor[row]), int(cursor[row]) + width, device=device, dtype=torch.int32)
                     for row in order.tolist()]
        if case.get("padding"):
            for name in chunks:
                chunks[name].append(source[name][0, :width].to(device))
            rows = torch.cat((rows, torch.tensor([-1], dtype=torch.int32, device=device)))
            positions.append(torch.arange(width, dtype=torch.int32, device=device))
        slots = rows.clamp_min(0)
        cu = torch.arange(len(rows) + 1, device=device, dtype=torch.int32) * width
        result = kernels.gdn_replay(torch.cat(chunks["qkv"]), torch.cat(chunks["a"]), torch.cat(chunks["b"]),
                                    source["A_log"].to(device), source["dt_bias"].to(device), state[0], u[0], k[0], g[0],
                                    start, cu, slots, rows, torch.cat(positions), 128 ** -.5)
        exact("output_dtype", result.dtype == dtype)
        result = result.reshape(len(rows), width, value_heads, 128)
        wanted = torch.stack([item["output"] for item in expected], dim=1)
        numeric("outputs", result[:batch], wanted[order], case["dtype"] + "_output")
        for row in range(batch):
            indices = (cursor[row].long() + torch.arange(width)) % ring
            numeric("u_records", u[0, row, :, indices].permute(1, 0, 2),
                    torch.stack([item["u"][row] for item in expected]))
            numeric("k_records", k[0, row, :, indices].permute(1, 0, 2),
                    torch.stack([item["k"][row, ::value_heads // heads] for item in expected]))
            numeric("g_records", g[0, row, :, indices].transpose(0, 1),
                    torch.stack([item["g"][row] for item in expected]))
        if case.get("padding"):
            exact("padding_zero_output", bool((result[-1] == 0).all()))
        exact("unused_row_records", all(bool((tensor[:, batch] == .375).all()) for tensor in (u, k, g)))
        exact("unused_slot_state", bool((state[0, 2 * batch] == .125).all()))
        exact("call_preserves_positions", torch.equal(start.cpu(), checkpoint_positions))
        cursor += width
        call_index += 1

    if case.get("discard"):
        call(4, original)
        cursor = torch.arange(batch, dtype=torch.int32)
        reference = data["initial"].double()
        for position in range(batch - 1):
            item = expected_step(original, torch.full((batch,), position), reference, heads, value_heads)
            reference = torch.where((cursor > position)[:, None, None, None], item["state"], reference)
        for row in range(batch):
            for name in ("qkv", "a", "b"):
                data[name][row, :int(cursor[row])] = original[name][row, :int(cursor[row])]
    remaining, part = 3 * ring + 5, 0
    while remaining:
        width = min(partitions[part % len(partitions)], remaining)
        call(width, data)
        remaining -= width
        part += 1
    rows = torch.arange(batch, dtype=torch.int32, device=device)
    before_start, before_state = start.clone(), state[0, :batch].clone()
    kernels.gdn_replay_fold(state, u, k, g, start, rows, rows, rows + batch, cursor.to(device), torch.zeros_like(rows))
    numeric("final_state", state[0, batch:2 * batch], reference)
    exact("materialize_preserves_source", torch.equal(state[0, :batch], before_state))
    exact("materialize_preserves_positions", torch.equal(start, before_start))
    exact("multiple_folds", int(expected_stats[0]) >= 3 * batch)
    return {"partitions": partitions, "positions": cursor.tolist(), "fold_stats": expected_stats.tolist(),
            "record_dtypes": {name: str(buffers[name].dtype) for name in ("u", "k", "g")},
            "passed": all(check["passed"] for check in checks.values()), "checks": checks,
            "final_state_cpu": state[0, batch:2 * batch].cpu()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    kernels = importlib.import_module("bigrabbit.kernel.triton.gdn_replay")
    shapes = importlib.import_module("bigrabbit.kvcache.gdn_replay")
    cases = [dict(name="partition_fold", dtype="bfloat16", batch=1, heads=16, value_heads=48, ring=16),
             dict(name="accepted_prefix", dtype="bfloat16", batch=4, heads=8, value_heads=24, ring=32, discard=True),
             dict(name="padding_reorder", dtype="float16", batch=4, heads=16, value_heads=48, ring=16, padding=True, reorder=True),
             dict(name="long_history", dtype="bfloat16", batch=1, heads=8, value_heads=24, ring=32)]
    report = {"candidate_commit": args.candidate_commit, "torch": torch.__version__, "device": args.device,
              "modules": {module.__name__: module.__file__ for module in (kernels, shapes)}, "cases": []}
    for case in cases:
        runs = [trajectory(case, partition, kernels, shapes.replay_shapes, torch.device(args.device))
                for partition in ([1], [3, 1, 4, 2])]
        agreement = error_metrics(runs[0].pop("final_state_cpu"), runs[1].pop("final_state_cpu"), "fp32_state_or_record")
        report["cases"].append({**case, "runs": runs, "partition_final_state_agreement": agreement,
                                "passed": all(run["passed"] for run in runs) and agreement["passed"]})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"case": case["name"], "passed": report["cases"][-1]["passed"]}), flush=True)
    return int(not all(case["passed"] for case in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
