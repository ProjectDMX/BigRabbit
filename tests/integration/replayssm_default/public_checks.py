#!/usr/bin/env python3
"""Check effective public configuration and actual production pool allocations."""

import argparse
import importlib
import json
import math
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdn-model", required=True)
    parser.add_argument("--plain-model", required=True)
    parser.add_argument("--small-gdn-model", required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    modules = {name: importlib.import_module(name) for name in (
        "bigrabbit.engine.config", "bigrabbit.engine.resolve", "bigrabbit.distributed.info",
        "bigrabbit.models.config", "bigrabbit.kvcache.gdn_replay", "bigrabbit.kvcache.linear_state_pool",
        "bigrabbit.kernel.gdn_precision")}
    config_api, resolve, distributed, models, shapes_api, pools, precision = modules.values()
    report = {"candidate_commit": args.candidate_commit, "torch": torch.__version__,
              "recurrence_dtype": str(precision.RECURRENCE_DTYPE),
              "modules": {name: module.__file__ for name, module in modules.items()},
              "adapter_corrections": [
                  "Allocation and shape/byte comparison use the same model_config.slot_states.",
                  "FP16 allocation uses eager mode.",
                  "The small checkpoint's current public capability resolves to AR despite MTP-named weights."],
              "configuration": [], "allocations": [], "coverage_limits": [
                  "The plain model has no Replay component or MTP. Incompatible linear attention with MTP is untested.",
                  "Allocator checks use a real 36-layer GDN group at the supplied production head dimensions.",
                  "Logical tensor bytes are checked; shared-runtime physical block rounding is outside this runtime=None allocation."]}

    def config(path, tp, dtype, options):
        fields = dict(max_running_req=4, cuda_graph_bs=[1, 2, 4], gdn_replay_buffer_len=32)
        fields.update(options)
        value = config_api.EngineConfig(path, distributed.DistributedInfo(0, tp), dtype, **fields)
        fallbacks = resolve.resolve_config(value)
        return value, fallbacks

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")

    cases = [("default", args.gdn_model, {}, 2, True),
             ("explicit_mtp", args.gdn_model, dict(speculative_method="mtp", speculative_num_steps=2), 2, True),
             ("steps_zero", args.gdn_model, dict(speculative_num_steps=0), 0, False),
             ("method_none", args.gdn_model, dict(speculative_method="none"), 0, False),
             ("manual_ar", args.gdn_model, dict(speculative_method="none", enable_gdn_replayssm=True), 0, True),
             ("plain_default", args.plain_model, {}, 0, False),
             ("small_gdn_default", args.small_gdn_model, {}, 0, False),
             ("invalid_ring", args.gdn_model, dict(gdn_replay_buffer_len=24, enable_gdn_replayssm=True), None, None)]
    for name, path, options, steps, active in cases:
        row = {"name": name, "model_path": path, "requested": options}
        try:
            value, fallbacks = config(path, 1, torch.bfloat16, options)
            row.update(effective_steps=value.speculative_num_steps, effective_method=value.speculative_method,
                       replay_enabled=value.enable_gdn_replayssm, fallbacks=fallbacks,
                       records=pools.replay_records(value), logical_record_bytes=pools.replay_buffer_bytes(value),
                       banks=pools.record_banks(value))
            row["passed"] = (name != "invalid_ring" and value.speculative_num_steps == steps
                             and value.enable_gdn_replayssm == active
                             and (steps == 0 or value.speculative_method == "mtp"))
            if not active:
                row["passed"] &= row["records"] is None and row["logical_record_bytes"] == 0 and row["banks"] == []
            else:
                row["passed"] &= row["records"] is not None and row["logical_record_bytes"] > 0 and bool(row["banks"])
        except Exception as error:
            row.update(error=f"{type(error).__name__}: {error}",
                       passed=name == "invalid_ring" and isinstance(error, ValueError))
        report["configuration"].append(row)
        save()

    group = models.LinearGatedDeltaGroupConfig("public_gdn_allocation", tuple(range(36)), 16, 48, 128, 128, 4, "silu")
    for tp, dtype in ((1, torch.bfloat16), (2, torch.float16)):
        row = {"tp_size": tp, "activation_dtype": str(dtype)}
        try:
            options = dict(speculative_method="mtp", speculative_num_steps=2, enable_gdn_replayssm=True)
            if dtype == torch.float16:
                options.update(cuda_graph_bs=[], cuda_graph_max_bs=0)
            value, _ = config(args.gdn_model, tp, dtype, options)
            records = pools.replay_records(value)
            slot_states = value.model_config.slot_states
            pool = pools.LinearStatePool(group, 4, dtype, torch.device(args.device), tp_size=tp,
                                         records=records, slot_states=slot_states)
            rows, ring, steps, graph_rows = records
            shapes = shapes_api.replay_shapes(36, (2 * 16 + 48) * 128 // tp, 48 // tp, 16 // tp,
                                              128, 128, 4, dtype, rows, ring, steps, graph_rows, slot_states=slot_states)
            tensors = {name: pool.replay.verify_states[name.removeprefix("verify_")]
                       if name.startswith("verify_") else getattr(pool.replay, name) for name in shapes}
            actual = {name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                             "bytes": tensor.numel() * tensor.element_size()} for name, tensor in tensors.items()}
            fixed = {"start", "stats", "graph_rows", "graph_slots", "graph_cu"}
            expected_banks = sorted((1, data["bytes"] // rows) for name, data in actual.items() if name not in fixed)
            actual_bytes = sum(data["bytes"] for data in actual.values())
            declared_bytes = sum(math.prod(shape) * torch.empty((), dtype=kind).element_size() for shape, kind in shapes.values())
            checks = {
                "declared_shapes_dtypes": all(tuple(tensors[name].shape) == shape and tensors[name].dtype == kind
                                              for name, (shape, kind) in shapes.items()),
                "record_fp32": all(tensors[name].dtype == torch.float32 for name in ("u", "k", "g")),
                "recurrence_declaration_fp32": precision.RECURRENCE_DTYPE == torch.float32,
                "records_match_declaration": all(tensors[name].dtype == precision.RECURRENCE_DTYPE for name in ("u", "k", "g")),
                "checkpoint_fp32": pool.recurrent_states.dtype == torch.float32,
                "conv_activation_dtype": pool.conv_states.dtype == dtype,
                "zero_initialized": all(bool((tensor == 0).all()) for tensor in
                                        (*tensors.values(), pool.conv_states, pool.recurrent_states)),
                "logical_bytes_match": actual_bytes == declared_bytes == pools.replay_buffer_bytes(value),
                "banks_match": sorted(pools.record_banks(value)) == expected_banks,
                "production_uk_bytes_per_row": (actual["u"]["bytes"] + actual["k"]["bytes"]) // rows == 37748736 // tp,
            }
            row.update(records=records, tensors=actual, actual_record_bytes=actual_bytes,
                       declared_bytes=declared_bytes, reported_bytes=pools.replay_buffer_bytes(value),
                       reported_banks=pools.record_banks(value), expected_banks=expected_banks,
                       checks=checks, passed=all(checks.values()))
            del tensors, pool
        except Exception as error:
            row.update(error=f"{type(error).__name__}: {error}", passed=False)
        report["allocations"].append(row)
        save()
    print(json.dumps({group: [{"name": row.get("name", row.get("tp_size")), "passed": row["passed"]}
                             for row in report[group]] for group in ("configuration", "allocations")}))
    return int(not all(row["passed"] for group in ("configuration", "allocations") for row in report[group]))


if __name__ == "__main__":
    raise SystemExit(main())
