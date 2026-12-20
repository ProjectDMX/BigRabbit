"""Capture public FP8 outputs against FP64, then compare control/change files.

W8A16 uses bf16 inputs directly. W8A8 uses explicit unit input scale,
avoiding automatic quantization assumptions.
"""

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import re
import statistics
import time

import torch

from reference_rounding import FORMATS, round_to_dtype


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def emit(**record):
    print(json.dumps(record), flush=True)


def errors(output, reference):
    absolute = (output.double() - reference).abs()
    relative = torch.where(reference != 0, absolute / reference.abs(),
                           torch.where(absolute == 0, 0.0, math.inf))
    zero = reference == 0
    return {"max_abs": absolute.max().item(), "max_rel": relative.max().item(),
            "rms": absolute.square().mean().sqrt().item(), "zero_reference": int(zero.sum()),
            "nonzero_at_zero_reference": int((zero & (absolute != 0)).sum())}


def activate(x, activation, scale):
    if activation is None:
        return x
    if activation == "silu":
        return torch.nn.functional.silu(x.float() * scale).to(x.dtype)
    gate, up = x.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(x.dtype)


def operands(rows, columns, inner, seed, device, strided, bias, mode, dtype=torch.bfloat16,
             activation=None, activation_scale=0.75, *, compute_reference=True):
    generator = torch.Generator().manual_seed(seed)

    def values(shape):
        unit = 2 ** {torch.bfloat16: 7, torch.float16: 10, torch.float32: 23}[dtype]
        mantissa = torch.randint(unit, unit * 2, shape, generator=generator).float() / unit
        exponent = torch.randint(-5, 6, shape, generator=generator)
        sign = torch.randint(0, 2, shape, generator=generator).float() * 2 - 1
        return (mantissa * torch.pow(2.0, exponent) * sign).to(dtype)

    width = inner * (2 if activation == "silu_mul" else 1)
    x = values((rows, width)).to(device)
    if activation is not None:
        x.mul_(0.125)
    if strided:
        backing = torch.empty((rows * 2, width), dtype=x.dtype, device=device)
        backing[::2].copy_(x)
        x = backing[::2]
    weight = values((columns, inner)).to(torch.float8_e4m3fn).to(device)
    scale = (torch.rand(columns, generator=generator) * 0.19 + 0.01).to(device)
    offset = values((columns,)).to(device) if bias else None
    if not compute_reference:
        return x, weight, scale, offset, None
    decoded_x = activate(x.cpu(), activation, activation_scale)
    if mode == "w8a8":
        decoded_x = decoded_x.to(torch.float8_e4m3fn)
    reference = decoded_x.double() @ weight.cpu().double().T
    reference *= scale.cpu().double()
    if offset is not None:
        reference = round_to_dtype(reference, x.dtype).double() + offset.cpu().double()
    return x, weight, scale, offset, reference


def fixture_settings(args):
    return {"phase": args.phase, "rows": args.rows, "shapes": args.shapes,
            "dtype": args.dtype, "mode": args.mode,
            "activation": None if args.activation == "none" else args.activation,
            "activation_scale": args.activation_scale, "seed_base": 113,
            "variants": [(False, False), (True, True)]}


def write_fixtures(args, path):
    settings = fixture_settings(args)
    emit(kind="fixture_export", pid=os.getpid(), output=str(path), settings=settings,
         cpu_threads=torch.get_num_threads())
    cells = {}
    for rows in args.rows:
        for columns, inner in args.shapes:
            for strided, bias in settings["variants"]:
                key = f"m{rows}_n{columns}_k{inner}_strided{int(strided)}_bias{int(bias)}"
                x, weight, scale, offset, reference = recreate(key, settings)
                cells[key] = {"x": x.contiguous(), "stride": x.stride(), "weight": weight,
                              "weight_scale": scale, "bias": offset, "reference": reference}
                emit(kind="fixture_ready", key=key)
    torch.save({"settings": settings, "cells": cells}, path)
    emit(kind="fixtures_written", pid=os.getpid(), output=str(path), cells=len(cells))


def stored_operands(cell, device):
    source = cell["x"]
    x = torch.empty_strided(source.shape, cell["stride"], dtype=source.dtype, device=device)
    x.copy_(source)
    weight, scale, bias = (value.to(device) if value is not None else None
                           for value in (cell["weight"], cell["weight_scale"], cell["bias"]))
    return x, weight, scale, bias, cell["reference"]


def capture(args):
    from bigrabbit.kernel.triton.fp8_pertensor_linear import fp8_pertensor_linear, weight_scale_segments

    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    frozen = None
    if args.fixtures:
        path = Path(args.fixtures)
        if not path.exists():
            write_fixtures(args, path)
        frozen = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if frozen["settings"] != fixture_settings(args):
            raise ValueError("fixture settings differ from the requested numeric matrix")
    activation = None if args.activation == "none" else args.activation
    parameters = inspect.signature(fp8_pertensor_linear).parameters
    result, failures, selection_failure = {}, [], None
    if args.select:
        from bigrabbit.kernel.triton.fp8_pertensor_linear import (
            gemv_report, recording, select_gemv_paths,
        )
        try:
            with recording():
                for columns, inner in args.shapes:
                    for rows in args.rows:
                        x, weight, scale, _, _ = operands(
                            rows, columns, inner, 113, device, False, False, args.mode, dtype,
                            activation, args.activation_scale, compute_reference=False)
                        kwargs = {"input_scale": None if args.mode == "w8a16" else
                                  torch.ones((), device=device), "input_act": activation,
                                  "input_act_scale": args.activation_scale}
                        if "decode" in parameters:
                            kwargs["decode"] = args.phase == "decode"
                        if args.mode == "w8a8":
                            kwargs["scale_segments"] = weight_scale_segments(scale)
                        fp8_pertensor_linear(x, weight, scale, **kwargs)
            select_gemv_paths(math.inf, lambda tensor: None, rows=args.rows, per_call=0.0)
            emit(kind="selection", report=gemv_report(), wall_time=time.time(), load=os.getloadavg())
        except Exception as error:
            selection_failure = {"type": type(error).__name__, "message": str(error)}
            failures.append("selection")
            emit(kind="selection_exception", **selection_failure)
    for rows in args.rows:
        for columns, inner in args.shapes:
            for strided, bias in ((False, False), (True, True)):
                key = f"m{rows}_n{columns}_k{inner}_strided{int(strided)}_bias{int(bias)}"
                if frozen is None:
                    x, weight, scale, offset, reference = operands(
                        rows, columns, inner, 113 + rows + columns + inner, device, strided, bias,
                        args.mode, dtype, activation, args.activation_scale)
                else:
                    x, weight, scale, offset, reference = stored_operands(frozen["cells"][key], device)
                kwargs = {"bias": offset, "input_scale": None if args.mode == "w8a16" else
                          torch.ones((), device=device), "input_act": activation,
                          "input_act_scale": args.activation_scale}
                if "decode" in parameters:
                    kwargs["decode"] = args.phase == "decode"
                inputs = {"input_shape": list(x.shape), "input_stride": list(x.stride())}
                try:
                    if args.mode == "w8a8":
                        kwargs["scale_segments"] = weight_scale_segments(scale)
                    output = fp8_pertensor_linear(x, weight, scale, **kwargs)
                    torch.cuda.synchronize(device)
                except Exception as error:
                    failure = {"type": type(error).__name__, "message": str(error)}
                    result[key] = {"output": None, "reference": reference, "failure": failure, **inputs}
                    failures.append(key)
                    emit(kind="shape_exception", key=key, **failure, **inputs)
                    continue
                assert output.shape == (rows, columns), key
                assert output.dtype == x.dtype and output.device == x.device, key
                finite = bool(torch.isfinite(output).all())
                if not finite:
                    nonfinite = {"nan": int(torch.isnan(output).sum()),
                                 "positive_inf": int(torch.isposinf(output).sum()),
                                 "negative_inf": int(torch.isneginf(output).sum())}
                    result[key] = {"output": output.cpu(), "reference": reference, "finite": False,
                                   "failure": "nonfinite output", "nonfinite": nonfinite, **inputs}
                    failures.append(key)
                    emit(kind="shape_failure", key=key, finite=False, **nonfinite)
                    continue
                metrics = errors(output.cpu(), reference)
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                for _ in range(args.warmup):
                    fp8_pertensor_linear(x, weight, scale, **kwargs)
                timing_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(timing_graph):
                    for _ in range(args.repeats):
                        fp8_pertensor_linear(x, weight, scale, **kwargs)
                samples, timing_load = [], []
                for _ in range(7):
                    start.record()
                    timing_graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / args.repeats)
                    timing_load.append({"wall_time": time.time(), "load": os.getloadavg()})
                timing = {"us": statistics.median(samples), "min_us": min(samples),
                          "median_us": statistics.median(samples), "max_us": max(samples),
                          "samples_us": samples, "timing_host_load": timing_load}
                graph_output = None
                if args.graph:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_output = fp8_pertensor_linear(x, weight, scale, **kwargs)
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize(device)
                    torch.testing.assert_close(graph_output, output, rtol=0, atol=0)
                    x.mul_(0.5)
                    changed = fp8_pertensor_linear(x, weight, scale, **kwargs)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    torch.testing.assert_close(graph_output, changed, rtol=0, atol=0)
                    x.mul_(2)
                result[key] = {"output": output.cpu(), "reference": reference, "finite": True,
                               **inputs, **metrics, **timing}
                emit(kind="shape", phase=args.phase, mode=args.mode, dtype=args.dtype, key=key, **metrics,
                     **timing, graph=args.graph,
                     load=os.getloadavg(), wall_time=time.time())
    from bigrabbit.kernel.triton.fp8_pertensor_linear import gemv_report

    report = gemv_report()
    emit(kind="final_selection", report=report)
    if args.selection_output:
        with open(args.selection_output, "w") as stream:
            json.dump(report, stream, indent=2)
    torch.save({"phase": args.phase, "mode": args.mode, "dtype": args.dtype,
                "gpu": torch.cuda.get_device_name(device), "fixtures": args.fixtures,
                "source_revision": args.source_revision,
                "activation": activation, "activation_scale": args.activation_scale, "shapes": result,
                "selection": report, "selection_failure": selection_failure, "failures": failures}, args.output)
    if failures:
        raise AssertionError(f"FP8 failures persisted in {args.output}: {failures}")


def output_ulp(reference, dtype):
    rounded = round_to_dtype(torch.tensor(reference, dtype=torch.float64), dtype).item()
    assert math.isfinite(rounded), "one-output-ULP allowance requires a finite rounded reference"
    precision, minimum = FORMATS[dtype]
    exponent = math.frexp(abs(rounded))[1] - precision if rounded else minimum
    return rounded, math.ldexp(1.0, max(exponent, minimum))


def compare(args):
    assert len(args.before) == len(args.after) == len(args.control_after)
    corrected = args.corrected_control_revision
    if corrected:
        assert corrected == "84a1ef97", "corrected control needs a publicly approved identity"
    groups, prefill_failures, candidate_failures = {}, [], []
    for paths in zip(args.before, args.after, args.control_after):
        before, after, last = [torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                               for path in paths]
        if corrected:
            assert before.get("source_revision") == last.get("source_revision") == corrected, \
                "both corrected-control captures must carry the explicitly selected source revision"
        if after.get("selection_failure"):
            candidate_failures.append((paths[1], "selection", after["selection_failure"]))
        for field in ("phase", "mode", "dtype", "activation", "activation_scale", "gpu"):
            assert before.get(field) == after.get(field) == last.get(field), (field, paths)
        assert before["shapes"].keys() == after["shapes"].keys() == last["shapes"].keys()
        for key, control in before["shapes"].items():
            change, final = after["shapes"][key], last["shapes"][key]
            reference = change["reference"]
            assert torch.equal(control["reference"], reference) and torch.equal(final["reference"], reference), key
            outputs = [record["output"] for record in (control, change, final)]
            dtype = next((output.dtype for output in outputs if output is not None), None)
            if dtype is None:
                dtype = DTYPES[after.get("dtype", "bf16")]
            assert all(output is None or output.dtype == dtype for output in outputs), key
            finite = [output is not None and bool(torch.isfinite(output).all()) for output in outputs]
            known = (not corrected and before.get("activation") == "silu_mul" and dtype in (torch.bfloat16, torch.float16)
                     and re.fullmatch(r"m([2-9]|[1-9]\d+)_n\d+_k\d+_strided1_bias[01]", key) is not None)
            available = finite[0] and finite[2] and not known
            if not finite[1]:
                candidate_failures.append((paths[1], key))
            metrics = [errors(output, reference) if output is not None else
                       {"max_abs": None, "max_rel": None, "rms": None, "zero_reference": int((reference == 0).sum()),
                        "nonzero_at_zero_reference": None} for output in outputs]
            bits = [output.contiguous().view(torch.uint8).reshape(-1, output.element_size())
                    if output is not None else None for output in outputs]
            different = [(bits[index] != bits[1]).any(dim=1).sum().item()
                         if bits[index] is not None and bits[1] is not None else None for index in (0, 2)]
            prefill_ok = before["phase"] != "prefill" or different == [0, 0]
            if not prefill_ok:
                prefill_failures.append((paths[1], key))
            group_key = (before.get("gpu"), before["mode"].removeprefix("wrappers_"), str(dtype))
            group = groups.setdefault(group_key, {"old_maxima": [0.0, 0.0], "new_maximum": -1.0,
                                                  "cells": 0, "unavailable": []})
            group["cells"] += 1
            if available:
                for index, metric in enumerate((metrics[0], metrics[2])):
                    group["old_maxima"][index] = max(group["old_maxima"][index], metric["max_abs"])
            else:
                group["unavailable"].append({"capture": paths[1], "key": key, "old_finite": [finite[0], finite[2]],
                                             "known_old_invalid": known,
                                             "old_failures": [control.get("failure"), final.get("failure")]})
            maximum = metrics[1]["max_abs"] if finite[1] else math.inf
            if maximum > group["new_maximum"]:
                index = int(torch.nan_to_num((outputs[1].double() - reference).abs(), nan=math.inf).argmax()) if outputs[1] is not None else 0
                value = reference.reshape(-1)[index].item()
                rounded, ulp = output_ulp(value, dtype)
                group.update(new_maximum=maximum, output_ulp=ulp,
                             worst={"capture": paths[1], "key": key, "flat_index": index,
                                    "reference_fp64": value, "rounded_reference": rounded,
                                    "output": outputs[1].reshape(-1)[index].item() if outputs[1] is not None else None})
            delta = [(outputs[1].double() - outputs[index].double()).abs()
                     if outputs[1] is not None and outputs[index] is not None else None for index in (0, 2)]
            emit(kind="comparison", capture=paths[1], key=key, phase=before["phase"],
                 dtype=str(dtype), numeric_gated=False, prefill_ok=prefill_ok,
                 baseline_available=available, known_old_invalid=known, finite=finite,
                 changed_elements=different[0], changed_elements_control_after=different[1],
                 control_max=metrics[0]["max_abs"], change_max=metrics[1]["max_abs"], control_after_max=metrics[2]["max_abs"],
                 control_relative=metrics[0]["max_rel"], change_relative=metrics[1]["max_rel"], control_after_relative=metrics[2]["max_rel"],
                 control_rms=metrics[0]["rms"], change_rms=metrics[1]["rms"], control_after_rms=metrics[2]["rms"],
                 zero_reference=metrics[1]["zero_reference"], control_nonzero_at_zero_reference=metrics[0]["nonzero_at_zero_reference"],
                 change_nonzero_at_zero_reference=metrics[1]["nonzero_at_zero_reference"], control_after_nonzero_at_zero_reference=metrics[2]["nonzero_at_zero_reference"],
                 elementwise_max=[value.max().item() if value is not None else None for value in delta],
                 elementwise_rms=[value.square().mean().sqrt().item() if value is not None else None for value in delta],
                 control_us=control.get("us"), change_us=change.get("us"), control_after_us=final.get("us"))
    failed = False
    for (gpu, mode, dtype), group in groups.items():
        old_range = sorted(group["old_maxima"])
        allowed = old_range[1] + group["output_ulp"]
        numeric_ok = group["new_maximum"] <= allowed if not group["unavailable"] else None
        failed |= numeric_ok is not True
        emit(kind="matrix_comparison", gpu=gpu, mode=mode, dtype=dtype, cells=group["cells"],
             corrected_control_revision=corrected,
             old_maximum_range=old_range if not group["unavailable"] else None,
             finite_comparable_old_range=old_range, change_maximum=group["new_maximum"],
             output_ulp=group["output_ulp"], allowed_maximum=allowed if not group["unavailable"] else None,
             numeric_ok=numeric_ok,
             baseline_status="blocked" if group["unavailable"] else "available",
             unavailable_baseline_cells=group["unavailable"],
             known_old_invalid_condition="baseline902 with installed FlashInfer: silu_mul BF16/FP16, M>1, last stride1 and row stride unequal to input width",
             ulp_definition="binade spacing toward increasing magnitude at RNE(reference, output dtype); zero uses minimum subnormal",
             candidate_worst=group["worst"])
    if failed or prefill_failures or candidate_failures:
        raise AssertionError(f"FP8 acceptance failed/blocked: wholematrix={failed}, prefill_bits={prefill_failures}, nonfinite_candidate={candidate_failures}")


def shape(value):
    columns, inner = value.lower().split("x")
    return int(columns), int(inner)


def recreate(key, capture):
    match = re.fullmatch(r"m(\d+)_n(\d+)_k(\d+)_strided([01])_bias([01])", key)
    rows, columns, inner, strided, bias = map(int, match.groups())
    return operands(
        rows, columns, inner, 113 + rows + columns + inner, torch.device("cpu"),
        bool(strided), bool(bias), capture["mode"], DTYPES[capture.get("dtype", "bf16")],
        capture.get("activation"), capture.get("activation_scale", 0.75))


def refresh(args):
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    for key, record in capture["shapes"].items():
        reference = (recreate(key, capture)[-1] if key.endswith("_bias1")
                     else record["reference"])
        changed = int((reference != record["reference"]).sum())
        record.update(reference=reference, **errors(record["output"], reference))
        emit(kind="reference_refresh", key=key, changed_reference_elements=changed,
             max_abs=record["max_abs"], max_rel=record["max_rel"], rms=record["rms"])
    torch.save(capture, args.output)


def bundle(args):
    before = torch.load(args.before, map_location="cpu", weights_only=True)
    after = torch.load(args.after, map_location="cpu", weights_only=True)
    x, weight, scale, offset, expected = recreate(args.key, before)
    assert torch.equal(expected, before["shapes"][args.key]["reference"])
    assert torch.equal(expected, after["shapes"][args.key]["reference"])
    torch.save({"x": x, "weight": weight, "weight_scale": scale, "bias": offset,
                "input_scale": None if before["mode"] == "w8a16" else torch.ones(()),
                "decode": before["phase"] == "decode", "reference_fp64": expected,
                "input_act": before.get("activation"),
                "input_act_scale": before.get("activation_scale", 0.75),
                "control_output": before["shapes"][args.key]["output"],
                "change_output": after["shapes"][args.key]["output"]}, args.output)
    emit(kind="reproduction_bundle", key=args.key, output=args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    frozen = commands.add_parser("fixtures")
    for command in (run, frozen):
        command.add_argument("--output", required=True)
        command.add_argument("--phase", choices=["decode", "prefill"], default="decode")
        command.add_argument("--rows", type=int, nargs="+", default=[1, 2, 8, 32, 64, 65, 96, 128, 129])
        command.add_argument("--shapes", type=shape, nargs="+", default=[(336, 10240), (512, 1024)])
        command.add_argument("--mode", choices=["w8a16", "w8a8"], default="w8a16")
        command.add_argument("--dtype", choices=list(DTYPES), default="bf16")
        command.add_argument("--activation", choices=["none", "silu", "silu_mul"], default="none")
        command.add_argument("--activation-scale", type=float, default=0.75)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--repeats", type=int, default=100)
    run.add_argument("--warmup", type=int, default=10)
    run.add_argument("--graph", action="store_true")
    run.add_argument("--fixtures")
    run.add_argument("--select", action="store_true")
    run.add_argument("--selection-output")
    run.add_argument("--source-revision")
    diff = commands.add_parser("compare")
    diff.add_argument("--before", required=True, nargs="+")
    diff.add_argument("--after", required=True, nargs="+")
    diff.add_argument("--control-after", required=True, nargs="+")
    diff.add_argument("--corrected-control-revision")
    export = commands.add_parser("bundle")
    export.add_argument("--before", required=True)
    export.add_argument("--after", required=True)
    export.add_argument("--key", required=True)
    export.add_argument("--output", required=True)
    update = commands.add_parser("refresh")
    update.add_argument("--capture", required=True)
    update.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "fixtures":
        torch.set_num_threads(4)
        write_fixtures(args, args.output)
    else:
        {"capture": capture, "compare": compare, "bundle": bundle, "refresh": refresh}[args.command](args)


if __name__ == "__main__":
    main()
