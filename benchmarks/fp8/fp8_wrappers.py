"""Public FP8 wrappers, vocabulary prefixes and changing-input graph replay.

Compare capture files with fp8_numeric.py compare. This standalone process uses
the documented decode default; explicit prefill is covered by that functional
driver's --phase prefill.
"""

import argparse
import json
import re

import torch

from fp8_numeric import DTYPES, activate, errors, operands
from reference_rounding import round_to_dtype


def export_fixture(args):
    match = re.fullmatch(r"linear_(bf16|fp16|fp32)_m(\d+)_(None|silu|silu_mul)", args.export_case)
    dtype_name, rows, activation = match.groups()
    rows, dtype = int(rows), DTYPES[dtype_name]
    activation = None if activation == "None" else activation
    torch.set_num_threads(2)
    x, weight, scale, bias, reference = operands(
        rows, args.columns, args.inner, 113 + rows + args.columns + args.inner,
        torch.device("cpu"), True, True, args.mode, dtype, activation)
    activated = activate(x, activation, 0.75)
    decoded = activated.to(torch.float8_e4m3fn) if args.mode == "w8a8" else activated
    dot = decoded.double() @ weight.double().T
    scaled = dot * scale.double()
    metadata = {"key": args.export_case, "mode": args.mode, "dtype": str(dtype),
                "input_shape": list(x.shape), "input_stride": list(x.stride()),
                "weight_shape": list(weight.shape), "output_shape": list(reference.shape),
                "raw_absmax": x.float().abs().max().item(),
                "activated_absmax": activated.float().abs().max().item(),
                "weight_absmax": weight.float().abs().max().item(),
                "scale_min": scale.min().item(), "scale_max": scale.max().item(),
                "bias_absmax": bias.float().abs().max().item(),
                "dot_fp64_absmax": dot.abs().max().item(),
                "scaled_fp64_absmax": scaled.abs().max().item(),
                "reference_fp64_absmax": reference.abs().max().item(),
                "target_max": torch.finfo(dtype).max,
                "target_nonfinite": int((~torch.isfinite(round_to_dtype(reference, dtype))).sum()),
                "input_layout": "packed logical values; recreate empty_strided(input_shape,input_stride) and copy x",
                "use": "synthetic public-API boundary fixture; not captured model activation statistics"}
    torch.save({"x": x.contiguous(), "weight": weight, "weight_scale": scale,
                "bias": bias.float(), "input_scale": None if args.mode == "w8a16" else torch.ones(()),
                "input_act": activation, "input_act_scale": 0.75,
                "activated_input": activated.contiguous(), "dot_fp64": dot,
                "scaled_fp64": scaled, "reference_fp64": reference, "metadata": metadata}, args.output)
    with open(args.output + ".json", "w") as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtypes", nargs="+", choices=list(DTYPES), default=list(DTYPES))
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 65])
    parser.add_argument("--columns", type=int, default=336)
    parser.add_argument("--inner", type=int, default=10240)
    parser.add_argument("--mode", choices=["w8a16", "w8a8"], default="w8a16")
    parser.add_argument("--export-case")
    args = parser.parse_args()
    if args.export_case:
        export_fixture(args)
        return
    from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8LMHead, Fp8PerTensorLinear

    records = {}
    device = torch.device("cuda:0")

    def capture(key, call, x, reference):
        original = x.clone()
        eager = call().clone()
        assert eager.dtype == x.dtype and eager.device == x.device
        assert tuple(eager.shape) == tuple(reference.shape) and torch.isfinite(eager).all()
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        call()  # Set up the public eager prefix before capturing its use.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay_output = call()
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(replay_output, eager, rtol=0, atol=0)
        x.mul_(0.5)
        changed = call().clone()
        replay_output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(replay_output, changed, rtol=0, atol=0)
        x.copy_(original)
        metrics = errors(eager.cpu(), reference)
        records[key] = {"output": eager.cpu(), "reference": reference, **metrics}
        print(json.dumps({"key": key, **metrics, "changed_input_graph": True}), flush=True)

    for dtype_name in args.dtypes:
        dtype = DTYPES[dtype_name]
        for rows in args.rows:
            for activation in (None, "silu", "silu_mul"):
                x, weight, scale, bias, reference = operands(
                    rows, args.columns, args.inner, 113 + rows + args.columns + args.inner,
                    device, True, True, args.mode, dtype, activation)
                state = {"weight": weight, "weight_scale": scale, "bias": bias.float()}
                if args.mode == "w8a8":
                    state["input_scale"] = torch.ones((), device=device)
                layer = Fp8PerTensorLinear(args.inner, args.columns, has_bias=True)
                layer.load_state_dict(state)
                key = f"linear_{dtype_name}_m{rows}_{activation}"
                if activation is None:
                    capture(key, lambda: layer.forward(x), x, reference)
                else:
                    capture(key, lambda: layer.forward_activated(x, activation, 0.75), x, reference)
                    activated = activate(x, activation, 0.75)
                    capture(key + "_separate", lambda: layer.forward(activated), activated, reference)
            x, weight, scale, _, reference = operands(
                rows, args.columns, args.inner, 113 + rows + args.columns + args.inner,
                device, True, False, args.mode, dtype)
            head = Fp8LMHead(args.columns, args.inner)
            state = {"weight": weight, "weight_scale": scale}
            if args.mode == "w8a8":
                state["input_scale"] = torch.ones((), device=device)
            head.load_state_dict(state)
            for prefix in (None, 1, args.columns // 2, args.columns, args.columns + 7):
                columns = args.columns if prefix is None or prefix >= args.columns else prefix
                key = f"head_{dtype_name}_m{rows}_prefix{prefix}"
                capture(key, lambda: head.forward_selected(x, rows=prefix), x, reference[:, :columns])
    torch.save({"phase": "decode", "mode": "wrappers_" + args.mode,
                "dtype": "mixed", "shapes": records}, args.output)


if __name__ == "__main__":
    main()
