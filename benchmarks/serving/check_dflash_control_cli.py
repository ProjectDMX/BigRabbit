"""CPU-only checks of the public DFlash control argument contract.

Run with the candidate installed or on PYTHONPATH:
    python benchmarks/serving/check_dflash_control_cli.py --target-config TARGET/config.json \
        --output /tmp/dflash-control-cli.json

Only config metadata is copied; no weights, tokenizer, service, or GPU is used.
Each case calls the public parse_args(args, run_shell=False) in a fresh process
with CUDA_VISIBLE_DEVICES empty. The steps=0 runtime check is intentionally not
claimed by this parser-level acceptance.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


WORKER = """
import json
import sys
from bigrabbit.server.args import parse_args

try:
    config, _ = parse_args(json.loads(sys.argv[1]), run_shell=False)
    result = {"ok": True, "dflash_control": config.dflash_control,
              "speculative_method": config.speculative_method,
              "speculative_num_steps": config.speculative_num_steps}
except Exception as error:
    result = {"ok": False, "type": type(error).__name__, "message": str(error)}
print("PUBLIC_PARSE_RESULT " + json.dumps(result))
"""


def parse_in_subprocess(arguments, experimental):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    environment.pop("BIGRABBIT_EXPERIMENTAL", None)
    if experimental:
        environment["BIGRABBIT_EXPERIMENTAL"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", WORKER, json.dumps(arguments)], env=environment,
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    records = [line.removeprefix("PUBLIC_PARSE_RESULT ") for line in completed.stdout.splitlines()
               if line.startswith("PUBLIC_PARSE_RESULT ")]
    assert len(records) == 1, completed.stdout + completed.stderr
    return json.loads(records[0])


def check(arguments):
    results = {"cases": []}
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    with tempfile.TemporaryDirectory(prefix="dflash-control-public-") as temporary:
        target, draft = Path(temporary) / "target", Path(temporary) / "draft"
        target.mkdir()
        draft.mkdir()
        shutil.copyfile(arguments.target_config, target / "config.json")
        target_config = json.loads(arguments.target_config.read_text())
        text = target_config["text_config"]
        (draft / "config.json").write_text(json.dumps({
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
            "hidden_size": text["hidden_size"], "vocab_size": text["vocab_size"],
            "num_hidden_layers": 1, "num_target_layers": text["num_hidden_layers"],
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
            "intermediate_size": 64, "rms_norm_eps": 1e-6, "hidden_act": "silu",
            "layer_types": ["sliding_attention"], "dtype": "bfloat16",
            "dflash_config": {"block_size": 8, "target_layer_ids": [0], "mask_token_id": 2,
                              "conv_group_size": 16, "conv_kernel_size": 2,
                              "selector_rank": 4, "selector_top_k": 16},
        }))
        base = ["--model", str(target), "--tool-call-parser", "qwen3_coder",
                "--reasoning-parser", "off", "--dtype", "bfloat16"]
        dflash = ["--speculative-method", "dflash", "--speculative-num-steps", "4",
                  "--speculative-draft-model-path", str(draft)]
        requires_dflash = "--dflash-control fixed requires --speculative-method dflash"
        cases = [
            ("default", [], False, None),
            ("explicit_adaptive", ["--dflash-control", "adaptive"], False, None),
            ("fixed", ["--dflash-control", "fixed", *dflash], True, None),
            ("fixed_default_method", ["--dflash-control", "fixed"], True, requires_dflash),
            ("fixed_mtp", ["--dflash-control", "fixed", "--speculative-method", "mtp"], True, requires_dflash),
            ("fixed_none", ["--dflash-control", "fixed", "--speculative-method", "none"], True, requires_dflash),
            ("fixed_without_experiment", ["--dflash-control", "fixed", *dflash], False, "BIGRABBIT_EXPERIMENTAL=1"),
        ]
        for name, extra, experimental, error_text in cases:
            actual = parse_in_subprocess(base + extra, experimental)
            if error_text is None:
                expected_control = "fixed" if name == "fixed" else "adaptive"
                passed = actual["ok"] and actual["dflash_control"] == expected_control
            else:
                passed = not actual["ok"] and actual["type"] == "ValueError" and error_text in actual["message"]
            if name == "fixed" and actual["ok"]:
                passed = passed and actual["speculative_method"] == "dflash" and actual["speculative_num_steps"] == 4
            results["cases"].append({"name": name, "experimental": experimental,
                                      "actual": actual, "passed": passed})
    results["passed"] = all(case["passed"] for case in results["cases"])
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    result = check(parser.parse_args())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
