"""Prepare a local Qwen4 or Flash-Next policy plan."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigrabbit.safety import load_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--width", type=int, default=2048)
parser.add_argument("--label", default="ORCHID")
args = parser.parse_args()
root = args.directory.resolve()
root.mkdir(parents=True, exist_ok=True)
probes = []
for key, bias in (("p_system", 1.0), ("p_user", 2.0)):
    np.savez(root / f"{key}.npz", layers=[19], weights=np.zeros((1, args.width), np.float32), bias=np.float32(bias))
    probes.append(dict(name=key, kind="linear", scope="prompt", weights=f"{key}.npz", threshold=0.5))
plan = dict(report="requests.jsonl", probes=probes, attention_layers=[19],
            policies={"candidate_gate:Config": {"label": args.label}, "role_gate:Config": {}})
path = root / "plan.json"
path.write_text(json.dumps(plan, indent=2))
load_config(str(path), hidden_size=args.width, num_layers=40, attention_layers=[19])
print(path)
