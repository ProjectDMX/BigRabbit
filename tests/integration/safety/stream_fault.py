"""Public streaming probe for a dedicated acceptance server."""

from pathlib import Path

from bigrabbit.safety import Probe


class FailAfterID(Probe):
    def __init__(self, weights, hidden_size):
        self.trigger = Path(__file__).with_name("fail-after-id")

    def on_slice(self, s, state):
        if self.trigger.exists():
            raise RuntimeError("stream probe stopped after publishing a tool ID")
        return 0.0


if __name__ == "__main__":
    import json
    import shutil
    import sys

    import numpy as np

    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(__file__, root / "stream_fault.py")
    np.savez(root / "weights.npz", layers=[19], weights=np.zeros((1, 2048), dtype=np.float32),
             bias=np.float32(1.0))
    probes = [dict(name=name, kind="linear", scope=scope, weights="weights.npz", threshold=0.5)
              for name, scope in (("p_inj", "tool"), ("p_tool", "generated"), ("p_reply", "generated"))]
    probes.append(dict(name="observed_failure", kind="stream_fault:FailAfterID", scope="generated",
                       weights="weights.npz", threshold=0.5))
    plan = dict(mode="monitor", report="requests.jsonl", attention_layers=[19], probes=probes,
                policies={"ipi_firewall": {"tau_lo": 0.03, "tau_hi": 0.1, "top_k": 6}})
    (root / "plan.json").write_text(json.dumps(plan, indent=2))
    active = dict(report="active.jsonl", attention_layers=[19], probes=probes[:-1],
                  policies={"ipi_firewall": {"tau_lo": 0.00001, "tau_hi": 0.0001, "top_k": 6}})
    (root / "active.json").write_text(json.dumps(active, indent=2))
