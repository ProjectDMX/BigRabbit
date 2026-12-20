import json
from typing import ClassVar

import numpy as np
import pytest

from bigrabbit.safety import Evidence, PolicyConfig, load_config
from bigrabbit.third_party.safeserve import Policy, ProbeSignal, Role, Span, udf


class SignalConfig(PolicyConfig):
    reason: ClassVar[str] = "Review shared scores"
    roles: list[Role]

    def build(self, thresholds):
        roles = self.roles

        class Reader(Policy):
            name = "reader"

            def signals(self):
                return [ProbeSignal("shared", roles, heads=[])]

            @udf(Role.REPLY)
            def read(self, ctx):
                return ctx.allow()

        return Reader()

    def report(self, ctx):
        return {
            "mass": 0.0,
            "tool": ctx.signal("shared", Span(0, ctx.prompt_len)),
            "control": ctx.signal("shared", Span(20, 21)),
            "reply": ctx.signal("shared"),
        }


@pytest.mark.parametrize(
    "roles, valid",
    [
        pytest.param(["tool_response", "reply"], {"all"}, id="tool-and-reply"),
        pytest.param(["tool_response"], {"tool", "prompt", "all"}, id="tool-only"),
        pytest.param(["reply"], {"generated", "all"}, id="reply-only"),
        pytest.param(["control"], {"generated", "all"}, id="control-only"),
        pytest.param(["control", "reply"], {"generated", "all"}, id="control-and-reply"),
    ],
)
@pytest.mark.parametrize("scope", ["all", "tool", "prompt", "generated"])
def test_signal_scope(tmp_path, roles, valid, scope):
    weights = np.zeros((1, 4), np.float32)
    np.savez(tmp_path / "head.npz", layers=[0], weights=weights, bias=np.float32(0))
    key = f"{__name__}:SignalConfig"
    probe = dict(name="shared", kind="linear", weights="head.npz", threshold=0.5, scope=scope)
    plan = {
        "report": "reports.jsonl",
        "attention_layers": [0],
        "probes": [probe],
        "policies": {key: {"roles": roles}},
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    model = dict(hidden_size=4, num_layers=1, attention_layers=(0,))
    if scope not in valid:
        with pytest.raises(ValueError, match="shared"):
            load_config(path, **model)
        return

    config = load_config(path, **model)
    if scope in {"all", "generated"}:
        scores = [0.25] * 16 + [0.125] * 4 + [0.5] + [0.75] * 4
        start = 16 if scope == "generated" else 0
        evidence = Evidence(
            prompt_tokens=16,
            tool_inputs=[(0, 16)],
            outputs=[("reasoning", 16, 20, ""), ("reply", 21, 25, "")],
            scores={"shared": list(enumerate(scores[start:], start))},
            thresholds={"shared": 0.5},
            attention=[(i, {0: 1.0}) for i in range(16, 26)],
        )
        (candidate,) = config.policies.evaluate(evidence)[key]["candidates"]
        assert candidate["tool"] == (0.25 if "tool_response" in roles else None)
        assert candidate["control"] == (0.5 if "control" in roles else None)
        assert candidate["reply"] == (0.75 if "reply" in roles else None)
