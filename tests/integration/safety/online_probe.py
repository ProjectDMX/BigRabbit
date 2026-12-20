import json
from pathlib import Path

import torch

from bigrabbit.safety import Probe


class FailDuringStream(Probe):
    def __init__(self, weights, hidden_size):
        self.length = int(weights["length"])

    def on_slice(self, s, state):
        if s.prompt_tokens == self.length and s.start == self.length + 3:
            return None
        return 0.0


class RecordCompletion(Probe):
    streaming = False

    def __init__(self, weights, hidden_size):
        self.log = Path(str(weights["finalizations"]))

    def on_slice(self, s, state):
        state["rows"] = state.get("rows", 0) + 1

    def finalize(self, req_id, state):
        event = [req_id, state["rows"], torch.is_inference_mode_enabled(), torch.is_grad_enabled()]
        with self.log.open("a") as log:
            print(json.dumps(event), file=log)
        return float(state["rows"])
