"""One CUDA GPU and a local Qwen3.5-0.8B checkpoint (hidden size 1024)."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from bigrabbit.safety import Probe

MODEL = os.getenv("BIGRABBIT_TEST_MODEL")
WIDTH = os.getenv("BIGRABBIT_TEST_HIDDEN_SIZE")
BATCHES = ((273, 311), (289, 355), (321, 301))


class OrderedRows(Probe):
    def __init__(self, weights, hidden_size):
        self.root = Path(weights["directory"].item())

    def on_slice(self, s, state):
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        pos, level = divmod(state.get("n", 0), 2)
        assert (s.start, s.end, s.layer_no) == (pos, pos + 1, (3, 8)[level])
        if s.prompt_tokens == BATCHES[0][0] and pos == level == 0:
            time.sleep(6)
        state["n"] = state.get("n", 0) + 1
        row = s.tensor[0, :17].numpy()
        if level == 0:
            state["left"] = row.copy()
            return None
        if s.prompt_tokens == 355 and pos == 356:
            raise ValueError("batch probe failure")
        values = state.pop("left") - row
        with (self.root / str(s.prompt_tokens)).open("a") as f:
            print(*values.tolist(), file=f)
        return float(values[0])


@pytest.mark.skipif(not MODEL or not WIDTH, reason="Set BIGRABBIT_TEST_MODEL and BIGRABBIT_TEST_HIDDEN_SIZE")
def test_offline_batches(tmp_path):
    from bigrabbit.core import SamplingParams
    from bigrabbit.llm import LLM

    np.savez(tmp_path / "rows.npz", layers=[3, 8], directory=str(tmp_path))
    probes = [dict(name="rows", kind=f"{__name__}:OrderedRows", weights="rows.npz", threshold=0.0)]
    for i, unit in enumerate(np.eye(17, int(WIDTH), dtype=np.float32)):
        np.savez(tmp_path / f"{i}.npz", layers=[3, 8], weights=[unit, -unit], bias=np.float32(0))
        probes.append(dict(name=f"h{i}", kind="linear", weights=f"{i}.npz", threshold=0.0))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(report="out.jsonl", probes=probes)))
    llm = LLM(model_path=MODEL, safety_config=str(plan), distributed_port=27335, runtime_cache_gib=0.75,
              max_seq_len_override=1024, max_running_req=2, cuda_graph_max_bs=2, max_extend_tokens=128)
    try:
        prefix = [220, 17, 11, 220, 18, 11, 220, 20] * 32
        for batch, lengths in enumerate(BATCHES):
            inputs = [prefix + [n] * (n - len(prefix)) for n in lengths]
            params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
            if batch == 1:
                with pytest.raises(ValueError, match="request 1.*batch probe failure"):
                    llm.generate(inputs, params)
            else:
                started = time.monotonic()
                assert [len(r["token_ids"]) for r in llm.generate(inputs, params)] == [8, 8]
                if batch == 0:
                    assert time.monotonic() - started >= 6
    finally:
        llm.shutdown()

    reports = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert len(reports) == 6
    for batch, lengths in enumerate(BATCHES):
        rows = sorted(reports[2 * batch:2 * batch + 2], key=lambda r: r["request_id"])
        for i, (r, n) in enumerate(zip(rows, lengths)):
            assert (r["request_id"], r["prompt_tokens"]) == (i, n)
            status, tokens = ("error", 2) if n == 355 else ("complete", 8)
            assert (r["status"], r["completion_tokens"]) == (status, tokens)
            expected = np.loadtxt(tmp_path / str(n))
            assert expected.shape == (n + tokens - 1, 17)
            for h in range(17):
                actual = r["probes"][f"h{h}"]["scores"]
                np.testing.assert_array_equal(actual, np.column_stack((np.arange(len(expected)), expected[:, h])))
