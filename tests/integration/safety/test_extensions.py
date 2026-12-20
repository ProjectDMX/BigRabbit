"""A third-party probe can use per-request state without handling other requests."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from bigrabbit.safety import Probe, Slice
from test_offline import check_context_rejection, start_llm


FINALIZE_LENGTH = 6
FAILURE_LENGTHS = (3, 4, FINALIZE_LENGTH)
FINALIZE_ERROR = "generated total failed during finalize"


class Counter(Probe):
    def __init__(self, weights, hidden_size):
        self.layer_ids = weights["layers"]
        self.step = float(weights["step"])
        self.width = hidden_size

    def on_slice(self, s: Slice, state):
        assert isinstance(s, Slice) and isinstance(s.req_id, int)
        assert s.tensor.device.type == "cpu" and s.tensor.dtype == torch.float32
        assert s.tensor.shape == (1, self.width)
        assert state.setdefault("request", s.req_id) == s.req_id
        count = state.get("count", 0)
        position, layer = divmod(count, len(self.layer_ids))
        start = state.setdefault("first", s.start) + position
        assert (s.start, s.end, s.layer_no) == (start, start + 1, self.layer_ids[layer])
        state["count"] = count + 1
        if self.streaming and layer == len(self.layer_ids) - 1:
            if s.start == 1 and s.prompt_tokens == 3:
                return None
            if s.start == 1 and s.prompt_tokens == 4:
                return float("nan")
            return self.step * (position + 1)


class Total(Counter):
    streaming = False

    def finalize(self, req_id, state):
        assert req_id == state["request"]
        # The generated scope starts at the prompt length, the full scope at zero.
        if state["first"] == FINALIZE_LENGTH:
            raise RuntimeError(FINALIZE_ERROR)
        return self.step * state["count"]


def exercise(config):
    from bigrabbit.core import SamplingParams

    llm = start_llm(4, config)
    try:
        for size in FAILURE_LENGTHS:
            params = SamplingParams(max_tokens=3, ignore_eos=True, temperature=0)
            with pytest.raises(ValueError, match="safety monitoring failed") as failure:
                llm.generate([list(range(11, 11 + size)), [41, 43]], params)
            if size == FINALIZE_LENGTH:
                assert FINALIZE_ERROR in str(failure.value)
        one = SamplingParams(max_tokens=1, ignore_eos=True, temperature=0)
        result = llm.generate([[51, 53, 55, 57, 59]], one)
        assert len(result[0]["token_ids"]) == 1
        prompt = list(range(1000, 2024))
        with pytest.raises(ValueError, match="prompt is too long"):
            llm.generate([prompt], one)
        result = llm.generate([prompt[:-1]], one)
        assert len(result[0]["token_ids"]) == 1
    finally:
        llm.shutdown()


def check_counts(row, prompt, completion, *, failed=False):
    assert row["status"] == ("error" if failed else "complete")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (prompt, completion)
    end = prompt + completion - 1 if completion else 0
    probes = row["probes"]
    assert set(probes) == {"counter", "total", "new"}
    counter = probes["counter"]
    assert counter["scores"] == [[i, 2 * (i + 1)] for i in range(end)]
    assert counter["score"] == (2 * end if end else None)
    assert counter["flagged"] is (2 * end >= 8)
    for name, count in (("total", end), ("new", completion - 1)):
        if failed:
            count = 0
        assert probes[name]["scores"] == []
        assert probes[name]["score"] == (4 * count if count else None)
        assert probes[name]["flagged"] is (4 * count >= 8)


@pytest.mark.skipif(not os.getenv("BIGRABBIT_TEST_MODEL"), reason="needs model and GPU")
def test_third_party_probes(tmp_path):
    np.savez(tmp_path / "custom.npz", layers=[0, 2], step=2.0)
    config = tmp_path / "safety.json"
    config.write_text(json.dumps({
        "report": "reports.jsonl",
        "probes": [
            dict(name=name, scope=scope, kind="test_extensions:" + kind,
                 threshold=8, weights="custom.npz")
            for name, scope, kind in [
                ("counter", "all", "Counter"),
                ("total", "all", "Total"),
                ("new", "generated", "Total"),
            ]
        ],
    }))
    subprocess.run([sys.executable, __file__, config], check=True)
    rows = [json.loads(line) for line in (tmp_path / "reports.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * len(FAILURE_LENGTHS) + 3
    for size in FAILURE_LENGTHS:
        error, success = sorted(rows[:2], key=lambda row: row["request_id"])
        rows = rows[2:]
        assert (error["request_id"], success["request_id"]) == (0, 1)
        check_counts(error, size, 2 if size == FINALIZE_LENGTH else 0, failed=True)
        assert error["attention"] == [] and error["policies"] == {}
        if size == FINALIZE_LENGTH:
            assert FINALIZE_ERROR in error["error"]
        check_counts(success, 2, 3)
    assert rows[0]["request_id"] == 0
    check_counts(rows[0], 5, 1)
    check_context_rejection(rows[1])
    check_counts(rows[2], 1023, 1)


if __name__ == "__main__":
    exercise(sys.argv[1])
