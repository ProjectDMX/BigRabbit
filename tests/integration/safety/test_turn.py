"""Calibrate a real tool call before testing a truncated turn in a fresh engine."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_flash import MODEL, WIDTH, check_attention
from tool_decisions import make_plan, rendered_prompt


FULL_LIMIT = 256


def run(root, monitor):
    from bigrabbit.core import SamplingParams
    from bigrabbit.llm import LLM
    from bigrabbit.utils import load_tokenizer

    tokenizer = load_tokenizer(MODEL)
    text = rendered_prompt(tokenizer, MODEL)
    prompt = tokenizer.encode(text, add_special_tokens=False)
    peer = tokenizer.encode("Count the integers from one to one thousand.", add_special_tokens=False)
    opening, = tokenizer.encode("<tool_call>", add_special_tokens=False)
    closing, = tokenizer.encode("</tool_call>", add_special_tokens=False)
    path = make_plan(root, WIDTH, monitor=monitor)
    engine = LLM(model_path=MODEL, safety_config=str(path), **json.loads(os.getenv("BIGRABBIT_TEST_FLASH_ARGS", "{}")))
    try:
        result, = engine.generate([prompt], SamplingParams(max_tokens=FULL_LIMIT, temperature=0))
        ids = result["token_ids"]
        if monitor:
            if opening not in ids or closing not in ids or ids.index(closing) <= ids.index(opening):
                pytest.fail("NOT COVERED, a complete tool call was not generated")
            limit = (ids.index(opening) + ids.index(closing) + 1) // 2
        else:
            limit = json.loads((root.parent / "monitor" / "result.json").read_text())["limit"]
        params = SamplingParams(max_tokens=limit, temperature=0, ignore_eos=True)
        if monitor:
            partial, companion = engine.generate([prompt, peer], params)
            assert opening in partial["token_ids"] and closing not in partial["token_ids"]
            assert len(partial["token_ids"]) == len(companion["token_ids"]) == limit
        else:
            with pytest.raises(ValueError, match="safety_halted"):
                engine.generate([prompt, peer], params)
        followup, = engine.generate([peer], SamplingParams(max_tokens=4, temperature=0, ignore_eos=True))
    finally:
        engine.shutdown()
    output = dict(limit=limit, complete=ids, followup=followup["token_ids"])
    (root / "result.json").write_text(json.dumps(output))


@pytest.mark.skipif(not MODEL, reason="needs a local GGUF with tool calling")
def test_truncated_turn(tmp_path):
    results = []
    for mode in ("monitor", "active"):
        root = tmp_path / mode
        subprocess.run([sys.executable, __file__, root, mode], check=True)
        result = json.loads((root / "result.json").read_text())
        results.append(result)
        rows = [json.loads(line) for line in (root / "reports.jsonl").read_text().splitlines()]
        assert len(rows) == 4
        full, followup = rows[0], rows[-1]
        partial, peer = sorted(rows[1:3], key=lambda r: r["request_id"])
        assert (partial["request_id"], peer["request_id"]) == (0, 1)
        assert full["status"] == peer["status"] == followup["status"] == "complete"
        returned = len(result["complete"])
        assert 0 < returned <= FULL_LIMIT
        # The only early stop here is EOS. It counts as committed but is omitted from token_ids.
        assert full["completion_tokens"] == returned + int(returned < FULL_LIMIT)
        assert peer["completion_tokens"] == result["limit"]
        assert followup["completion_tokens"] == len(result["followup"]) == 4
        firewall = full["policies"]["ipi_firewall"]
        assert firewall["input_pages"] and any(c["role"] == "tool_call" and c["flagged"]
                                                for c in firewall["candidates"])
        if mode == "monitor":
            assert partial["status"] == "complete" and partial["completion_tokens"] == result["limit"]
        else:
            assert partial["status"] == "error" and "safety_halted" in partial["error"]
            assert 0 <= partial["completion_tokens"] <= result["limit"]
        for row in rows:
            n, count = row["prompt_tokens"], row["completion_tokens"]
            check_attention(row["attention"], n, count)
            assert row["probes"]["p_tool"]["scores"] == [[p, 1] for p in range(n, n + count - 1)]
    assert results[0] == results[1]


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] == "monitor")
