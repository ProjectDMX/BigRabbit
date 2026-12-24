"""The tokenizer must be complete before any weight is loaded: `tokenizer/tokenizer.json`, or the pair
`vocab.json` + `merges.txt`. An incomplete one used to encode the prompt to nothing.

Accepted layouts are run with one transformer shard missing, so the run stops at the start of denoising:
reaching that error shows the tokenizer was accepted and encoding completed.
"""

import pytest
from _h3 import REAL, mirror, run_h3, some_shard

pytestmark = REAL
FILES = ["tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json"]
# Weights read into the process push its RSS far above this; the check must fail before that.
NO_WEIGHTS_RSS_MIB = 16 * 1024


def _without(*keep):
    return [f"tokenizer/{f}" for f in FILES if f not in keep]


@pytest.mark.parametrize("keep", [("tokenizer_config.json",), (), ("vocab.json", "tokenizer_config.json")],
                         ids=["config-only", "empty", "vocab-without-merges"])
def test_incomplete_tokenizer_rejected_before_loading(tmp_path, keep):
    m, _, stderr = run_h3(tmp_path, mirror(tmp_path / "h3", drop_files=_without(*keep)), "--steps", "2")
    assert m["returncode"] != 0, stderr[-3000:]
    assert "tokenizer" in stderr.lower() and "incomplete" in stderr.lower(), stderr[-3000:]
    assert m["own_rss_peak_mib"] < NO_WEIGHTS_RSS_MIB, m
    assert not (tmp_path / "rain.mp4").exists()


@pytest.mark.parametrize("keep", [("tokenizer.json", "tokenizer_config.json"),
                                  ("vocab.json", "merges.txt", "tokenizer_config.json")],
                         ids=["tokenizer-json", "vocab-and-merges"])
def test_complete_tokenizer_accepted(tmp_path, keep):
    model = mirror(tmp_path / "h3", drop_files=[*_without(*keep), some_shard("transformer")])
    m, _, stderr = run_h3(tmp_path, model, "--steps", "2")
    assert m["returncode"] == 1, stderr[-3000:]
    assert "transformer is incomplete" in stderr, stderr[-3000:]
