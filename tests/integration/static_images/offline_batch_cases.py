"""Run against an installed BigRabbit wheel with BR_IMAGE_MODEL set to a Qwen3.5-0.8B BRW directory."""

import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


LIMIT = 4096
TEXT = "The capital of France is"


def greedy(count):
    from bigrabbit.core import SamplingParams

    return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True)


@pytest.fixture(scope="module")
def inputs():
    from tokenizers import Tokenizer

    path = Path(os.environ["BR_IMAGE_MODEL"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    config = json.loads((path / "config.json").read_text())
    text = tokenizer.encode(TEXT, add_special_tokens=False).ids
    sentence = tokenizer.encode(" The quick brown fox jumps over the lazy dog.", add_special_tokens=False).ids
    picture = [config[key] for key in ("vision_start_token_id", "image_token_id", "vision_end_token_id")]
    picture += tokenizer.encode("What color is this image?", add_special_tokens=False).ids
    png = io.BytesIO()
    Image.new("RGB", (224, 224), "red").save(png, format="PNG")
    return text, sentence, picture, png.getvalue()


def repeated(ids, length):
    return (ids * (length // len(ids) + 1))[:length]


def token_ids(rows):
    return [row["token_ids"] for row in rows]


@pytest.fixture(scope="module")
def offline(inputs):
    from bigrabbit.llm import LLM

    text, _, picture, png = inputs
    llm = LLM(os.environ["BR_IMAGE_MODEL"], max_running_req=2, max_extend_tokens=128,
              max_seq_len_override=LIMIT, cuda_graph_max_bs=2, runtime_cache_gib=1,
              speculative_method="none")
    try:
        single = token_ids(llm.generate([text], greedy(4)))
        mixed = token_ids(llm.generate([picture, text], greedy(4), images=[[png], None]))
        assert list(map(len, single)) == [4] and list(map(len, mixed)) == [4, 4]
        assert mixed[0] != mixed[1], "The text and image controls must distinguish a swapped result"
        yield llm, single, mixed
    finally:
        llm.shutdown()


@pytest.mark.parametrize(("lengths", "bad_at", "attempts"), [
    ((220,), 1, 1), ((127,), 1, 1), ((128,), 1, 1), ((129,), 1, 1),
    ((220,), 0, 1), ((220, 180), 2, 2),
], ids=["text-220", "below-tile", "at-tile", "above-tile", "image-first", "third-request-twice"])
def test_failed_batch_releases_requests(offline, inputs, lengths, bad_at, attempts):
    llm, single, mixed = offline
    text, sentence, picture, png = inputs
    prompts = [repeated(sentence, length) for length in lengths]
    images = [None] * len(prompts)
    prompts.insert(bad_at, picture)
    images.insert(bad_at, [png[:len(png) // 2]])
    for _ in range(attempts):
        with pytest.raises(OSError, match=r"(?i)image|png|truncat|decod|corrupt|read"):
            llm.generate(prompts, greedy(32), images=images)
    assert token_ids(llm.generate([text], greedy(4))) == single
    assert token_ids(llm.generate([picture, text], greedy(4), images=[[png], None])) == mixed


@pytest.mark.parametrize("near_first", [True, False], ids=["broadcast-near-first", "shared-list-near-last"])
def test_per_prompt_context_budget(offline, inputs, near_first):
    llm, single, _ = offline
    text, sentence, _, _ = inputs
    near = repeated(sentence, LIMIT - 1)
    shared = greedy(4)
    prompts = [near, text] if near_first else [text, near]
    rows = token_ids(llm.generate(prompts, shared if near_first else [shared, shared]))
    assert list(map(len, rows)) == ([1, 4] if near_first else [4, 1])
    assert rows[1 if near_first else 0] == single[0]
    assert shared.max_tokens == 4
    assert token_ids(llm.generate([text], shared)) == single


@pytest.mark.parametrize("length", [LIMIT, LIMIT + 1])
def test_full_context_rejects_only_failed_call(offline, inputs, length):
    llm, single, _ = offline
    text, sentence, _, _ = inputs
    with pytest.raises(ValueError, match=r"(?i)context|length|token|limit|prompt"):
        llm.generate([text, repeated(sentence, length)], greedy(4))
    for prompt in (text, TEXT, np.asarray(text, dtype=np.int32)):
        assert token_ids(llm.generate([prompt], greedy(4))) == single


@pytest.mark.parametrize("field", ["sampling_params", "images", "mm_inputs"])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_one_batch_entry_per_prompt(offline, inputs, field, count):
    llm, single, _ = offline
    text = inputs[0]
    options = {"sampling_params": greedy(4)}
    entry = options["sampling_params"] if field == "sampling_params" else None
    options[field] = [entry] * count
    with pytest.raises(ValueError):
        llm.generate([text, text], **options)
    options[field] = [entry]
    assert token_ids(llm.generate([text], **options)) == single
