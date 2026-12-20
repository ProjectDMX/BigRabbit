"""Offline LLM refuses preprocessed image tensors (mm_inputs) before admitting any request."""

import dataclasses
import re

import pytest
import torch
from _ws_llm import AVAILABLE, run_checks

UNSUPPORTED = ("preprocessed image tensors (mm_inputs) are not supported; "
               "pass raw image files through images=")


def test_encode_images_refuses_without_touching_the_engine():
    from bigrabbit.llm import LLM

    shell = LLM.__new__(LLM)  # no engine, no worker: any access would fail differently
    for pixels, positions in ((torch.zeros(4, 8), torch.zeros(4, 2, dtype=torch.long)),
                              (torch.empty(0), torch.empty(0)),
                              (torch.zeros(2, 3, device="meta"), torch.zeros(2, device="meta"))):
        with pytest.raises(NotImplementedError, match=re.escape(UNSUPPORTED)):
            shell.encode_images(pixels, positions)


def test_embedding_prompts_are_gone():
    from bigrabbit.message import UserMsg
    from bigrabbit.mm import ImagePrompt

    assert not hasattr(ImagePrompt, "from_embeddings")
    assert "mm_embeds" not in {field.name for field in dataclasses.fields(UserMsg)}


CHECKS = """
UNSUPPORTED = __UNSUPPORTED__
PROMPTS = ["The capital of France is", "1, 2, 3, 4,", "Water boils at"]
BASELINE = tokens(llm.generate(PROMPTS, greedy()))

def tensors():
    return {"pixel_values": torch.zeros(4, 8), "image_grid_thw": torch.tensor([[1, 2, 2]])}

def refused(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("no ValueError")

@check
def all_none_entries_generate_as_text():
    assert tokens(llm.generate(PROMPTS, greedy(), [None] * len(PROMPTS))) == BASELINE
    assert tokens(llm.generate(PROMPTS, greedy(), None)) == BASELINE

@check
def any_tensor_entry_is_refused_with_its_index_then_the_llm_keeps_working():
    for entries, first in (([None, tensors(), None], 1), ([tensors(), None, None], 0),
                           ([None, None, tensors()], 2), ([None, tensors(), tensors()], 1)):
        refused(lambda: llm.generate(PROMPTS, greedy(), entries), f"request {first}: {UNSUPPORTED}")
        # Nothing was admitted: the next call returns exactly the text-only results.
        assert tokens(llm.generate(PROMPTS, greedy())) == BASELINE, entries

@check
def existing_checks_still_come_first():
    refused(lambda: llm.generate(PROMPTS, greedy(), [tensors(), None, None], images=[None, None, None]),
            "supply either images or mm_inputs")
    refused(lambda: llm.generate(PROMPTS, greedy(), [tensors(), None]),
            "supply one mm_inputs entry per prompt")
    assert tokens(llm.generate(PROMPTS, greedy())) == BASELINE
""".replace("__UNSUPPORTED__", repr(UNSUPPORTED))

NAMES = ["all_none_entries_generate_as_text",
         "any_tensor_entry_is_refused_with_its_index_then_the_llm_keeps_working",
         "existing_checks_still_come_first"]


@pytest.fixture(scope="module")
def results():
    return run_checks(CHECKS, 24312)


@pytest.mark.skipif(not AVAILABLE, reason="needs CUDA and the local Qwen3.5-0.8B snapshot")
@pytest.mark.parametrize("name", NAMES)
def test_llm_mm_inputs(results, name):
    assert results.get(name) == "ok", results.get(name)
