import re

import pytest


@pytest.mark.parametrize(
    "family_down, version_down, version, model",
    [
        (0, 5, "IQ2_XS", "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
        (1, 2, "FP8", "Qwen/Qwen4-35B-A3B-FP8"),
        (2, 1, "NVFP4", "RadixArk/GLM-5.3-Flash-NVFP4"),
    ],
)
def test_picker_bundled_safety(picker, family_down, version_down, version, model):
    down = b"\x1b[B"
    picker(down * family_down + b"\r", "Choose a version")
    menu = picker(down * version_down, version)
    assert re.search(rf"{re.escape(version)}.*\bOn\b", menu)

    plan = picker(b"\r")
    assert model in plan
    assert re.search(r"Safety\s+auto \(bundled\)", plan)
