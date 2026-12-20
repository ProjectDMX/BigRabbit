import re

import pytest

DOWN, UP, ENTER, ESC = b"\x1b[B", b"\x1b[A", b"\r", b"\x1b"
QWEN_VERSIONS = ("UD-Q4_K_XL", "UD-IQ3_XXS", "FP8", "NVFP4", "BF16")


@pytest.fixture
def qwen(picker):
    picker(DOWN, "Qwen4-35B-A3B")
    picker(ENTER, "Choose a version", *QWEN_VERSIONS, "Download")
    return picker


def test_back_then_cancel(picker):
    picker(ENTER, "Flash-Next", "Choose a version")
    picker(ESC, "Choose a model")
    assert "http://127.0.0.1:" not in picker(ESC)


@pytest.mark.parametrize(
    ("keys", "quant", "safety"),
    [
        ((), "UD-Q4_K_XL", "auto (bundled)"),
        ((DOWN,), "UD-IQ3_XXS", "auto (bundled)"),
        ((DOWN, UP), "UD-Q4_K_XL", "off"),
    ],
)
def test_safety_is_per_version(qwen, keys, quant, safety):
    if keys:
        qwen(b"s", "Off")
        for key in keys:
            qwen(key, "UD-Q4_K_XL")
    plan = qwen(ENTER)
    assert "/Qwen4-35B-A3B" in plan and quant in plan
    assert re.search(r"Safety\s+" + re.escape(safety), plan)
    assert all(field in plan for field in ("Model", "GPU", "API"))


@pytest.fixture
def unmatched(qwen, picker_options):
    for version in QWEN_VERSIONS[1:]:
        screen = qwen(DOWN, version)
        if any(version in row and "No matching plan" in row for row in screen.splitlines()):
            if "--plan" in picker_options:
                assert "Show plan" in screen
            else:
                assert "Disable Safety" in screen
                assert re.search(r"\bS\b", qwen(ENTER, "disable", "Tab"))
            return qwen, version
    pytest.fail("Expected a version without a matching plan")


def test_unmatched_version_can_preview(unmatched):
    picker, _ = unmatched
    plan = picker(ENTER)
    assert "/Qwen4-35B-A3B" in plan and re.search(r"Safety\s+configuration required", plan)


@pytest.mark.parametrize("picker_options", [[], ["--plan"]])
def test_unmatched_version_needs_explicit_opt_out(unmatched, picker_options):
    picker, version = unmatched
    screen = picker(b"s", "Off")
    assert any(version in row and "Off" in row for row in screen.splitlines())
    if "--plan" in picker_options:
        plan = picker(ENTER)
        assert "/Qwen4-35B-A3B" in plan and re.search(r"Safety\s+off", plan)
    else:
        picker(ESC, "Choose a model")
        picker(ESC)


@pytest.mark.parametrize("picker_options", [[]])
def test_unmatched_version_allows_advanced_settings(unmatched):
    picker, _ = unmatched
    picker(b"\t", "Advanced settings", "Safety")
    picker(ESC, "Choose a version")


def test_manual_input_accepts_s(picker):
    picker(DOWN * 3, "Local files or Hub ID")
    picker(ENTER, "Model path or ID")
    picker(b"tests/small", "tests/small")
    picker(ENTER, "Choose a version", "Hub ID")
    picker(b"s", "Off")
    assert "tests/small" in picker(ENTER)
