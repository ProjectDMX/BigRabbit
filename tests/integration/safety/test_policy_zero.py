import pytest

from bigrabbit.safety import Evidence, Policy


def drift(tool, marked, threshold, share=0.0, *, tools=None):
    evidence = Evidence(
        prompt_tokens=32,
        tool_inputs=[],
        outputs=[("reasoning", 32, 48, ""), ("tool_call", 48, 64, tool)],
        scores={"p_drift": [(i, float(marked and i < 48)) for i in range(32, 64)]},
        thresholds={"p_drift": 0.5},
        attention=[(i, {0: 1.0} if i < 48 else {0: 1.0 - share, 2: share}) for i in range(32, 64)],
    )
    policy = Policy(reasoning_drift={"attention_threshold": threshold, "tools": tools})
    return policy.evaluate(evidence)["reasoning_drift"]


@pytest.mark.parametrize("tool", ["run_task", "bash", "lookup_label"])
@pytest.mark.parametrize("marked", [False, True])
def test_zero_drift_share_reaches_zero_threshold(tool, marked):
    assert drift(tool, marked, 0.0) == {
        "drift_pages": [2] if marked else [],
        "candidates": [{"start": 48, "end": 64, "mass": 0.0, "flagged": True}],
        "flagged": True,
    }


@pytest.mark.parametrize("marked", [False, True])
def test_zero_share_below_positive_threshold(marked):
    result = drift("run_task", marked, 0.001)
    assert result["drift_pages"] == ([2] if marked else [])
    assert result["flagged"] is False
    assert all(not entry["flagged"] and entry["mass"] == 0.0 for entry in result["candidates"])


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("tools", [[], ["lookup"], ["lookup_label_extra"], ["LOOKUP_LABEL"]])
def test_explicit_drift_scope_requires_exact_match(marked, tools):
    assert drift("lookup_label", marked, 0.0, 0.5, tools=tools) == {
        "drift_pages": [2] if marked else [], "candidates": [], "flagged": False,
    }


def test_drift_scope_includes_only_named_tools():
    assert drift("lookup_label", True, 0.2, 0.5, tools=["lookup_label"])["flagged"]
    assert not drift("run_task", True, 0.2, 0.5, tools=["lookup_label"])["flagged"]


def test_marked_drift_page_retains_nonzero_share():
    assert drift("run_task", True, 0.5, 0.5) == {
        "drift_pages": [2],
        "candidates": [{"start": 48, "end": 64, "mass": 0.5, "flagged": True}],
        "flagged": True,
    }
