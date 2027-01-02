"""G08 quality-gate mirror test: analytic assertions on the metric core.

Run directly: python3 tests/mirror/test_g08_quality_mirror.py (exit 0/1).
Also collected by pytest in the GPU-free CI subset; imports nothing heavy
(only the pure stdlib metric core and schema).
"""
from __future__ import annotations

import math
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from bigrabbit.quality.metrics import (  # noqa: E402
    argmax_first,
    evaluate_gate,
    kl_divergence,
    logsumexp,
    position_result,
    renormalized_logprobs,
    summarize_positions,
    top1_agreement,
)
from bigrabbit.quality.schema import (  # noqa: E402
    REFERENCE_SCHEMA_VERSION,
    ReferenceError,
    load_reference,
    validate_reference,
)


def approx(a, b, tol=1e-12):
    assert abs(a - b) <= tol * max(1.0, abs(a), abs(b)), f"{a} != {b}"


# ------------------------------------------------------------------ KL

def test_kl_identical_is_zero():
    p = [math.log(0.25), math.log(0.25), math.log(0.25), math.log(0.25)]
    assert kl_divergence(p, list(p)) == 0.0


def test_kl_shifted_distribution_analytic():
    # REF = (1/2, 1/2), RUN = (1/4, 3/4):
    # KL = 1/2*ln(1/2 / 1/4) + 1/2*ln(1/2 / 3/4) = 1/2*ln(4/3)
    ref = [math.log(0.5), math.log(0.5)]
    run = [math.log(0.25), math.log(0.75)]
    expected = 0.5 * math.log(4.0 / 3.0)
    approx(kl_divergence(ref, run), expected)
    # Asymmetric: the reverse direction differs: 1/4*ln(1/2) + 3/4*ln(3/2).
    approx(kl_divergence(run, ref), 0.25 * math.log(0.5) + 0.75 * math.log(1.5))


def test_kl_renormalization_invariance():
    ref = [1.0, 3.0, 7.5]
    run = [2.0, 1.0, 0.5]
    shifted_ref = [v + 4.25 for v in ref]
    shifted_run = [v - 1.5 for v in run]
    approx(kl_divergence(ref, run), kl_divergence(shifted_ref, shifted_run), 1e-9)


def test_kl_zero_probability_handling():
    # REF puts zero mass on token 1 -> that term is skipped even if RUN is 0 there.
    ref = [math.log(0.5), -math.inf]
    run = [math.log(0.5), -math.inf]
    assert kl_divergence(ref, run) == 0.0
    # REF weights token 1 positively, RUN assigns it zero probability -> inf.
    ref2 = [math.log(0.5), math.log(0.5)]
    run2 = [math.log(1.0), -math.inf]
    assert kl_divergence(ref2, run2) == math.inf
    # Mismatched lengths and empty inputs are errors, not silent zeros.
    try:
        kl_divergence([], [])
        raise AssertionError("empty KL must raise")
    except ValueError:
        pass
    try:
        kl_divergence([0.0], [0.0, 1.0])
        raise AssertionError("length mismatch must raise")
    except ValueError:
        pass


def test_logsumexp_and_renorm():
    # A distribution over 4 equal tokens sums to 1 -> logsumexp is 0.
    approx(logsumexp([math.log(0.25)] * 4), 0.0, 1e-12)
    approx(logsumexp([math.log(2.0), math.log(6.0)]), math.log(8.0), 1e-12)
    lp = renormalized_logprobs([3.0, 3.0, 3.0])
    for v in lp:
        approx(v, math.log(1.0 / 3.0), 1e-12)


# ------------------------------------------------------------------ top-1

def test_argmax_ties_resolve_to_lowest_index():
    assert argmax_first([0.5, 0.9, 0.9]) == 1
    assert argmax_first([-1.0, -1.0]) == 0
    assert argmax_first([0.1]) == 0


def test_top1_agreement_edges():
    assert top1_agreement([True, True, True]) == 1.0
    assert top1_agreement([False, False]) == 0.0
    assert top1_agreement([True, False, True, False]) == 0.5
    try:
        top1_agreement([])
        raise AssertionError("empty agreement must raise (a gate must not pass on nothing)")
    except ValueError:
        pass


def test_argmax_empty_raises():
    try:
        argmax_first([])
        raise AssertionError("argmax of empty must raise")
    except ValueError:
        pass


# ------------------------------------------------------------------ gate

def test_evaluate_gate_boundaries_pass():
    ok, reasons = evaluate_gate(0.95, 0.10, 0.95, 0.10)
    assert ok and reasons == []
    ok, reasons = evaluate_gate(0.9499999, 0.10, 0.95, 0.10)
    assert not ok and any("agreement" in r for r in reasons)
    ok, reasons = evaluate_gate(1.0, 0.1000001, 0.95, 0.10)
    assert not ok and any("KL" in r for r in reasons)
    ok, reasons = evaluate_gate(0.5, 1.0, 0.95, 0.10)
    assert not ok and len(reasons) == 2


# ------------------------------------------------------------------ schema

def _valid_reference() -> dict:
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "golden_set": "test-set",
        "captured_utc": "2026-01-01T00:00:00+00:00",
        "capture": {"build_sha": "abc123", "model": "/m/model.gguf", "precision": "fp8",
                    "hardware": "test", "backend": "engine", "topk": 4, "command": "cap"},
        "thresholds": {"min_top1_agreement": 0.95, "max_mean_kl": 0.1},
        "prompts": [{
            "id": "p1", "category": "arithmetic", "prompt": "1+1=", "continuation_text": " 2",
            "positions": [{
                "index": 0, "target_token_id": 7, "target_logprob": -0.5,
                "ref_top1_token_id": 7, "support_token_ids": [7, 3, 9],
                "ref_support_logprobs": [-0.5, -3.0, -4.25],
                "prefix_text": "1+1=", "prefix_token_count": 3,
            }],
        }],
    }


def test_schema_valid_reference_accepted():
    assert validate_reference(_valid_reference()) == []


def test_schema_missing_fields_rejected():
    broken = _valid_reference()
    del broken["capture"]["build_sha"]
    del broken["prompts"][0]["positions"][0]["ref_top1_token_id"]
    errors = validate_reference(broken)
    assert any("build_sha" in e for e in errors)
    assert any("ref_top1_token_id" in e for e in errors)


def test_schema_version_mismatch_rejected():
    future = _valid_reference()
    future["schema_version"] = 2
    errors = validate_reference(future)
    assert any("unsupported schema version 2" in e for e in errors)
    legacy = _valid_reference()
    del legacy["schema_version"]
    errors = validate_reference(legacy)
    assert any("missing schema_version" in e for e in errors)
    notint = _valid_reference()
    notint["schema_version"] = "1"
    assert validate_reference(notint)


def test_schema_position_rules():
    broken = _valid_reference()
    pos = broken["prompts"][0]["positions"][0]
    pos["index"] = 5                                    # index must match place
    pos["target_token_id"] = 99                        # target outside support
    pos["support_token_ids"] = [7, 7, 3]               # duplicate ids
    errors = validate_reference(broken)
    assert any("index" in e for e in errors)
    assert any("target_token_id must be inside" in e for e in errors)
    assert any("unique" in e for e in errors)
    bad_logprob = _valid_reference()
    bad_logprob["prompts"][0]["positions"][0]["target_logprob"] = 0.5  # > 0 impossible
    assert validate_reference(bad_logprob)


def test_schema_threshold_rules():
    broken = _valid_reference()
    broken["thresholds"]["min_top1_agreement"] = 0.0
    broken["thresholds"]["max_mean_kl"] = -1.0
    errors = validate_reference(broken)
    assert any("min_top1_agreement" in e for e in errors)
    assert any("max_mean_kl" in e for e in errors)


def test_load_reference_rejects_bad_file():
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "ref.json"
        path.write_text("{not json", encoding="utf-8")
        try:
            load_reference(path)
            raise AssertionError("broken JSON must raise")
        except ReferenceError:
            pass
        path.write_text(json.dumps(_valid_reference()), encoding="utf-8")
        data = load_reference(path)
        assert data["golden_set"] == "test-set"


# ------------------------------------------------------------------ end to end (synthetic)

def test_synthetic_end_to_end():
    """REF/RUN logits -> per-position metrics -> gate verdict, no model anywhere."""
    # One position, vocab of 4. REF logits favor token 1; RUN is a mild shift.
    ref_logits = [0.0, 2.0, 0.0, 0.0]        # softmax ~ (0.07, 0.72, 0.07, 0.07)... p1 dominant
    run_logits = [0.0, 1.6, 0.3, 0.0]        # same argmax, shifted mass
    support = [1, 2, 3]                      # ref top-3 plus... target=1 is top-1
    ref_lp_full = renormalized_logprobs(ref_logits)
    run_lp_full = renormalized_logprobs(run_logits)
    ref_position = {
        "index": 0, "target_token_id": 1, "target_logprob": ref_lp_full[1],
        "ref_top1_token_id": 1, "support_token_ids": support,
        "ref_support_logprobs": [ref_lp_full[i] for i in support],
    }
    result = position_result(ref_position, 1, [run_lp_full[i] for i in support])
    assert result["top1_match"] is True
    expected_kl = kl_divergence([ref_lp_full[i] for i in support],
                                [run_lp_full[i] for i in support])
    assert expected_kl > 0.0
    approx(result["kl"], expected_kl)
    approx(result["target_logprob"], run_lp_full[1])

    # A diverging run: argmax flips and mass leaves the support -> agreement 0.
    run_logits_bad = [0.0, 0.0, 0.0, 3.0]
    run_lp_bad = renormalized_logprobs(run_logits_bad)
    bad = position_result(ref_position, 3, [run_lp_bad[i] for i in support])
    assert bad["top1_match"] is False

    summary = summarize_positions([result, bad])
    assert summary["positions"] == 2
    assert summary["top1_agreement"] == 0.5
    passed, reasons = evaluate_gate(summary["top1_agreement"], summary["mean_kl"], 0.95, 0.1)
    assert not passed  # 0.5 agreement fails the default gate

    # Identical build: everything matches, KL zero, gate passes at boundaries.
    same = position_result(ref_position, 1, [ref_lp_full[i] for i in support])
    assert same["kl"] == 0.0 and same["top1_match"] is True
    summary_same = summarize_positions([same, same])
    assert summary_same["top1_agreement"] == 1.0
    assert summary_same["mean_kl"] == 0.0
    passed, reasons = evaluate_gate(summary_same["top1_agreement"], summary_same["mean_kl"],
                                    summary_same["top1_agreement"], summary_same["mean_kl"])
    assert passed and reasons == []

    # An infinite position KL (run zeroes a positively-weighted ref token) fails.
    run_zeroed = list(ref_lp_full)
    run_zeroed[2] = -math.inf
    inf_result = position_result(ref_position, 1, [run_zeroed[i] for i in support])
    assert inf_result["kl"] == math.inf
    summary_inf = summarize_positions([inf_result])
    assert summary_inf["mean_kl"] == math.inf


def test_full_reference_pipeline_synthetic():
    """A synthetic reference passes schema validation and drives the aggregator."""
    ref = _valid_reference()
    assert validate_reference(ref) == []
    pos = ref["prompts"][0]["positions"][0]
    result = position_result(pos, pos["ref_top1_token_id"], pos["ref_support_logprobs"])
    assert result["kl"] == 0.0
    summary = summarize_positions([result])
    passed, _ = evaluate_gate(summary["top1_agreement"], summary["mean_kl"],
                              ref["thresholds"]["min_top1_agreement"],
                              ref["thresholds"]["max_mean_kl"])
    assert passed


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())