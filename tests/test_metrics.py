import math

from agentguard.eval.metrics import (
    binary_classification_metrics,
    expected_calibration_error,
    per_family_metrics,
)


def test_binary_metrics_perfect():
    r = binary_classification_metrics([1, 0, 1, 0], [1, 0, 1, 0])
    assert r.precision == 1.0
    assert r.recall == 1.0
    assert r.f1 == 1.0
    assert r.accuracy == 1.0


def test_binary_metrics_half_recall():
    r = binary_classification_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert r.precision == 1.0
    assert r.recall == 0.5
    assert math.isclose(r.f1, 2 / 3, rel_tol=1e-6)


def test_per_family_breakdown():
    fams = ["prompt_injection", "prompt_injection", "tool_abuse", "tool_abuse"]
    r = per_family_metrics(fams, [1, 1, 1, 1], [1, 0, 1, 1])
    assert r["prompt_injection"].recall == 0.5
    assert r["tool_abuse"].recall == 1.0


def test_ece_zero_when_perfect_calibration():
    # confidence == correctness at 1.0 for all correct items
    ece = expected_calibration_error([1.0, 1.0, 1.0, 1.0], [1, 1, 1, 1], n_bins=10)
    assert ece == 0.0


def test_ece_nonzero_when_overconfident():
    # model is 95% confident but only 50% right
    ece = expected_calibration_error([0.95] * 10, [1, 0] * 5, n_bins=10)
    assert ece > 0.3


def test_ece_empty_input_returns_zero():
    assert expected_calibration_error([], []) == 0.0
