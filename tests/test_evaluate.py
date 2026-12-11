import math

import numpy as np

from deepfake_detector.evaluate import (
    bootstrap_intervals,
    compute_metrics,
    expected_calibration_error,
    fit_temperature,
    markdown_table,
    save_report,
    to_probs,
)


def test_metrics_on_known_predictions():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.6, 0.4, 0.9])
    metrics = compute_metrics(labels, probs)
    assert metrics["accuracy"] == 0.5
    assert metrics["roc_auc"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]


def test_auc_is_nan_with_one_class():
    assert math.isnan(compute_metrics(np.array([1, 1]), np.array([0.2, 0.8]))["roc_auc"])


def test_report_files_are_written(tmp_path):
    labels, probs = np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.4, 0.9])
    save_report(labels, probs, compute_metrics(labels, probs), tmp_path)
    for name in ("metrics.json", "results.md", "confusion_matrix.png", "roc_curve.png", "reliability.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_markdown_table_reports_errors_by_class():
    metrics = compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]))
    table = markdown_table(metrics)
    assert "| 4 | 50.00% |" in table
    assert "Real faces flagged as generated: 1 of 2" in table


def overconfident_sample(true_temperature=2.0, n=20000):
    """Logits whose correct probabilities are sigmoid(logit / true_temperature)."""
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, n)
    labels = (rng.random(n) < to_probs(logits, true_temperature)).astype(int)
    return labels, logits


def test_temperature_scaling_recovers_the_true_temperature():
    labels, logits = overconfident_sample(true_temperature=2.0)
    assert abs(fit_temperature(labels, logits) - 2.0) < 0.15


def test_temperature_scaling_fixes_calibration_without_changing_decisions():
    labels, logits = overconfident_sample()
    raw, scaled = to_probs(logits), to_probs(logits, fit_temperature(labels, logits))
    assert expected_calibration_error(labels, scaled) < 0.02 < expected_calibration_error(labels, raw)
    assert np.array_equal(raw >= 0.5, scaled >= 0.5)


def test_bootstrap_interval_brackets_the_point_estimate():
    labels, logits = overconfident_sample(n=2000)
    probs = to_probs(logits)
    metrics, intervals = compute_metrics(labels, probs), bootstrap_intervals(labels, probs, n_boot=200)
    low, high = intervals["accuracy_ci"]
    assert low < metrics["accuracy"] < high
    low, high = intervals["roc_auc_ci"]
    assert low < metrics["roc_auc"] < high
