"""Metric correctness and deterministic bootstrap tests (no external data)."""

import numpy as np

from ecg_arrhythmia.modeling import (
    binary_metrics,
    bootstrap_binary_from_groups,
    null_baselines,
)


def test_binary_metrics_from_confusion_counts():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 0, 1, 0])
    m = binary_metrics(y_true, y_pred)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (2, 1, 4, 1)
    assert np.isclose(m["sensitivity_recall"], 2 / 3)
    assert np.isclose(m["specificity"], 4 / 5)
    assert np.isclose(m["precision_ppv"], 2 / 3)
    assert np.isclose(m["f1"], 4 / 6)
    assert np.isclose(m["accuracy"], 6 / 8)
    assert np.isclose(m["balanced_accuracy"], (2 / 3 + 4 / 5) / 2)


def test_scores_give_perfect_auc_and_positive_prevalence():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_metrics(y, (scores >= 0.5).astype(int), scores)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert np.isclose(m["prevalence"], 0.5)


def test_trivial_baselines():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    b = null_baselines(y)
    assert b["always_non_veb"]["accuracy"] == 0.8
    assert b["always_non_veb"]["f1"] == 0.0
    assert b["always_veb"]["sensitivity_recall"] == 1.0
    assert np.isclose(b["always_veb"]["precision_ppv"], 0.2)


def test_cluster_bootstrap_is_deterministic_and_bounded():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0])
    pred = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0])
    groups = np.array(["a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "c", "c"])
    first = bootstrap_binary_from_groups(y, pred, groups, n_boot=200, seed=11)
    second = bootstrap_binary_from_groups(y, pred, groups, n_boot=200, seed=11)
    assert first == second
    for name in ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1"):
        ci = first[name]
        assert 0.0 <= ci["ci_low"] <= ci["ci_high"] <= 1.0
