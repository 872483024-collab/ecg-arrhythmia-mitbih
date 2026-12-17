"""Binary ventricular-ectopic-beat classifiers and imbalance-aware metrics."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# A binary target: 1 = ventricular ectopic beat (AAMI VEB, including escape and
# R-on-T symbols mapped into V); 0 = any other annotated heartbeat (N/S/F).
POSITIVE_CLASS = 1


def make_classifier(model_name: str, random_state: int = 42):
    """Return one of three pre-specified binary classifiers.

    Class weighting is used for the random forest and logistic regression.
    The gradient-boosting baseline is left unweighted (DS1 CV showed that
    inverse-frequency sample weights did not improve its F1).
    """

    name = model_name.lower()
    if name in {"logreg", "logistic", "lr"}:
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.03,
                        class_weight="balanced",
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name in {"rf", "random_forest", "randomforest"}:
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            bootstrap=True,
            n_jobs=-1,
            random_state=random_state,
        )
    if name in {"hgb", "hist_gradient_boosting"}:
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model family: {model_name!r}")


def fit_classifier(model_name: str, X: np.ndarray, y: np.ndarray, random_state: int = 42):
    """Fit a fresh binary classifier.  ``y`` is 0/1 with 1 = VEB."""

    clf = make_classifier(model_name, random_state=random_state)
    clf.fit(X, np.asarray(y, dtype=np.int64))
    return clf


def binary_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_score: Iterable[float] | None = None,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Counts, accuracy, sensitivity, specificity, precision, F1, ROC/PR AUC."""

    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.size == 0 or true.size != pred.size:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    tp = int(np.sum((true == 1) & (pred == 1)))
    tn = int(np.sum((true == 0) & (pred == 0)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    fn = int(np.sum((true == 1) & (pred == 0)))
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    out: dict[str, float | int] = {
        "n": int(true.size),
        "positive": int(tp + fn),
        "negative": int(tn + fp),
        "prevalence": float((tp + fn) / true.size),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float((sensitivity + specificity) / 2.0),
        "sensitivity_recall": float(sensitivity),
        "specificity": float(specificity),
        "precision_ppv": float(precision),
        "f1": float(f1),
        "threshold": float(threshold),
    }
    if y_score is not None:
        score = np.asarray(y_score, dtype=np.float64)
        out["roc_auc"] = float(roc_auc_score(true, score))
        out["pr_auc"] = float(average_precision_score(true, score))
        out["brier_score"] = float(brier_score_loss(true, score))
    return out


def null_baselines(y_true: Iterable[int]) -> dict[str, dict[str, float | int]]:
    """Metrics for always-negative and always-positive trivial rules."""

    true = np.asarray(y_true, dtype=np.int64)
    ones = np.ones(true.size, dtype=np.int64)
    zeros = np.zeros(true.size, dtype=np.int64)
    return {"always_non_veb": binary_metrics(true, zeros), "always_veb": binary_metrics(true, ones)}


def per_record_binary_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    groups: Iterable[str],
) -> list[dict[str, float | int | str]]:
    """Binary metrics per held-out record (NaN for undefined rates)."""

    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    grp = np.asarray(groups)
    rows: list[dict[str, float | int | str]] = []
    for group in sorted(set(grp.tolist())):
        mask = grp == group
        m = binary_metrics(true[mask], pred[mask])
        rows.append(
            {
                "record_id": str(group),
                "n": int(m["n"]),
                "n_veb": int(m["positive"]),
                "n_non_veb": int(m["negative"]),
                "tp": int(m["tp"]),
                "fp": int(m["fp"]),
                "tn": int(m["tn"]),
                "fn": int(m["fn"]),
                "sensitivity": m["sensitivity_recall"],
                "specificity": m["specificity"],
                "precision": m["precision_ppv"],
                "f1": m["f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                "accuracy": m["accuracy"],
            }
        )
    return rows


def bootstrap_binary_from_groups(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    groups: Iterable[str],
    *,
    n_boot: int = 1000,
    seed: int = 20261217,
) -> dict[str, dict[str, float]]:
    """Record-level cluster bootstrap 95% CIs for held-out test metrics.

    Test records (not beats) are resampled with replacement.  Resampling
    beats independently would create artificially narrow intervals.
    """

    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    grp = np.asarray(groups)
    unique = sorted(set(grp.tolist()))
    counts = []
    for g in unique:
        mask = grp == g
        tp = int(np.sum((true[mask] == 1) & (pred[mask] == 1)))
        tn = int(np.sum((true[mask] == 0) & (pred[mask] == 0)))
        fp = int(np.sum((true[mask] == 0) & (pred[mask] == 1)))
        fn = int(np.sum((true[mask] == 1) & (pred[mask] == 0)))
        counts.append([tp, fp, tn, fn])
    counts_arr = np.asarray(counts, dtype=np.int64)
    rng = np.random.default_rng(seed)
    metric_names = ["accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1"]
    samples = {name: [] for name in metric_names}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(unique), size=len(unique))
        tp, fp, tn, fn = counts_arr[chosen].sum(axis=0)
        n = int(tp + fp + tn + fn)
        sensitivity = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        samples["accuracy"].append((tp + tn) / n)
        samples["balanced_accuracy"].append((sensitivity + specificity) / 2.0)
        samples["sensitivity_recall"].append(sensitivity)
        samples["specificity"].append(specificity)
        samples["precision_ppv"].append(precision)
        samples["f1"].append(f1)
    result: dict[str, dict[str, float]] = {}
    for name, values in samples.items():
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        result[name] = {
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "bootstrap_mean": float(arr.mean()),
        }
    return result
