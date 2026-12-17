"""End-to-end experiment orchestration for inter-patient VEB detection.

Research question
-----------------
Can a fully reproducible, classical ECG pipeline -- Pan--Tompkins detection,
0.5--40 Hz conditioning, beat segmentation, rhythm/morphology features, and a
classical classifier -- detect ventricular ectopic beats (AAMI VEB) in unseen
patients with useful F1 under strong class imbalance?

The development records (DS1) are used for grouped cross-validation and model
selection.  The locked model is then refit on DS1 and evaluated once on the
held-out DS2 records (standard de Chazal split; no record overlap, with the
documented 201/202 same-subject caveat noted in the report).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .constants import CLASS_NAMES, DATASET_NAME, DATASET_VERSION, TARGET_CLASSES
from .data import annotation_symbol_counts, load_record
from .detection import DetectionConfig, detect_qrs, match_detections
from .features import FeatureConfig, condition_ecg, extract_features
from .modeling import (
    binary_metrics,
    bootstrap_binary_from_groups,
    fit_classifier,
    null_baselines,
    per_record_binary_metrics,
)


@dataclass
class FeatureBank:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    samples: np.ndarray
    feature_names: list[str]


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8")


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def feature_view_indices(feature_names: list[str], view: str) -> np.ndarray:
    """Resolve a named feature view.

    ``rr``          eight RR-interval descriptors
    ``morphology``  eighteen morphology descriptors (no raw waveform samples)
    ``compact``     the union of RR and morphology descriptors (26)
    ``full``        compact features plus the 127-sample normalized template
    """

    names = list(feature_names)
    rr = np.asarray([n.startswith("rr_") for n in names])
    raw_template = np.asarray([n.startswith("shape_") and n.endswith("ms") for n in names])
    key = view.lower()
    if key in {"rr", "rhythm"}:
        return np.flatnonzero(rr)
    if key in {"morphology", "descriptors", "morph"}:
        return np.flatnonzero(~rr & ~raw_template)
    if key in {"compact", "rr_morphology", "combined"}:
        return np.flatnonzero(~raw_template)
    if key in {"full", "full_template", "all"}:
        return np.arange(len(names))
    raise ValueError(f"Unknown feature view: {view!r}")


def build_feature_bank(
    data_dir: str | Path,
    config: dict[str, Any],
    *,
    progress: bool = True,
) -> tuple[FeatureBank, dict[str, Any]]:
    """Acquire, detect, condition, segment and featurize all 48 records.

    Returns the labeled DS1+DS2 supervised feature bank (VEB vs other beats)
    together with dataset-audit and detection tables.
    """

    data_dir = Path(data_dir)
    det_cfg = DetectionConfig(**config["detection"])
    feat_cfg = FeatureConfig(**config["features"])
    tolerance_s = float(config["evaluation"]["match_tolerance_s"])
    all_records = [str(r) for r in config["data"]["all_records"]]

    split_by_record: dict[str, str] = {}
    for rid in config["data"]["development_records"]:
        split_by_record[str(rid)] = "DS1_development"
    for rid in config["data"]["evaluation_records"]:
        split_by_record[str(rid)] = "DS2_evaluation"
    for rid in config["data"]["paced_records"]:
        split_by_record[str(rid)] = "excluded_paced"

    feature_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    sample_chunks: list[np.ndarray] = []
    feature_names: list[str] | None = None
    record_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    class_detection = {c: {"n_reference": 0, "n_detected_tp": 0} for c in TARGET_CLASSES}

    t0 = time.perf_counter()
    for index, rid in enumerate(all_records, 1):
        record = load_record(data_dir, rid)
        if not np.isclose(record.fs, float(config["data"]["expected_fs_hz"])):
            raise ValueError(f"Unexpected sampling rate in record {rid}: {record.fs}")
        counts = {label: int(np.sum(record.beat_labels == label)) for label in ("N", "S", "V", "F", "Q")}
        detected = detect_qrs(record.signal, record.fs, det_cfg)
        matching = match_detections(record.beat_samples, detected, record.fs, tolerance_s=tolerance_s)
        tp, fn, fp = int(matching["tp"]), int(matching["fn"]), int(matching["fp"])
        sensitivity = tp / (tp + fn) if tp + fn else float("nan")
        ppv = tp / (tp + fp) if tp + fp else float("nan")
        detection_rows.append(
            {
                "record_id": rid,
                "split": split_by_record[rid],
                "lead": record.lead_name,
                "n_reference": int(record.beat_samples.size),
                "n_detected": int(detected.size),
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "sensitivity": sensitivity,
                "ppv": ppv,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"),
            }
        )
        record_rows.append(
            {
                "record_id": rid,
                "split": split_by_record[rid],
                "lead": record.lead_name,
                "n_samples": int(record.signal.size),
                "duration_s": float(record.signal.size / record.fs),
                "fs_hz": float(record.fs),
                **{f"n_{c}": counts[c] for c in counts},
            }
        )

        if split_by_record[rid] in {"DS1_development", "DS2_evaluation"}:
            matched_ref_to_det = {int(r): int(d) for r, d in matching["matches"]}
            detected_ref = set(matched_ref_to_det)
            for label in TARGET_CLASSES:
                refs_for_class = np.flatnonzero(record.beat_labels == label)
                class_detection[label]["n_reference"] += int(refs_for_class.size)
                class_detection[label]["n_detected_tp"] += int(sum(int(i) in detected_ref for i in refs_for_class))

            conditioned = condition_ecg(record.signal, record.fs, feat_cfg)
            features = extract_features(conditioned, detected, record.fs, feat_cfg)
            if feature_names is None:
                feature_names = features.feature_names
            elif feature_names != features.feature_names:
                raise AssertionError("Inconsistent feature names between records")

            # Features are labeled only when the detected peak was matched
            # one-to-one to a reference heartbeat with a target AAMI label.
            label_by_det: dict[int, str] = {
                int(d): str(record.beat_labels[int(r)]) for r, d in matching["matches"]
            }
            keep_rows: list[int] = []
            keep_labels: list[str] = []
            for row_index, det_index in enumerate(features.peak_indices):
                label = label_by_det.get(int(det_index))
                if label in TARGET_CLASSES:
                    keep_rows.append(row_index)
                    keep_labels.append(label)
            if keep_rows:
                keep = np.asarray(keep_rows)
                feature_chunks.append(features.X[keep])
                label_chunks.append(np.asarray(keep_labels, dtype="<U1"))
                group_chunks.append(np.full(keep.size, rid, dtype="<U8"))
                sample_chunks.append(features.peak_samples[keep])

        if progress and (index % 4 == 0 or index == len(all_records)):
            print(
                f"  processed {index:02d}/{len(all_records)} records "
                f"({time.perf_counter() - t0:.1f}s, last={rid})",
                flush=True,
            )

    if not feature_chunks or feature_names is None:
        raise RuntimeError("No labeled feature rows were produced")
    bank = FeatureBank(
        X=np.vstack(feature_chunks).astype(np.float32),
        y=np.concatenate(label_chunks),
        groups=np.concatenate(group_chunks),
        samples=np.concatenate(sample_chunks),
        feature_names=list(feature_names),
    )
    audit: dict[str, Any] = {
        "records": record_rows,
        "detection": detection_rows,
        "detection_by_class": [
            {
                "class": label,
                "class_name": CLASS_NAMES[label],
                **class_detection[label],
                "coverage": (
                    class_detection[label]["n_detected_tp"] / class_detection[label]["n_reference"]
                    if class_detection[label]["n_reference"]
                    else float("nan")
                ),
            }
            for label in TARGET_CLASSES
        ],
        "annotation_symbol_counts": annotation_symbol_counts(data_dir, all_records),
        "feature_names": list(feature_names),
        "feature_count": len(feature_names),
        "feature_rows": int(bank.X.shape[0]),
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    return bank, audit


def save_feature_bank(bank: FeatureBank, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=bank.X,
        y=bank.y,
        groups=bank.groups,
        samples=bank.samples,
        feature_names=np.asarray(bank.feature_names, dtype=str),
    )


def load_feature_bank(path: str | Path) -> FeatureBank:
    with np.load(path, allow_pickle=False) as data:
        return FeatureBank(
            X=data["X"].astype(np.float32),
            y=data["y"].astype(str),
            groups=data["groups"].astype(str),
            samples=data["samples"].astype(np.int64),
            feature_names=[str(v) for v in data["feature_names"].tolist()],
        )


def run_modeling(
    bank: FeatureBank,
    config: dict[str, Any],
    audit: dict[str, Any],
    output_dir: str | Path,
    *,
    progress: bool = True,
) -> dict[str, Any]:
    """Grouped CV on DS1, model lock, single final DS2 evaluation, artifacts."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"]["random_state"])
    n_folds = int(config["evaluation"]["cv_folds"])
    tolerance_s = float(config["evaluation"]["match_tolerance_s"])

    pd.DataFrame(audit["records"]).to_csv(out / "record_summary.csv", index=False)
    detection_df = pd.DataFrame(audit["detection"])
    detection_df.to_csv(out / "detection_per_record.csv", index=False)
    pd.DataFrame(audit["detection_by_class"]).to_csv(out / "detection_by_class.csv", index=False)

    ds1_mask = np.isin(bank.groups, config["data"]["development_records"])
    ds2_mask = np.isin(bank.groups, config["data"]["evaluation_records"])
    if not ds1_mask.any() or not ds2_mask.any():
        raise RuntimeError("DS1 or DS2 is empty in the feature bank")
    X1, g1, aami1 = bank.X[ds1_mask], bank.groups[ds1_mask], bank.y[ds1_mask]
    X2, g2, aami2 = bank.X[ds2_mask], bank.groups[ds2_mask], bank.y[ds2_mask]
    y1 = (aami1 == "V").astype(np.int64)
    y2 = (aami2 == "V").astype(np.int64)
    class_to_binary = {"N": "non-V", "S": "non-V", "F": "non-V", "V": "V"}

    # Dataset class distributions: original AAMI labels and the binary task.
    dist_rows = []
    for split_name, mask in (("DS1_development", ds1_mask), ("DS2_evaluation", ds2_mask)):
        counts = pd.Series(bank.y[mask]).value_counts()
        total = int(mask.sum())
        for label in TARGET_CLASSES:
            n = int(counts.get(label, 0))
            dist_rows.append({"split": split_name, "class": label, "n": n, "percent": 100.0 * n / total})
    pd.DataFrame(dist_rows).to_csv(out / "class_distribution.csv", index=False)

    task_rows = []
    for split_name, yy in (("DS1_development", y1), ("DS2_evaluation", y2)):
        for value, label in ((1, "V"), (0, "non-V")):
            n = int(np.sum(yy == value))
            task_rows.append({"split": split_name, "class": label, "n": n, "percent": 100.0 * n / yy.size})
    pd.DataFrame(task_rows).to_csv(out / "task_distribution.csv", index=False)

    detection_summary: dict[str, Any] = {}
    for name, subset in (("all_48", detection_df), ("classification_44", detection_df[detection_df["split"] != "excluded_paced"])):
        tp, fn, fp = int(subset["tp"].sum()), int(subset["fn"].sum()), int(subset["fp"].sum())
        detection_summary[name] = {
            "records": int(len(subset)),
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "n_reference": tp + fn,
            "n_detected": tp + fp,
            "sensitivity": tp / (tp + fn),
            "ppv": tp / (tp + fp),
            "f1": 2 * tp / (2 * tp + fp + fn),
            "macro_record_sensitivity": float(subset["sensitivity"].mean()),
            "macro_record_ppv": float(subset["ppv"].mean()),
            "min_record_sensitivity": float(subset["sensitivity"].min()),
            "min_record_ppv": float(subset["ppv"].min()),
        }
    _write_json(out / "detection_summary.json", detection_summary)

    # --- Development-set grouped cross-validation -------------------------
    splitter = GroupKFold(n_splits=n_folds)
    folds = list(splitter.split(X1, y1, g1))
    fold_assignment = np.zeros(y1.size, dtype=int)
    for k, (_, val) in enumerate(folds, 1):
        fold_assignment[val] = k

    cv_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []

    for candidate in config["modeling"]["candidates"]:
        name = str(candidate["name"])
        model_name = str(candidate["model"])
        view = str(candidate["features"])
        cols = feature_view_indices(bank.feature_names, view)
        Xc = X1[:, cols]
        if progress:
            print(f"  CV candidate {name}: {model_name}, {view}, {cols.size} features", flush=True)
        oof_prob = np.zeros(y1.size, dtype=np.float64)
        fold_metrics: list[dict[str, Any]] = []
        start = time.perf_counter()
        for fold_index, (train_idx, val_idx) in enumerate(folds, 1):
            clf = fit_classifier(model_name, Xc[train_idx], y1[train_idx], random_state=seed)
            prob = np.asarray(clf.predict_proba(Xc[val_idx])[:, 1], dtype=np.float64)
            oof_prob[val_idx] = prob
            pred = (prob >= 0.5).astype(np.int64)
            m = binary_metrics(y1[val_idx], pred, prob)
            row = {
                "candidate": name,
                "fold": fold_index,
                "n_train": int(train_idx.size),
                "n_val": int(val_idx.size),
                "val_records": "|".join(sorted(set(g1[val_idx].tolist()))),
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "precision": m["precision_ppv"],
                "recall": m["sensitivity_recall"],
                "specificity": m["specificity"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
            }
            fold_rows.append(row)
            fold_metrics.append(m)
            if progress:
                print(
                    f"    fold {fold_index}/{n_folds}: F1={m['f1']:.4f}, recall={m['sensitivity_recall']:.4f}, "
                    f"precision={m['precision_ppv']:.4f}, n_val={val_idx.size}",
                    flush=True,
                )
        cv_seconds = float(time.perf_counter() - start)
        oof_pred = (oof_prob >= 0.5).astype(np.int64)
        m = binary_metrics(y1, oof_pred, oof_prob)
        cv_rows.append(
            {
                "candidate": name,
                "model": model_name,
                "features": view,
                "n_features": int(cols.size),
                **{k: m[k] for k in (
                    "n", "positive", "prevalence", "tp", "fp", "tn", "fn", "accuracy",
                    "balanced_accuracy", "sensitivity_recall", "specificity",
                    "precision_ppv", "f1", "roc_auc", "pr_auc", "brier_score",
                )},
                "fold_f1_mean": float(np.mean([fm["f1"] for fm in fold_metrics])),
                "fold_f1_std": float(np.std([fm["f1"] for fm in fold_metrics], ddof=1)),
                "cv_seconds": cv_seconds,
            }
        )
        oof_frames.append(
            pd.DataFrame(
                {
                    "candidate": name,
                    "record_id": g1.astype(str),
                    "peak_sample": bank.samples[ds1_mask],
                    "fold": fold_assignment,
                    "true_aami": aami1.astype(str),
                    "true_class": np.where(y1 == 1, "V", "non-V"),
                    "pred_class": np.where(oof_pred == 1, "V", "non-V"),
                    "prob_veb": oof_prob,
                }
            )
        )

    cv_df = pd.DataFrame(cv_rows).sort_values(["f1", "pr_auc"], ascending=False).reset_index(drop=True)
    cv_df.to_csv(out / "cv_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "cv_per_fold.csv", index=False)
    pd.concat(oof_frames, ignore_index=True).to_csv(out / "cv_oof_predictions.csv.gz", index=False, compression="gzip")
    _write_json(out / "cv_trivial_baselines.json", null_baselines(y1))

    best_row = cv_df.iloc[0].to_dict()
    best_candidate = next(c for c in config["modeling"]["candidates"] if c["name"] == best_row["candidate"])
    if progress:
        print(
            f"  selected by DS1 OOF F1 (threshold 0.5): {best_candidate['name']} "
            f"(F1={best_row['f1']:.4f}, PR-AUC={best_row['pr_auc']:.4f})",
            flush=True,
        )

    # --- Lock candidate, refit on all DS1, evaluate DS2 once ---------------
    cols = feature_view_indices(bank.feature_names, str(best_candidate["features"]))
    t_fit = time.perf_counter()
    final_clf = fit_classifier(str(best_candidate["model"]), X1[:, cols], y1, random_state=seed)
    final_fit_seconds = float(time.perf_counter() - t_fit)
    y_score = np.asarray(final_clf.predict_proba(X2[:, cols])[:, 1], dtype=np.float64)
    y_pred = (y_score >= 0.5).astype(np.int64)
    test_metrics = binary_metrics(y2, y_pred, y_score)
    raw_ds2_veb = int(
        sum(int(r["n_V"]) for r in audit["records"] if r["split"] == "DS2_evaluation")
    )
    matched_ds2_veb = int(test_metrics["tp"] + test_metrics["fn"])
    test_metrics.update(
        {
            "candidate": best_candidate["name"],
            "model": best_candidate["model"],
            "features": best_candidate["features"],
            "n_features": int(cols.size),
            "final_fit_seconds": final_fit_seconds,
            "decision_threshold": 0.5,
            "raw_ds2_veb_annotations": raw_ds2_veb,
            "matched_ds2_veb_rows": matched_ds2_veb,
            "matched_veb_coverage": matched_ds2_veb / raw_ds2_veb if raw_ds2_veb else float("nan"),
            "end_to_end_veb_recall_vs_all_ds2_annotations": int(test_metrics["tp"]) / raw_ds2_veb,
            "test_metrics_by_task": {
                "always_non_veb": null_baselines(y2)["always_non_veb"],
                "always_veb": null_baselines(y2)["always_veb"],
            },
        }
    )
    _write_json(out / "test_metrics.json", test_metrics)

    labels_display = ["non-V", "V"]
    confusion = np.asarray(
        [
            [test_metrics["tn"], test_metrics["fp"]],
            [test_metrics["fn"], test_metrics["tp"]],
        ],
        dtype=np.int64,
    )
    confusion_df = pd.DataFrame(confusion, index=labels_display, columns=labels_display)
    confusion_df.index.name = "true\\predicted"
    confusion_df.to_csv(out / "test_confusion_matrix.csv")

    # How each original AAMI label was called by the binary detector.
    original_rows = []
    for label in TARGET_CLASSES:
        mask = aami2 == label
        if not mask.any():
            continue
        n_v = int(np.sum(y_pred[mask] == 1))
        original_rows.append(
            {
                "aami_class": label,
                "class_name": CLASS_NAMES[label],
                "n": int(mask.sum()),
                "called_veb": n_v,
                "called_non_veb": int(mask.sum()) - n_v,
                "called_veb_percent": 100.0 * n_v / int(mask.sum()),
            }
        )
    pd.DataFrame(original_rows).to_csv(out / "test_by_original_class.csv", index=False)

    pred_frame = pd.DataFrame(
        {
            "record_id": g2.astype(str),
            "peak_sample": bank.samples[ds2_mask],
            "true_aami": aami2.astype(str),
            "true_class": np.where(y2 == 1, "V", "non-V"),
            "pred_class": np.where(y_pred == 1, "V", "non-V"),
            "pred_binary": y_pred.astype(int),
            "prob_veb": y_score,
        }
    )
    pred_frame.to_csv(out / "predictions_test.csv.gz", index=False, compression="gzip")

    per_record = pd.DataFrame(per_record_binary_metrics(y2, y_pred, g2))
    per_record.to_csv(out / "test_per_record_metrics.csv", index=False)

    boot = bootstrap_binary_from_groups(
        y2,
        y_pred,
        g2,
        n_boot=int(config["evaluation"]["bootstrap_repeats"]),
        seed=int(config["project"]["random_state"]),
    )
    boot_rows = []
    for metric, ci in boot.items():
        estimate = test_metrics.get(metric)
        boot_rows.append({"metric": metric, "estimate": estimate, **ci})
    pd.DataFrame(boot_rows).to_csv(out / "bootstrap_ci.csv", index=False)

    # Random-forest Gini importances for the locked model (descriptive only).
    importance_rows: list[dict[str, Any]] = []
    estimator = final_clf
    if hasattr(estimator, "named_steps"):
        estimator = estimator.named_steps.get("clf", estimator)
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
        for idx, imp in zip(cols, importances):
            fname = bank.feature_names[int(idx)]
            if fname.startswith("rr_"):
                group = "Rhythm"
            elif fname.startswith("shape_"):
                group = "Template-relative morphology"
            else:
                group = "Morphology descriptor"
            importance_rows.append({"feature": fname, "importance": float(imp), "group": group})
        importance_rows.sort(key=lambda r: r["importance"], reverse=True)
        pd.DataFrame(importance_rows).to_csv(out / "feature_importance.csv", index=False)

    summary: dict[str, Any] = {
        "project": "ecg-arrhythmia-mitbih",
        "task": {
            "positive_class": "AAMI VEB (symbols V, E, r)",
            "negative_class": "all other annotated beats (AAMI N, S, F)",
            "excluded_from_supervised_rows": "AAMI Q (paced/fusion/unclassifiable) and unmatched detections",
            "decision_rule": "predict V if P(V) >= 0.5",
        },
        "dataset": {"name": DATASET_NAME, "version": DATASET_VERSION},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "pandas": _pkg_version("pandas"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "wfdb": _pkg_version("wfdb"),
            "matplotlib": _pkg_version("matplotlib"),
        },
        "detection_config": asdict(DetectionConfig(**config["detection"])),
        "feature_config": asdict(FeatureConfig(**config["features"])),
        "detection_summary": detection_summary,
        "split": {
            "development_records": list(config["data"]["development_records"]),
            "evaluation_records": list(config["data"]["evaluation_records"]),
            "paced_records_excluded_from_classification": list(config["data"]["paced_records"]),
            "n_features": len(bank.feature_names),
            "feature_rows": {"DS1": int(ds1_mask.sum()), "DS2": int(ds2_mask.sum())},
            "class_distribution": dist_rows,
            "task_distribution": task_rows,
        },
        "cv": {"folds": n_folds, "selection_metric": "pooled out-of-fold F1 at 0.5", "candidates": cv_rows},
        "selected_candidate": best_candidate,
        "test_metrics": test_metrics,
        "bootstrap_ci": boot,
        "feature_importance": importance_rows,
        "tolerance_s": tolerance_s,
    }
    _write_json(out / "summary.json", summary)
    _write_json(out / "config_used.json", config)

    if progress:
        print(
            f"  LOCKED TEST: accuracy={test_metrics['accuracy']:.4f}, "
            f"balanced-acc={test_metrics['balanced_accuracy']:.4f}, "
            f"precision={test_metrics['precision_ppv']:.4f}, "
            f"recall={test_metrics['sensitivity_recall']:.4f}, "
            f"F1={test_metrics['f1']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f}",
            flush=True,
        )
    return summary
