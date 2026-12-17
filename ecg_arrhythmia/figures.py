"""Publication-quality figures generated from the actual experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.signal import welch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .data import load_record
from .detection import DetectionConfig, detect_qrs
from .features import FeatureConfig, condition_ecg
from .pipeline import FeatureBank, load_config

NAVY = "#17324D"
TEAL = "#0F766E"
ORANGE = "#D97706"
RED = "#B91C1C"
PURPLE = "#6D28D9"
BLUE = "#2563EB"
SLATE = "#64748B"
LIGHT = "#E2E8F0"
GRAY = "#475569"
CLASS_COLORS = {"N": BLUE, "S": ORANGE, "V": RED, "F": PURPLE}
CLASS_LABELS = {
    "N": "N · Normal / bundle-branch block",
    "S": "S · Supraventricular ectopic",
    "V": "V · Ventricular ectopic",
    "F": "F · Fusion of ventricular and normal",
}
CLASS_SHORT = {
    "N": "N · Normal / BBB",
    "S": "S · Supraventric.",
    "V": "V · Ventricular",
    "F": "F · Fusion",
}
MODEL_COLORS = {"logreg": SLATE, "rf": TEAL, "hgb": ORANGE}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#1F2937",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 220,
        }
    )


def _save(fig: plt.Figure, out: Path, filename: str) -> str:
    path = out / filename
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.name


def _arrow(ax, p1, p2, color=SLATE):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.5,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def make_pipeline_figure(out: Path) -> str:
    """Conceptual overview: acquisition through locked evaluation."""

    fig, ax = plt.subplots(figsize=(12.6, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    stages = [
        # number, x_center, y_center, width, height, title, body, accent
        (1, 13.0, 34.0, 21.5, 14.2, "Acquisition & labels", "MIT-BIH v1.0.0 · 48 records\n30 min each · 360 Hz · MLII pref.\n144 files SHA-256 verified", BLUE),
        (2, 37.5, 34.0, 21.5, 14.2, "Pan–Tompkins QRS", "5–15 Hz → derivative → square\n150 ms integration · adaptive\nthresholds · ±100 ms refinement", TEAL),
        (3, 62.0, 34.0, 21.5, 14.2, "Conditioning & windows", "0.5–40 Hz zero-phase filter\n−250…+450 ms around each R\n127-sample template at 180 Hz", TEAL),
        (4, 86.5, 34.0, 21.5, 14.2, "Feature engineering", "Rhythm: 8 RR features\nMorphology: 18 descriptors\ncompact = 26 · full template = 153", ORANGE),
        (5, 86.5, 10.5, 25.0, 14.2, "Grouped CV on DS1", "22 development records · 3 folds\n8 pre-specified candidates\nselect by out-of-fold F1 at 0.5", ORANGE),
        (6, 50.0, 10.5, 25.0, 14.2, "Locked DS2 evaluation", "refit once on all DS1\n22 unseen records · 49,552 beats\nF1 · PR-AUC · cluster bootstrap", RED),
        (7, 14.0, 10.5, 25.0, 14.2, "Reproducible outputs", "pinned environment · tests\npredictions, tables, figures\nEnglish PDF report + README", NAVY),
    ]
    for number, cx, cy, w, h, title, body, accent in stages:
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.32,rounding_size=1.3",
            linewidth=1.2,
            edgecolor="#CBD5E1",
            facecolor="#FFFFFF",
            zorder=2,
        )
        ax.add_patch(box)
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy + h / 2 - 0.9),
            w,
            0.9,
            boxstyle="round,pad=0.32,rounding_size=1.3",
            linewidth=0,
            facecolor=accent,
            alpha=0.10,
            zorder=2,
        ))
        ax.add_patch(plt.Circle((cx - w / 2 + 2.0, cy + h / 2 - 2.2), 1.5, color=accent, zorder=4))
        ax.text(cx - w / 2 + 2.0, cy + h / 2 - 2.22, str(number), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=5)
        ax.text(cx - w / 2 + 4.4, cy + h / 2 - 2.22, title, ha="left", va="center", fontsize=8.8, fontweight="bold", color=NAVY, zorder=5)
        ax.text(cx, cy - 2.75, body, ha="center", va="center", fontsize=8.0, color="#334155", linespacing=1.40, zorder=5)

    # Top row, left to right.
    _arrow(ax, (24.1, 34.0), (26.3, 34.0))
    _arrow(ax, (48.6, 34.0), (50.8, 34.0))
    _arrow(ax, (73.1, 34.0), (75.3, 34.0))
    # Down from stage 4 to stage 5, then bottom row right to left.
    _arrow(ax, (86.5, 26.45), (86.5, 18.0))
    _arrow(ax, (73.6, 10.5), (62.9, 10.5))
    _arrow(ax, (37.1, 10.5), (26.9, 10.5))
    return _save(fig, out, "fig01_pipeline.png")


def make_dataset_figure(audit: dict[str, Any], out: Path) -> str:
    """Reference annotation counts and prevalence in the two record splits."""

    records = pd.DataFrame(audit["records"])
    splits = [("DS1_development", "DS1 · development (22 records)", "#0F766E"), ("DS2_evaluation", "DS2 · evaluation (22 records)", ORANGE)]
    classes = ["N", "S", "V", "F"]
    counts = {
        split: [int(records.loc[records["split"] == split, f"n_{c}"].sum()) for c in classes]
        for split, _, _ in splits
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), gridspec_kw={"width_ratios": [1.25, 1.0]})
    y = np.arange(len(classes))
    height = 0.36
    for k, (split, label, color) in enumerate(splits):
        offset = (k - 0.5) * height
        bars = ax1.barh(y + offset, counts[split], height=height * 0.92, color=color, label=label, alpha=0.95)
        for bar, value in zip(bars, counts[split]):
            ax1.text(bar.get_width() * 1.10, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", ha="left", fontsize=8.0, color=GRAY)
    ax1.set_yticks(y)
    ax1.set_yticklabels([CLASS_SHORT[c] for c in classes])
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(100, 1.5e5)
    ax1.set_xlabel("Reference heartbeat annotations (log scale)")
    ax1.set_title("A · AAMI superclass counts", loc="left")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", color="#E2E8F0", linewidth=0.7, which="major")
    ax1.set_axisbelow(True)

    for k, (split, label, color) in enumerate(splits):
        total = sum(counts[split])
        pct = [100.0 * v / total for v in counts[split]]
        offset = (k - 0.5) * height
        bars = ax2.barh(y + offset, pct, height=height * 0.92, color=color, alpha=0.95)
        for bar, value in zip(bars, pct):
            ax2.text(bar.get_width() + 0.7, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", ha="left", fontsize=7.9, color=GRAY)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 109)
    ax2.set_xlabel("Share of annotations in split (%)")
    ax2.set_title("B · Class prevalence", loc="left")
    ax2.grid(axis="x", color="#E2E8F0", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.text(0.98, 0.04, "VEB is the positive class for modelling", transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.0, color=RED, fontweight="bold")
    fig.tight_layout(w_pad=1.8)
    return _save(fig, out, "fig02_dataset_overview.png")


def _find_example_window(record, detected, fs, start_s=62.2, end_s=72.2):
    # The segment 62.2--72.2 s of record 208 contains N, V and a fusion beat;
    # all are detected.  Hard-coded only for display, never for evaluation.
    return start_s, end_s


def make_detection_figure(data_dir: Path, config: dict[str, Any], out: Path) -> str:
    """Actual ECG, reference labels and detector output for development record 208."""

    rec = load_record(data_dir, "208")
    det_cfg = DetectionConfig(**config["detection"])
    feat_cfg = FeatureConfig(**config["features"])
    detected = detect_qrs(rec.signal, rec.fs, det_cfg)
    conditioned = condition_ecg(rec.signal, rec.fs, feat_cfg)
    start_s, end_s = _find_example_window(rec, detected, rec.fs)
    t = np.arange(rec.signal.size) / rec.fs
    win = (t >= start_s) & (t <= end_s)
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 4.55), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]})
    ax = axes[0]
    ax.plot(t[win], rec.signal[win], color="#94A3B8", linewidth=0.75, label="Raw MLII", alpha=0.9)
    ax.plot(t[win], conditioned[win], color=NAVY, linewidth=1.05, label="0.5–40 Hz conditioned", alpha=0.95)
    for label, marker, size in (("N", "o", 26), ("S", "s", 24), ("V", "v", 30), ("F", "D", 23)):
        idx = np.flatnonzero((rec.beat_labels == label) & (t[rec.beat_samples] >= start_s) & (t[rec.beat_samples] <= end_s))
        xs = t[rec.beat_samples[idx]]
        ys = conditioned[rec.beat_samples[idx]]
        ax.scatter(xs, ys, s=size, facecolors=CLASS_COLORS[label], edgecolors="white", linewidths=0.55, zorder=4, label=f"Reference {label}")
    det_win = detected[(t[detected] >= start_s) & (t[detected] <= end_s)]
    ax.scatter(t[det_win], conditioned[det_win], marker="x", s=26, color="#111827", linewidths=0.9, zorder=5, label="Detected QRS")
    ax.set_ylabel("Amplitude (mV)")
    ax.set_title("A · Beat detection and AAMI reference labels — MIT-BIH record 208, 62.2–72.2 s", loc="left")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.13), fontsize=7.6, columnspacing=1.2, handletextpad=0.3)
    ax.margins(x=0.01)

    # Pan-Tompkins integrated squared-derivative envelope for the same window.
    from .detection import pan_tompkins_filter

    stages = pan_tompkins_filter(rec.signal, rec.fs, det_cfg)
    integ = stages["integrated"]
    ax2 = axes[1]
    ax2.plot(t[win], integ[win], color=TEAL, linewidth=0.9, label="150 ms integrated squared derivative")
    for d in det_win:
        ax2.axvline(t[d], color="#111827", alpha=0.30, linewidth=0.6)
    ax2.scatter(t[det_win], integ[det_win], color=ORANGE, s=15, zorder=5, label="Detected peak")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Integrated energy (a.u.)")
    ax2.set_title("B · Pan–Tompkins energy envelope (5–15 Hz branch)", loc="left")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.margins(x=0.01)
    fig.align_ylabels()
    fig.tight_layout(h_pad=1.0)
    return _save(fig, out, "fig03_ecg_detection_example.png")


def make_psd_figure(data_dir: Path, config: dict[str, Any], out: Path) -> str:
    """Welch PSD before/after the 0.5--40 Hz conditioning filter."""

    rec = load_record(data_dir, "208")
    cfg = FeatureConfig(**config["features"])
    filtered = condition_ecg(rec.signal, rec.fs, cfg)
    f_raw, p_raw = welch(rec.signal, fs=rec.fs, nperseg=4096, noverlap=2048, detrend="linear")
    f_fil, p_fil = welch(filtered, fs=rec.fs, nperseg=4096, noverlap=2048, detrend="linear")
    keep = (f_raw >= 0.2) & (f_raw <= 110)
    fig, ax = plt.subplots(figsize=(7.5, 3.65))
    ax.semilogx(f_raw[keep], 10 * np.log10(p_raw[keep] + 1e-16), color="#94A3B8", lw=1.0, label="Raw MLII")
    ax.semilogx(f_fil[keep], 10 * np.log10(p_fil[keep] + 1e-16), color=TEAL, lw=1.2, label="0.5–40 Hz zero-phase filter")
    ax.axvspan(cfg.low_hz, cfg.high_hz, color=TEAL, alpha=0.07, lw=0)
    for edge in (cfg.low_hz, cfg.high_hz):
        ax.axvline(edge, color=ORANGE, ls="--", lw=1.0)
    ax.set_xlim(0.2, 110)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Power spectral density (dB re 1 mV²/Hz)")
    ax.grid(which="both", color="#E2E8F0", lw=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    ax.text(4.0, ax.get_ylim()[0] + 3.0, "retained diagnostic band\n0.5–40 Hz", color=TEAL, fontsize=8.2)
    # Direct labels help in grayscale printing.
    ax.annotate("baseline / wander", xy=(0.35, np.interp(0.35, f_raw[keep], 10 * np.log10(p_raw[keep] + 1e-16))), xytext=(0.24, 28), fontsize=7.8, color=SLATE, arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 0.6})
    ax.annotate("strong attenuation\nabove 40 Hz", xy=(70, np.interp(70, f_fil[keep], 10 * np.log10(p_fil[keep] + 1e-16))), xytext=(58, 8), fontsize=7.8, color=TEAL, ha="center")
    fig.tight_layout()
    return _save(fig, out, "fig04_psd_conditioning.png")


def make_templates_figure(bank: FeatureBank, config: dict[str, Any], out: Path) -> str:
    """Class-conditional normalized beat templates from DS1 only."""

    ds1 = np.isin(bank.groups, config["data"]["development_records"])
    raw_names = [n for n in bank.feature_names if n.startswith("shape_") and n.endswith("ms")]
    times = np.asarray([float(n[len("shape_"):-2]) for n in raw_names], dtype=np.float64)
    cols = [bank.feature_names.index(n) for n in raw_names]
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 5.7), sharex=True, sharey=True)
    for ax, cls in zip(axes.ravel(), ["N", "S", "V", "F"]):
        rows = ds1 & (bank.y == cls)
        data = bank.X[rows][:, cols]
        med = np.median(data, axis=0)
        q25 = np.quantile(data, 0.25, axis=0)
        q75 = np.quantile(data, 0.75, axis=0)
        color = CLASS_COLORS[cls]
        ax.fill_between(times, q25, q75, color=color, alpha=0.17, linewidth=0, label="IQR across beats")
        ax.plot(times, med, color=color, lw=1.7, label="Median normalized template")
        if cls != "N":
            ax.plot(times, np.median(bank.X[ds1 & (bank.y == "N")][:, cols], axis=0), color=BLUE, lw=1.0, alpha=0.55, ls="--", label="Median N template")
        ax.axhline(0, color="#CBD5E1", lw=0.6)
        ax.axvline(0, color="#CBD5E1", lw=0.6, ls=":")
        ax.set_title(f"{CLASS_LABELS[cls]}   (n = {int(rows.sum()):,})", loc="left", fontsize=9.3)
        ax.set_xlim(-250, 450)
        ax.set_ylim(-1.35, 1.35)
        ax.grid(color="#F1F5F9", lw=0.5)
        ax.set_axisbelow(True)
    for ax in axes[1, :]:
        ax.set_xlabel("Time from detected QRS peak (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Amplitude / max |QRS|")
    axes[0, 0].legend(loc="upper right", fontsize=7.3)
    axes[1, 1].legend(loc="upper right", fontsize=7.3)
    fig.suptitle("Normalized beat morphology by AAMI class (development set only)", x=0.01, ha="left", fontsize=11.2, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.1, w_pad=1.0)
    return _save(fig, out, "fig05_class_templates.png")


def make_cv_figure(results_dir: Path) -> str:
    cv = pd.read_csv(results_dir / "cv_results.csv")
    labels = {
        "logreg_compact": "Logistic regression · compact (26)",
        "rf_rr": "Random forest · RR only (8)",
        "rf_morphology": "Random forest · morphology (18)",
        "rf_compact": "Random forest · compact (26)",
        "rf_full_template": "Random forest · full template (153)",
        "hgb_rr": "Hist. grad. boosting · RR only (8)",
        "hgb_morphology": "Hist. grad. boosting · morphology (18)",
        "hgb_compact": "Hist. grad. boosting · compact (26)",
    }
    cv = cv.sort_values("f1", ascending=True).reset_index(drop=True)
    selected = cv.loc[cv["f1"].idxmax(), "candidate"]
    fig, ax = plt.subplots(figsize=(8.6, 4.55))
    for i, row in cv.iterrows():
        color = MODEL_COLORS[row["model"]]
        ax.barh(i, row["f1"], height=0.64, color=color, alpha=0.88 if row["candidate"] != selected else 1.0,
                edgecolor=NAVY if row["candidate"] == selected else "none", linewidth=1.6, zorder=3)
        ax.text(row["f1"] - 0.012, i, f"{row['f1']:.3f}", va="center", ha="right", fontsize=8.0,
                color="white" if row["f1"] > 0.16 else "#111827", fontweight="bold")
    ax.set_yticks(range(len(cv)))
    ax.set_yticklabels([labels.get(x, x) for x in cv["candidate"]], fontsize=8.2)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Pooled out-of-fold F1 at threshold 0.5  (DS1, n = 50,760)")
    ax.grid(axis="x", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS["logreg"], label="Logistic regression"),
        plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS["rf"], label="Random forest"),
        plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS["hgb"], label="Histogram gradient boosting"),
        Line2D([0], [0], color=NAVY, lw=1.7, label="Selected by CV"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=7.8, ncol=4)
    ax.set_title("Model and feature-set selection on development patients only", loc="left", color=NAVY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, results_dir / "figures", "fig06_cv_model_comparison.png")


def make_confusion_figure(results_dir: Path) -> str:
    pred = pd.read_csv(results_dir / "predictions_test.csv.gz")
    labels = ["non-VEB", "VEB"]
    cm = np.zeros((2, 2), dtype=int)
    for i, actual in enumerate(["non-V", "V"]):
        for j, called in enumerate(["non-V", "V"]):
            cm[i, j] = int(((pred["true_class"] == actual) & (pred["pred_class"] == called)).sum())
    row_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.35))
    im = ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            text_color = "white" if row_norm[i, j] > 0.55 else "#111827"
            ax.text(j, i - 0.07, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15, fontweight="bold", color=text_color)
            ax.text(j, i + 0.20, f"{100 * row_norm[i, j]:.2f}% of row", ha="center", va="center", fontsize=8.4, color=text_color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted\nnon-VEB", "Predicted\nVEB"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Reference\nnon-VEB", "Reference\nVEB"])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Held-out DS2 confusion matrix (n = 49,552)", loc="left", color=NAVY, pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.035)
    cb.set_label("Row-normalized proportion", fontsize=8.5)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return _save(fig, results_dir / "figures", "fig07_test_confusion_matrix.png")


def make_roc_pr_figure(results_dir: Path) -> str:
    pred = pd.read_csv(results_dir / "predictions_test.csv.gz")
    y = (pred["true_class"] == "V").astype(int).to_numpy()
    score = pred["prob_veb"].to_numpy()
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    roc_auc = roc_auc_score(y, score)
    pr_auc = average_precision_score(y, score)
    pred_bin = (score >= 0.5).astype(int)
    tp = int(np.sum((y == 1) & (pred_bin == 1)))
    fn = int(np.sum((y == 1) & (pred_bin == 0)))
    fp = int(np.sum((y == 0) & (pred_bin == 1)))
    tn = int(np.sum((y == 0) & (pred_bin == 0)))
    tpr_op, fpr_op = tp / (tp + fn), fp / (fp + tn)
    precision_op = tp / (tp + fp)
    prevalence = float(np.mean(y))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.85))
    ax1.plot(fpr, tpr, color=TEAL, lw=1.8, label=f"Random forest (ROC-AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], ls="--", lw=0.9, color=SLATE, label="Chance")
    ax1.scatter([fpr_op], [tpr_op], s=42, color=RED, zorder=5, edgecolor="white", linewidth=0.7)
    ax1.annotate(f"threshold 0.5\nsens {tpr_op:.1%} · spec {1 - fpr_op:.2%}", xy=(fpr_op, tpr_op), xytext=(0.16, 0.72), fontsize=7.9,
                 arrowprops={"arrowstyle": "->", "color": RED, "lw": 0.8}, color=RED)
    ax1.set_xlim(-0.01, 1.0)
    ax1.set_ylim(-0.01, 1.01)
    ax1.set_xlabel("False-positive rate (1 − specificity)")
    ax1.set_ylabel("True-positive rate (sensitivity)")
    ax1.set_title("A · ROC curve", loc="left")
    ax1.grid(color="#E2E8F0", lw=0.6)
    ax1.legend(loc="lower right", fontsize=7.7)
    ax1.set_axisbelow(True)

    ax2.plot(recall, precision, color=ORANGE, lw=1.8, label=f"Random forest (PR-AUC = {pr_auc:.4f})")
    ax2.axhline(prevalence, color=SLATE, ls="--", lw=0.9, label=f"Chance prevalence = {prevalence:.3f}")
    ax2.scatter([tp / (tp + fn)], [precision_op], s=42, color=RED, zorder=5, edgecolor="white", linewidth=0.7)
    ax2.annotate(f"threshold 0.5\nprecision {precision_op:.1%} · recall {tpr_op:.1%}", xy=(tpr_op, precision_op), xytext=(0.20, 0.50), fontsize=7.9,
                 arrowprops={"arrowstyle": "->", "color": RED, "lw": 0.8}, color=RED)
    ax2.set_xlim(-0.01, 1.0)
    ax2.set_ylim(-0.01, 1.01)
    ax2.set_xlabel("Recall (VEB sensitivity)")
    ax2.set_ylabel("Precision (positive predictive value)")
    ax2.set_title("B · Precision–recall curve", loc="left")
    ax2.grid(color="#E2E8F0", lw=0.6)
    ax2.legend(loc="lower left", fontsize=7.7)
    ax2.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    return _save(fig, results_dir / "figures", "fig08_roc_pr_curves.png")


def make_importance_figure(results_dir: Path) -> str:
    df = pd.read_csv(results_dir / "feature_importance.csv").head(15).sort_values("importance")
    pretty = {
        "qrs_distance_local10_median": "Local QRS-template distance",
        "qrs_corr_local10_median": "Local QRS-template correlation",
        "shape_distance_local10_median": "Local full-beat distance",
        "shape_distance_prev5_median": "Distance from previous 5-beat median",
        "power_ratio_1_5hz": "Low-band power (1–5 Hz)",
        "shape_corr_local10_median": "Local full-beat correlation",
        "power_ratio_5_15hz": "QRS-band power (5–15 Hz)",
        "qrs_energy_norm": "Normalized QRS energy",
        "power_ratio_15_40hz": "High-band power (15–40 Hz)",
        "shape_corr_prev5_median": "Correlation with previous 5-beat median",
        "rr_prev_to_local_median": "Pre-RR / local median RR",
        "rr_next_minus_prev_s": "RR_next − RR_prev",
        "rr_next_to_prev_ratio": "RR_next / RR_prev",
        "qrs_net_area_norm": "Normalized net QRS area",
        "rr_next_to_local_median": "Post-RR / local median RR",
        "rr_prev_s": "Preceding RR interval (s)",
        "p_wave_mean_norm": "Mean normalized P-wave amplitude",
    }
    group_colors = {"Rhythm": BLUE, "Morphology descriptor": TEAL, "Template-relative morphology": ORANGE}
    fig, ax = plt.subplots(figsize=(8.2, 4.55))
    for i, (_, row) in enumerate(df.iterrows()):
        color = group_colors.get(row["group"], SLATE)
        ax.barh(i, row["importance"] * 100, height=0.64, color=color, alpha=0.9)
        ax.text(row["importance"] * 100 + 0.22, i, f"{row['importance'] * 100:.1f}%", va="center", fontsize=7.8, color=GRAY)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([pretty.get(f, f.replace("_", " ")) for f in df["feature"]], fontsize=8.3)
    ax.set_xlabel("Mean decrease in Gini impurity (% of total forest importance)")
    ax.set_xlim(0, max(df["importance"] * 100) + 3.0)
    ax.grid(axis="x", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=g) for g, c in group_colors.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=7.7)
    ax.set_title("What the locked random forest used (top 15 features)", loc="left", color=NAVY)
    fig.tight_layout()
    return _save(fig, results_dir / "figures", "fig09_feature_importance.png")


def make_patient_heterogeneity_figure(results_dir: Path) -> str:
    per = pd.read_csv(results_dir / "test_per_record_metrics.csv")
    sub = per[per["n_veb"] >= 20].sort_values("n_veb", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    x = np.arange(len(sub))
    w = 0.37
    sens = sub["sensitivity"].to_numpy() * 100
    prec = sub["precision"].to_numpy() * 100
    bars1 = ax.bar(x - w / 2, sens, width=w, color=RED, alpha=0.88, label="VEB sensitivity (recall)")
    bars2 = ax.bar(x + w / 2, prec, width=w, color=TEAL, alpha=0.88, label="VEB precision (PPV)")
    for b, value in list(zip(bars1, sens)) + list(zip(bars2, prec)):
        ax.text(b.get_x() + b.get_width() / 2, value + 1.3, f"{value:.0f}%", ha="center", va="bottom", fontsize=7.0, color=GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.record_id}\n(n={int(r.n_veb)})" for r in sub.itertuples()], fontsize=8.0)
    ax.set_ylabel("Held-out performance (%)")
    ax.set_ylim(0, 109)
    ax.axhline(92.71, color=RED, ls="--", lw=0.8, alpha=0.6)
    ax.axhline(91.41, color=TEAL, ls="--", lw=0.8, alpha=0.6)
    ax.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=8.0)
    ax.set_title("Patient-level heterogeneity: held-out records with ≥20 annotated VEBs", loc="left", color=NAVY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, results_dir / "figures", "fig10_patient_heterogeneity.png")


def make_detection_per_record_figure(results_dir: Path) -> str:
    det = pd.read_csv(results_dir / "detection_per_record.csv")
    order = list(det["record_id"])
    fig, ax = plt.subplots(figsize=(10.3, 3.35))
    colors = {"DS1_development": TEAL, "DS2_evaluation": BLUE, "excluded_paced": SLATE}
    x = np.arange(len(det))
    for split, label in (("DS1_development", "DS1 development"), ("DS2_evaluation", "DS2 evaluation"), ("excluded_paced", "paced · excluded")):
        mask = det["split"] == split
        ax.scatter(x[mask], det.loc[mask, "sensitivity"] * 100, s=20, color=colors[split], marker="o", label=label, alpha=0.9, zorder=3)
        ax.scatter(x[mask], det.loc[mask, "ppv"] * 100, s=22, facecolors="none", edgecolors=colors[split], marker="s", label=None, alpha=0.9, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=90, fontsize=6.1)
    ax.set_ylabel("Per-record percentage (%)")
    ax.set_ylim(86, 100.6)
    ax.set_xlabel("MIT-BIH record (reference order)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.55)
    ax.set_axisbelow(True)
    ax.axhline(99.667, color=ORANGE, ls="--", lw=0.9)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markersize=5, label="DS1 development"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=5, label="DS2 evaluation"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SLATE, markersize=5, label="paced · excluded"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="none", markeredgecolor=SLATE, markersize=5, label="open squares = PPV (filled circles = sensitivity)"),
        Line2D([0], [0], color=ORANGE, ls="--", lw=0.9, label="pooled F1 = 99.67%"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.3, bbox_to_anchor=(0.5, -0.30))
    ax.set_title("Pan–Tompkins performance for every record: sensitivity and positive predictive value", loc="left", color=NAVY)
    fig.tight_layout()
    return _save(fig, results_dir / "figures", "fig11_detection_per_record.png")


def generate_all_figures(
    data_dir: str | Path,
    bank: FeatureBank | None,
    config: dict[str, Any],
    results_dir: str | Path,
    *,
    progress: bool = True,
) -> list[str]:
    """Generate all figures from current outputs; return filenames created."""

    _apply_style()
    out = Path(results_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir)
    names: list[str] = []
    names.append(make_pipeline_figure(out))
    # The audit JSON is saved by the CLI next to the feature bank.  If absent,
    # derive the required tables from the results CSVs.
    audit_path = Path(results_dir).parent / "artifacts" / "feature_audit.json"
    if audit_path.is_file():
        import json

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        records = pd.read_csv(Path(results_dir) / "record_summary.csv").to_dict(orient="records")
        audit = {"records": records}
    names.append(make_dataset_figure(audit, out))
    names.append(make_detection_figure(data_dir, config, out))
    names.append(make_psd_figure(data_dir, config, out))
    if bank is not None:
        names.append(make_templates_figure(bank, config, out))
    results_path = Path(results_dir)
    names.append(make_cv_figure(results_path))
    names.append(make_confusion_figure(results_path))
    names.append(make_roc_pr_figure(results_path))
    names.append(make_importance_figure(results_path))
    names.append(make_patient_heterogeneity_figure(results_path))
    names.append(make_detection_per_record_figure(results_path))
    if progress:
        for n in names:
            print(f"  figure: {n}", flush=True)
    return names
