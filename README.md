# Inter-Patient Ventricular Ectopic Beat Detection from ECG

**A reproducible biomedical signal-processing and machine-learning pipeline on the MIT-BIH Arrhythmia Database**

Course: **Biomedical Signal Processing — Fall 2026** · Instructor: **Dr. DUAN Fang** · Huaqiao University  
Author: **Farra** · Repository: **https://github.com/872483024-collab/ecg-arrhythmia-mitbih**

> **Deliverables:** [Course Design Report (PDF)](reports/Course_Project_Report.pdf) · [Code Documentation / README (PDF)](reports/Code_Documentation_README.pdf)  
> This is an individual academic course project. It is **not** a medical device and must not be used for clinical diagnosis or treatment.

---

## 1. One-minute overview

This project asks a narrow, testable question:

> **Can a completely reproducible, classical ECG pipeline detect ventricular ectopic beats (AAMI class V, VEB) in patients it has never seen, with useful F1 under strong class imbalance?**

The answer obtained on the held-out evaluation records is **yes within this benchmark**: the locked random forest reaches **VEB F1 = 0.921**, recall **0.927**, precision **0.914**, specificity **0.994**, and PR-AUC **0.977** on **49,552** beats from 22 unseen records. The model is a random forest on **26 interpretable rhythm and morphology descriptors** selected entirely on the separate 22-record development set.

| Held-out DS2 metric | Value | 95% record-level bootstrap CI |
|---|---:|---:|
| Evaluated beats | 49,552 | — |
| Ventricular ectopic beats (positive) | 3,157 (6.37%) | — |
| Accuracy | **0.9898** | 0.9829–0.9957 |
| Balanced accuracy | **0.9606** | 0.9298–0.9747 |
| VEB sensitivity / recall | **0.9271** | 0.8708–0.9529 |
| VEB precision / PPV | **0.9141** | 0.7009–0.9885 |
| VEB F1 | **0.9206** | 0.7853–0.9650 |
| Specificity | **0.9941** | 0.9876–0.9991 |
| ROC-AUC | **0.9976** | — |
| PR-AUC (average precision) | **0.9774** | — |

**Reading the numbers correctly.** Classification metrics are conditional on the beat having been detected and matched one-to-one to a reference annotation within 150 ms (3,157 of the 3,221 annotated DS2 VEBs, 98.01% coverage). Counting missed detections as errors, sensitivity against **all** DS2 VEB annotations is **90.87%** (2,927 / 3,221). The upstream custom Pan–Tompkins detector alone achieves **99.69% sensitivity and 99.64% PPV** over all 109,494 reference heartbeats in all 48 records. See [§6](#6-results) for the complete picture.

![Project pipeline](results/figures/fig01_pipeline.png)

---

## 2. Research scope and task definition

* **Dataset:** MIT-BIH Arrhythmia Database v1.0.0 — 48 half-hour, two-channel ambulatory ECG records from 47 subjects, sampled at 360 Hz.
* **Lead:** MLII when present (46/48 records); the loader selects by lead name, so record 114 correctly uses its second channel. Records 102 and 104 have no MLII and fall back to V5; both are paced records excluded from classification.
* **Positive class (label 1):** ventricular ectopic beats — AAMI **V**, i.e. MIT-BIH symbols `V` (premature ventricular contraction), `E` (ventricular escape), and `r` (R-on-T PVC). There are 7,009 such annotations in the 44 non-paced records.
* **Negative class (label 0):** all other annotated heartbeats in the four supervised AAMI classes N, S and F. AAMI **Q** (paced/fusion/unclassifiable; only 15 beats in the 44 records) is excluded from supervised rows. Unmatched detections are not silently treated as negative examples.
* **Why this question?** VEBs are frequent, clinically important ectopic beats with heterogeneous wide-QRS morphology. They are a minority (about 7% in this cohort), so accuracy is misleading and **F1, recall, precision and PR-AUC** are the appropriate headline metrics. The task is deliberately a focused detector rather than a five-class arrhythmia diagnosis system.
* **Why inter-patient?** Training and test records are disjoint, so patient-specific QRS shape cannot be memorised. The split is the standard de Chazal/AAMI partition of the 44 non-paced records: **DS1 = 22 development records, DS2 = 22 evaluation records**, both containing about 40,000 s of ECG. Records 102, 104, 107 and 217 contain paced beats and are used only for the detector audit.

> **Strict evaluation discipline.** DS1 is used for every modelling decision including feature-set comparison and the detector's sensitivity threshold. The DS2 records are featurised once, but the winning candidate is refit on all of DS1 and evaluated **once** on DS2. No DS2 record, beat, threshold or hyperparameter is used to select the model. The reported 95% intervals resample whole DS2 records (cluster bootstrap, 1,000 replicates).

### Reference annotations by split

| Split | Records | N | S | V (VEB) | F | Q | Modelled rows: V / non-V |
|---|---:|---:|---:|---:|---:|---:|---:|
| DS1 development | 22 | 45,866 | 944 | 3,788 | 415 | 8 | 50,760: 3,710 / 47,050 |
| DS2 evaluation | 22 | 44,259 | 1,837 | 3,221 | 388 | 7 | 49,552: 3,157 / 46,395 |
| Paced records (audit only) | 4 | 506 | 0 | 227 | 0 | 8,028 | excluded |

Raw reference counts differ slightly from modelled rows because an analysed row requires: (i) a one-to-one detection match within 150 ms, (ii) a complete −250…+450 ms window, and (iii) a non-Q target label. N includes LBBB/RBBB/escape beats and S includes atrial/junctional premature beats under the AAMI mapping in [`ecg_arrhythmia/constants.py`](ecg_arrhythmia/constants.py).

---

## 3. Data acquisition and provenance

The raw data are **not committed** to this repository (keeps the repository small and respects the data licence). The downloader fetches only the 144 core files (`.dat`, `.atr`, `.hea` for 48 records) from PhysioNet mirrors, writes atomically, retries failures, and checks every file against the SHA-256 manifest shipped in [`manifests/mitdb_sha256.txt`](manifests/mitdb_sha256.txt).

```powershell
python -m ecg_arrhythmia download    # resumable, checksum-verified; about 94 MB / 144 files
python -m ecg_arrhythmia verify      # 144/144 valid -> exit code 0
```

* Dataset page: <https://physionet.org/content/mitdb/1.0.0/> · DOI: <https://doi.org/10.13026/C2F305>
* Licence: **Open Data Commons Attribution License v1.0 (ODC-By 1.0)**. Attribution and full citations are in [`NOTICE.md`](NOTICE.md).
* All 48 records have 650,000 samples × 2 leads at 360 Hz (each ≈30 min 5.6 s). Twenty-four WFDB annotation symbols were audited; non-heartbeat markers such as rhythm change (`+`), signal-quality change (`~`), QRS-like artifact (`|`), blocked P wave (`x`), and the ventricular-flutter episode in record 207 (`[`, `!`, `]`) are excluded from heartbeat-reference scoring.

---

## 4. Quick start (from a clean clone)

Requirements: Python 3.10–3.12 (tested on **3.10.8**), internet access for the initial data download, and about 2 GB of free disk space. The locked runtime is in [`requirements.txt`](requirements.txt).

```powershell
git clone https://github.com/872483024-collab/ecg-arrhythmia-mitbih.git
cd ecg-arrhythmia-mitbih
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate            # Linux / macOS

python -m pip install -r requirements.txt
python -m ecg_arrhythmia download
python -m ecg_arrhythmia verify
python -m ecg_arrhythmia run
python -m pytest -q
```

On the development host (16 logical CPUs, Windows 11) a fresh run takes about **80–90 seconds** after installation: ≈22 s for signal processing/features, ≈55 s for cross-validation and final fitting, and ≈4 s for figures. `--reuse-features` skips the first stage and reuses `artifacts/feature_bank.npz`.

Expected final status lines:

```text
Checksum verification: 144/144 valid
  selected by DS1 OOF F1 (threshold 0.5): rf_compact (F1=0.8208, PR-AUC=0.9010)
  LOCKED TEST: accuracy=0.9898, balanced-acc=0.9606, precision=0.9141, recall=0.9271, F1=0.9206, PR-AUC=0.9774
Finished in ... s
```

### Command-line reference

| Command | What it does |
|---|---|
| `python -m ecg_arrhythmia download [--data-dir DIR] [--workers 6] [--verify-only]` | Resumable checksum-verified download of the 144 core files. |
| `python -m ecg_arrhythmia verify [--data-dir DIR]` | Recompute SHA-256 of every core file; non-zero exit on any mismatch. |
| `python -m ecg_arrhythmia run [--config FILE] [--data-dir DIR] [--output-dir DIR] [--artifacts-dir DIR] [--reuse-features] [--no-figures]` | Full pipeline: features → grouped CV → locked DS2 test → tables → figures. |

Default paths are resolved relative to the repository root, so the commands work from any current directory. The deterministic seed is **42** for Python/NumPy/scikit-learn; the bootstrap seed is the same.

---

## 5. Pipeline and methods

### 5.1 Signal acquisition and QRS detection (Pan–Tompkins)

For each record the preferred lead is physical MLII (mV). The custom offline Pan–Tompkins implementation in [`ecg_arrhythmia/detection.py`](ecg_arrhythmia/detection.py) applies:

1. **5–15 Hz Butterworth band-pass** (order 3, zero-phase `sosfiltfilt`).
2. **Five-point derivative**, squaring, and a **150 ms moving-window integration** of the squared derivative.
3. **Candidate local maxima** separated by at least 200 ms. Running signal/noise estimates (`SPKI`/`NPKI`, update factor 1/8) form the adaptive threshold `NPKI + 0.10·(SPKI − NPKI)`.
4. **T-wave discrimination** for low humps within 360 ms of the previous accepted QRS and 250 ms refractory gating; a taller candidate can replace a weaker, immediately preceding P-wave-like hump.
5. **Search-back** when a gap exceeds 1.66× the initial median RR, using half the primary threshold for rejected candidates.
6. **Fiducial refinement** to the largest absolute band-passed deflection in ±100 ms.

Detected peaks are matched to reference heartbeat annotations by a globally greedy **one-to-one nearest match within 150 ms**. Detector development used DS1 only; the primary threshold fraction was set to 0.10 (textbook 0.25) because it improved DS1 sensitivity while keeping PPV above 99.4%.

### 5.2 Conditioning, segmentation and normalization

The MLII signal is detrended by a zero-phase 0.5–40 Hz Butterworth band-pass (order 3), directly following the assignment's suggestion to suppress baseline wander and muscle noise. Around every refined detection we extract **−250 ms to +450 ms**, decimated to **180 Hz** (127 samples); the 40 Hz low-pass makes this alias-free. Each window is baseline-corrected using its first ~50 ms and divided by the maximum absolute deflection in ±90 ms around the fiducial point. Raw QRS amplitude (mV) is retained separately.

### 5.3 Feature extraction — 26 compact features

Feature code: [`ecg_arrhythmia/features.py`](ecg_arrhythmia/features.py). The primary "compact" representation intentionally excludes the 127 raw waveform samples.

**A. Rhythm descriptors (8)**

`rr_prev_s`, `rr_next_s`, `rr_local_median_s` (median of up to 10 recent RR intervals), `rr_prev_to_local_median`, `rr_next_to_local_median`, `rr_next_minus_prev_s`, `rr_next_to_prev_ratio`, `rr_local_cv`.

**B. Morphology descriptors (18)**

* QRS: absolute QRS amplitude, contiguous QRS width at 12% of the normalized peak (short gaps at zero crossings allowed), normalized QRS energy and net area, maximum absolute slope, zero crossings.
* Repolarization/depolarization: mean and mean-absolute T-wave amplitude (120–400 ms), mean P-wave amplitude (−220 to −100 ms).
* Spectral: band-power ratios 1–5, 5–15 and 15–40 Hz from the Hann-windowed template FFT.
* **Patient-adaptive template-relative morphology (6):** mean absolute distance and Pearson correlation between the current normalized beat and (i) the median of the previous 5 beats and (ii) the median of the surrounding up-to-10 beats excluding the current beat. These are computed without labels, and they capture the fact that an ectopic beat is an outlier relative to the same patient's background rhythm.

The full 153-dimensional variant adds the 127 normalized waveform samples; it is included as an ablation candidate. The compact model retained for deployment uses only the 26 descriptors.

> **Retrospective by design.** `rr_next_*` and the surrounding-template features use information after the current beat. This is an offline/retrospective analysis pipeline, not a causal real-time algorithm. A streaming deployment would need a small fixed look-ahead or a causal redesign.

### 5.4 Candidate models and inter-patient protocol

All eight candidates were specified before looking at DS2. Features are unscaled for tree models; logistic regression uses `StandardScaler`. Class weighting is used only where it improved DS1 F1.

| Candidate | Model | Inputs | Imbalance handling |
|---|---|---|---|
| `logreg_compact` | Logistic regression, C = 0.03, lbfgs, max_iter = 2000 | compact 26 | `class_weight="balanced"` |
| `rf_rr` | Random forest, 300 trees, leaf ≥ 2, `max_features="sqrt"` | RR 8 | `class_weight="balanced"` |
| `rf_morphology` | same random forest | morphology 18 | `class_weight="balanced"` |
| `rf_compact` | same random forest | compact 26 | `class_weight="balanced"` |
| `rf_full_template` | same random forest | full 153 | `class_weight="balanced"` |
| `hgb_rr` | Histogram gradient boosting, 250 iterations, lr 0.08, 31 leaves, leaf ≥ 20, L2 = 1.0 | RR 8 | unweighted |
| `hgb_morphology` | same HGB | morphology 18 | unweighted |
| `hgb_compact` | same HGB | compact 26 | unweighted |

* **CV:** `GroupKFold(n_splits=3)` over DS1 records. Folds are record-disjoint: validation groups are `{101,109,112,119,115,205,223}` (16,399 rows), `{106,108,114,116,118,124,209,215,220,230}` (16,428 rows), and `{122,201,203,207,208}` (17,933 rows). Pooled out-of-fold (OOF) F1 at the fixed 0.5 threshold is the selection metric.
* **Locked test:** choose the highest OOF F1 candidate, refit on all 50,760 DS1 rows, predict DS2 once.
* **Metrics:** confusion-based accuracy, balanced accuracy, sensitivity/recall, specificity, precision/PPV, F1; ranking metrics ROC-AUC and PR-AUC from `P(VEB)`; 95% CIs from 1,000 record-level bootstraps. No test-set threshold tuning is performed.

---

## 6. Results

All numbers in this section are copied from the generated artifacts in [`results/`](results/), not typed by hand. The machine-readable source of truth is [`results/summary.json`](results/summary.json) / [`results/test_metrics.json`](results/test_metrics.json).

### 6.1 QRS detection audit (Pan–Tompkins)

| Population | Records | Reference beats | TP | FN | FP | Sensitivity | PPV | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All MIT-BIH records** | 48 | 109,494 | 109,159 | 335 | 393 | **99.694%** | **99.641%** | **99.668%** |
| Classification subset | 44 | 100,733 | 100,408 | 325 | 387 | 99.677% | 99.616% | 99.647% |

Per-record sensitivity exceeds 99% for 45 of 48 records (median 99.95%); the worst is record 203 (96.64%, 100 of 2,980 beats missed due to low-amplitude or atypical complexes). Record 207 has PPV 87.92%, but **251 of its 255 false detections lie inside annotated ventricular-flutter episodes** (not individual heartbeat annotations); outside those episodes its PPV is approximately 99.78%. AAMI-class detection coverage in the 44 non-paced records is N 99.85%, S 98.63%, V 98.00%, F 99.25%. See [`results/detection_per_record.csv`](results/detection_per_record.csv) and [`fig11_detection_per_record.png`](results/figures/fig11_detection_per_record.png).

![Detected beats on record 208](results/figures/fig03_ecg_detection_example.png)

*Figure: development record 208, 62.2–72.2 s. Markers at the reference R annotation are coloured by AAMI class; crosses are refined detections. For wide negative VEBs the fiducial is the largest absolute deflection (the deep S/trough), not necessarily the annotation's positive peak. Bottom: integrated squared-derivative envelope for the same window.*

![PSD before and after conditioning](results/figures/fig04_psd_conditioning.png)

*Figure: Welch PSD of raw and conditioned MLII. The 0.5–40 Hz zero-phase filter removes baseline drift and strongly attenuates power above 40 Hz while preserving QRS morphology.*

### 6.2 Model and feature-set selection on DS1 (grouped cross-validation)

| Candidate | F1 | Recall | Precision | PR-AUC | ROC-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **rf_compact (selected)** | **0.8208** | **0.8369** | **0.8052** | **0.9010** | **0.9866** | **0.9733** |
| rf_morphology | 0.7751 | 0.8003 | 0.7515 | 0.8407 | 0.9765 | 0.9661 |
| hgb_compact | 0.7575 | 0.8315 | 0.6956 | 0.8575 | 0.9815 | 0.9611 |
| hgb_morphology | 0.7270 | 0.8499 | 0.6352 | 0.8096 | 0.9780 | 0.9533 |
| rf_full_template (153) | 0.7263 | 0.8356 | 0.6424 | 0.8417 | 0.9754 | 0.9540 |
| hgb_rr | 0.5950 | 0.5941 | 0.5958 | 0.5960 | 0.9012 | 0.9409 |
| rf_rr | 0.5857 | 0.6086 | 0.5645 | 0.6206 | 0.8993 | 0.9371 |
| logreg_compact | 0.5278 | 0.8561 | 0.3815 | 0.7435 | 0.9621 | 0.8881 |

DS1 OOF prevalence is 7.31% (3,710 VEBs / 50,760 rows). The always-negative trivial baseline gets accuracy 90.07% but F1 = 0; accuracy alone is therefore not informative. Three observations stand out:

* **Rhythm is necessary but not sufficient.** RR-only models have similar ranking ability (ROC-AUC ≈ 0.90) but reach only ≈ 0.60 F1; morphology lifts PR-AUC to ≈ 0.90.
* **Committed morphology beats the raw template.** Adding all 127 normalized samples (`rf_full_template`) lowers F1 from 0.821 to 0.726, suggesting that high-dimensional patient-specific shape memorisation does not transfer as well across patients as compact descriptors and within-record template-relative features. Compact morphology alone reaches 0.775.
* **Random forest + compact features wins out-of-fold F1** by 0.046 over the second candidate; it is locked before touching DS2.

![Cross-validation comparison](results/figures/fig06_cv_model_comparison.png)

### 6.3 Locked held-out DS2 result

Selected model: **random forest, 300 trees, `class_weight="balanced"`, 26 compact features**. Refit on all DS1 rows once; test predictions thresholded at `P(VEB) ≥ 0.5`.

| Actual \ Predicted | non-VEB | VEB | Total |
|---|---:|---:|---:|
| **non-VEB** | 46,120 (TN) | 275 (FP) | 46,395 |
| **VEB** | 230 (FN) | 2,927 (TP) | 3,157 |

| Metric | Estimate | 95% record-bootstrap CI |
|---|---:|---:|
| Accuracy | 0.9898 | 0.9829–0.9957 |
| Balanced accuracy | 0.9606 | 0.9298–0.9747 |
| Sensitivity / recall | 0.9271 | 0.8708–0.9529 |
| Specificity | 0.9941 | 0.9876–0.9991 |
| Precision / PPV | 0.9141 | 0.7009–0.9885 |
| F1 | 0.9206 | 0.7853–0.9650 |
| ROC-AUC | 0.9976 | — |
| PR-AUC | 0.9774 | — |

The very wide precision/F1 interval reflects **between-patient heterogeneity** with only 22 test records: some records produce many false alarms, and a record with few positive beats can swing precision strongly. Random forest probabilities are class-weighted tree votes and are **not calibrated clinical probabilities**; the Brier score in `test_metrics.json` is reported for completeness, not as evidence of clinical calibration.

![Confusion matrix](results/figures/fig07_test_confusion_matrix.png)

![ROC and precision-recall curves](results/figures/fig08_roc_pr_curves.png)

**By original AAMI label on DS2** (how the binary detector treated each label):

| Reference label | n | Called VEB | Rate called VEB |
|---|---:|---:|---:|
| N — normal / bundle-branch block | 44,186 | 232 | 0.525% |
| S — supraventricular ectopic | 1,825 | 7 | 0.384% |
| V — ventricular ectopic | 3,157 | 2,927 | 92.715% |
| F — fusion | 384 | 36 | 9.375% |

Fusion beats are a small intermediate group; calling some of them VEB is clinically not unreasonable, though they are counted as errors in the binary F1. The detector almost never flags supraventricular ectopic beats as ventricular.

### 6.4 What the model learned

![Feature importance](results/figures/fig09_feature_importance.png)

Gini-impurity importance in the locked forest (% of total across all 26 features; descriptive only) places the patient-adaptive shape descriptors first. The top six features are all template-relative distances/correlations and jointly carry **70.0%** of total importance; all morphology descriptors together carry ≈ 91.9%, while the eight RR features carry ≈ 8.1%. The single largest feature is the mean absolute distance between the current normalized beat and the local QRS-template median (17.0%), followed by local QRS-template correlation (15.7%). This is consistent with the domain: VEBs are morphologically distinct from the patient's background rhythm, while RR irregularity alone is a weaker discriminator. A permutation/ablation analysis would be needed to claim causal importance; impurity importance is biased toward correlated and continuous features and should be read descriptively.

![Normalized class templates](results/figures/fig05_class_templates.png)

### 6.5 Patient-level error analysis (why aggregate numbers are not the whole story)

![Patient heterogeneity](results/figures/fig10_patient_heterogeneity.png)

* **High-burden records perform well.** Nine DS2 records contain ≥ 20 annotated VEBs; together they contribute 3,129 positives (TP 2,903, FP 146, FN 226). Their aggregate recall is **92.8%** and precision **95.2%**. Records 233 (828 VEBs; F1 0.962), 200 (822; F1 0.978), 221 (394; F1 0.994) dominate the aggregate result and show that the method can work at scale on unseen rhythms.
* **Two records drive most mistakes.** Record 105 has only 7 TP, 101 FP and 34 FN for its 41 VEBs (recall 17.1%, precision 6.5%). Record 111 has a single annotated VEB but 113 of its 2,123 beats are called VEB (precision 0.9%). Those two records alone generate **214 of the 275 false positives (77.8%)**. Record 111 is annotated almost entirely as LBBB (`L`) beats: its wide, abnormal QRS morphology is labelled N in the AAMI convention, and the model — trained with class weighting on a mix of narrow and broad N — over-calls it as VEB. This is a clinically important confounder: bundle-branch-block and paced/ventricular morphologies overlap with compartmentalised features. Record 105 is a known difficult record in this benchmark; a per-record breakdown should be checked before any deployment claim.
* **Small-positive records add variance.** Six DS2 records contain no annotated VEBs, so per-record sensitivity is undefined and their F1 is 0 by convention; they still contribute false-positive counts. Sixteen records have at least one VEB; only nine have ≥ 20. This is why the record-level bootstrap CI for F1 (0.785–0.965) is much wider than a beat-level binomial interval would suggest.
* **Misses are not random.** The largest FN counts are record 233 (57), 200 (36), 105 (34), 214 (32), 213 (21), 210 (20); all but 105 were detected at high overall rates. Some VEBs remain morphologically subtle or overlap with the local template. A future threshold could trade precision for recall, but the operating threshold was fixed a priori and not tuned on DS2.

---

## 7. Reproducibility checklist

* [x] **Public, single-command code**: `python -m ecg_arrhythmia run` performs preprocessing, feature extraction, CV, final fit, evaluation, tables, and figures from the downloaded dataset.
* [x] **Data integrity**: 144/144 downloaded files match PhysioNet's SHA-256 manifest; the manifest is versioned in the repository.
* [x] **Leakage control**: record-disjoint train/test split, folds grouped by record, all fits/scalers/feature selection limited to training folds, final test used once.
* [x] **Fixed seeds** (42) for NumPy, Python, scikit-learn, and the bootstrap (1,000 replicates); deterministic `GroupKFold`; no stochastic oversampling.
* [x] **Pinned runtime** in [`requirements.txt`](requirements.txt), with the actual Python and package versions recorded in `results/summary.json`.
* [x] **Raw predictions and confusion counts** saved (`results/predictions_test.csv.gz`, `results/cv_oof_predictions.csv.gz`, `results/test_confusion_matrix.csv`).
* [x] **Unit and integration tests** (`python -m pytest -q`; 16 tests) cover AAMI mapping/split invariants, synthetic Pan–Tompkins recovery, one-to-one matching, feature shapes/finiteness/normalization, metric formulas, bootstrap determinism, checksum verification, lead selection, and internal consistency of the published result.
* [x] **Generated tables and figures**: report tables/plots are built from `results/` artifacts by [`tools/build_reports.py`](tools/build_reports.py); headline metrics are inserted from `summary.json`.
* [x] **Environment**: Python 3.10.8 on Windows 11 (16 logical CPUs), NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, Matplotlib 3.10.9, scikit-learn 1.7.2, WFDB 4.3.0.

### Outputs to inspect

| Path | Contents |
|---|---|
| `results/summary.json` | Single machine-readable source for dataset audit, candidate scores, selected model, test metrics, bootstrap intervals, feature importance. |
| `results/test_metrics.json` | Locked DS2 metrics and trivial baselines. |
| `results/test_confusion_matrix.csv`, `test_per_record_metrics.csv`, `test_by_original_class.csv` | Counts, patient-level sensitivity/specificity, AAMI label breakdown. |
| `results/cv_results.csv`, `cv_per_fold.csv`, `cv_oof_predictions.csv.gz` | All eight candidates and per-fold OOF predictions. |
| `results/detection_per_record.csv`, `detection_summary.json`, `detection_by_class.csv` | Detector audit and per-class coverage. |
| `results/figures/fig01…fig11*.png` | Every figure embedded in the report and this README. |
| `reports/Course_Project_Report.pdf` | English course design report (cover, methodology, results, discussion, conclusion, references). |
| `reports/Code_Documentation_README.pdf` | This README typeset as the code documentation PDF. |

---

## 8. Repository layout

```text
ecg-arrhythmia-mitbih/
├── README.md                     ← this file (also rendered as PDF)
├── LICENSE  NOTICE.md            ← MIT for code; ODC-By attribution for data
├── requirements.txt              ← pinned runtime
├── requirements-dev.txt          ← tests + report rendering
├── configs/default.json          ← all experimental settings; no hidden constants
├── manifests/mitdb_sha256.txt    ← SHA-256 for the 144 core dataset files
├── ecg_arrhythmia/
│   ├── cli.py                    ← download / verify / run
│   ├── constants.py              ← record order, split, AAMI mapping
│   ├── data.py                   ← acquisition, lead selection, WFDB loading
│   ├── detection.py              ← custom Pan–Tompkins + matching
│   ├── features.py               ← conditioning, windows, 153 features
│   ├── modeling.py               ← binary metrics, classifiers, bootstrap
│   ├── pipeline.py               ← feature bank, grouped CV, locked test
│   └── figures.py                ← 11 figures from real result artifacts
├── tests/                        ← 16 unit/integration checks
├── tools/build_reports.py        ← deterministic HTML→PDF report builder
├── results/                      ← metrics, predictions, 11 figures
├── reports/                      ← two final PDF deliverables
├── data/mitdb/                   ← not committed; created by download
└── artifacts/                    ← not committed; feature cache/audit
```

---

## 9. Reproducibility notes, assumptions and limitations

* **Offline retrospective features:** the pipeline uses the next RR interval and neighbouring templates, so it is not causal. A prospective monitor would need look-ahead or retraining with causal features.
* **Reference R peaks, not an implanted monitor:** MIT-BIH annotations are expert human labels from a selected 47-person cohort (1975–1979). The split is record-disjoint per de Chazal; records 201 (DS1) and 202 (DS2) come from the same subject, a known caveat of that split. This is not a multi-centre external validation.
* **QRS detection errors are reported separately and matter.** On DS2, 64 of 3,221 annotated VEBs (1.99%) were not present in the classified rows (missed, unmatched, or boundary); counting these misses lowers VEB sensitivity from 92.71% to 90.87%. The full end-to-end figure is in `test_metrics.json`.
* **The detector's threshold was tuned on DS1 only.** Its `signal_threshold_fraction=0.10` is lower than textbook 0.25 to improve sensitivity; a user valuing PPV over sensitivity can change it in config and re-run (results will change).
* **Patient-level heterogeneity is substantial.** Current DS2 aggregate results do not imply equal performance on every patient: explore record 105/111 LBBB/FP behaviour before any translational claim. Per-record metrics are explicitly saved.
* **No deep learning was needed for this scoped question.** The compact classical pipeline is fast, CPU-only, deterministic and interpretable. A multi-class S/V/F extension, LBBB-aware calibration, and causal/ambulatory evaluation are natural next steps; a four-class N/S/V/F model would expose the much harder supraventricular and fusion classes.
* **Probabilities are not calibrated.** `class_weight="balanced"` changes the effective prior; the 0.5 threshold is a decision rule, not a risk score. Report F1 and PR curves instead of relying on accuracy.
* **No clinical use.** This is an academic signal-processing project. It is not validated as a medical device, has no regulatory approval, and must not guide patient care.

---

## 10. License, attribution and citation

The project **code and written materials** are MIT-licensed (see [`LICENSE`](LICENSE)). The **MIT-BIH Arrhythmia Database** is not bundled and remains under **ODC-By 1.0**; full attribution and citations are in [`NOTICE.md`](NOTICE.md). When reusing this work, cite the dataset (Moody & Mark, 2005, PhysioNet, DOI 10.13026/C2F305; original Moody & Mark, 2001, DOI 10.1109/51.932724), PhysioNet (Goldberger et al., 2000), and the methodological references in the course report: Pan & Tompkins (1985), de Chazal et al. (2004), Breiman (2001), and the scikit-learn/NumPy/SciPy software papers.

**Author:** Farra · **GitHub:** [@872483024-collab](https://github.com/872483024-collab)  
**Course:** Biomedical Signal Processing, Fall 2026 · Huaqiao University · Instructor: Dr. DUAN Fang

*Generated from the project's pinned pipeline; no result in this README is illustrative or invented.*
