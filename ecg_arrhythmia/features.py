"""ECG conditioning, beat segmentation, and interpretable feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters controlling the morphology and rhythm feature spaces."""

    low_hz: float = 0.5
    high_hz: float = 40.0
    filter_order: int = 3
    pre_s: float = 0.250
    post_s: float = 0.450
    morphology_hz: float = 180.0
    rr_history: int = 10
    qrs_halfwidth_s: float = 0.090
    qrs_width_window_s: float = 0.130
    qrs_width_level: float = 0.120


@dataclass
class FeatureMatrix:
    """Feature rows for interior detected beats of one record."""

    X: np.ndarray  # float32, shape (n_valid_beats, n_features)
    feature_names: list[str]
    peak_indices: np.ndarray  # indices into the input peaks array
    peak_samples: np.ndarray  # sample numbers of valid beats
    offsets: np.ndarray  # decimated window offsets relative to peak, in samples


def condition_ecg(signal: np.ndarray, fs: float, cfg: FeatureConfig | None = None) -> np.ndarray:
    """Zero-phase 0.5--40 Hz Butterworth band-pass (baseline/wander + noise)."""

    cfg = cfg or FeatureConfig()
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 100:
        raise ValueError("signal must be a one-dimensional array with at least 100 samples")
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=float(np.nanmedian(x)), posinf=0.0, neginf=0.0)
    if not (0.0 < cfg.low_hz < cfg.high_hz < fs / 2.0):
        raise ValueError("Invalid band-pass edges for the sampling rate")
    sos = butter(cfg.filter_order, [cfg.low_hz, cfg.high_hz], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def _feature_names_for_shapes(offsets: np.ndarray, fs: float) -> list[str]:
    return [f"shape_{1000.0 * float(off) / fs:+07.2f}ms" for off in offsets]


def extract_features(
    conditioned_signal: np.ndarray,
    peaks: np.ndarray,
    fs: float,
    cfg: FeatureConfig | None = None,
) -> FeatureMatrix:
    """Extract rhythm + morphology features from already-conditioned ECG.

    Beat windows span [-250, +450] ms around each refined detection and are
    decimated from 360 to 180 Hz (the 40 Hz low-pass makes this alias-free).
    Each window is baseline-corrected and normalized by its peak absolute QRS
    deflection, leaving 127 standardized shape samples plus 18 descriptors
    (including patient-adaptive distances from neighbouring beat templates).
    Eight RR-interval descriptors capture prematurity, pauses and local rate.
    """

    cfg = cfg or FeatureConfig()
    y = np.asarray(conditioned_signal, dtype=np.float64)
    p = np.asarray(peaks, dtype=np.int64).ravel()
    if p.size == 0 or not np.all(np.diff(p) > 0):
        raise ValueError("peaks must be non-empty, sorted and unique")
    decim = max(1, int(round(fs / cfg.morphology_hz)))
    pre = int(round(cfg.pre_s * fs))
    post = int(round(cfg.post_s * fs))
    # Offsets like -90, -88, ..., +162 at 360 Hz -> 127 points at 180 Hz.
    offsets = np.arange(-pre, post + 1, decim, dtype=np.int64)
    if offsets[0] != -pre or offsets[-1] != post or not np.any(offsets == 0):
        raise ValueError("pre_s and post_s must align with the decimation grid")
    if offsets.size < 64:
        raise ValueError("Window too short for the requested features")

    half_pre = pre
    half_post = post
    interior = (p >= half_pre) & (p + half_post < y.size) & (np.arange(p.size) >= 1) & (np.arange(p.size) < p.size - 1)
    peak_indices = np.flatnonzero(interior)
    if peak_indices.size < 2:
        raise ValueError("At least three interior detected beats are required for RR features")
    centers = p[peak_indices]
    windows = y[centers[:, None] + offsets[None, :]]

    # Isoelectric anchor: the first 10 decimated points (about -250 to -200 ms).
    baseline_points = max(4, int(round(0.050 * fs / decim)))
    baseline = windows[:, :baseline_points].mean(axis=1)
    windows = windows - baseline[:, None]

    qrs_mask = np.abs(offsets) <= int(round(cfg.qrs_halfwidth_s * fs))
    if qrs_mask.sum() < 7:
        raise ValueError("QRS half-width too small for the decimated window")
    qrs_abs = np.abs(windows[:, qrs_mask])
    qrs_amp = np.max(qrs_abs, axis=1)
    valid_amp = qrs_amp > 1e-8
    if not np.all(valid_amp):
        # A perfectly flat QRS cannot be normalized.  These are extremely rare
        # artifact detections; assign a tiny floor so rows remain finite.
        qrs_amp = np.maximum(qrs_amp, 1e-6)
    shape = windows / qrs_amp[:, None]

    t_ms = 1000.0 * offsets.astype(np.float64) / fs
    shape_names = _feature_names_for_shapes(offsets, fs)

    # --- Morphology descriptors -----------------------------------------
    abs_shape = np.abs(shape)
    qw_mask = np.abs(t_ms) <= cfg.qrs_width_window_s * 1000.0
    above = abs_shape[:, qw_mask] > cfg.qrs_width_level
    qw_offsets = offsets[qw_mask]
    center_col = int(np.argmin(np.abs(qw_offsets)))
    first = np.empty(shape.shape[0], dtype=np.int64)
    last = np.empty(shape.shape[0], dtype=np.int64)
    # Grow a contiguous QRS region around the fiducial point, tolerating one
    # short below-threshold gap at a zero crossing.  The former max/min extent
    # over the whole window could be contaminated by a tall T wave.
    max_gap = 2
    for row in range(shape.shape[0]):
        left = center_col
        missed = 0
        col = center_col - 1
        while col >= 0:
            if above[row, col]:
                left = col
                missed = 0
            else:
                missed += 1
                if missed >= max_gap:
                    break
            col -= 1
        right = center_col
        missed = 0
        col = center_col + 1
        while col < above.shape[1]:
            if above[row, col]:
                right = col
                missed = 0
            else:
                missed += 1
                if missed >= max_gap:
                    break
            col += 1
        first[row] = left
        last[row] = right
    qrs_width_s = (qw_offsets[last] - qw_offsets[first] + decim) / fs

    qrs_energy = np.mean(shape[:, qrs_mask] ** 2, axis=1)
    qrs_net_area = np.mean(shape[:, qrs_mask], axis=1)
    qrs_max_slope = np.max(np.abs(np.diff(shape[:, qrs_mask], axis=1)), axis=1) * (fs / decim)
    positive = shape[:, qrs_mask] > 0
    qrs_zero_crossings = np.sum(positive[:, 1:] != positive[:, :-1], axis=1).astype(np.float64)

    tmask = (t_ms >= 120.0) & (t_ms <= 400.0)
    pmask = (t_ms >= -220.0) & (t_ms <= -100.0)
    t_wave_mean = np.mean(shape[:, tmask], axis=1)
    t_wave_abs_mean = np.mean(abs_shape[:, tmask], axis=1)
    p_wave_mean = np.mean(shape[:, pmask], axis=1)

    # Band-power ratios from the Hann-windowed beat template.
    power = np.abs(np.fft.rfft(shape * np.hanning(shape.shape[1])[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(shape.shape[1], d=decim / fs)
    total = power[:, (freqs >= 1.0) & (freqs <= min(40.0, fs / decim / 2.0))].sum(axis=1) + 1e-12
    band_ratios: list[np.ndarray] = []
    for lo, hi in ((1.0, 5.0), (5.0, 15.0), (15.0, 40.0)):
        fmask = (freqs >= lo) & (freqs < hi)
        band_ratios.append(power[:, fmask].sum(axis=1) / total)

    # Template-relative morphology: an ectopic beat is often an outlier with
    # respect to the same patient's recent beats.  These six descriptors are
    # patient-adaptive yet computed without any labels and generalize across
    # patients better than raw amplitude alone.
    k_neighbours = 5
    dist_prev = np.zeros(shape.shape[0], dtype=np.float64)
    corr_prev = np.ones(shape.shape[0], dtype=np.float64)
    dist_local = np.zeros(shape.shape[0], dtype=np.float64)
    corr_local = np.ones(shape.shape[0], dtype=np.float64)
    qrs_dist_local = np.zeros(shape.shape[0], dtype=np.float64)
    qrs_corr_local = np.ones(shape.shape[0], dtype=np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        aa = a - a.mean()
        bb = b - b.mean()
        denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
        return float(np.sum(aa * bb) / denom) if denom > 1e-12 else 1.0

    for row in range(shape.shape[0]):
        prev = shape[max(0, row - k_neighbours):row]
        if prev.shape[0] >= 1:
            ref = np.median(prev, axis=0)
            dist_prev[row] = float(np.mean(np.abs(shape[row] - ref)))
            corr_prev[row] = _corr(shape[row], ref)
        pool = np.concatenate(
            [shape[max(0, row - k_neighbours):row], shape[row + 1:min(shape.shape[0], row + 1 + k_neighbours)]],
            axis=0,
        )
        if pool.shape[0] >= 2:
            ref = np.median(pool, axis=0)
            dist_local[row] = float(np.mean(np.abs(shape[row] - ref)))
            corr_local[row] = _corr(shape[row], ref)
            qrs_dist_local[row] = float(np.mean(np.abs(shape[row, qrs_mask] - ref[qrs_mask])))
            qrs_corr_local[row] = _corr(shape[row, qrs_mask], ref[qrs_mask])

    descriptors = [
        qrs_amp,
        qrs_width_s,
        qrs_energy,
        qrs_net_area,
        qrs_max_slope,
        qrs_zero_crossings,
        t_wave_mean,
        t_wave_abs_mean,
        p_wave_mean,
        band_ratios[0],
        band_ratios[1],
        band_ratios[2],
        dist_prev,
        corr_prev,
        dist_local,
        corr_local,
        qrs_dist_local,
        qrs_corr_local,
    ]
    descriptor_names = [
        "qrs_amp_mv",
        "qrs_width_s",
        "qrs_energy_norm",
        "qrs_net_area_norm",
        "qrs_max_abs_slope_per_s",
        "qrs_zero_crossings",
        "t_wave_mean_norm",
        "t_wave_abs_mean_norm",
        "p_wave_mean_norm",
        "power_ratio_1_5hz",
        "power_ratio_5_15hz",
        "power_ratio_15_40hz",
        "shape_distance_prev5_median",
        "shape_corr_prev5_median",
        "shape_distance_local10_median",
        "shape_corr_local10_median",
        "qrs_distance_local10_median",
        "qrs_corr_local10_median",
    ]

    # --- RR interval descriptors (8) ------------------------------------
    rr = np.diff(p).astype(np.float64) / fs  # rr[k] = time from peak k to k+1
    rr_prev, rr_next, rr_base, rr_cv = [], [], [], []
    for center_index in peak_indices:
        i = int(center_index)
        history = rr[max(0, i - cfg.rr_history):i]  # intervals ending at current beat
        base = float(np.median(history))
        base = max(base, 1e-3)
        rr_prev.append(rr[i - 1])
        rr_next.append(rr[i])
        rr_base.append(base)
        rr_cv.append(float(np.std(history) / base))
    rr_prev_a = np.asarray(rr_prev)
    rr_next_a = np.asarray(rr_next)
    rr_base_a = np.asarray(rr_base)
    rr_cv_a = np.asarray(rr_cv)
    rr_features = [
        rr_prev_a,
        rr_next_a,
        rr_base_a,
        rr_prev_a / rr_base_a,
        rr_next_a / rr_base_a,
        rr_next_a - rr_prev_a,
        rr_next_a / np.maximum(rr_prev_a, 1e-3),
        rr_cv_a,
    ]
    rr_names = [
        "rr_prev_s",
        "rr_next_s",
        "rr_local_median_s",
        "rr_prev_to_local_median",
        "rr_next_to_local_median",
        "rr_next_minus_prev_s",
        "rr_next_to_prev_ratio",
        "rr_local_cv",
    ]

    columns = [shape] + descriptors + rr_features
    X = np.column_stack(columns).astype(np.float32)
    names = shape_names + descriptor_names + rr_names
    if X.shape[1] != len(names):
        raise AssertionError("Feature name/number mismatch")
    if not np.isfinite(X).all():
        raise FloatingPointError("Non-finite feature values produced")
    return FeatureMatrix(
        X=X,
        feature_names=names,
        peak_indices=peak_indices.astype(np.int64),
        peak_samples=p[peak_indices].astype(np.int64),
        offsets=offsets,
    )
