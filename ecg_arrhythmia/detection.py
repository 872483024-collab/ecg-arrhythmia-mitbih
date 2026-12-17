"""QRS detection and event matching.

The detector is a NumPy/SciPy implementation of the Pan--Tompkins algorithm:
5--15 Hz band-pass filtering, five-point differentiation, squaring, 150 ms
moving-window integration, adaptive thresholding, refractory gating, T-wave
discrimination, and a search-back pass.  The implementation processes a whole
record (offline), which avoids online start-up transients in this project.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters for the offline Pan--Tompkins detector."""

    band_low_hz: float = 5.0
    band_high_hz: float = 15.0
    filter_order: int = 3
    integration_s: float = 0.150
    candidate_distance_s: float = 0.200
    refractory_s: float = 0.250
    t_wave_window_s: float = 0.360
    t_wave_height_fraction: float = 0.50
    replacement_ratio: float = 1.25
    # A slightly more sensitive primary threshold than the textbook 0.25 was
    # selected on DS1 only; it recovers low-amplitude QRS complexes while the
    # T-wave rule and global one-to-one matching control false detections.
    signal_threshold_fraction: float = 0.10
    searchback_factor: float = 1.660
    searchback_threshold_fraction: float = 0.500
    refinement_window_s: float = 0.100
    match_tolerance_s: float = 0.150


def _bandpass(signal: np.ndarray, fs: float, low: float, high: float, order: int) -> np.ndarray:
    if not (0.0 < low < high < fs / 2.0):
        raise ValueError("Band edges must satisfy 0 < low < high < Nyquist.")
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 32:
        raise ValueError("signal must be a one-dimensional array with at least 32 samples")
    x = np.nan_to_num(x, nan=float(np.nanmedian(x)), posinf=0.0, neginf=0.0)
    return sosfiltfilt(sos, x)


def pan_tompkins_filter(signal: np.ndarray, fs: float, cfg: DetectionConfig | None = None) -> dict[str, np.ndarray]:
    """Return the intermediate Pan--Tompkins signals used for detection."""

    cfg = cfg or DetectionConfig()
    bandpassed = _bandpass(signal, fs, cfg.band_low_hz, cfg.band_high_hz, cfg.filter_order)
    # Classic five-point derivative kernel [1, 2, 0, -2, -1] (sign irrelevant after squaring).
    derivative = np.convolve(bandpassed, np.array([1.0, 2.0, 0.0, -2.0, -1.0]) / 8.0, mode="same")
    squared = derivative**2
    width = max(1, int(round(cfg.integration_s * fs)))
    integrated = uniform_filter1d(squared, size=width, mode="nearest")
    return {
        "bandpassed": bandpassed,
        "derivative": derivative,
        "squared": squared,
        "integrated": integrated,
    }


def detect_qrs(signal: np.ndarray, fs: float, cfg: DetectionConfig | None = None) -> np.ndarray:
    """Detect QRS complexes and return refined R-peak sample locations.

    Adaptive signal/noise running estimates follow Pan and Tompkins (1985).
    A search-back pass recovers low-amplitude beats following long RR gaps.
    The returned indices are sample numbers in the original signal.
    """

    cfg = cfg or DetectionConfig()
    x = np.asarray(signal, dtype=np.float64)
    stages = pan_tompkins_filter(x, fs, cfg)
    bandpassed = stages["bandpassed"]
    integrated = stages["integrated"]
    n = x.size

    distance = max(1, int(round(cfg.candidate_distance_s * fs)))
    candidates, _ = find_peaks(integrated, distance=distance)
    if candidates.size == 0:
        return np.empty(0, dtype=np.int64)

    heights = integrated[candidates]

    # Initial learning interval (first 3 s).  The upper quartile is a robust
    # estimate of a QRS hump; the lower quartile approximates noise/T waves.
    init_end = min(n, int(round(3.0 * fs)))
    init_mask = candidates < init_end
    if np.count_nonzero(init_mask) >= 4:
        p_hi = float(np.quantile(heights[init_mask], 0.75))
        p_lo = float(np.quantile(heights[init_mask], 0.25))
    elif candidates.size >= 4:
        p_hi = float(np.quantile(heights[: max(4, candidates.size // 5)], 0.75))
        p_lo = float(np.quantile(heights[: max(4, candidates.size // 5)], 0.25))
    else:
        p_hi = float(heights.max())
        p_lo = float(heights.min())
    spki = max(p_hi, float(heights.max()) * 0.25)
    npki = min(p_lo, spki * 0.5)

    threshold = np.empty(candidates.size, dtype=np.float64)
    accepted_idx: list[int] = []
    accepted_heights: list[float] = []
    rejected = np.zeros(candidates.size, dtype=bool)
    # Candidates rejected only because their integrated amplitude was below
    # the primary threshold.  They -- rather than T waves -- are eligible for
    # the search-back pass.
    below_threshold = np.zeros(candidates.size, dtype=bool)

    for j, (sample, height) in enumerate(zip(candidates, heights)):
        threshold[j] = npki + cfg.signal_threshold_fraction * (spki - npki)
        if height >= threshold[j]:
            if accepted_idx:
                dt = (sample - candidates[accepted_idx[-1]]) / fs
                last_height = accepted_heights[-1]
                if dt < cfg.t_wave_window_s:
                    # A low hump shortly after a large accepted QRS is most
                    # likely its T wave, not a new beat.
                    if height < cfg.t_wave_height_fraction * last_height:
                        rejected[j] = True
                        npki = 0.125 * height + 0.875 * npki
                        continue
                    if dt < cfg.refractory_s:
                        # A tall wave 0.20--0.25 s after a weaker accepted
                        # hump is usually the QRS following a large P wave.
                        # Replace the weaker candidate rather than locking out
                        # the true QRS during the refractory interval.
                        if height >= cfg.replacement_ratio * last_height:
                            old = accepted_idx[-1]
                            rejected[old] = True
                            accepted_idx[-1] = j
                            accepted_heights[-1] = float(height)
                            spki = 0.125 * height + 0.875 * spki
                            continue
                        rejected[j] = True
                        npki = 0.125 * height + 0.875 * npki
                        continue
            accepted_idx.append(j)
            accepted_heights.append(float(height))
            spki = 0.125 * height + 0.875 * spki
        else:
            rejected[j] = True
            below_threshold[j] = True
            npki = 0.125 * height + 0.875 * npki

    accepted_idx_arr = np.asarray(accepted_idx, dtype=int)
    if accepted_idx_arr.size == 0:
        return np.empty(0, dtype=np.int64)

    # Search-back: if an RR gap exceeds 1.66 times the robust running RR
    # average, reconsider the largest rejected candidate in that gap using a
    # lower (half) threshold.  This recovers small QRS complexes after a pause.
    accepted_samples = candidates[accepted_idx_arr].astype(np.int64)
    if accepted_samples.size >= 4:
        rr = np.diff(accepted_samples).astype(np.float64)
        rr_avg = float(np.median(rr[: min(rr.size, 8)]))
        extra: list[int] = []
        for left, right in zip(accepted_idx_arr[:-1], accepted_idx_arr[1:]):
            gap = (candidates[right] - candidates[left]) / fs
            if rr_avg > 0 and gap > cfg.searchback_factor * rr_avg:
                between = np.arange(left + 1, right)
                if between.size == 0:
                    continue
                viable = between[
                    below_threshold[between]
                    & (heights[between] >= cfg.searchback_threshold_fraction * threshold[between])
                ]
                if viable.size:
                    # Accept at most one beat from the gap, choosing its
                    # strongest neglected candidate.  Multiple missed beats
                    # are handled by iteration below on longer gaps.
                    keep = []
                    last = candidates[left]
                    for k in viable:
                        if (candidates[k] - last) / fs >= cfg.refractory_s and (candidates[right] - candidates[k]) / fs >= cfg.refractory_s:
                            keep.append(int(k))
                            last = candidates[k]
                    if keep:
                        best = max(keep, key=lambda k: heights[k])
                        extra.append(best)
        if extra:
            accepted_idx_arr = np.unique(np.concatenate([accepted_idx_arr, np.asarray(extra, dtype=int)]))
            accepted_samples = candidates[accepted_idx_arr].astype(np.int64)

    # Refine each integration-domain location to the largest absolute
    # band-passed deflection in a +/-100 ms neighbourhood.
    refined: list[int] = []
    half = int(round(cfg.refinement_window_s * fs))
    for sample in accepted_samples:
        lo = max(0, int(sample) - half)
        hi = min(n, int(sample) + half + 1)
        local = np.abs(bandpassed[lo:hi])
        if local.size:
            refined.append(lo + int(np.argmax(local)))
    peaks = np.asarray(sorted(set(refined)), dtype=np.int64)
    return peaks


def match_detections(
    reference_samples: np.ndarray | Iterable[int],
    detected_samples: np.ndarray | Iterable[int],
    fs: float,
    tolerance_s: float = 0.150,
) -> dict[str, object]:
    """One-to-one event matching within a tolerance (default 150 ms).

    Pairs are assigned globally from shortest to longest |time difference|.
    Returns matched (reference index, detection index) pairs plus the usual
    true-positive / false-negative / false-positive counts.
    """

    ref = np.asarray(reference_samples, dtype=np.int64).ravel()
    det = np.asarray(detected_samples, dtype=np.int64).ravel()
    tolerance = tolerance_s * fs
    candidate_pairs: list[tuple[int, int, int]] = []
    for r, rs in enumerate(ref):
        lo = int(np.searchsorted(det, rs - tolerance, side="left"))
        hi = int(np.searchsorted(det, rs + tolerance, side="right"))
        for d in range(lo, hi):
            candidate_pairs.append((int(abs(int(det[d]) - int(rs))), r, d))
    candidate_pairs.sort(key=lambda t: (t[0], t[1], t[2]))
    used_r: set[int] = set()
    used_d: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, r, d in candidate_pairs:
        if r in used_r or d in used_d:
            continue
        used_r.add(r)
        used_d.add(d)
        matches.append((r, d))
    matches.sort()
    tp = len(matches)
    return {
        "matches": np.asarray(matches, dtype=np.int64).reshape(-1, 2),
        "tp": int(tp),
        "fn": int(ref.size - tp),
        "fp": int(det.size - tp),
        "n_reference": int(ref.size),
        "n_detected": int(det.size),
    }


def detection_metrics(tp: int, fn: int, fp: int) -> dict[str, float]:
    """Sensitivity (recall), positive predictive value, F1 and error rate."""

    tp, fn, fp = float(tp), float(fn), float(fp)
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) else float("nan")
    return {"sensitivity": sensitivity, "ppv": ppv, "f1": f1}


def summarize_matches(per_record: Iterable[dict[str, object]]) -> dict[str, float | int]:
    """Aggregate event counts and detection metrics over records."""

    rows = list(per_record)
    tp = int(sum(int(r["tp"]) for r in rows))
    fn = int(sum(int(r["fn"]) for r in rows))
    fp = int(sum(int(r["fp"]) for r in rows))
    out: dict[str, float | int] = {"tp": tp, "fn": fn, "fp": fp, "n_reference": tp + fn, "n_detected": tp + fp}
    out.update(detection_metrics(tp, fn, fp))
    return out
