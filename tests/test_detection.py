"""Unit tests for Pan--Tompkins detection and event matching."""

import numpy as np

from ecg_arrhythmia.detection import (
    DetectionConfig,
    detect_qrs,
    detection_metrics,
    match_detections,
    pan_tompkins_filter,
)


def synthetic_ecg(fs=360.0, duration=30.0, seed=7):
    """Synthetic sinus rhythm with P/QRS/T waves and mild noise."""

    n = int(round(fs * duration))
    t = np.arange(n) / fs
    x = np.zeros(n)
    rng = np.random.default_rng(seed)
    r_times = np.arange(1.0, 29.0, 0.92)
    for k, r in enumerate(r_times):
        amplitude = 1.0 if k % 7 != 3 else 0.75
        x += amplitude * (
            np.exp(-0.5 * ((t - r) / 0.012) ** 2)
            - 0.35 * np.exp(-0.5 * ((t - r - 0.035) / 0.014) ** 2)
        )
        x += 0.22 * np.exp(-0.5 * ((t - r - 0.27) / 0.060) ** 2)
        x += 0.07 * np.exp(-0.5 * ((t - r + 0.17) / 0.035) ** 2)
    x += 0.01 * rng.standard_normal(n)
    return x, np.round(r_times * fs).astype(np.int64), fs


def test_pan_tompkins_filter_stages_have_expected_shapes():
    x, _, fs = synthetic_ecg(duration=5.0)
    stages = pan_tompkins_filter(x, fs, DetectionConfig())
    for key in ("bandpassed", "derivative", "squared", "integrated"):
        assert stages[key].shape == x.shape
        assert np.isfinite(stages[key]).all()
    assert (stages["squared"] >= 0).all()
    assert (stages["integrated"] >= 0).all()


def test_detector_recovers_synthetic_r_peaks():
    x, ref, fs = synthetic_ecg()
    detected = detect_qrs(x, fs, DetectionConfig())
    m = match_detections(ref, detected, fs, tolerance_s=0.05)
    assert m["tp"] == ref.size
    assert m["fn"] == 0
    assert m["fp"] == 0
    offsets = detected[m["matches"][:, 1]] - ref[m["matches"][:, 0]]
    assert np.max(np.abs(offsets)) <= 3  # <= 8.3 ms at 360 Hz


def test_one_to_one_matching_and_metrics():
    # Two detections compete for one reference; only the nearer one is a TP.
    m = match_detections([1000], [990, 1010], fs=360.0, tolerance_s=0.1)
    assert (m["tp"], m["fn"], m["fp"]) == (1, 0, 1)
    assert m["matches"].tolist() == [[0, 0]]
    m2 = match_detections([1000, 1200], [1040, 1160], fs=360.0, tolerance_s=0.2)
    assert (m2["tp"], m2["fn"], m2["fp"]) == (2, 0, 0)
    metrics = detection_metrics(tp=90, fn=10, fp=5)
    assert np.isclose(metrics["sensitivity"], 0.9)
    assert np.isclose(metrics["ppv"], 90 / 95)
    assert np.isclose(metrics["f1"], 180 / 195)


def test_empty_inputs_return_empty_detection():
    assert detect_qrs(np.zeros(1000), 360.0).size == 0
    m = match_detections([], [], 360.0)
    assert (m["tp"], m["fn"], m["fp"]) == (0, 0, 0)
