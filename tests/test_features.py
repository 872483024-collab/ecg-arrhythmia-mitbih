"""Feature-engine shape, normalization, grouping, and finiteness tests."""

import numpy as np

from ecg_arrhythmia.detection import detect_qrs
from ecg_arrhythmia.features import FeatureConfig, condition_ecg, extract_features
from ecg_arrhythmia.pipeline import feature_view_indices

from test_detection import synthetic_ecg


def test_feature_groups_are_disjoint_and_partitioned():
    x, _, fs = synthetic_ecg(duration=10.0)
    f = extract_features(condition_ecg(x, fs), detect_qrs(x, fs), fs)
    names = f.feature_names
    rr = feature_view_indices(names, "rr")
    morph = feature_view_indices(names, "morphology")
    compact = feature_view_indices(names, "compact")
    full = feature_view_indices(names, "full")
    assert (rr.size, morph.size, compact.size, full.size) == (8, 18, 26, 153)
    assert set(rr).isdisjoint(set(morph))
    assert set(compact) == set(rr) | set(morph)
    assert full.size == 153
    raw_templates = [n for n in names if n.startswith("shape_") and n.endswith("ms")]
    assert len(raw_templates) == 127


def test_extract_features_is_finite_and_well_shaped():
    x, _, fs = synthetic_ecg()
    detected = detect_qrs(x, fs)
    f = extract_features(condition_ecg(x, fs), detected, fs, FeatureConfig())
    assert f.X.dtype == np.float32
    assert f.X.shape == (detected.size - 2, 153)
    assert f.feature_names[-8:] == [
        "rr_prev_s", "rr_next_s", "rr_local_median_s", "rr_prev_to_local_median",
        "rr_next_to_local_median", "rr_next_minus_prev_s", "rr_next_to_prev_ratio", "rr_local_cv",
    ]
    assert np.isfinite(f.X).all()
    assert f.offsets[0] == -90 and f.offsets[-1] == 162
    assert f.offsets[f.offsets == 0].size == 1
    idx = {name: i for i, name in enumerate(f.feature_names)}
    assert np.all(f.X[:, idx["qrs_width_s"]] > 0)
    assert np.all(f.X[:, idx["qrs_amp_mv"]] > 0)
    # Synthetic regular rhythm RR ~0.92 s; the RR feature should recover it.
    assert np.abs(np.median(f.X[:, idx["rr_prev_s"]]) - 0.92) < 0.01
    # Normalized templates have a peak absolute QRS deflection close to one.
    template = f.X[:, :127]
    center = int(np.flatnonzero(f.offsets == 0)[0])
    qrs_cols = np.abs(f.offsets) <= 32
    assert np.max(np.abs(template[:, qrs_cols]), axis=1).max() > 0.98


def test_boundary_peaks_are_excluded():
    x, _, fs = synthetic_ecg(duration=10.0)
    y = condition_ecg(x, fs)
    # Use real detections for the interior to keep peak spacing and RR sane.
    real = detect_qrs(x, fs)
    f = extract_features(y, real, fs)
    # Boundary peaks lack a complete -250..+450 ms window and are excluded.
    assert f.peak_indices.min() >= 1
    assert f.peak_indices.max() <= real.size - 2
    assert np.all(f.peak_samples - int(0.25 * fs) >= 0)
    assert np.all(f.peak_samples + int(0.45 * fs) < x.size)
