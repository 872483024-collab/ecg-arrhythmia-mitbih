"""Optional integration checks requiring downloaded data / generated results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ecg_arrhythmia.data import load_record, verify_dataset
from ecg_arrhythmia.pipeline import load_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mitdb"
HAS_DATA = (DATA / "100.hea").is_file()
HAS_RESULTS = (ROOT / "results" / "summary.json").is_file()


@pytest.mark.skipif(not HAS_DATA, reason="MIT-BIH data are not downloaded")
def test_downloaded_dataset_matches_manifest():
    report = verify_dataset(DATA, progress=False)
    assert report["valid"] is True
    assert report["valid_files"] == 144


@pytest.mark.skipif(not HAS_DATA, reason="MIT-BIH data are not downloaded")
def test_preferred_lead_selection_and_annotation_mapping():
    # Record 114 has MLII as its second lead; selection must be by lead name.
    r114 = load_record(DATA, "114")
    assert r114.lead_name == "MLII"
    assert r114.signal.size == 650000
    assert np.isclose(r114.fs, 360.0)
    # Records 102/104 have no MLII: the loader falls back to the first lead.
    r102 = load_record(DATA, "102")
    assert r102.lead_name == "V5"
    # A known record: 208 has 2,955 annotated heartbeats in the AAMI classes.
    r208 = load_record(DATA, "208")
    assert r208.beat_samples.size == 2955
    assert {"N", "S", "V", "F"} <= set(np.unique(r208.beat_labels).tolist()) <= {"N", "S", "V", "F", "Q"}


@pytest.mark.skipif(not HAS_RESULTS, reason="Results have not been generated")
def test_published_results_are_internally_consistent():
    s = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    m = s["test_metrics"]
    assert s["selected_candidate"]["name"] == m["candidate"]
    assert m["n"] == 49552
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == m["n"]
    assert m["tp"] + m["fn"] == m["positive"]
    assert m["f1"] > 0.90 and m["accuracy"] > 0.98 and m["pr_auc"] > 0.95
    assert s["detection_summary"]["all_48"]["n_reference"] == 109494
    assert s["detection_summary"]["all_48"]["sensitivity"] > 0.99
    assert s["selected_candidate"]["features"] == "compact"
    for figure in ("fig01_pipeline.png", "fig07_test_confusion_matrix.png", "fig08_roc_pr_curves.png"):
        assert (ROOT / "results" / "figures" / figure).stat().st_size > 10_000
