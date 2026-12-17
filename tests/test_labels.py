"""AAMI label mapping and inter-patient split invariants."""

from ecg_arrhythmia.constants import (
    AAMI_MAP,
    ALL_RECORDS,
    DEVELOPMENT_RECORDS,
    EVALUATION_RECORDS,
    PACED_RECORDS,
    TARGET_CLASSES,
)


def test_standard_split_is_complete_and_disjoint():
    assert len(ALL_RECORDS) == 48
    assert len(set(ALL_RECORDS)) == 48
    assert len(DEVELOPMENT_RECORDS) == 22
    assert len(EVALUATION_RECORDS) == 22
    assert len(PACED_RECORDS) == 4
    assert set(DEVELOPMENT_RECORDS).isdisjoint(EVALUATION_RECORDS)
    assert set(DEVELOPMENT_RECORDS) | set(EVALUATION_RECORDS) | set(PACED_RECORDS) == set(ALL_RECORDS)


def test_aami_superclass_mapping():
    assert AAMI_MAP["N"] == "N"
    assert AAMI_MAP["L"] == "N"
    assert AAMI_MAP["R"] == "N"
    assert AAMI_MAP["A"] == "S"
    assert AAMI_MAP["a"] == "S"
    assert AAMI_MAP["J"] == "S"
    assert AAMI_MAP["V"] == "V"
    assert AAMI_MAP["E"] == "V"
    assert AAMI_MAP["F"] == "F"
    assert AAMI_MAP["/"] == "Q"
    assert AAMI_MAP["f"] == "Q"
    assert set(TARGET_CLASSES) == {"N", "S", "V", "F"}
    # Non-beat symbols must not have a superclass mapping.
    for symbol in ("+", "~", "|", "x", "[", "]", "!", '"'):
        assert symbol not in AAMI_MAP
