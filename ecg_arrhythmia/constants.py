"""Dataset constants, AAMI label mapping, and the standard inter-patient split."""

from __future__ import annotations

PROJECT_NAME = "ecg-arrhythmia-mitbih"
DATASET_NAME = "MIT-BIH Arrhythmia Database"
DATASET_VERSION = "1.0.0"
DATASET_FS_HZ = 360.0
N_RECORDS = 48

# Standard de Chazal / AAMI inter-patient partition of the 44 non-paced records.
DEVELOPMENT_RECORDS: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
)
EVALUATION_RECORDS: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
)
PACED_RECORDS: tuple[str, ...] = ("102", "104", "107", "217")
ALL_RECORDS: tuple[str, ...] = tuple(sorted(DEVELOPMENT_RECORDS + EVALUATION_RECORDS + PACED_RECORDS))

# AAMI EC57-style grouping of MIT-BIH annotation symbols.
AAMI_MAP: dict[str, str] = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N", "n": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V", "r": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
TARGET_CLASSES: tuple[str, ...] = ("N", "S", "V", "F")
ALL_AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F", "Q")
CLASS_NAMES: dict[str, str] = {
    "N": "Normal / bundle-branch block",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion of ventricular and normal",
    "Q": "Paced / unclassifiable",
}

# Symbols used to score heartbeat detection.  QRS-like artifacts ('|'),
# rhythm changes ('+'), signal-quality changes ('~'), comments ('"'),
# blocked P waves ('x'), and the ventricular-flutter episode in record 207
# ('[', '!', ']') are not individual AAMI heartbeat annotations.
HEARTBEAT_REFERENCE_SYMBOLS: frozenset[str] = frozenset(AAMI_MAP)


def all_records() -> list[str]:
    """Return all 48 MIT-BIH record identifiers in deterministic order."""

    return list(ALL_RECORDS)


def select_records(role: str) -> list[str]:
    """Return the record list for ``development``, ``evaluation`` or ``all``."""

    key = role.lower()
    if key in {"development", "ds1", "train"}:
        return list(DEVELOPMENT_RECORDS)
    if key in {"evaluation", "ds2", "test"}:
        return list(EVALUATION_RECORDS)
    if key in {"all", "48"}:
        return list(ALL_RECORDS)
    raise ValueError(f"Unknown record role: {role!r}")
