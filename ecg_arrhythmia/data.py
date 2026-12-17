"""Dataset acquisition, checksum verification, metadata, and WFDB loading."""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import requests
import wfdb

from .constants import AAMI_MAP, HEARTBEAT_REFERENCE_SYMBOLS

MIRRORS: tuple[str, ...] = (
    "https://archive.physionet.org/physiobank/database/mitdb/",
    "https://physionet.org/files/mitdb/1.0.0/",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "manifests" / "mitdb_sha256.txt"


@dataclass
class MitbRecord:
    """One physical ECG lead and its aligned heartbeat annotations."""

    record_id: str
    signal: np.ndarray
    fs: float
    lead_name: str
    beat_samples: np.ndarray
    beat_symbols: np.ndarray
    beat_labels: np.ndarray


def read_manifest(path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Read the 144-entry core-file SHA-256 manifest shipped with the project."""

    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST
    expected: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            expected[parts[1]] = parts[0]
    if len(expected) != 144:
        raise ValueError(f"Expected 144 core MIT-BIH files in {manifest_path}, found {len(expected)}")
    return expected


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset(
    data_dir: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    progress: bool = True,
) -> dict[str, object]:
    """Verify all .dat/.atr/.hea files against PhysioNet's SHA-256 manifest."""

    root = Path(data_dir)
    expected = read_manifest(manifest_path)
    bad: list[str] = []
    valid = 0
    total_bytes = 0
    for i, (name, sha) in enumerate(sorted(expected.items()), 1):
        path = root / name
        ok = path.is_file() and sha256_file(path) == sha
        if ok:
            valid += 1
            total_bytes += path.stat().st_size
        else:
            bad.append(name)
        if progress and (i % 24 == 0 or i == len(expected)):
            print(f"  checksum verification: {i}/{len(expected)} files inspected", flush=True)
    return {
        "data_dir": str(root.resolve()),
        "expected_files": len(expected),
        "valid_files": valid,
        "missing_or_invalid": bad,
        "valid": not bad,
        "total_bytes": total_bytes,
        "manifest": str(Path(manifest_path or DEFAULT_MANIFEST).resolve()),
    }


def _download_with_retries(name: str, expected_sha: str, dest_dir: Path) -> tuple[str, bool, str]:
    destination = dest_dir / name
    tmp = dest_dir / f".{name}.part"
    last_error = ""
    for base in MIRRORS:
        for attempt in range(1, 4):
            try:
                with requests.get(
                    base + name,
                    stream=True,
                    timeout=(20, 180),
                    headers={"User-Agent": "ecg-arrhythmia-mitbih/1.0 (course project)"},
                ) as response:
                    response.raise_for_status()
                    with open(tmp, "wb") as handle:
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            if chunk:
                                handle.write(chunk)
                got = sha256_file(tmp)
                if got != expected_sha:
                    last_error = f"SHA-256 mismatch from {base}"
                    tmp.unlink(missing_ok=True)
                    continue
                os.replace(tmp, destination)
                return name, True, f"downloaded from {base}"
            except Exception as exc:  # network errors are retried; last error is returned
                last_error = f"{type(exc).__name__}: {exc}"
                tmp.unlink(missing_ok=True)
                time.sleep(1.5 * attempt)
    return name, False, last_error


def download_mitdb(
    data_dir: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    workers: int = 6,
    verify_only: bool = False,
    progress: bool = True,
) -> dict[str, object]:
    """Download the 144 core MIT-BIH files, resumably, with checksum checks.

    Existing files with the correct SHA-256 are never downloaded again.
    Files are written atomically as ``.part`` and renamed after verification.
    """

    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    expected = read_manifest(manifest_path)

    def is_valid(name: str) -> bool:
        path = root / name
        return path.is_file() and sha256_file(path) == expected[name]

    pending = sorted(name for name in expected if not is_valid(name))
    if progress:
        print(f"MIT-BIH core files: {len(expected) - len(pending)} valid, {len(pending)} to download", flush=True)
    if pending and not verify_only:
        failures: dict[str, str] = {}
        with cf.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = {pool.submit(_download_with_retries, n, expected[n], root): n for n in pending}
            for i, future in enumerate(cf.as_completed(futures), 1):
                name, ok, message = future.result()
                if not ok:
                    failures[name] = message
                if progress:
                    print(f"  [{i:03d}/{len(pending)}] {name}: {message}", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} files could not be downloaded: {list(failures)[:5]}")
    report = verify_dataset(root, manifest_path, progress=False)
    if progress:
        print(
            f"Checksum verification: {report['valid_files']}/{report['expected_files']} valid "
            f"({report['total_bytes'] / 1e6:.2f} MB)",
            flush=True,
        )
    if not report["valid"]:
        raise RuntimeError(f"Dataset verification failed for {len(report['missing_or_invalid'])} files")
    return report


def load_record(
    data_dir: str | os.PathLike[str],
    record_id: str,
) -> MitbRecord:
    """Load the preferred lead (MLII when present) and its beat annotations.

    MLII is available in 46 of 48 records; for records 102 and 104 (both paced
    records excluded from classification) the first lead (V5) is used.  In
    record 114 MLII is the second channel, so selecting by lead name matters.
    """

    root = Path(data_dir)
    stem = root / str(record_id)
    if not Path(str(stem) + ".hea").is_file():
        raise FileNotFoundError(f"Missing WFDB header: {stem}.hea")
    raw = wfdb.rdrecord(str(stem), physical=True)
    names = [str(n).upper() for n in raw.sig_name]
    channel = names.index("MLII") if "MLII" in names else 0
    signal = np.asarray(raw.p_signal[:, channel], dtype=np.float64)
    if not np.isfinite(signal).all():
        finite = np.isfinite(signal)
        if not finite.any():
            raise ValueError(f"Record {record_id} contains no finite samples")
        signal = np.interp(np.arange(signal.size), np.flatnonzero(finite), signal[finite])
    annotation = wfdb.rdann(str(stem), "atr")
    symbols = np.asarray([str(s) for s in annotation.symbol])
    mask = np.asarray([s in HEARTBEAT_REFERENCE_SYMBOLS for s in symbols], dtype=bool)
    beat_symbols = symbols[mask]
    beat_labels = np.asarray([AAMI_MAP[s] for s in beat_symbols], dtype="<U1")
    return MitbRecord(
        record_id=str(record_id),
        signal=signal,
        fs=float(raw.fs),
        lead_name=str(raw.sig_name[channel]),
        beat_samples=np.asarray(annotation.sample[mask], dtype=np.int64),
        beat_symbols=beat_symbols,
        beat_labels=beat_labels,
    )


def annotation_symbol_counts(data_dir: str | os.PathLike[str], record_ids: Iterable[str] | None = None) -> dict[str, int]:
    """Count every raw WFDB annotation symbol (used for the dataset audit)."""

    root = Path(data_dir)
    from collections import Counter

    if record_ids is None:
        record_ids = sorted(p.stem for p in root.glob("*.hea"))
    counts: Counter[str] = Counter()
    for rid in record_ids:
        ann = wfdb.rdann(str(root / str(rid)), "atr")
        counts.update(str(s) for s in ann.symbol)
    return dict(sorted(counts.items()))
