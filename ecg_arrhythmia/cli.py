"""Command-line interface for data acquisition, verification, and experiments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .data import DEFAULT_MANIFEST, download_mitdb, verify_dataset
from .figures import generate_all_figures
from .pipeline import (
    _write_json,
    build_feature_bank,
    load_config,
    load_feature_bank,
    run_modeling,
    save_feature_bank,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    return (
        Path(args.data_dir or PROJECT_ROOT / "data" / "mitdb"),
        Path(getattr(args, "output_dir", None) or PROJECT_ROOT / "results"),
        Path(getattr(args, "artifacts_dir", None) or PROJECT_ROOT / "artifacts"),
    )


def cmd_download(args: argparse.Namespace) -> int:
    data_dir, _, _ = _paths(args)
    report = download_mitdb(data_dir, args.manifest, workers=args.workers, verify_only=args.verify_only)
    print(json.dumps(report, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    data_dir, _, _ = _paths(args)
    report = verify_dataset(data_dir, args.manifest)
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 2


def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    data_dir, results_dir, artifacts_dir = _paths(args)
    config = load_config(args.config or PROJECT_ROOT / "configs" / "default.json")

    verification = verify_dataset(data_dir, progress=False)
    if not verification["valid"]:
        print(
            "Dataset checksum verification failed. Run `python -m ecg_arrhythmia download` first.\n"
            f"Missing or invalid files ({len(verification['missing_or_invalid'])}): "
            f"{verification['missing_or_invalid'][:8]}",
            file=sys.stderr,
        )
        return 2
    print(f"Dataset verified: {verification['valid_files']}/{verification['expected_files']} files", flush=True)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    bank_path = artifacts_dir / "feature_bank.npz"
    audit_path = artifacts_dir / "feature_audit.json"
    if args.reuse_features and bank_path.is_file() and audit_path.is_file():
        print(f"Reusing cached features: {bank_path}", flush=True)
        bank = load_feature_bank(bank_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        print("Stage 1/3 - signal processing and feature extraction", flush=True)
        bank, audit = build_feature_bank(data_dir, config, progress=True)
        save_feature_bank(bank, bank_path)
        _write_json(audit_path, audit)

    if bank.feature_names != audit.get("feature_names"):
        print("Cached feature bank is incompatible with its audit metadata; rebuilding is required.", file=sys.stderr)
        return 2

    print("Stage 2/3 - grouped cross-validation and locked DS2 evaluation", flush=True)
    summary = run_modeling(bank, config, audit, results_dir, progress=True)

    if not args.no_figures:
        print("Stage 3/3 - figures", flush=True)
        generate_all_figures(data_dir, bank, config, results_dir, progress=True)
    print(f"Finished in {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"Summary: {results_dir / 'summary.json'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ecg_arrhythmia",
        description="Reproducible inter-patient ECG ventricular ectopic beat detection on MIT-BIH.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download and SHA-256 verify the MIT-BIH core files")
    dl.add_argument("--data-dir", default=None, help="Destination directory (default: data/mitdb in the repository)")
    dl.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="SHA-256 manifest")
    dl.add_argument("--workers", type=int, default=6)
    dl.add_argument("--verify-only", action="store_true")
    dl.set_defaults(func=cmd_download)

    verify = sub.add_parser("verify", help="Verify existing files against the SHA-256 manifest")
    verify.add_argument("--data-dir", default=None)
    verify.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    verify.set_defaults(func=cmd_verify)

    run = sub.add_parser("run", help="Run signal processing, CV, locked test, and figures")
    run.add_argument("--config", default=None, help="JSON config (default: configs/default.json)")
    run.add_argument("--data-dir", default=None)
    run.add_argument("--output-dir", default=None, help="Results directory (default: results)")
    run.add_argument("--artifacts-dir", default=None, help="Feature cache directory (default: artifacts)")
    run.add_argument("--reuse-features", action="store_true", help="Reuse artifacts/feature_bank.npz when present")
    run.add_argument("--no-figures", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
