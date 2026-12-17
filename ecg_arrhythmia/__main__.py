"""Allow ``python -m ecg_arrhythmia``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
