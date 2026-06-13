"""Fetch the LoCoMo dataset into ``data/locomo/`` (gitignored).

Datasets are never committed. Run manually:  ``python -m eval.scripts.download_locomo``.
Implemented in Phase 1.
"""

from __future__ import annotations

from pathlib import Path

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEST = Path("data/locomo/locomo10.json")


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":  # pragma: no cover
    main()
