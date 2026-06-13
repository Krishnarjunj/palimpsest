"""Fetch the LoCoMo dataset into ``data/locomo/`` (gitignored).

Datasets are never committed. Run manually:  ``python -m eval.scripts.download_locomo``.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEST = Path("data/locomo/locomo10.json")


def download(url: str = LOCOMO_URL, dest: Path = DEST) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "palimpsest-eval/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def main() -> None:
    path = download()
    print(f"downloaded {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":  # pragma: no cover
    main()
