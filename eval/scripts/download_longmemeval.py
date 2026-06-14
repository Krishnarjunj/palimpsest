"""Fetch LongMemEval_S into ``data/longmemeval/`` (gitignored).

LongMemEval_S (~115K tokens / ~40 sessions) is the primary benchmark for the differentiator
categories (knowledge-update, temporal, multi-session, abstention). Datasets are never committed.

The canonical source is the LongMemEval project (github.com/xiaowu0162/LongMemEval) and its HuggingFace
mirror; the exact file URL can change and may be gated by the dataset's terms, so the source is
overridable via ``--url`` or the ``LONGMEMEVAL_URL`` environment variable.

Run manually:  ``python -m eval.scripts.download_longmemeval [--url URL]``
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

#: The HuggingFace mirror of LongMemEval_S (~264 MB). Override with --url / LONGMEMEVAL_URL if it moves.
DEFAULT_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
DEST = Path("data/longmemeval/longmemeval_s.json")


def download(url: str = DEFAULT_URL, dest: Path = DEST) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "palimpsest-eval/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - documented dataset URL
        dest.write_bytes(resp.read())
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eval.scripts.download_longmemeval")
    parser.add_argument("--url", default=os.environ.get("LONGMEMEVAL_URL", DEFAULT_URL))
    args = parser.parse_args(argv)
    path = download(args.url)
    print(f"downloaded {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":  # pragma: no cover
    main()
