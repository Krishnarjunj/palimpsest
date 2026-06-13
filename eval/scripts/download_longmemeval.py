"""Fetch LongMemEval_S into ``data/longmemeval/`` (gitignored).

LongMemEval_S (~115K tokens / ~40 sessions) is the primary benchmark for the differentiator
categories (knowledge-update, temporal, multi-session, abstention). Datasets are never committed.
Run manually:  ``python -m eval.scripts.download_longmemeval``. Implemented in Phase 2.
"""

from __future__ import annotations

from pathlib import Path

DEST = Path("data/longmemeval/longmemeval_s.json")


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":  # pragma: no cover
    main()
