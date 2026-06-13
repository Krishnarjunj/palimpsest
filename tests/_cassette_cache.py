"""A tiny sha256-keyed JSON cassette for in-process model calls (NLI, extraction).

The Ollama HTTP path is recorded with vcrpy; but in-process transformers calls never touch HTTP, so
they get this content-addressed cache instead. The key is the sha256 of the canonicalized request, so
a replay either finds the exact recorded response or fails loudly — never silently re-runs the model.

Recording is opt-in via the ``PALIMPSEST_RECORD`` environment variable (any non-empty value). With it
unset (the CI default), a miss raises :class:`CassetteMiss`, so weights never load in CI.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


class CassetteMiss(KeyError):
    """Raised on replay when a request has no recorded response and recording is disabled."""


def _digest(request: Any) -> str:
    canonical = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class JsonCassette:
    """A flat ``{sha256(request): response}`` JSON file on disk."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._data: dict[str, Any] = {}
        if self._path.exists():
            self._data = json.loads(self._path.read_text("utf-8"))

    @property
    def recording(self) -> bool:
        return bool(os.environ.get("PALIMPSEST_RECORD"))

    def get_or_call(self, request: Any, fn: Callable[[], Any]) -> Any:
        """Return the recorded response for ``request``; if absent, either record (when enabled) or
        raise :class:`CassetteMiss`."""
        key = _digest(request)
        if key in self._data:
            return self._data[key]
        if not self.recording:
            raise CassetteMiss(f"no recorded response for request digest {key[:12]}… in {self._path}")
        value = fn()
        self._data[key] = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, indent=2, sort_keys=True), "utf-8")
        return value


__all__ = ["JsonCassette", "CassetteMiss"]
