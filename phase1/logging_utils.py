"""Small logging helpers shared by Phase 1 training scripts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping


class CsvLogger:
    """Append epoch dictionaries to a CSV file and write a header when needed."""

    def __init__(self, path: Path, fieldnames: Iterable[str]):
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        self._handle = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames)
        if needs_header:
            self._writer.writeheader()
            self._handle.flush()

    def write(self, row: Mapping[str, Any]) -> None:
        self._writer.writerow({key: row.get(key, "") for key in self.fieldnames})
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "CsvLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
