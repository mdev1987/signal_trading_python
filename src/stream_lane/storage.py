"""Durable JSON/JSONL storage primitives for lane state and journals.

Critical records (state snapshots, trades and live intent transitions) use
atomic replace or synchronous durable appends. Small audit rows use the same
atomic-compatible JSONL format without forcing an fsync per row.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

from .helpers import _dumps


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically replace a JSON file and fsync the data and directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    data = _dumps(payload)
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    try:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        # Some filesystems do not support directory fsync; the replace is still
        # atomic and the file itself is durable.
        pass


def append_jsonl(path: Path, row: Any, *, durable: bool = False) -> None:
    """Append one compact JSON row, separating any torn final line first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() > 0:
            handle.seek(handle.tell() - 1)
            if handle.read(1) != "\n":
                handle.write("\n")
            handle.seek(0, os.SEEK_END)
        handle.write(_dumps(row))
        handle.write("\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield valid JSON-object rows from a JSONL file, skipping torn rows."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value
