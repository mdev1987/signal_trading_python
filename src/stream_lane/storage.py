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


def _fsync_directory(directory: Path) -> None:
    """Best-effort fsync of a directory after a create/replace operation."""
    try:
        handle = os.open(directory, os.O_RDONLY)
    except OSError:
        # Some filesystems do not support directory fsync; the file itself is
        # still durable/atomic.
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically replace a JSON file and fsync the data and directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    data = _dumps(payload)
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        # Never leave a partial temp file behind after a failed write/replace.
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_directory(path.parent)


def append_jsonl(path: Path, row: Any, *, durable: bool = False) -> None:
    """Append one compact JSON row, separating any torn final line first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    data = _dumps(row).encode("utf-8") + b"\n"
    with path.open("ab+") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        prefix = b""
        if size:
            handle.seek(size - 1)
            if handle.read(1) != b"\n":
                prefix = b"\n"
            handle.seek(0, os.SEEK_END)
        # One write reduces the chance of a partial row on crash.
        handle.write(prefix + data)
        handle.flush()
        if durable:
            os.fsync(handle.fileno())
    if durable and not existed:
        # A newly created durable journal needs its directory entry synced too.
        _fsync_directory(path.parent)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield valid JSON-object rows from a JSONL file, skipping torn rows."""
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        return
    with handle:
        for raw in handle:
            try:
                text = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                # A crash can tear the final line mid UTF-8 sequence.
                continue
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value
