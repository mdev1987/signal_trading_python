"""Durability and parsing tests for the lane storage primitives."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from stream_lane.storage import append_jsonl, atomic_write_json, read_jsonl


class StorageTests(unittest.TestCase):
    """Atomic JSON replacement and durable JSONL append behavior."""

    def test_atomic_write_replaces_without_tmp_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            atomic_write_json(path, {"version": 1, "positions": []})
            self.assertEqual(json.loads(path.read_text()), {"version": 1, "positions": []})
            atomic_write_json(path, {"version": 1, "positions": [{"mint": "M"}]})
            self.assertEqual(json.loads(path.read_text())["positions"][0]["mint"], "M")
            self.assertFalse((Path(tmp) / "state.json.tmp").exists())

    def test_jsonl_append_order_and_torn_row_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "intents.jsonl"
            append_jsonl(path, {"event": "prepared", "id": 1}, durable=True)
            append_jsonl(path, {"event": "broadcast", "id": 1}, durable=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write('{"event": "torn"')
            rows = list(read_jsonl(path))
            self.assertEqual([row["event"] for row in rows], ["prepared", "broadcast"])
            append_jsonl(path, {"event": "confirmed", "id": 1})
            rows = list(read_jsonl(path))
            self.assertEqual(
                [row["event"] for row in rows],
                ["prepared", "broadcast", "confirmed"],
            )

    def test_atomic_write_cleans_temp_file_when_replace_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            atomic_write_json(path, {"version": 1})
            with mock.patch(
                "stream_lane.storage.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaises(OSError):
                    atomic_write_json(path, {"version": 2})
            # Previous state stays intact and no partial temp file remains.
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")), {"version": 1}
            )
            self.assertFalse((Path(tmp) / "state.json.tmp").exists())

    def test_jsonl_skips_torn_multibyte_and_non_object_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.jsonl"
            path.write_bytes(
                b'{"ok":1}\n\xe2\x82\n[1,2]\n{"ok":2}\n\xff\xfe'
            )
            rows = list(read_jsonl(path))
            self.assertEqual(rows, [{"ok": 1}, {"ok": 2}])
            # Appending after a torn multibyte tail separates the rows safely.
            append_jsonl(path, {"ok": 3}, durable=True)
            rows = list(read_jsonl(path))
            self.assertEqual([row["ok"] for row in rows], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
