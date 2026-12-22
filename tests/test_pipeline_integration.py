"""Integration test: websocket frames flow through the ordered pipeline."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from stream_lane import engine as engine_module
from stream_lane.engine import StreamMigrateLane
from stream_lane.models import LaneConfig


class _FakeWebSocket:
    """Async context manager yielding predetermined frames then closing."""

    def __init__(self, frames: list[str], on_exhausted) -> None:
        self._frames = frames
        self._on_exhausted = on_exhausted

    async def __aenter__(self) -> "_FakeWebSocket":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self):
        async def iterator():
            for frame in self._frames:
                await asyncio.sleep(0)
                yield frame
            self._on_exhausted()

        return iterator()


class PipelineIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """The lane run loop consumes ordered frames and records pipeline metrics."""

    async def test_run_processes_frames_in_order_and_drains_on_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            seen: list[dict] = []

            def record(raw: bytes | str) -> None:
                seen.append(json.loads(raw))

            lane.handle_raw = record  # type: ignore[method-assign]
            frames = [json.dumps({"seq": index}) for index in range(5)]

            def fake_connect(*_args: object, **_kwargs: object) -> _FakeWebSocket:
                return _FakeWebSocket(frames, lane._stop.set)

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=2.0)

            self.assertEqual([event["seq"] for event in seen], [0, 1, 2, 3, 4])
            self.assertIsNone(lane.event_pipeline)
            snapshot = lane.metrics.snapshot()
            self.assertGreaterEqual(snapshot["counters"]["events_processed"], 5)
            self.assertIn("queue_lag_ms", snapshot["timings"])
            self.assertIn("handler_processing_ms", snapshot["timings"])


    async def test_run_rebuilds_pipeline_and_recovers_after_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            seen: list[int] = []

            def record(raw: bytes | str) -> None:
                seen.append(json.loads(raw)["seq"])

            lane.handle_raw = record  # type: ignore[method-assign]
            real_submit = lane._submit_event
            triggered = {"done": False}
            old_pipeline = {"pipeline": None}

            async def simulate_first_overflow(raw: bytes | str) -> bool:
                if not triggered["done"]:
                    triggered["done"] = True
                    pipeline = lane.event_pipeline
                    old_pipeline["pipeline"] = pipeline
                    assert pipeline is not None
                    pipeline.overflowed = True
                    lane._mark_feed_unhealthy("event_queue_overflow")
                    return False
                return await real_submit(raw)

            lane._submit_event = simulate_first_overflow  # type: ignore[method-assign]
            connects = {"count": 0}

            def fake_connect(*_args: object, **_kwargs: object) -> _FakeWebSocket:
                connects["count"] += 1
                if connects["count"] == 1:
                    return _FakeWebSocket([json.dumps({"seq": 0})], lambda: None)
                return _FakeWebSocket(
                    [json.dumps({"seq": 1})], lane._stop.set
                )

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=2.0)

            self.assertEqual(connects["count"], 2)
            self.assertEqual(seen, [1])
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.incidents, 1)
            self.assertEqual(lane.feed_health.recoveries, 1)
            self.assertTrue(old_pipeline["pipeline"].closed)
            self.assertIsNone(lane.event_pipeline)


if __name__ == "__main__":
    unittest.main()
