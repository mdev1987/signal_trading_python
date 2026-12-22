"""Tests for the bounded ordered event pipeline and lightweight metrics."""

from __future__ import annotations

import asyncio
import time
import unittest

from stream_lane.events import EventPipeline, RecoverableEventError
from stream_lane.feed_health import FeedHealth
from stream_lane.metrics import Metrics


class EventPipelineTests(unittest.IsolatedAsyncioTestCase):
    """Ordering, backpressure and failure isolation of the frame pipeline."""

    async def test_preserves_fifo_order_and_records_metrics(self) -> None:
        seen: list[bytes | str] = []
        metrics = Metrics()
        pipeline = EventPipeline(seen.append, metrics=metrics, max_queue=8)
        pipeline.start()
        for index in range(50):
            self.assertTrue(await pipeline.submit(f"event-{index}"))
        await pipeline.aclose()
        self.assertEqual(seen, [f"event-{index}" for index in range(50)])
        snap = metrics.snapshot()
        self.assertEqual(snap["counters"]["events_processed"], 50)
        self.assertEqual(pipeline.processed, 50)
        self.assertEqual(pipeline.dropped, 0)

    async def test_recoverable_handler_failure_does_not_stop_later_events(self) -> None:
        seen: list[bytes | str] = []

        def handler(raw: bytes | str) -> None:
            seen.append(raw)
            if raw == "bad":
                raise RecoverableEventError("malformed frame")

        metrics = Metrics()
        pipeline = EventPipeline(handler, metrics=metrics, max_queue=4)
        pipeline.start()
        await pipeline.submit("first")
        await pipeline.submit("bad")
        await pipeline.submit("last")
        await pipeline.aclose()
        self.assertEqual(seen, ["first", "bad", "last"])
        self.assertEqual(pipeline.processed, 2)
        self.assertEqual(pipeline.failed, 1)
        self.assertEqual(pipeline.recoverable_failed, 1)
        self.assertIsNone(pipeline.critical_error)
        snap = metrics.snapshot()
        self.assertEqual(snap["counters"]["events_processed"], 2)
        self.assertEqual(snap["counters"]["events_failed"], 1)
        self.assertEqual(snap["counters"]["events_failed_recoverable"], 1)
        self.assertNotIn("events_failed_critical", snap["counters"])

    async def test_critical_handler_failure_stops_consumer(self) -> None:
        seen: list[bytes | str] = []
        critical: list[BaseException] = []

        def handler(raw: bytes | str) -> None:
            seen.append(raw)
            if raw == "bad":
                raise RuntimeError("strategy boom")

        metrics = Metrics()
        pipeline = EventPipeline(
            handler,
            metrics=metrics,
            max_queue=4,
            on_critical_error=critical.append,
        )
        pipeline.start()
        await pipeline.submit("first")
        await pipeline.submit("bad")
        for _ in range(20):
            await asyncio.sleep(0)
            if pipeline.critical_error is not None:
                break
        self.assertFalse(await pipeline.submit("last"))
        await pipeline.aclose()
        self.assertEqual(seen, ["first", "bad"])
        self.assertEqual(pipeline.processed, 1)
        self.assertEqual(pipeline.failed, 1)
        self.assertIsInstance(pipeline.critical_error, RuntimeError)
        self.assertEqual(len(critical), 1)
        self.assertFalse(pipeline.accepting)
        self.assertFalse(await pipeline.submit("after"))
        snap = metrics.snapshot()
        self.assertEqual(snap["counters"]["events_processed"], 1)
        self.assertEqual(snap["counters"]["events_failed"], 1)
        self.assertEqual(snap["counters"]["events_failed_critical"], 1)
        self.assertGreaterEqual(snap["counters"].get("events_rejected", 0), 1)

    async def test_saturation_is_explicit_not_silent(self) -> None:
        release = asyncio.Event()
        started = asyncio.Event()

        async def handler(_raw: bytes | str) -> None:
            started.set()
            await release.wait()

        metrics = Metrics()
        pipeline = EventPipeline(
            handler,
            metrics=metrics,
            max_queue=1,
            submit_timeout_s=0.05,
        )
        pipeline.start()
        self.assertTrue(await pipeline.submit("blocker"))
        await started.wait()
        self.assertTrue(await pipeline.submit("queued"))
        self.assertFalse(await pipeline.submit("overflow"))
        self.assertTrue(pipeline.overflowed)
        self.assertFalse(pipeline.accepting)
        self.assertEqual(pipeline.dropped, 1)
        self.assertFalse(await pipeline.submit("after-overflow"))
        snap = metrics.snapshot()
        self.assertEqual(snap["counters"]["events_dropped"], 1)
        self.assertGreaterEqual(snap["counters"].get("events_rejected", 0), 1)
        release.set()
        await pipeline.aclose()
        self.assertEqual(pipeline.processed, 2)


    async def test_close_is_bounded_when_handler_hangs(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def handler(_raw: bytes | str) -> None:
            started.set()
            await release.wait()

        pipeline = EventPipeline(handler, max_queue=1)
        pipeline.start()
        self.assertTrue(await pipeline.submit("stuck"))
        await started.wait()
        await asyncio.wait_for(pipeline.aclose(drain_timeout=0.05), timeout=1.0)
        self.assertTrue(pipeline.closed)
        self.assertIsNone(pipeline._task)
        self.assertFalse(await pipeline.submit("after-close"))
        release.set()

    async def test_async_handler_runs_in_order(self) -> None:
        seen: list[bytes | str] = []

        async def handler(raw: bytes | str) -> None:
            await asyncio.sleep(0)
            seen.append(raw)

        pipeline = EventPipeline(handler, max_queue=8)
        pipeline.start()
        for index in range(10):
            await pipeline.submit(f"async-{index}")
        await pipeline.aclose()
        self.assertEqual(seen, [f"async-{index}" for index in range(10)])


    async def test_unexpected_consumer_cancellation_marks_not_accepting(self) -> None:
        seen: list[bytes | str] = []
        metrics = Metrics()
        pipeline = EventPipeline(seen.append, metrics=metrics, max_queue=4)
        pipeline.start()
        self.assertTrue(pipeline.consumer_alive)
        self.assertTrue(pipeline.accepting)
        task = pipeline._task
        assert task is not None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(pipeline.consumer_alive)
        self.assertFalse(pipeline.accepting)
        self.assertFalse(await pipeline.submit("after-cancel"))
        self.assertGreaterEqual(
            metrics.snapshot()["counters"].get("events_rejected", 0), 1
        )
        await pipeline.abort()

    async def test_unexpected_consumer_stop_notifies_callback_immediately(self) -> None:
        stopped: list[tuple[str, EventPipeline]] = []
        pipeline = EventPipeline(
            lambda _raw: None,
            on_consumer_stopped=lambda reason, p: stopped.append((reason, p)),
        )
        pipeline.start()
        task = pipeline._task
        assert task is not None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for _ in range(20):
            await asyncio.sleep(0)
            if stopped:
                break
        self.assertEqual(stopped, [("event_consumer_dead", pipeline)])
        self.assertTrue(pipeline.closed)
        self.assertIsNone(pipeline._task)
        self.assertFalse(pipeline.consumer_alive)
        self.assertGreaterEqual(
            pipeline.metrics.snapshot()["counters"].get(
                "event_consumer_terminated", 0
            ),
            1,
        )
        await pipeline.abort()

    async def test_intentional_stop_does_not_report_consumer_incident(self) -> None:
        stopped: list[str] = []
        for action in ("abort", "aclose"):
            pipeline = EventPipeline(
                lambda _raw: None,
                on_consumer_stopped=lambda reason, _p: stopped.append(reason),
            )
            pipeline.start()
            if action == "abort":
                await pipeline.abort()
            else:
                await pipeline.aclose()
            await asyncio.sleep(0)
        self.assertEqual(stopped, [])

    async def test_handler_receives_frame_reception_time(self) -> None:
        received: list[tuple[bytes | str, int]] = []

        def handler(raw: bytes | str, *, received_at_ms: int) -> None:
            received.append((raw, received_at_ms))

        pipeline = EventPipeline(handler, max_queue=4)
        pipeline.start()
        before = int(time.time() * 1000)
        self.assertTrue(await pipeline.submit("timed"))
        await pipeline.aclose()
        after = int(time.time() * 1000)
        self.assertEqual(received[0][0], "timed")
        self.assertGreaterEqual(received[0][1], before)
        self.assertLessEqual(received[0][1], after)


class FeedHealthTests(unittest.TestCase):
    """Explicit fail-closed feed state transitions."""

    def test_requires_explicit_two_step_recovery(self) -> None:
        health = FeedHealth()
        self.assertTrue(health.healthy)
        self.assertTrue(health.mark_unhealthy("event_queue_overflow"))
        self.assertFalse(health.healthy)
        self.assertEqual(health.state, FeedHealth.UNHEALTHY)
        self.assertEqual(health.reason, "event_queue_overflow")
        self.assertEqual(health.incidents, 1)
        # Completion cannot skip the recovering state.
        self.assertFalse(health.complete_recovery())
        self.assertFalse(health.healthy)
        self.assertTrue(health.begin_recovery("reconnect"))
        self.assertTrue(health.recovering)
        self.assertFalse(health.healthy)
        self.assertTrue(health.complete_recovery())
        self.assertTrue(health.healthy)
        self.assertIsNone(health.reason)
        self.assertEqual(health.recoveries, 1)

    def test_repeated_unhealthy_reason_updates_without_double_count(self) -> None:
        health = FeedHealth()
        self.assertTrue(health.mark_unhealthy("first"))
        self.assertFalse(health.mark_unhealthy("second"))
        self.assertEqual(health.reason, "second")
        self.assertEqual(health.incidents, 1)


class MetricsTests(unittest.TestCase):
    """Bounded timing summaries and counters."""

    def test_snapshot_percentiles_and_timer(self) -> None:
        metrics = Metrics(max_samples=4)
        for value in (1.0, 2.0, 3.0, 4.0, 5.0):
            metrics.observe("handler_processing_ms", value)
        metrics.increment("events_processed", 3)
        metrics.gauge("event_queue_depth", 2)
        with metrics.timer("persistence_latency_ms"):
            pass
        snap = metrics.snapshot()
        timing = snap["timings"]["handler_processing_ms"]
        self.assertEqual(timing["count"], 4)
        self.assertEqual(timing["max_ms"], 5.0)
        self.assertIn("p95_ms", timing)
        self.assertEqual(snap["counters"]["events_processed"], 3)
        self.assertEqual(snap["gauges"]["event_queue_depth"], 2.0)
        self.assertEqual(snap["timings"]["persistence_latency_ms"]["count"], 1)
