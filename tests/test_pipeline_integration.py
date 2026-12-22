"""Integration test: websocket frames flow through the ordered pipeline."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from paper_bot.models import FillQuote, WSOL_MINT
from stream_lane import engine as engine_module
from stream_lane.engine import StreamMigrateLane
from stream_lane.models import LaneConfig


class _FakeWebSocket:
    """Async context manager yielding predetermined frames then closing."""

    def __init__(self, frames: list[str], on_exhausted, before_close=None) -> None:
        self._frames = frames
        self._on_exhausted = on_exhausted
        self._before_close = before_close

    async def __aenter__(self) -> "_FakeWebSocket":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self):
        async def iterator():
            for frame in self._frames:
                await asyncio.sleep(0)
                yield frame
            if self._before_close is not None:
                result = self._before_close()
                if asyncio.iscoroutine(result):
                    await result
            if self._on_exhausted is not None:
                self._on_exhausted()

        return iterator()


class _IdleWebSocket:
    """Yields frames then stays open without sending any more frames."""

    def __init__(self, frames: list[str], idle: asyncio.Event) -> None:
        self._frames = frames
        self._idle = idle
        self.closed = False

    async def __aenter__(self) -> "_IdleWebSocket":
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True
        return None

    def __aiter__(self):
        async def iterator():
            for frame in self._frames:
                await asyncio.sleep(0)
                yield frame
            # Remain open and idle: no further frames arrive.
            await self._idle.wait()

        return iterator()


def _migrate(mint: str = "MINT", ts: int | None = None) -> str:
    if ts is None:
        ts = int(time.time() * 1000)
    return json.dumps(
        {
            "action": "migrate",
            "mint": mint,
            "timestamp": ts,
            "quoteInPool": 40.0,
            "quoteMint": WSOL_MINT,
            "pool": "pump-amm",
            "poolId": f"POOL-{mint}",
            "poolFeeRate": 0.003,
            "marketCapSol": 200.0,
        }
    )


def _buy(mint: str = "MINT", ts: int | None = None) -> str:
    if ts is None:
        ts = int(time.time() * 1000)
    return json.dumps(
        {
            "action": "buy",
            "mint": mint,
            "timestamp": ts,
            "priceSol": 0.01,
            "tokenAmount": 100.0,
            "quoteAmount": 1.0,
            "quoteMint": WSOL_MINT,
            "poolId": f"POOL-{mint}",
        }
    )


class _BlockingQuotes:
    """Quote provider that blocks until the test releases it."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.done = asyncio.Event()
        self.calls = 0

    async def entry_quote(
        self, mint: str, notional_sol: float, reference: object, **kwargs: object
    ) -> FillQuote:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        self.done.set()
        return FillQuote(
            price_sol=0.01,
            source="test",
            in_amount=200_000_000,
            out_amount=20_000_000,
            price_impact_pct=-0.1,
            router="metis",
            request_id="req",
            latency_ms=1,
            quoted_at_ms=1_000_050,
            slippage_bps=50,
            raw={"routePlan": [], "transaction": None},
        )

    async def close(self) -> None:
        return None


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
            lane._feed_reconnect_initial_backoff_s = 0.01
            lane._feed_reconnect_max_backoff_s = 0.02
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


    async def test_normal_closure_clears_pending_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._feed_reconnect_initial_backoff_s = 0.01
            lane._feed_reconnect_max_backoff_s = 0.02

            async def wait_for_pending() -> None:
                for _ in range(200):
                    if "MINT-A" in lane.pending:
                        return
                    await asyncio.sleep(0)
                raise AssertionError("migration was not processed before closure")

            connects = {"count": 0}

            def fake_connect(*_args: object, **_kwargs: object) -> _FakeWebSocket:
                connects["count"] += 1
                if connects["count"] == 1:
                    # Remote closes normally (iterator ends, no exception).
                    return _FakeWebSocket(
                        [_migrate("MINT-A")], None, before_close=wait_for_pending
                    )
                return _FakeWebSocket(
                    [_migrate("MINT-C")], lane._stop.set
                )

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=3.0)

            self.assertEqual(connects["count"], 2)
            self.assertEqual(lane.feed_health.incidents, 1)
            self.assertEqual(lane.feed_health.recoveries, 1)
            self.assertTrue(lane.feed_health.healthy)
            self.assertNotIn("MINT-A", lane.pending)
            self.assertIn("MINT-C", lane.pending)
            snapshot = lane.metrics.snapshot()
            self.assertEqual(snapshot["counters"]["feed_disconnects"], 1)
            self.assertGreater(snapshot["gauges"]["feed_reconnect_backoff_s"], 0.0)

    async def test_reconnect_failures_stay_unhealthy_until_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._feed_reconnect_initial_backoff_s = 0.001
            lane._feed_reconnect_max_backoff_s = 0.004
            attempts = {"n": 0}
            states_at_connect: list[str] = []

            def fake_connect(*_args: object, **_kwargs: object) -> _FakeWebSocket:
                attempts["n"] += 1
                states_at_connect.append(lane.feed_health.state)
                if attempts["n"] < 3:
                    raise ConnectionError("pumpapi down")
                return _FakeWebSocket([_migrate("MINT-R")], lane._stop.set)

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=3.0)

            self.assertEqual(attempts["n"], 3)
            self.assertNotEqual(states_at_connect[1], "healthy")
            self.assertNotEqual(states_at_connect[2], "healthy")
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)
            self.assertGreaterEqual(lane.feed_health.incidents, 2)
            self.assertIn("MINT-R", lane.pending)
            self.assertEqual(
                lane.metrics.snapshot()["counters"]["feed_disconnects"], 2
            )

    async def test_disconnect_while_quote_pending_blocks_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(
                    run_dir=Path(tmp),
                    record_filters=False,
                    notify=False,
                    quote_checks=False,
                    entry_quote_required=True,
                    quote_timeout_s=1.0,
                ),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._feed_reconnect_initial_backoff_s = 0.05
            lane._feed_reconnect_max_backoff_s = 0.05
            quotes = _BlockingQuotes()
            lane.quotes = quotes  # type: ignore[assignment]

            async def wait_for_quote() -> None:
                await asyncio.wait_for(quotes.started.wait(), timeout=1.0)

            async def release_when_unhealthy() -> None:
                for _ in range(500):
                    if not lane.feed_health.healthy:
                        quotes.release.set()
                        return
                    await asyncio.sleep(0)
                quotes.release.set()

            connects = {"count": 0}

            def fake_connect(*_args: object, **_kwargs: object) -> _FakeWebSocket:
                connects["count"] += 1
                if connects["count"] == 1:
                    return _FakeWebSocket(
                        [_migrate(), _buy()], None, before_close=wait_for_quote
                    )

                async def wait_for_quote_done() -> None:
                    await asyncio.wait_for(quotes.done.wait(), timeout=1.0)

                return _FakeWebSocket(
                    [], lane._stop.set, before_close=wait_for_quote_done
                )

            releaser = asyncio.create_task(release_when_unhealthy())
            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=3.0)
            await releaser

            self.assertEqual(connects["count"], 2)
            self.assertEqual(quotes.calls, 1)
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.pending, {})
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)


    async def test_consumer_termination_interrupts_idle_websocket_and_recovers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._feed_reconnect_initial_backoff_s = 0.01
            lane._feed_reconnect_max_backoff_s = 0.02
            first_idle = asyncio.Event()
            first_socket: dict[str, _IdleWebSocket] = {}
            old_pipeline: dict[str, object] = {}
            connects = {"count": 0}

            async def wait_for_first_pending() -> None:
                for _ in range(500):
                    if "MINT-A" in lane.pending:
                        return
                    await asyncio.sleep(0)
                raise AssertionError("first migration was not processed")

            async def wait_for_second_pending() -> None:
                for _ in range(500):
                    if "MINT-B" in lane.pending:
                        return
                    await asyncio.sleep(0)
                raise AssertionError("fresh migration was not processed")

            def fake_connect(*_args: object, **_kwargs: object):
                connects["count"] += 1
                if connects["count"] == 1:
                    socket = _IdleWebSocket([_migrate("MINT-A")], first_idle)
                    first_socket["socket"] = socket
                    return socket
                return _FakeWebSocket(
                    [_migrate("MINT-B")],
                    lane._stop.set,
                    before_close=wait_for_second_pending,
                )

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                run_task = asyncio.create_task(lane.run())
                await wait_for_first_pending()
                pipeline = lane.event_pipeline
                assert pipeline is not None
                old_pipeline["pipeline"] = pipeline
                task = pipeline._task
                assert task is not None
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                # No further frame is sent on the first websocket; the lane must
                # still close it, rebuild the pipeline and reconnect.
                await asyncio.wait_for(run_task, timeout=3.0)

            self.assertEqual(connects["count"], 2)
            self.assertTrue(first_socket["socket"].closed)
            self.assertTrue(old_pipeline["pipeline"].closed)
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)
            self.assertNotIn("MINT-A", lane.pending)
            self.assertIn("MINT-B", lane.pending)
            counters = lane.metrics.snapshot()["counters"]
            self.assertEqual(counters["event_consumer_terminated"], 1)
            self.assertGreaterEqual(counters["feed_disconnects"], 1)

    async def test_critical_handler_failure_interrupts_idle_websocket_and_recovers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._feed_reconnect_initial_backoff_s = 0.01
            lane._feed_reconnect_max_backoff_s = 0.02
            first_idle = asyncio.Event()
            first_socket: dict[str, _IdleWebSocket] = {}
            old_pipeline: dict[str, object] = {}
            connects = {"count": 0}
            states_at_connect: list[str] = []

            async def wait_for_fresh_pending() -> None:
                for _ in range(500):
                    if "MINT-C" in lane.pending:
                        return
                    await asyncio.sleep(0)
                raise AssertionError("fresh migration was not processed")

            def fake_connect(*_args: object, **_kwargs: object):
                connects["count"] += 1
                states_at_connect.append(lane.feed_health.state)
                if connects["count"] == 1:
                    old_pipeline["pipeline"] = lane.event_pipeline
                    socket = _IdleWebSocket(
                        [_migrate("MINT-D"), "{not-json"], first_idle
                    )
                    first_socket["socket"] = socket
                    return socket
                return _FakeWebSocket(
                    [_migrate("MINT-C")],
                    lane._stop.set,
                    before_close=wait_for_fresh_pending,
                )

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=3.0)

            self.assertEqual(connects["count"], 2)
            self.assertEqual(states_at_connect[0], "healthy")
            self.assertNotEqual(states_at_connect[1], "healthy")
            self.assertTrue(first_socket["socket"].closed)
            pipeline = old_pipeline.get("pipeline")
            # The first connection used the original pipeline; it is closed
            # with a recorded critical handler failure.
            self.assertIsNotNone(pipeline)
            self.assertTrue(pipeline.closed)  # type: ignore[attr-defined]
            self.assertIsNotNone(pipeline.critical_error)  # type: ignore[attr-defined]
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)
            self.assertNotIn("MINT-D", lane.pending)
            self.assertIn("MINT-C", lane.pending)
            self.assertEqual(lane.positions, {})
            counters = lane.metrics.snapshot()["counters"]
            self.assertEqual(counters["malformed_frames"], 1)
            self.assertEqual(counters["events_failed_critical"], 1)
            self.assertEqual(counters["pending_cleared_feed_unhealthy"], 1)
            self.assertEqual(counters.get("event_consumer_terminated", 0), 0)
            self.assertGreaterEqual(counters["feed_disconnects"], 1)

    async def test_reconnect_rejects_old_migration_and_first_print(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False, notify=False),
                {},
            )
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._feed_reconnect_initial_backoff_s = 0.01
            lane._feed_reconnect_max_backoff_s = 0.02
            connects = {"count": 0}
            old = int(time.time() * 1000) - 60_000

            def fake_connect(*_args: object, **_kwargs: object) -> _FakeWebSocket:
                connects["count"] += 1
                if connects["count"] == 1:
                    # Normal closure with no frames, then reconnect.
                    return _FakeWebSocket([], None)
                return _FakeWebSocket(
                    [
                        _migrate("OLD", ts=old),
                        _buy("OLD", ts=old + 50),
                    ],
                    lane._stop.set,
                )

            with mock.patch.object(engine_module.websockets, "connect", fake_connect):
                await asyncio.wait_for(lane.run(), timeout=3.0)

            self.assertEqual(connects["count"], 2)
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)
            self.assertEqual(lane.pending, {})
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.skips["stale_migration"], 1)


if __name__ == "__main__":
    unittest.main()
