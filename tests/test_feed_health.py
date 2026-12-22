"""Fail-closed feed-health tests for queue overflow and handler failures."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

from paper_bot.execution import PreparedOrder
from paper_bot.models import FillQuote, WSOL_MINT
from stream_lane.engine import StreamMigrateLane
from stream_lane.events import EventPipeline
from stream_lane.models import LaneConfig


def _migrate(mint: str = "MINT", ts: int | None = None) -> dict:
    if ts is None:
        ts = 1_000_000
    return {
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


def _buy(mint: str = "MINT", ts: int | None = None) -> dict:
    if ts is None:
        ts = 1_000_050
    return {
        "action": "buy",
        "mint": mint,
        "timestamp": ts,
        "priceSol": 0.01,
        "tokenAmount": 100.0,
        "quoteAmount": 1.0,
        "quoteMint": WSOL_MINT,
        "poolId": f"POOL-{mint}",
    }


def _lane(tmp: str, **overrides: object) -> StreamMigrateLane:
    options: dict[str, object] = {
        "run_dir": Path(tmp),
        "record_filters": False,
        "notify": False,
        "quote_checks": False,
    }
    options.update(overrides)
    return StreamMigrateLane(LaneConfig(**options), {})  # type: ignore[arg-type]


async def _recover(lane: StreamMigrateLane) -> None:
    """Run the verified recovery sequence used by the connection loop."""
    await lane._prepare_feed_recovery()
    assert lane.feed_health.recovering
    assert not lane._complete_feed_recovery("premature")
    assert lane._on_feed_connected()
    assert lane.feed_health.healthy


def _prepared_buy(mint: str = "MINT") -> PreparedOrder:
    return PreparedOrder(
        action="entry",
        side="buy",
        mint=mint,
        in_mint=WSOL_MINT,
        out_mint=mint,
        in_amount=20_000_000,
        out_amount=2_000_000_000,
        token_decimals=6,
        price_sol=0.01,
        price_impact_pct=-0.1,
        router="metis",
        request_id="rid-1",
        slippage_bps=50,
        quoted_at_ms=1_000_050,
        latency_ms=10,
        transaction_b64="unsigned",
        raw={},
    )


class _BlockingQuotes:
    """Quote client whose entry request stays pending until released."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def entry_quote(
        self, mint: str, notional_sol: float, reference: object, **kwargs: object
    ) -> FillQuote:
        self.started.set()
        await self.release.wait()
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


class _BlockingLive:
    """Live executor whose prepare request stays pending until released."""

    def __init__(self, prepared: PreparedOrder) -> None:
        self.prepared = prepared
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.executed: list[str] = []

    async def prepare_buy(
        self, mint: str, notional_sol: float, **_kwargs: object
    ) -> PreparedOrder:
        self.started.set()
        await self.release.wait()
        return self.prepared

    async def sol_balance(self) -> float:
        return 1.0

    async def execute_prepared(self, prepared, **_kwargs: object) -> object:
        self.executed.append(prepared.action)
        raise AssertionError("must not sign or broadcast after feed incident")

    async def close(self) -> None:
        return None


class FeedHealthLaneTests(unittest.IsolatedAsyncioTestCase):
    """Queue overflow and critical handler failures fail closed until recovery."""

    async def test_queue_overflow_blocks_entries_clears_pending_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps(_migrate("MINT-A")))
            self.assertIn("MINT-A", lane.pending)

            started = asyncio.Event()
            release = asyncio.Event()

            async def slow_handler(_raw: bytes | str) -> None:
                started.set()
                await release.wait()

            pipeline = EventPipeline(
                slow_handler,
                metrics=lane.metrics,
                max_queue=1,
                submit_timeout_s=0.05,
                on_critical_error=lane._on_event_handler_critical,
            )
            pipeline.start()
            lane.event_pipeline = pipeline
            self.assertTrue(await pipeline.submit("blocker"))
            await started.wait()
            self.assertTrue(await pipeline.submit("queued"))

            self.assertFalse(await lane._submit_event("overflow-frame"))
            self.assertTrue(pipeline.overflowed)
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertEqual(lane.feed_health.reason, "event_queue_overflow")
            self.assertEqual(lane.pending, {})
            counters = lane.metrics.snapshot()["counters"]
            self.assertEqual(counters["events_dropped"], 1)
            self.assertEqual(counters["feed_incidents"], 1)
            self.assertEqual(counters["pending_cleared_feed_unhealthy"], 1)

            # New entries are rejected while the feed is unhealthy.
            lane.handle_raw(json.dumps(_migrate("MINT-B")))
            self.assertNotIn("MINT-B", lane.pending)
            self.assertEqual(lane.skips["feed_unhealthy"], 1)

            release.set()
            await pipeline.abort()
            lane.event_pipeline = None
            await _recover(lane)
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)

            # Recovery restores normal migration handling.
            lane.handle_raw(json.dumps(_migrate("MINT-C")))
            self.assertIn("MINT-C", lane.pending)
            self.assertEqual(lane.skips["feed_unhealthy"], 1)
            await lane.shutdown()

    async def test_critical_handler_failure_blocks_entries_until_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps(_migrate("MINT-A")))
            self.assertIn("MINT-A", lane.pending)

            def bad_handler(_raw: bytes | str) -> None:
                raise RuntimeError("strategy boom")

            pipeline = EventPipeline(
                bad_handler,
                metrics=lane.metrics,
                max_queue=4,
                on_critical_error=lane._on_event_handler_critical,
            )
            pipeline.start()
            lane.event_pipeline = pipeline
            self.assertTrue(await pipeline.submit("bad"))
            for _ in range(20):
                await asyncio.sleep(0)
                if pipeline.critical_error is not None:
                    break
            await pipeline.aclose()
            self.assertIsInstance(pipeline.critical_error, RuntimeError)
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertEqual(lane.feed_health.reason, "event_handler_error")
            self.assertEqual(lane.pending, {})
            counters = lane.metrics.snapshot()["counters"]
            self.assertEqual(counters["events_failed"], 1)
            self.assertEqual(counters["events_failed_critical"], 1)
            self.assertEqual(counters["event_handler_critical_errors"], 1)

            lane.handle_raw(json.dumps(_migrate("MINT-B")))
            self.assertNotIn("MINT-B", lane.pending)
            self.assertEqual(lane.skips["feed_unhealthy"], 1)

            lane.event_pipeline = None
            await _recover(lane)
            lane.handle_raw(json.dumps(_migrate("MINT-C")))
            self.assertIn("MINT-C", lane.pending)
            await lane.shutdown()

    async def test_disconnect_while_paper_quote_pending_blocks_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(
                tmp,
                entry_quote_required=True,
                quote_timeout_s=1.0,
            )
            quotes = _BlockingQuotes()
            lane.quotes = quotes  # type: ignore[assignment]
            lane.handle_raw(json.dumps(_migrate()))
            lane.handle_raw(json.dumps(_buy()))
            await asyncio.wait_for(quotes.started.wait(), timeout=1.0)
            self.assertIn("MINT", lane.pending)

            await lane._handle_feed_disconnect("websocket_disconnected")
            self.assertEqual(lane.feed_health.reason, "websocket_disconnected")
            self.assertEqual(lane.pending, {})
            quotes.release.set()
            for _ in range(50):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            self.assertEqual(lane.positions, {})
            await lane.shutdown()


    async def test_manual_recovery_is_not_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            self.assertFalse(hasattr(lane, "recover_feed"))
            lane._mark_feed_unhealthy("event_queue_overflow")
            # Cannot complete from unhealthy without begin_recovery.
            self.assertFalse(lane._complete_feed_recovery("premature"))
            self.assertEqual(lane.feed_health.state, "unhealthy")
            await lane._prepare_feed_recovery()
            self.assertTrue(lane.feed_health.recovering)
            # Cannot complete while recovering without a verified connection.
            self.assertFalse(lane._complete_feed_recovery("premature"))
            self.assertEqual(lane.feed_health.state, "recovering")
            self.assertTrue(lane._on_feed_connected())
            self.assertTrue(lane.feed_health.healthy)
            await lane.shutdown()

    async def test_disconnect_preserves_inflight_live_order_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps(_migrate("INFLIGHT")))
            lane.handle_raw(json.dumps(_migrate("PENDING")))
            lane.pending["INFLIGHT"].in_flight = True
            await lane._handle_feed_disconnect("websocket_disconnected")
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertIn("INFLIGHT", lane.pending)
            self.assertNotIn("PENDING", lane.pending)
            counters = lane.metrics.snapshot()["counters"]
            self.assertEqual(counters["pending_cleared_feed_unhealthy"], 1)
            self.assertEqual(counters["feed_disconnects"], 1)

    async def test_disconnect_during_live_prepare_does_not_sign(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(
                tmp,
                mode="live",
                notional_sol=0.02,
                live_max_notional_sol=0.02,
                live_min_sol_reserve=0.05,
                live_max_daily_loss_sol=0.05,
                max_entry_price_impact_pct=10.0,
                horizon_ms=60_000,
                freshness_ms=60_000,
            )
            live = _BlockingLive(_prepared_buy())
            lane.live = live  # type: ignore[assignment]
            lane.handle_raw(json.dumps(_migrate()))
            lane.handle_raw(json.dumps(_buy()))
            await asyncio.wait_for(live.started.wait(), timeout=1.0)
            self.assertIn("MINT", lane.pending)
            await lane._handle_feed_disconnect("websocket_disconnected")
            self.assertEqual(lane.pending, {})
            live.release.set()
            for _ in range(50):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            self.assertEqual(live.executed, [])
            self.assertEqual(lane.positions, {})
            await lane.shutdown()

    async def test_old_queued_events_are_discarded_on_disconnect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            started = asyncio.Event()
            release = asyncio.Event()
            calls = {"n": 0}

            async def handler(raw: bytes | str) -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    started.set()
                    await release.wait()
                else:
                    lane.handle_raw(raw)

            pipeline = EventPipeline(
                handler,
                metrics=lane.metrics,
                max_queue=4,
                on_critical_error=lane._on_event_handler_critical,
            )
            pipeline.start()
            lane.event_pipeline = pipeline
            self.assertTrue(await pipeline.submit("blocker"))
            await started.wait()
            self.assertTrue(
                await pipeline.submit(json.dumps(_migrate("STALE")))
            )
            await lane._handle_feed_disconnect("websocket_disconnected")
            self.assertIsNone(lane.event_pipeline)
            self.assertTrue(pipeline.closed)
            self.assertEqual(lane.pending, {})
            await _recover(lane)
            self.assertEqual(lane.pending, {})
            self.assertEqual(calls["n"], 1)
            lane.handle_raw(json.dumps(_migrate("FRESH")))
            self.assertIn("FRESH", lane.pending)
            release.set()
            await lane.shutdown()

    async def test_malformed_frame_is_critical_and_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps(_migrate("MINT-A")))
            pipeline = lane._create_event_pipeline()
            pipeline.start()
            lane.event_pipeline = pipeline
            self.assertTrue(await pipeline.submit("{not-json"))
            for _ in range(20):
                await asyncio.sleep(0)
                if pipeline.critical_error is not None:
                    break
            await pipeline.aclose()
            self.assertIsNotNone(pipeline.critical_error)
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertEqual(lane.feed_health.reason, "malformed_frame")
            self.assertEqual(lane.pending, {})
            counters = lane.metrics.snapshot()["counters"]
            self.assertEqual(counters["malformed_frames"], 1)
            self.assertEqual(counters["events_failed"], 1)
            self.assertEqual(counters["events_failed_critical"], 1)
            self.assertEqual(counters.get("events_processed", 0), 0)

    def test_unknown_valid_event_type_is_ignored_with_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps({"action": "heartbeat", "timestamp": 1}))
            self.assertEqual(lane.messages_seen, 1)
            self.assertEqual(
                lane.metrics.snapshot()["counters"]["unknown_event_types"], 1
            )


    async def test_dead_consumer_blocks_entries_until_fresh_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps(_migrate("MINT-A")))
            pipeline = lane._create_event_pipeline()
            pipeline.start()
            lane.event_pipeline = pipeline
            await asyncio.sleep(0)
            task = pipeline._task
            assert task is not None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.assertFalse(pipeline.consumer_alive)
            self.assertFalse(pipeline.accepting)

            self.assertFalse(await lane._submit_event("frame"))
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertEqual(lane.feed_health.reason, "event_consumer_dead")
            self.assertEqual(lane.pending, {})

            await _recover(lane)
            self.assertTrue(lane.feed_health.healthy)
            self.assertIsNot(lane.event_pipeline, pipeline)
            assert lane.event_pipeline is not None
            self.assertTrue(lane.event_pipeline.consumer_alive)
            self.assertTrue(lane.event_pipeline.accepting)
            lane.handle_raw(json.dumps(_migrate("MINT-B")))
            self.assertIn("MINT-B", lane.pending)
            await lane.shutdown()

    def test_stale_migration_and_first_print_rejected_by_reception_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            now = int(time.time() * 1000)
            old = now - 60_000
            lane.handle_raw(
                json.dumps(_migrate("OLD", ts=old)), received_at_ms=now
            )
            self.assertEqual(lane.pending, {})
            self.assertEqual(lane.skips["stale_migration"], 1)

            lane.handle_raw(
                json.dumps(_migrate("MINT", ts=now)), received_at_ms=now
            )
            self.assertIn("MINT", lane.pending)
            lane.handle_raw(
                json.dumps(_buy("MINT", ts=now - 60_000)), received_at_ms=now
            )
            self.assertIn("MINT", lane.pending)
            self.assertEqual(lane.skips["stale_first_print"], 1)
            self.assertEqual(lane.positions, {})

            # A fresh event-time sequence still opens normally.
            lane.handle_raw(
                json.dumps(_buy("MINT", ts=now + 50)), received_at_ms=now + 60
            )
            self.assertIn("MINT", lane.positions)

    def test_queue_lag_rejects_entry_events_processed_after_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp, entry_window_ms=1000)
            now = int(time.time() * 1000)

            # Received inside the window, but processed after queue delay.
            lane.handle_raw(
                json.dumps(_migrate("LATE", ts=now)),
                received_at_ms=now,
                processed_at_ms=now + 5000,
            )
            self.assertNotIn("LATE", lane.pending)
            self.assertEqual(lane.skips["stale_migration"], 1)

            lane.handle_raw(
                json.dumps(_migrate("MINT", ts=now)),
                received_at_ms=now,
                processed_at_ms=now,
            )
            self.assertIn("MINT", lane.pending)
            lane.handle_raw(
                json.dumps(_buy("MINT", ts=now + 50)),
                received_at_ms=now + 60,
                processed_at_ms=now + 5000,
            )
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.skips["stale_first_print"], 1)
            lane.expire_pending(now + 5000)
            self.assertEqual(lane.pending, {})

            # Fresh reception and processing time still opens normally.
            lane.handle_raw(
                json.dumps(_migrate("FRESH", ts=now)),
                received_at_ms=now,
                processed_at_ms=now + 10,
            )
            lane.handle_raw(
                json.dumps(_buy("FRESH", ts=now + 50)),
                received_at_ms=now + 60,
                processed_at_ms=now + 70,
            )
            self.assertIn("FRESH", lane.positions)

    async def test_queue_wait_beyond_entry_window_rejects_pipeline_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp, entry_window_ms=100)
            now = int(time.time() * 1000)

            async def slow_handler(raw: bytes | str, *, received_at_ms: int) -> None:
                if raw == "block":
                    await asyncio.sleep(0.15)
                    return
                lane.handle_raw(raw, received_at_ms=received_at_ms)

            pipeline = EventPipeline(
                slow_handler,
                metrics=lane.metrics,
                max_queue=8,
                on_consumer_stopped=lane._on_event_consumer_stopped,
            )
            pipeline.start()
            lane.event_pipeline = pipeline
            self.assertTrue(await pipeline.submit("block"))
            self.assertTrue(
                await pipeline.submit(json.dumps(_migrate("LAGGED", ts=now)))
            )
            await pipeline.aclose()
            self.assertNotIn("LAGGED", lane.pending)
            self.assertEqual(lane.skips["stale_migration"], 1)
            await lane.shutdown()

    def test_direct_handle_raw_without_reception_time_keeps_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp)
            lane.handle_raw(json.dumps(_migrate("DIRECT", ts=1_000_000)))
            self.assertIn("DIRECT", lane.pending)
            lane.handle_raw(json.dumps(_buy("DIRECT", ts=1_000_050)))
            self.assertIn("DIRECT", lane.positions)

    async def test_consumer_cancel_while_paper_quote_pending_blocks_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(tmp, entry_quote_required=True, quote_timeout_s=1.0)
            quotes = _BlockingQuotes()
            lane.quotes = quotes  # type: ignore[assignment]
            pipeline = lane._create_event_pipeline()
            pipeline.start()
            lane.event_pipeline = pipeline
            now = int(time.time() * 1000)
            self.assertTrue(
                await pipeline.submit(json.dumps(_migrate("MINT", ts=now)))
            )
            self.assertTrue(
                await pipeline.submit(json.dumps(_buy("MINT", ts=now + 50)))
            )
            await asyncio.wait_for(quotes.started.wait(), timeout=1.0)
            self.assertIn("MINT", lane.pending)

            task = pipeline._task
            assert task is not None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for _ in range(20):
                await asyncio.sleep(0)
                if lane.feed_health.reason == "event_consumer_dead":
                    break
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertEqual(lane.feed_health.reason, "event_consumer_dead")
            self.assertEqual(lane.pending, {})
            self.assertEqual(
                lane.metrics.snapshot()["counters"][
                    "event_consumer_terminated"
                ],
                1,
            )

            quotes.release.set()
            for _ in range(50):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.skips["entry_quote_cancelled"], 1)
            await lane.shutdown()

    async def test_consumer_cancel_while_live_prepare_pending_does_not_sign(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(
                tmp,
                mode="live",
                notional_sol=0.02,
                live_max_notional_sol=0.02,
                live_min_sol_reserve=0.05,
                live_max_daily_loss_sol=0.05,
                max_entry_price_impact_pct=10.0,
                horizon_ms=60_000,
                freshness_ms=60_000,
            )
            live = _BlockingLive(_prepared_buy())
            lane.live = live  # type: ignore[assignment]
            pipeline = lane._create_event_pipeline()
            pipeline.start()
            lane.event_pipeline = pipeline
            now = int(time.time() * 1000)
            self.assertTrue(
                await pipeline.submit(json.dumps(_migrate("MINT", ts=now)))
            )
            self.assertTrue(
                await pipeline.submit(json.dumps(_buy("MINT", ts=now + 50)))
            )
            await asyncio.wait_for(live.started.wait(), timeout=1.0)
            self.assertIn("MINT", lane.pending)

            task = pipeline._task
            assert task is not None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for _ in range(20):
                await asyncio.sleep(0)
                if lane.feed_health.reason == "event_consumer_dead":
                    break
            self.assertEqual(lane.feed_health.state, "unhealthy")
            self.assertEqual(lane.pending, {})

            live.release.set()
            for _ in range(50):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            self.assertEqual(live.executed, [])
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.skips["entry_quote_cancelled"], 1)
            await lane.shutdown()

    async def test_live_entry_feed_guards_block_sign_and_broadcast(self) -> None:
        class _PreSignLive:
            def __init__(self) -> None:
                self.executed: list[str] = []

            async def execute_prepared(
                self, prepared: PreparedOrder, **_kwargs: object
            ) -> object:
                self.executed.append(prepared.action)
                return None

        class _FlipBeforeBroadcastLive:
            def __init__(self, lane: StreamMigrateLane) -> None:
                self.lane = lane
                self.executed: list[str] = []
                self.broadcasted: list[str] = []

            async def execute_prepared(
                self, prepared: PreparedOrder, *, before_broadcast=None
            ) -> object:
                self.executed.append(prepared.action)
                # Simulate the consumer dying after signing, before broadcast.
                self.lane.feed_health.mark_unhealthy("event_consumer_dead")
                if before_broadcast is not None:
                    await before_broadcast(prepared, "signed", "sig-entry")
                self.broadcasted.append(prepared.action)
                return None

        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(
                tmp,
                mode="live",
                notional_sol=0.02,
                live_max_notional_sol=0.02,
                live_min_sol_reserve=0.05,
                live_max_daily_loss_sol=0.05,
                max_entry_price_impact_pct=10.0,
                horizon_ms=60_000,
                freshness_ms=60_000,
            )
            pre_sign = _PreSignLive()
            lane.live = pre_sign  # type: ignore[assignment]
            lane.feed_health.mark_unhealthy("event_consumer_dead")
            fill = await lane._execute_live_prepared(
                _prepared_buy(), action="entry", mint="MINT"
            )
            self.assertIsNone(fill)
            self.assertEqual(pre_sign.executed, [])
            self.assertEqual(lane.skips["live_entry_feed_unhealthy"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            lane = _lane(
                tmp,
                mode="live",
                notional_sol=0.02,
                live_max_notional_sol=0.02,
                live_min_sol_reserve=0.05,
                live_max_daily_loss_sol=0.05,
                max_entry_price_impact_pct=10.0,
                horizon_ms=60_000,
                freshness_ms=60_000,
            )
            flip = _FlipBeforeBroadcastLive(lane)
            lane.live = flip  # type: ignore[assignment]
            fill = await lane._execute_live_prepared(
                _prepared_buy(), action="entry", mint="MINT"
            )
            self.assertIsNone(fill)
            self.assertEqual(flip.executed, ["entry"])
            self.assertEqual(flip.broadcasted, [])
            self.assertEqual(lane.skips["live_entry_feed_unhealthy"], 1)


if __name__ == "__main__":
    unittest.main()
