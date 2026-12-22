"""Fail-closed feed-health tests for queue overflow and handler failures."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from paper_bot.models import FillQuote, WSOL_MINT
from stream_lane.engine import StreamMigrateLane
from stream_lane.events import EventPipeline
from stream_lane.models import LaneConfig


def _migrate(mint: str = "MINT") -> dict:
    return {
        "action": "migrate",
        "mint": mint,
        "timestamp": 1_000_000,
        "quoteInPool": 40.0,
        "quoteMint": WSOL_MINT,
        "pool": "pump-amm",
        "poolId": f"POOL-{mint}",
        "poolFeeRate": 0.003,
        "marketCapSol": 200.0,
    }


def _buy(mint: str = "MINT") -> dict:
    return {
        "action": "buy",
        "mint": mint,
        "timestamp": 1_000_050,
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
            lane.recover_feed("test")
            self.assertTrue(lane.feed_health.healthy)
            self.assertEqual(lane.feed_health.recoveries, 1)

            # Recovery restores normal migration handling.
            lane.handle_raw(json.dumps(_migrate("MINT-C")))
            self.assertIn("MINT-C", lane.pending)
            self.assertEqual(lane.skips["feed_unhealthy"], 1)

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
            lane.recover_feed("test")
            lane.handle_raw(json.dumps(_migrate("MINT-C")))
            self.assertIn("MINT-C", lane.pending)

    async def test_inflight_paper_quote_cannot_open_after_incident(self) -> None:
        class _BlockingQuotes:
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

            lane._mark_feed_unhealthy("event_queue_overflow")
            self.assertEqual(lane.pending, {})
            quotes.release.set()
            for _ in range(50):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            self.assertEqual(lane.positions, {})
            await lane.shutdown()


if __name__ == "__main__":
    unittest.main()
