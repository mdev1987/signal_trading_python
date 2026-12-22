"""Deterministic end-to-end paper-lane lifecycle validation."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from paper_bot.models import FillQuote, WSOL_MINT
from stream_lane.engine import StreamMigrateLane
from stream_lane.models import LaneConfig


class FakeQuotes:
    """Deterministic offline quote provider for lifecycle regression tests."""

    def __init__(self) -> None:
        self.closed = False
        self.calls: list[tuple[str, str]] = []

    async def entry_quote(self, mint, notional_sol, reference_price_sol, **kwargs):
        self.calls.append(("entry", mint))
        return FillQuote(
            price_sol=0.01,
            source="test",
            in_amount=200_000_000,
            out_amount=20_000_000,
            price_impact_pct=-0.1,
            router="metis",
            request_id="req-entry",
            latency_ms=12,
            quoted_at_ms=1_000_100,
            slippage_bps=50,
            raw={"routePlan": [], "transaction": None},
        )

    async def sell_quote_raw(self, mint, amount_raw, *, action="preflight", **kwargs):
        self.calls.append((action, mint))
        return FillQuote(
            price_sol=0.011,
            source="test",
            in_amount=amount_raw,
            out_amount=220_000_000,
            price_impact_pct=-0.2,
            router="metis",
            request_id="req-exit",
            latency_ms=15,
            quoted_at_ms=1_031_100,
            slippage_bps=50,
            raw={"routePlan": [], "transaction": None},
        )

    async def exit_quote(self, mint, size_tokens, reference_price_sol, **kwargs):
        return await self.sell_quote_raw(
            mint, int(round(size_tokens * 1_000_000)), action="exit"
        )

    async def close(self):
        self.closed = True


def _migrate() -> dict:
    return {
        "action": "migrate",
        "mint": "MINT",
        "timestamp": 1_000_000,
        "quoteInPool": 40.0,
        "quoteMint": WSOL_MINT,
        "pool": "pump-amm",
        "poolId": "POOL-A",
        "poolFeeRate": 0.003,
        "marketCapSol": 200.0,
    }


def _buy(ts: int, price: float, notional: float = 1.0) -> dict:
    return {
        "action": "buy",
        "mint": "MINT",
        "timestamp": ts,
        "priceSol": price,
        "tokenAmount": notional / price,
        "quoteAmount": notional,
        "quoteMint": WSOL_MINT,
        "poolId": "POOL-A",
    }


def _sell(ts: int, price: float) -> dict:
    return {
        "action": "sell",
        "mint": "MINT",
        "timestamp": ts,
        "priceSol": price,
        "tokenAmount": 50.0,
        "quoteAmount": 0.55,
        "quoteMint": WSOL_MINT,
        "poolId": "POOL-A",
    }


class PaperReplayLifecycleTests(unittest.IsolatedAsyncioTestCase):
    """One deterministic paper trade persists the expected audit contract."""

    async def test_migration_entry_mark_exit_and_audit_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            config = LaneConfig(
                run_dir=run_dir,
                record_filters=False,
                notify=False,
                quote_checks=True,
                entry_quote_required=True,
                quote_timeout_s=0.2,
                horizon_ms=30_000,
                entry_deadline_ms=150,
                min_first_print_sol=0.5,
                max_first_print_sol=10.0,
                notional_sol=0.2,
                fee=0.0125,
            )
            lane = StreamMigrateLane(config, {})
            fake = FakeQuotes()
            lane.quotes = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(_migrate()))
            self.assertIn("MINT", lane.pending)
            lane.handle_raw(json.dumps(_buy(1_000_050, 0.01)))
            # Let the entry quote task resolve and open the position.
            for _ in range(20):
                await asyncio.sleep(0)
                if "MINT" in lane.positions and not lane.quote_inflight:
                    break
            self.assertIn("MINT", lane.positions)
            position = lane.positions["MINT"]
            self.assertEqual(position.entry_ts, 1_000_050)
            self.assertAlmostEqual(position.entry_px, 0.01, places=12)
            self.assertEqual(position.entry_out_amount, 20_000_000)
            lane.handle_raw(json.dumps(_sell(1_010_000, 0.011)))
            lane.close_due(1_030_050)
            self.assertNotIn("MINT", lane.positions)
            for _ in range(20):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            self.assertEqual(len(lane.trades), 1)
            trade = lane.trades[0]
            self.assertEqual(trade["exit_reason"], "horizon")
            self.assertAlmostEqual(trade["return_pct"], 0.10, places=12)
            expected_pnl = 0.2 * ((1.10 * (1 - 0.0125) / (1 + 0.0125)) - 1.0)
            self.assertAlmostEqual(trade["pnl_sol"], expected_pnl, places=12)
            self.assertEqual(trade["entry_out_amount"], 20_000_000)
            self.assertTrue((run_dir / "state.json").exists())
            self.assertTrue((run_dir / "trades.jsonl").exists())
            quotes = [
                json.loads(line)
                for line in (run_dir / "quotes.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual([row["kind"] for row in quotes], ["entry", "roundtrip", "exit"])
            self.assertTrue(all(row["ok"] for row in quotes))
            self.assertIn("quote_latency_ms", lane.metrics.snapshot()["timings"])
            await lane.quotes.close()
            await lane.shutdown()
            self.assertTrue((run_dir / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
