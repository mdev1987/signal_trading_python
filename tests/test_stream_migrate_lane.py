"""Tests for the paper stream migrate lane.

These pin the contract, not a result: the entry waits for a BUY print, the
liquidity gate rejects thin migrations, the exit is a 60 s mark with a -100 %
write-off when stale, and the PnL uses the same formula as the exit study.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import contextmanager
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stream_migrate_lane import (  # noqa: E402
    CANARY_V8,
    CANARY_V8_PRINTCAP10,
    CANARY_V8_PRINTCAP10_SMALL,
    CANARY_V8_PRINTCAP10_SMALL_V4,
    CANARY_V8_PRINTCAP10_SMALL_V5,
    DEFAULT_URL,
    LIVE_STRATEGY_KEYS,
    STRATEGY_KEYS,
    WSOL_MINT,
    FilterRecorder,
    LaneConfig,
    PendingEntry,
    Position,
    StreamMigrateLane,
    apply_preset,
    build_parser,
    canonical_notional_sol,
    format_close_message,
    format_open_message,
    is_liquidity_candidate,
    lane_config_from_args,
    load_env,
    main,
    parse_allowed_pools,
    pick_exit_price,
    quote_return,
    trade_return,
)
from paper_bot.execution import (  # noqa: E402
    ATA_RENT_SOL,
    DEFAULT_BASE_URL,
    NETWORK_FEE_SOL,
    CloseResult,
    LiveExecutionError,
    LiveFill,
    PreparedOrder,
)
from paper_bot.models import FillQuote  # noqa: E402
from paper_bot.quotes import QuoteError  # noqa: E402


def migrate(**overrides):
    event = {
        "action": "migrate",
        "mint": "MINT",
        "timestamp": 1_000_000,
        "quoteInPool": 40.0,
        "quoteMint": WSOL_MINT,
        "pool": "pump-amm",
        "priceSol": 1e-6,
        "marketCapSol": 200.0,
    }
    event.update(overrides)
    return event


def buy(ts, px, *, notional=0.05, mint="MINT", pool_id=None):
    event = {
        "action": "buy",
        "mint": mint,
        "timestamp": ts,
        "priceSol": px,
        "quoteAmount": notional,
        "quoteMint": WSOL_MINT,
    }
    if pool_id is not None:
        event["poolId"] = pool_id
    return event


class PrimitiveTests(unittest.TestCase):
    def test_trade_return_matches_the_study_formula(self) -> None:
        ret, pnl = trade_return(1.0, 1.5, fee=0.0125, notional_sol=0.1)
        self.assertAlmostEqual(ret, 0.5)
        self.assertAlmostEqual(pnl, 0.1 * (1.5 * 0.9875 / 1.0125 - 1.0))

    def test_write_off_loses_the_whole_notional(self) -> None:
        ret, pnl = trade_return(1.0, None, fee=0.0125, notional_sol=0.1)
        self.assertEqual(ret, -1.0)
        self.assertAlmostEqual(pnl, -0.1)

    def test_return_is_capped_at_999_pct(self) -> None:
        ret, _ = trade_return(1.0, 1_000_000.0, fee=0.0, notional_sol=0.1)
        self.assertAlmostEqual(ret, 9.99)

    def test_canonical_notional_handles_sol_usdc_and_fallback(self) -> None:
        self.assertAlmostEqual(
            canonical_notional_sol(
                {"quoteAmount": 0.5, "quoteMint": WSOL_MINT}
            ),
            0.5,
        )
        self.assertAlmostEqual(
            canonical_notional_sol(
                {
                    "quoteAmount": 100.0,
                    "quoteMint": "USDC",
                    "quotePriceSol": 0.01,
                }
            ),
            1.0,
        )
        self.assertAlmostEqual(
            canonical_notional_sol(
                {"tokenAmount": 1_000.0, "priceSol": 0.001}
            ),
            1.0,
        )

    def test_liquidity_gate_requires_threshold_and_pool(self) -> None:
        self.assertTrue(
            is_liquidity_candidate(40.0, "pump-amm", min_liquidity_sol=30.0)
        )
        self.assertFalse(
            is_liquidity_candidate(20.0, "pump-amm", min_liquidity_sol=30.0)
        )
        self.assertFalse(
            is_liquidity_candidate(40.0, "raydium", min_liquidity_sol=30.0)
        )
        self.assertFalse(
            is_liquidity_candidate(None, "pump-amm", min_liquidity_sol=30.0)
        )
        self.assertFalse(
            is_liquidity_candidate(
                40.0,
                "pump-amm",
                min_liquidity_sol=30.0,
                quote_mint="USDC",
            )
        )
        self.assertTrue(
            is_liquidity_candidate(
                40.0,
                "pump-amm",
                min_liquidity_sol=30.0,
                quote_mint=WSOL_MINT,
            )
        )

    def test_pick_exit_price_honours_freshness(self) -> None:
        prints = [(0, 1.0), (5_000, 2.0)]
        self.assertEqual(
            pick_exit_price(prints, 10_000, freshness_ms=6_000), 2.0
        )
        self.assertIsNone(
            pick_exit_price(prints, 10_000, freshness_ms=4_000)
        )


class EnvFileTests(unittest.TestCase):
    def test_quotes_and_export_are_syntax_not_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                'TEST_LANE_TOKEN="123:abc"\n'
                "export TEST_LANE_CHAT='42'\n"
                "TEST_LANE_PLAIN=value\n"
                'TEST_LANE_UNBALANCED="abc\n',
                encoding="utf-8",
            )
            env = load_env(path)
        self.assertEqual(env["TEST_LANE_TOKEN"], "123:abc")
        self.assertEqual(env["TEST_LANE_CHAT"], "42")
        self.assertEqual(env["TEST_LANE_PLAIN"], "value")
        # A malformed line is dropped by python-dotenv, not kept raw.
        self.assertNotIn("TEST_LANE_UNBALANCED", env)


class ConsoleLogTests(unittest.TestCase):
    def test_status_block_reports_feed_and_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            lane.messages_seen = 120
            lane.migrations_seen = 7
            lane._last_msg_mono = time.monotonic()
            lane._last_migrate_mono = time.monotonic()
            lane.skips["first_print_too_small"] = 2
            with self.assertLogs("stream_migrate", level="INFO") as captured:
                lane.log_status()
        text = "\n".join(captured.output)
        self.assertIn("status    up", text)
        self.assertIn("migrations 7", text)
        self.assertIn("skips  first_print_too_small 2", text)

    def test_status_interval_defaults_to_five_minutes(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.status_every_s, 300.0)


class LaneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
        )
        self.lane = StreamMigrateLane(self.config, {})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def feed(self, event) -> None:
        self.lane.handle_raw(json.dumps(event))

    def test_migrate_then_buy_opens_and_60s_mark_closes(self) -> None:
        self.feed(migrate())
        self.assertIn("MINT", self.lane.pending)
        self.feed(buy(1_000_100, 1e-6))
        self.assertIn("MINT", self.lane.positions)

        # Price doubles before the deadline.
        self.feed(buy(1_030_000, 2e-6))
        self.lane.close_due(1_060_100)

        self.assertEqual(len(self.lane.trades), 1)
        trade = self.lane.trades[0]
        self.assertEqual(trade["exit_px"], 2e-6)
        self.assertAlmostEqual(trade["return_pct"], 1.0)
        self.assertAlmostEqual(
            trade["pnl_sol"], 0.1 * (2.0 * 0.9875 / 1.0125 - 1.0)
        )

    def test_pool_locked_shadow_ignores_foreign_and_unknown_prints(self) -> None:
        """Primary PnL is unchanged; the locked shadow marks the selected pool."""
        self.feed(migrate(poolId="POOL-A", tokensInPool=1_000_000.0))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        self.feed(buy(1_030_000, 2e-6, pool_id="POOL-A"))
        self.feed(buy(1_040_000, 9e-6, pool_id="POOL-B"))
        self.feed(
            {
                "action": "sell",
                "mint": "MINT",
                "timestamp": 1_045_000,
                "priceSol": 8e-6,
                "quoteAmount": 0.05,
                "quoteMint": WSOL_MINT,
            }
        )
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertEqual(trade["migration_pool_id"], "POOL-A")
        self.assertTrue(trade["entry_pool_locked"])
        self.assertEqual(trade["foreign_prints"], 1)
        self.assertEqual(trade["unknown_pool_prints"], 1)
        # Primary mark is still the unfiltered last print (9e-6? no, 8e-6).
        self.assertEqual(trade["exit_px"], 8e-6)
        # Locked shadow uses only POOL-A's 2e-6 print.
        self.assertEqual(trade["shadow_locked_exit_px"], 2e-6)
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertAlmostEqual(
            trade["shadow_locked_return_pct"], 1.0
        )
        self.assertAlmostEqual(
            trade["shadow_locked_pnl_sol"],
            0.1 * (2.0 * 0.9875 / 1.0125 - 1.0),
        )
        self.assertEqual(trade["shadow_locked_marks_n"], 2)
        self.assertEqual(trade["shadow_locked_min_px"], 1e-6)
        self.assertEqual(trade["shadow_locked_max_px"], 2e-6)

    def test_locked_marks_survive_state_restore(self) -> None:
        """A resumed open position keeps its selected-pool shadow mark."""
        self.feed(migrate(poolId="POOL-A", tokensInPool=1_000_000.0))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        self.feed(buy(1_030_000, 2e-6, pool_id="POOL-A"))
        self.feed(buy(1_040_000, 9e-6, pool_id="POOL-B"))
        position = self.lane.positions["MINT"]
        self.assertEqual(position.locked_last_ts, 1_030_000)
        self.assertEqual(position.locked_last_px, 2e-6)
        self.lane.persist_state()

        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_040_100)
        self.assertIn("MINT", restored.positions)
        restored_pos = restored.positions["MINT"]
        self.assertEqual(restored_pos.locked_last_ts, 1_030_000)
        self.assertEqual(restored_pos.locked_last_px, 2e-6)
        self.assertEqual(restored_pos.foreign_prints, 1)
        self.assertEqual(
            list(restored.locked_prints["MINT"]), [(1_030_000, 2e-6)]
        )
        restored.handle_raw(
            json.dumps(
                {
                    "action": "sell",
                    "mint": "MINT",
                    "timestamp": 1_045_000,
                    "priceSol": 8e-6,
                    "quoteAmount": 0.05,
                    "quoteMint": WSOL_MINT,
                }
            )
        )
        restored.close_due(1_060_100)
        trade = restored.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertEqual(trade["shadow_locked_exit_px"], 2e-6)
        self.assertEqual(trade["shadow_locked_min_px"], 1e-6)
        self.assertEqual(trade["shadow_locked_max_px"], 2e-6)
        self.assertEqual(trade["shadow_locked_marks_n"], 2)
        self.assertAlmostEqual(
            trade["shadow_locked_pnl_sol"],
            0.1 * (2.0 * 0.9875 / 1.0125 - 1.0),
        )

    def test_pre_entry_event_cannot_alter_locked_marks(self) -> None:
        self.feed(migrate(poolId="POOL-A", tokensInPool=1_000_000.0))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        # Delayed event timestamped before the accepted entry print.
        self.feed(buy(1_000_050, 5e-7, pool_id="POOL-A"))
        position = self.lane.positions["MINT"]
        self.assertEqual(position.locked_marks_n, 1)
        self.assertEqual(position.locked_last_ts, 1_000_100)
        self.assertEqual(position.locked_last_px, 1e-6)
        self.assertEqual(position.locked_mark_min_ts, 1_000_100)
        self.assertEqual(position.locked_mark_min_px, 1e-6)
        self.assertEqual(position.locked_mark_max_px, 1e-6)
        self.assertEqual(
            list(self.lane.locked_prints["MINT"]), [(1_000_100, 1e-6)]
        )
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertEqual(trade["shadow_locked_exit_px"], 1e-6)
        self.assertEqual(trade["shadow_locked_marks_n"], 1)
        self.assertEqual(trade["shadow_locked_min_px"], 1e-6)

    def test_post_horizon_event_cannot_alter_locked_marks(self) -> None:
        self.feed(migrate(poolId="POOL-A", tokensInPool=1_000_000.0))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        # Arrives before the close tick but its event time is past the 60 s
        # holding horizon.
        self.feed(buy(1_060_101, 5e-6, pool_id="POOL-A"))
        position = self.lane.positions["MINT"]
        self.assertEqual(position.locked_marks_n, 1)
        self.assertEqual(position.locked_last_ts, 1_000_100)
        self.assertEqual(position.locked_last_px, 1e-6)
        self.assertEqual(position.locked_mark_max_px, 1e-6)
        self.assertEqual(position.locked_mark_max_ts, 1_000_100)
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertEqual(trade["shadow_locked_exit_px"], 1e-6)
        self.assertEqual(trade["shadow_locked_max_px"], 1e-6)
        self.assertEqual(trade["shadow_locked_marks_n"], 1)

    def test_older_in_window_event_keeps_min_max_but_not_persisted_latest(self) -> None:
        self.feed(migrate(poolId="POOL-A", tokensInPool=1_000_000.0))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        self.feed(buy(1_030_000, 2e-6, pool_id="POOL-A"))
        # In-window but timestamped between entry and the 1_030_000 mark.
        self.feed(buy(1_020_000, 5e-7, pool_id="POOL-A"))
        position = self.lane.positions["MINT"]
        self.assertEqual(position.locked_marks_n, 3)
        self.assertEqual(position.locked_mark_min_px, 5e-7)
        self.assertEqual(position.locked_mark_min_ts, 1_020_000)
        self.assertEqual(position.locked_mark_max_px, 2e-6)
        self.assertEqual(position.locked_mark_max_ts, 1_030_000)
        self.assertEqual(position.locked_last_ts, 1_030_000)
        self.assertEqual(position.locked_last_px, 2e-6)
        self.lane.persist_state()

        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_040_100)
        restored_pos = restored.positions["MINT"]
        self.assertEqual(restored_pos.locked_last_ts, 1_030_000)
        self.assertEqual(restored_pos.locked_last_px, 2e-6)
        self.assertEqual(restored_pos.locked_marks_n, 3)
        self.assertEqual(
            list(restored.locked_prints["MINT"]), [(1_030_000, 2e-6)]
        )
        restored.close_due(1_060_100)
        trade = restored.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertEqual(trade["shadow_locked_exit_px"], 2e-6)
        self.assertEqual(trade["shadow_locked_min_px"], 5e-7)
        self.assertEqual(trade["shadow_locked_max_px"], 2e-6)
        self.assertEqual(trade["shadow_locked_marks_n"], 3)

    def test_restored_locked_mark_that_is_stale_writes_off(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=1_000,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate(poolId="POOL-A")))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6, pool_id="POOL-A")))
        lane.persist_state()
        restored = StreamMigrateLane(config, {})
        restored.load_state(now_ms=1_000_200)
        restored.close_due(1_060_100)
        trade = restored.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "write_off")
        self.assertIsNone(trade["shadow_locked_exit_px"])
        self.assertAlmostEqual(trade["shadow_locked_pnl_sol"], -0.1)

    def test_legacy_state_without_locked_last_recovers_newest_mark(self) -> None:
        self.feed(migrate(poolId="POOL-A"))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        self.feed(buy(1_030_000, 2e-6, pool_id="POOL-A"))
        self.lane.persist_state()
        state_path = Path(self.tmp.name) / "state.json"
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        for row in payload["positions"]:
            row.pop("locked_last_ts", None)
            row.pop("locked_last_px", None)
        state_path.write_text(json.dumps(payload), encoding="utf-8")

        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_040_100)
        self.assertEqual(
            list(restored.locked_prints["MINT"]), [(1_030_000, 2e-6)]
        )
        restored.close_due(1_060_100)
        trade = restored.trades[0]
        self.assertEqual(trade["shadow_locked_exit_px"], 2e-6)
        self.assertEqual(trade["shadow_locked_status"], "ok")

    def test_invalid_persisted_locked_last_mark_is_rejected(self) -> None:
        """Issue A: a pre-entry persisted latest mark cannot be restored."""
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=30_000,
            freshness_ms=60_000,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate(poolId="POOL-A")))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6, pool_id="POOL-A")))
        lane.persist_state()
        state_path = Path(self.tmp.name) / "state.json"
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        row = payload["positions"][0]
        row["locked_last_ts"] = 1_000_050
        row["locked_last_px"] = 5e-7
        state_path.write_text(json.dumps(payload), encoding="utf-8")

        restored = StreamMigrateLane(config, {})
        restored.load_state(now_ms=1_010_000)
        restored_pos = restored.positions["MINT"]
        self.assertEqual(restored_pos.locked_last_ts, 1_000_100)
        self.assertEqual(restored_pos.locked_last_px, 1e-6)
        self.assertEqual(
            list(restored.locked_prints["MINT"]), [(1_000_100, 1e-6)]
        )
        self.assertFalse(restored_pos.locked_marks_timestamp_valid)
        self.assertEqual(restored_pos.locked_marks_unvalidated_n, 1)
        restored.close_due(1_030_100)
        trade = restored.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertEqual(trade["shadow_locked_exit_px"], 1e-6)
        self.assertEqual(trade["shadow_locked_return_pct"], 0.0)
        self.assertFalse(trade["shadow_locked_marks_validated"])
        self.assertEqual(trade["shadow_locked_marks_unvalidated_n"], 1)

    def test_invalid_persisted_min_max_marks_are_dropped(self) -> None:
        self.feed(migrate(poolId="POOL-A"))
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        self.feed(buy(1_030_000, 2e-6, pool_id="POOL-A"))
        self.lane.persist_state()
        state_path = Path(self.tmp.name) / "state.json"
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        row = payload["positions"][0]
        row["locked_mark_min_ts"] = 1_000_050
        row["locked_mark_min_px"] = 5e-7
        row["locked_mark_max_ts"] = 1_070_000
        row["locked_mark_max_px"] = 9e-6
        state_path.write_text(json.dumps(payload), encoding="utf-8")

        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_040_100)
        restored_pos = restored.positions["MINT"]
        self.assertIsNone(restored_pos.locked_mark_min_ts)
        self.assertIsNone(restored_pos.locked_mark_min_px)
        self.assertIsNone(restored_pos.locked_mark_max_ts)
        self.assertIsNone(restored_pos.locked_mark_max_px)
        self.assertEqual(restored_pos.locked_last_ts, 1_030_000)
        self.assertEqual(restored_pos.locked_last_px, 2e-6)
        self.assertEqual(
            list(restored.locked_prints["MINT"]), [(1_030_000, 2e-6)]
        )
        self.assertFalse(restored_pos.locked_marks_timestamp_valid)
        self.assertEqual(restored_pos.locked_marks_unvalidated_n, 2)
        restored.close_due(1_060_100)
        trade = restored.trades[0]
        self.assertEqual(trade["shadow_locked_status"], "ok")
        self.assertEqual(trade["shadow_locked_exit_px"], 2e-6)
        self.assertIsNone(trade["shadow_locked_min_px"])
        self.assertIsNone(trade["shadow_locked_max_px"])

    def test_foreign_entry_print_is_not_pool_locked(self) -> None:
        self.feed(migrate(poolId="POOL-A"))
        self.feed(buy(1_000_100, 2e-6, pool_id="POOL-B"))
        self.feed(buy(1_030_000, 3e-6, pool_id="POOL-A"))
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertEqual(trade["migration_pool_id"], "POOL-A")
        self.assertFalse(trade["entry_pool_locked"])
        self.assertEqual(trade["shadow_locked_status"], "foreign_entry_print")
        self.assertIsNone(trade["shadow_locked_exit_px"])
        self.assertIsNone(trade["shadow_locked_pnl_sol"])

    def test_unknown_entry_print_fails_closed_in_shadow(self) -> None:
        self.feed(migrate(poolId="POOL-A"))
        self.feed(buy(1_000_100, 2e-6, pool_id=None))
        self.feed(buy(1_030_000, 3e-6, pool_id="POOL-A"))
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertEqual(trade["migration_pool_id"], "POOL-A")
        self.assertIsNone(trade["entry_pool_id"])
        self.assertFalse(trade["entry_pool_locked"])
        self.assertEqual(trade["shadow_locked_status"], "unknown_entry_print")
        self.assertIsNone(trade["shadow_locked_pnl_sol"])
        # Entry is not locked; subsequent matching prints must not be used as a
        # locked entry mark, so no shadow PnL is emitted.
        self.assertIsNone(trade["shadow_locked_exit_px"])

    def test_missing_migration_pool_id_fails_closed_in_shadow(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6, pool_id="POOL-A"))
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertIsNone(trade["migration_pool_id"])
        self.assertIsNone(trade["entry_pool_locked"])
        self.assertEqual(
            trade["shadow_locked_status"], "missing_migration_pool_id"
        )
        self.assertIsNone(trade["shadow_locked_pnl_sol"])

    def test_trade_records_the_entry_impact_provenance(self) -> None:
        """The pre-registration compares fallback vs guarded cohorts."""
        self.feed(migrate())
        pending = self.lane.pending["MINT"]
        self.lane._open(
            pending,
            1_000_100,
            1e-6,
            entry_quote={
                "ok": True,
                "out_amount": 1_000_000,
                "price_impact_pct": -62.0,
                "entry_impact_fallback": True,
            },
        )
        self.feed(buy(1_030_000, 2e-6))
        self.lane.close_due(1_060_100)
        trade = self.lane.trades[0]
        self.assertTrue(trade["entry_impact_fallback"])
        self.assertEqual(trade["entry_impact_pct"], -62.0)

    def test_mark_log_records_the_intrabar_range(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            mark_log=True,
            horizon_ms=60_000,
            freshness_ms=60_000,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
        lane.handle_raw(json.dumps(buy(1_010_000, 1.5e-6)))
        lane.handle_raw(json.dumps(buy(1_020_000, 0.5e-6)))
        lane.handle_raw(json.dumps(buy(1_030_000, 0.8e-6)))
        lane.close_due(1_060_100)

        rows = [
            json.loads(line)
            for line in (Path(self.tmp.name) / "marks.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["mint"], "MINT")
        self.assertAlmostEqual(row["min_ret"], -0.5)
        self.assertAlmostEqual(row["max_ret"], 0.5)
        self.assertEqual(row["marks_n"], 3)
        self.assertEqual(row["min_ts"], 1_020_000)
        self.assertEqual(row["max_ts"], 1_010_000)
        self.assertAlmostEqual(row["exit_px"], 0.8e-6)

    def test_mark_log_is_off_by_default(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6))
        self.feed(buy(1_010_000, 1.5e-6))
        self.lane.close_due(1_060_100)
        self.assertFalse((Path(self.tmp.name) / "marks.jsonl").exists())

    def test_thin_migration_is_rejected(self) -> None:
        self.feed(migrate(quoteInPool=20.0))
        self.assertNotIn("MINT", self.lane.pending)
        self.assertEqual(self.lane.skips["liquidity_or_pool"], 1)

    def test_non_wsol_quote_is_rejected(self) -> None:
        # A huge quoteInPool in a non-SOL quote is not 439k SOL of liquidity.
        self.feed(migrate(quoteMint="USDC", quoteInPool=439_155.0))
        self.assertNotIn("MINT", self.lane.pending)
        self.assertEqual(self.lane.skips["non_wsol_quote"], 1)

    def test_pool_outside_allowed_pools_is_rejected(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            allowed_pools=frozenset({"pump-amm"}),
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate(pool="meteora-damm-v2")))
        self.assertEqual(lane.pending, {})
        self.assertEqual(lane.skips["liquidity_or_pool"], 1)
        lane.handle_raw(json.dumps(migrate(mint="PUMP", pool="pump-amm")))
        self.assertIn("PUMP", lane.pending)

    def test_parse_allowed_pools_rejects_unknown_venues(self) -> None:
        self.assertEqual(
            parse_allowed_pools("pump-amm, meteora-damm-v2"),
            frozenset({"pump-amm", "meteora-damm-v2"}),
        )
        self.assertEqual(
            parse_allowed_pools("pump-amm"), frozenset({"pump-amm"})
        )
        with self.assertRaises(Exception):
            parse_allowed_pools("pump")
        with self.assertRaises(Exception):
            parse_allowed_pools("")

    def test_no_buy_in_window_expires(self) -> None:
        self.feed(migrate())
        self.lane.expire_pending(1_005_001)
        self.assertNotIn("MINT", self.lane.pending)
        self.assertEqual(self.lane.skips["entry_window_expired"], 1)

    def test_entry_deadline_150_ms_takes_a_fast_fill(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
            entry_window_ms=5_000,
            entry_deadline_ms=150,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
        self.assertIn("MINT", lane.positions)

    def test_entry_deadline_150_ms_drops_a_late_fill(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
            entry_window_ms=5_000,
            entry_deadline_ms=150,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_200, 1e-6)))
        self.assertNotIn("MINT", lane.positions)
        self.assertNotIn("MINT", lane.pending)
        self.assertEqual(lane.skips["entry_window_expired"], 1)

    def test_small_buy_does_not_enter(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6, notional=0.001))
        self.assertNotIn("MINT", self.lane.positions)

    def test_first_print_gate_rejects_a_dust_first_buy(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
            entry_deadline_ms=150,
            min_first_print_sol=0.5,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6, notional=0.1)))
        self.assertNotIn("MINT", lane.positions)
        self.assertNotIn("MINT", lane.pending)
        self.assertEqual(lane.skips["first_print_too_small"], 1)
        self.assertEqual(lane.first_print_accepted, 0)
        # The abandoned mint must not be revived by a later large print.
        lane.handle_raw(json.dumps(buy(1_000_120, 1e-6, notional=5.0)))
        self.assertNotIn("MINT", lane.positions)

    def test_first_print_gate_accepts_a_large_first_buy(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
            entry_deadline_ms=150,
            min_first_print_sol=0.5,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6, notional=0.5)))
        self.assertIn("MINT", lane.positions)
        self.assertAlmostEqual(
            lane.positions["MINT"].entry_notional_sol or 0.0, 0.5
        )
        self.assertEqual(lane.skips["first_print_too_small"], 0)
        self.assertEqual(lane.first_print_accepted, 1)

    def test_first_print_gate_is_off_by_default(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6, notional=0.05))
        self.assertIn("MINT", self.lane.positions)
        self.assertEqual(self.lane.skips["first_print_too_small"], 0)

    def test_first_print_cap_rejects_a_large_first_buy(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
            entry_deadline_ms=150,
            min_first_print_sol=0.5,
            max_first_print_sol=10.0,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6, notional=10.0)))
        self.assertNotIn("MINT", lane.positions)
        self.assertNotIn("MINT", lane.pending)
        self.assertEqual(lane.skips["first_print_too_large"], 1)
        self.assertEqual(lane.first_print_accepted, 0)
        # The abandoned mint must not be revived by a later small print.
        lane.handle_raw(json.dumps(buy(1_000_120, 1e-6, notional=1.0)))
        self.assertNotIn("MINT", lane.positions)

    def test_first_print_cap_accepts_a_smaller_first_buy(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=60_000,
            freshness_ms=60_000,
            entry_deadline_ms=150,
            min_first_print_sol=0.5,
            max_first_print_sol=10.0,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6, notional=1.0)))
        self.assertIn("MINT", lane.positions)
        self.assertEqual(lane.skips["first_print_too_large"], 0)
        self.assertEqual(lane.first_print_accepted, 1)

    def test_first_print_cap_is_off_by_default(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6, notional=50.0))
        self.assertIn("MINT", self.lane.positions)
        self.assertEqual(self.lane.skips["first_print_too_large"], 0)

    def test_stale_mark_writes_off(self) -> None:
        config = LaneConfig(
            run_dir=Path(self.tmp.name),
            record_filters=False,
            min_liquidity_sol=30.0,
            horizon_ms=10_000,
            freshness_ms=1_000,
        )
        lane = StreamMigrateLane(config, {})
        lane.handle_raw(json.dumps(migrate()))
        lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
        lane.close_due(1_010_100)
        self.assertEqual(len(lane.trades), 1)
        self.assertEqual(lane.trades[0]["return_pct"], -1.0)
        self.assertAlmostEqual(lane.trades[0]["pnl_sol"], -0.1)
        self.assertEqual(lane.trades[0]["exit_reason"], "write_off")

    def test_state_round_trips_open_positions(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6))
        self.lane.persist_state()

        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_000_200)
        self.assertIn("MINT", restored.positions)
        self.assertEqual(restored.positions["MINT"].entry_ts, 1_000_100)

    def test_quote_counters_restore_from_the_audit_file(self) -> None:
        rows = [
            {"kind": "entry", "ok": True},
            {"kind": "exit", "ok": False},
            {"kind": "entry", "ok": True},
        ]
        (Path(self.tmp.name) / "quotes.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )
        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_000_200)
        self.assertEqual(restored.quote_ok["entry"], 2)
        self.assertEqual(restored.quote_errors["exit"], 1)

    def test_shutdown_does_not_force_close(self) -> None:
        self.feed(migrate())
        self.feed(buy(1_000_100, 1e-6))

        asyncio.run(self.lane.shutdown())

        self.assertEqual(self.lane.trades, [])
        restored = StreamMigrateLane(self.config, {})
        restored.load_state(now_ms=1_000_200)
        self.assertIn("MINT", restored.positions)


class QuoteGateTests(unittest.TestCase):
    """The lane must exercise the same Jupiter endpoints live trading uses."""

    def _lane(self, tmp: str, *, quotes, **overrides) -> StreamMigrateLane:
        config = LaneConfig(
            run_dir=Path(tmp),
            record_filters=False,
            quote_checks=True,
            entry_quote_required=True,
            quote_timeout_s=0.2,
            **overrides,
        )
        lane = StreamMigrateLane(config, {})
        lane.quotes = quotes  # type: ignore[assignment]
        return lane

    def test_entry_is_skipped_when_the_buy_route_is_missing(self) -> None:
        class NoRoute:
            async def entry_quote(self, *args, **kwargs):
                raise QuoteError("quote_no_route", "not indexed")

            async def exit_quote(self, *args, **kwargs):
                raise QuoteError("quote_no_route", "not indexed")

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=NoRoute())
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            await asyncio.sleep(0.05)
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.skips["entry_quote_unavailable"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(rows[0]["kind"], "entry")
            self.assertFalse(rows[0]["ok"])
            self.assertIn("quote_no_route", rows[0]["error"])

    def test_firstquote_skips_on_the_first_missing_route(self) -> None:
        """The pre-registered variant: no second ask for an unindexed mint."""

        class NotIndexed:
            def __init__(self) -> None:
                self.entry_calls = 0

            async def entry_quote(self, *args, **kwargs):
                self.entry_calls += 1
                raise QuoteError("quote_not_ready", "not a valid token mint")

            async def exit_quote(self, *args, **kwargs):
                raise QuoteError("quote_not_ready", "not a valid token mint")

        async def scenario(tmp: str) -> None:
            quotes = NotIndexed()
            lane = self._lane(
                tmp, quotes=quotes, entry_quote_not_ready_retries=0
            )
            pending = PendingEntry(
                mint="MINT",
                trigger_ts=1_000_000,
                expires_ts=int(time.time() * 1000) + 60_000,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=None,
            )
            lane.pending[pending.mint] = pending
            await lane._quoted_open(pending, 1_000_000, 1e-6)
            self.assertEqual(quotes.entry_calls, 1)
            self.assertEqual(lane.skips["entry_quote_not_ready"], 1)
            self.assertNotIn("MINT", lane.pending)
            self.assertEqual(lane.positions, {})

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_retry_count_is_recorded_on_the_trade_row(self) -> None:
        """The firstquote comparison needs the attempt count after the fact."""

        class Flaky:
            def __init__(self) -> None:
                self.entry_calls = 0

            async def entry_quote(self, *args, **kwargs):
                self.entry_calls += 1
                if self.entry_calls == 1:
                    raise QuoteError("quote_not_ready", "not a valid token mint")
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=100_000_000_000,
                )

            async def exit_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=1,
                    out_amount=1,
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=100_000_000,
                )

        async def scenario(tmp: str) -> None:
            quotes = Flaky()
            lane = self._lane(tmp, quotes=quotes)
            pending = PendingEntry(
                mint="MINT",
                trigger_ts=1_000_000,
                expires_ts=int(time.time() * 1000) + 60_000,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=None,
            )
            lane.pending[pending.mint] = pending
            await lane._quoted_open(pending, 1_000_000, 1e-6)
            self.assertEqual(quotes.entry_calls, 2)
            self.assertEqual(lane.positions["MINT"].entry_quote_attempts, 2)
            lane.close_due(1_060_100)
            await asyncio.sleep(0.05)
            self.assertEqual(lane.trades[0]["entry_quote_attempts"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_quote_return_prices_the_round_trip(self) -> None:
        """The shadow PnL is the two quotes, with nothing added back."""
        ret, pnl = quote_return(0.2, 210_000_000)
        self.assertAlmostEqual(ret, 0.05)
        self.assertAlmostEqual(pnl, 0.01)
        # The entry quote is the denominator, so a missing side is not priced.
        self.assertEqual(quote_return(0.0, 210_000_000), (None, None))
        self.assertEqual(quote_return(0.2, None), (None, None))

    def test_exit_quote_records_the_executable_pnl(self) -> None:
        """One exit row carries both the booked mark and the quote outcome."""

        class Sellable:
            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=210_000_000,
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=Sellable())
            position = Position(
                mint="MINT",
                trigger_ts=1_000_000,
                entry_ts=1_000_000,
                entry_px=1e-6,
                notional_sol=0.2,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=None,
                delay_ms=10,
                last_px=1e-6,
                last_ts=1_000_000,
                entry_out_amount=200_000_000_000,
            )
            trade = {
                "exit_reason": "horizon",
                "return_pct": 0.04,
                "pnl_sol": 0.0033,
            }
            row = await lane._quote_exit(position, trade)
            # 0.21 SOL back on 0.20 in, both AMM fees and impacts included.
            self.assertAlmostEqual(row["quote_return"], 0.05)
            self.assertAlmostEqual(row["quote_pnl_sol"], 0.01)
            self.assertEqual(row["notional_sol"], 0.2)
            self.assertEqual(row["mark_return"], 0.04)
            self.assertEqual(row["mark_pnl_sol"], 0.0033)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_opens_at_the_print_after_the_quote_succeeds(self) -> None:
        quoted: list[float] = []

        class Routed:
            async def entry_quote(self, mint, notional_sol, reference_price_sol, **kwargs):
                quoted.append(notional_sol)
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=100_000_000_000,
                )

            async def exit_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=1,
                    out_amount=1,
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=100_000_000,
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=Routed())
            lane.handle_raw(json.dumps(migrate()))
            # The feed print is far larger than the order the lane places.
            lane.handle_raw(json.dumps(buy(1_000_100, 1.2e-6, notional=2_823.0)))
            await asyncio.sleep(0.05)
            self.assertIn("MINT", lane.positions)
            self.assertEqual(lane.positions["MINT"].entry_ts, 1_000_100)
            self.assertAlmostEqual(lane.positions["MINT"].entry_px, 1.2e-6)
            self.assertAlmostEqual(quoted[0], lane.config.notional_sol)
            lane.handle_raw(json.dumps(buy(1_030_000, 2.4e-6)))
            lane.close_due(1_060_100)
            await asyncio.sleep(0.05)
            self.assertEqual(len(lane.trades), 1)
            self.assertEqual(lane.trades[0]["entry_out_amount"], 100_000_000_000)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [row["kind"] for row in rows], ["entry", "roundtrip", "exit"]
            )
            self.assertTrue(all(row["ok"] for row in rows))

    def test_slow_quote_does_not_erase_a_fast_print(self) -> None:
        class SlowRouted:
            async def entry_quote(self, *args, **kwargs):
                await asyncio.sleep(0.3)
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=100_000_000_000,
                )

            async def exit_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=1,
                    out_amount=1,
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=100_000_000,
                )

        async def scenario(tmp: str) -> None:
            config = LaneConfig(
                run_dir=Path(tmp),
                record_filters=False,
                quote_checks=True,
                entry_quote_required=True,
                quote_timeout_s=1.0,
                entry_window_ms=5_000,
                entry_deadline_ms=150,
            )
            lane = StreamMigrateLane(config, {})
            lane.quotes = SlowRouted()  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            # A later print must not cancel the accepted fast print while the
            # Jupiter quote is still in flight.
            lane.handle_raw(json.dumps(buy(1_000_300, 1.1e-6)))
            await asyncio.sleep(0.45)
            self.assertIn("MINT", lane.positions)
            self.assertEqual(lane.positions["MINT"].entry_ts, 1_000_100)
            self.assertAlmostEqual(lane.positions["MINT"].entry_px, 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_pause_blocks_new_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = LaneConfig(run_dir=Path(tmp), record_filters=False)
            lane = StreamMigrateLane(config, {})
            lane.paused = True
            lane.handle_raw(json.dumps(migrate()))
            self.assertNotIn("MINT", lane.pending)
            self.assertEqual(lane.skips["paused"], 1)


class QuoteGuardTests(unittest.TestCase):
    """v3 rejects void or off-market buy routes before they can fill."""

    def _lane(self, tmp: str, quotes, **overrides) -> StreamMigrateLane:
        config = LaneConfig(
            run_dir=Path(tmp),
            record_filters=False,
            quote_checks=True,
            entry_quote_required=True,
            quote_timeout_s=0.2,
            max_entry_price_impact_pct=25.0,
            max_entry_price_gap=3.0,
            **overrides,
        )
        lane = StreamMigrateLane(config, {})
        lane.quotes = quotes  # type: ignore[assignment]
        return lane

    @staticmethod
    def _pending() -> PendingEntry:
        return PendingEntry(
            mint="MINT",
            trigger_ts=1_000_000,
            expires_ts=1_000_000,
            liquidity_sol=40.0,
            pool="pump-amm",
            mcap_sol=None,
        )

    def _reject(self, **quote_overrides) -> str | None:
        row = {"ok": True, "price_sol": 1e-6, "price_impact_pct": -1.0}
        row.update(quote_overrides)
        with tempfile.TemporaryDirectory() as tmp:
            lane = self._lane(tmp, None)
            return lane._entry_quote_rejection(row, 1e-6)

    def test_void_impact_is_rejected(self) -> None:
        self.assertEqual(
            self._reject(price_impact_pct=-100.0), "entry_quote_impact"
        )

    def test_impact_below_the_ceiling_passes(self) -> None:
        self.assertIsNone(self._reject(price_impact_pct=-11.0))

    def test_missing_impact_fails_closed(self) -> None:
        self.assertEqual(
            self._reject(price_impact_pct=None), "entry_quote_impact_missing"
        )

    def test_malformed_impact_fails_closed(self) -> None:
        self.assertEqual(
            self._reject(price_impact_pct="nan-ish"),
            "entry_quote_impact_missing",
        )

    def test_off_market_quote_is_rejected_both_ways(self) -> None:
        self.assertEqual(
            self._reject(price_sol=10e-6), "entry_quote_price_gap"
        )
        self.assertEqual(
            self._reject(price_sol=0.01e-6), "entry_quote_price_gap"
        )

    def _reject_with(self, lane_kwargs: dict, row: dict) -> str | None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = self._lane(tmp, None, **lane_kwargs)
            return lane._entry_quote_rejection(row, 1e-6)

    @staticmethod
    def _bad_impact_row(**overrides) -> dict:
        row = {
            "ok": True,
            "price_sol": 1e-6,
            "price_impact_pct": -100.0,
            "direct": {"ok": True, "price_impact_pct": 0.11},
        }
        row.update(overrides)
        return row

    def test_impact_fallback_is_off_by_default(self) -> None:
        self.assertEqual(
            self._reject_with({}, self._bad_impact_row()),
            "entry_quote_impact",
        )

    def test_impact_fallback_accepts_when_direct_route_is_fine(self) -> None:
        row = self._bad_impact_row()
        self.assertIsNone(
            self._reject_with({"entry_impact_fallback": True}, row)
        )
        self.assertTrue(row.get("entry_impact_fallback"))

    def test_impact_fallback_needs_a_direct_quote(self) -> None:
        row = self._bad_impact_row()
        row.pop("direct")
        self.assertEqual(
            self._reject_with({"entry_impact_fallback": True}, row),
            "entry_quote_impact",
        )

    def test_impact_fallback_does_not_excuse_a_price_gap(self) -> None:
        row = self._bad_impact_row(price_sol=10e-6)
        self.assertEqual(
            self._reject_with({"entry_impact_fallback": True}, row),
            "entry_quote_price_gap",
        )

    def test_impact_fallback_needs_a_usable_direct_impact(self) -> None:
        row = self._bad_impact_row(
            direct={"ok": True, "price_impact_pct": -100.0}
        )
        self.assertEqual(
            self._reject_with({"entry_impact_fallback": True}, row),
            "entry_quote_impact",
        )

    def test_live_aggregator_source_is_the_default(self) -> None:
        self.assertEqual(
            self._reject_with({"mode": "live"}, self._bad_impact_row()),
            "entry_quote_impact",
        )

    def test_price_source_is_ignored_for_paper(self) -> None:
        # A shared .env may carry the live-only value; paper must keep the
        # aggregator check rather than silently change contract.
        self.assertEqual(
            self._reject_with(
                {"entry_impact_source": "price"}, self._bad_impact_row()
            ),
            "entry_quote_impact",
        )

    def test_live_price_source_ignores_the_broken_impact_field(self) -> None:
        row = self._bad_impact_row()
        self.assertIsNone(
            self._reject_with(
                {"mode": "live", "entry_impact_source": "price"}, row
            )
        )
        # No fallback is claimed: live did not route the direct pool.
        self.assertFalse(row.get("entry_impact_fallback"))

    def test_live_price_source_still_rejects_an_off_market_route(self) -> None:
        row = self._bad_impact_row(price_sol=10e-6)
        self.assertEqual(
            self._reject_with(
                {"mode": "live", "entry_impact_source": "price"}, row
            ),
            "entry_quote_price_gap",
        )
        row = self._bad_impact_row(price_sol=0.01e-6)
        self.assertEqual(
            self._reject_with(
                {"mode": "live", "entry_impact_source": "price"}, row
            ),
            "entry_quote_price_gap",
        )

    def test_live_entry_premium_cap_rejects_expensive_route_only(self) -> None:
        lane_kwargs = {
            "mode": "live",
            "entry_impact_source": "price",
            "live_max_entry_premium_pct": 0.50,
        }
        # Exactly +50% passes: the cap rejects prices *more than* the premium.
        self.assertIsNone(
            self._reject_with(
                lane_kwargs, self._bad_impact_row(price_sol=1.5e-6)
            )
        )
        # A route 2x the signal print is inside the 3x gap band but violates
        # the new live-only asymmetric premium cap.
        self.assertEqual(
            self._reject_with(
                lane_kwargs, self._bad_impact_row(price_sol=2.0e-6)
            ),
            "entry_quote_premium_cap",
        )
        # A cheaper route remains allowed; the cap is not symmetric.
        self.assertIsNone(
            self._reject_with(
                lane_kwargs, self._bad_impact_row(price_sol=0.8e-6)
            )
        )

    def test_live_entry_premium_cap_is_off_by_default(self) -> None:
        row = self._bad_impact_row(price_sol=2.0e-6)
        self.assertIsNone(
            self._reject_with(
                {"mode": "live", "entry_impact_source": "price"}, row
            )
        )

    def test_v4_fifteen_percent_premium_cap_boundary(self) -> None:
        lane_kwargs = {
            "mode": "live",
            "entry_impact_source": "price",
            "live_max_entry_premium_pct": 0.15,
        }
        # A quote just inside +15% passes; one above +15% is rejected before
        # signing even though it is inside the symmetric 3x price gap.
        self.assertIsNone(
            self._reject_with(
                lane_kwargs, self._bad_impact_row(price_sol=1.14e-6)
            )
        )
        self.assertEqual(
            self._reject_with(
                lane_kwargs, self._bad_impact_row(price_sol=1.16e-6)
            ),
            "entry_quote_premium_cap",
        )

    def test_live_entry_premium_cap_is_ignored_in_paper(self) -> None:
        # A shared .env may carry the live-only value; paper keeps its frozen
        # symmetric gap guard and must not reject this route.
        self.assertIsNone(
            self._reject_with(
                {
                    "mode": "paper",
                    "live_max_entry_premium_pct": 0.50,
                },
                {"ok": True, "price_sol": 2.0e-6, "price_impact_pct": -1.0},
            )
        )

    def test_guarded_entry_does_not_open_and_is_counted(self) -> None:
        class VoidRoute:
            async def entry_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=1_000_000,
                    price_impact_pct=-100.0,
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, VoidRoute())
            pending = self._pending()
            lane.pending[pending.mint] = pending
            await lane._quoted_open(pending, 1_000_000, 1e-6)
            self.assertEqual(lane.positions, {})
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.skips["entry_quote_impact"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))


class NotificationFormatTests(unittest.TestCase):
    def test_cash_balance_tracks_realised_pnl_and_open_notional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            self.assertAlmostEqual(lane.balance_sol(), 10.0)
            lane.trades.append({"pnl_sol": 0.02, "return_pct": 0.2})
            lane.positions["MINT"] = type(
                "P", (), {"notional_sol": 0.1, "mint": "MINT"}
            )()
            self.assertAlmostEqual(lane.balance_sol(), 9.92)
            self.assertAlmostEqual(lane.stats()["balance_sol"], 9.92)

    def test_open_and_close_messages_carry_the_quote_status(self) -> None:
        position = type(
            "P",
            (),
            {
                "mint": "MINTxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                "pool": "pump-amm",
                "liquidity_sol": 40.0,
                "entry_px": 1.23e-6,
                "entry_ts": 1_000_100,
                "delay_ms": 120,
                "notional_sol": 0.1,
            },
        )()
        opened = format_open_message(
            position,
            {"ok": True, "ms": 210.0, "price_impact_pct": 0.4},
            open_count=1,
            max_open=10,
            balance_before=10.0,
            balance_after=9.9,
        )
        self.assertIn("POSITION OPENED", opened)
        self.assertIn("✅ routed · 210 ms", opened)
        self.assertIn("Balance** · `10.0000 → 9.9000 SOL`", opened)
        self.assertIn("solscan.io/token/MINT", opened)

        trade = {
            "mint": "MINTxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            "pool": "pump-amm",
            "exit_reason": "horizon",
            "return_pct": 0.25,
            "pnl_sol": 0.02,
            "entry_ts": 1_000_000,
            "exit_ts": 1_060_000,
            "liquidity_sol": 40.0,
        }
        stats = {"closed": 1, "pnl_sol": 0.02, "win_rate": 1.0}
        closed = format_close_message(
            trade,
            stats=stats,
            open_count=0,
            balance_before=9.9,
            balance_after=10.02,
        )
        self.assertIn("POSITION CLOSED", closed)
        self.assertIn("Horizon mark", closed)
        self.assertIn("+25.0%", closed)
        self.assertIn("Balance** · `9.9000 → 10.0200 SOL`", closed)


class RecorderSamplingTests(unittest.TestCase):
    """CabalSpy bills per call, so sampling must actually skip the request."""

    def _run_recorder(self, sample: float) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as tmp:
            config = LaneConfig(
                run_dir=Path(tmp),
                record_filters=True,
                cabalspy_sample=sample,
            )
            recorder = FilterRecorder(config, {})
            calls = {"cabalspy": 0}

            async def fake_rug(mint: str) -> dict:
                return {"ms": 1.0}

            async def fake_hel(mint: str) -> dict:
                return {"ms": 1.0}

            async def fake_cab(mint: str) -> dict:
                calls["cabalspy"] += 1
                return {"ms": 1.0}

            recorder._rugcheck = fake_rug  # type: ignore[assignment]
            recorder._helius = fake_hel  # type: ignore[assignment]
            recorder._cabalspy = fake_cab  # type: ignore[assignment]

            asyncio.run(recorder._run("MINT", 1, 40.0, "pump-amm"))
            asyncio.run(recorder.aclose())
            row = json.loads(
                (Path(tmp) / "filters.jsonl").read_text(encoding="utf-8")
            )
            return calls["cabalspy"], row

    def test_sample_zero_skips_cabalspy(self) -> None:
        calls, row = self._run_recorder(0.0)
        self.assertEqual(calls, 0)
        self.assertEqual(row["cabalspy"], {"skipped": "sampled_out"})
        self.assertEqual(row["rugcheck"], {"ms": 1.0})
        self.assertEqual(row["helius"], {"ms": 1.0})

    def test_sample_one_calls_cabalspy(self) -> None:
        calls, row = self._run_recorder(1.0)
        self.assertEqual(calls, 1)
        self.assertEqual(row["cabalspy"], {"ms": 1.0})


class _FakeLiveExecutor:
    """Live executor stand-in: prepare and execute are separate calls."""

    def __init__(
        self,
        *,
        entry: PreparedOrder | LiveExecutionError | None = None,
        exit_order: PreparedOrder | LiveExecutionError | None = None,
        balance: float = 1.0,
        reconcile_state: str = "unknown",
        execute_error: Exception | None = None,
        entry_fill: LiveFill | None = None,
        exit_fill: LiveFill | None = None,
        fee_sol: float | None = None,
        deltas: dict[str, float | int] | None = None,
        deltas_by_signature: dict[str, dict[str, float | int] | None]
        | None = None,
    ) -> None:
        self.entry = entry
        self.exit_order = exit_order
        self.balance = balance
        self.reconcile_state = reconcile_state
        self.execute_error = execute_error
        self.entry_fill = entry_fill
        self.exit_fill = exit_fill
        self.fee_sol = fee_sol
        self.deltas = deltas
        self.deltas_by_signature = deltas_by_signature
        self.prepare_buy_calls: list[tuple[str, float]] = []
        self.prepare_sell_calls: list[tuple[str, int]] = []
        self.prepare_sell_slippage_calls: list[int | None] = []
        self.executed: list[str] = []
        self.balance_calls = 0
        self.reconciled: list[str | None] = []

    async def sol_balance(self) -> float:
        self.balance_calls += 1
        return self.balance

    async def prepare_buy(self, mint: str, notional_sol: float, **_kwargs):
        self.prepare_buy_calls.append((mint, notional_sol))
        if isinstance(self.entry, LiveExecutionError):
            raise self.entry
        assert self.entry is not None
        return self.entry

    async def prepare_sell_raw(self, mint: str, raw_amount: int, **kwargs):
        self.prepare_sell_calls.append((mint, raw_amount))
        self.prepare_sell_slippage_calls.append(kwargs.get("slippage_bps"))
        if isinstance(self.exit_order, LiveExecutionError):
            raise self.exit_order
        assert self.exit_order is not None
        return self.exit_order

    async def execute_prepared(self, prepared, *, before_broadcast=None):
        self.executed.append(prepared.action)
        if before_broadcast is not None:
            await before_broadcast(prepared, "signed", f"sig-{prepared.action}")
        if self.execute_error is not None:
            raise self.execute_error
        fixed = self.entry_fill if prepared.action == "entry" else self.exit_fill
        if fixed is not None:
            return fixed
        return _fill_for(prepared)

    async def reconcile(self, signature: str | None) -> str:
        self.reconciled.append(signature)
        return self.reconcile_state

    async def transaction_fee(self, signature: str | None) -> float | None:
        return self.fee_sol

    async def transaction_deltas(
        self, signature: str | None, mint: str
    ) -> dict[str, float | int] | None:
        if (
            self.deltas_by_signature is not None
            and signature in self.deltas_by_signature
        ):
            return self.deltas_by_signature[signature]
        return self.deltas

    async def token_balance_raw(self, mint: str) -> int:
        return 0

    async def close(self) -> None:
        return None


def _prepared_order(
    *,
    action: str = "entry",
    side: str = "buy",
    mint: str = "MINT",
    in_amount: int = 20_000_000,
    out_amount: int = 1_000_000_000,
    decimals: int = 6,
    impact: float | None = -0.1,
    price_sol: float | None = None,
) -> PreparedOrder:
    if price_sol is None:
        if side == "buy":
            price_sol = (in_amount / 1_000_000_000) / (
                out_amount / (10**decimals)
            )
        else:
            price_sol = (out_amount / 1_000_000_000) / (
                in_amount / (10**decimals)
            )
    return PreparedOrder(
        action=action,
        side=side,
        mint=mint,
        in_mint=WSOL_MINT if side == "buy" else mint,
        out_mint=mint if side == "buy" else WSOL_MINT,
        in_amount=in_amount,
        out_amount=out_amount,
        token_decimals=decimals,
        price_sol=price_sol,
        price_impact_pct=impact,
        router="metis",
        request_id="rid-1",
        slippage_bps=50,
        quoted_at_ms=1_000_050,
        latency_ms=10,
        transaction_b64="unsigned",
        raw={},
    )


def _fill_for(prepared: PreparedOrder, *, confirmed_at_ms: int = 1_000_200) -> LiveFill:
    if prepared.side == "buy":
        size = prepared.out_amount / (10**prepared.token_decimals)
        value_sol = prepared.in_amount / 1_000_000_000
    else:
        size = prepared.in_amount / (10**prepared.token_decimals)
        value_sol = prepared.out_amount / 1_000_000_000
    quote = FillQuote(
        price_sol=prepared.price_sol,
        source="jupiter_live",
        in_amount=prepared.in_amount,
        out_amount=prepared.out_amount,
    )
    return LiveFill(
        price_sol=prepared.price_sol,
        size=size,
        value_sol=value_sol,
        signature=f"sig-{prepared.action}",
        quote=quote,
        confirmed_at_ms=confirmed_at_ms,
    )


def _live_lane(tmp: str, **overrides) -> StreamMigrateLane:
    config = LaneConfig(
        run_dir=Path(tmp),
        record_filters=False,
        mode="live",
        notional_sol=0.02,
        live_max_notional_sol=0.02,
        live_min_sol_reserve=0.05,
        live_max_daily_loss_sol=0.05,
        max_entry_price_impact_pct=10.0,
        min_liquidity_sol=30.0,
        horizon_ms=60_000,
        freshness_ms=60_000,
        **overrides,
    )
    return StreamMigrateLane(config, {})


def _live_lane_with_env(tmp: str, env: dict[str, str], **overrides) -> StreamMigrateLane:
    config = LaneConfig(
        run_dir=Path(tmp),
        record_filters=False,
        mode="live",
        notional_sol=0.02,
        live_max_notional_sol=0.02,
        live_min_sol_reserve=0.05,
        live_max_daily_loss_sol=0.05,
        max_entry_price_impact_pct=10.0,
        min_liquidity_sol=30.0,
        horizon_ms=60_000,
        freshness_ms=60_000,
        **overrides,
    )
    return StreamMigrateLane(config, env)


def _intents(tmp: str) -> list[dict]:
    path = Path(tmp) / "intents.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class LiveCliTests(unittest.TestCase):
    """Live needs --execute and LIVE_TRADING_ENABLED=1; paper stays default."""

    def test_defaults_to_paper(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.mode, "paper")
        self.assertFalse(args.execute)

    def test_allowed_pools_default_and_override(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(
            args.allowed_pools,
            frozenset({"meteora-damm-v2", "pump-amm"}),
        )
        args = build_parser().parse_args(["--allowed-pools", "pump-amm"])
        self.assertEqual(args.allowed_pools, frozenset({"pump-amm"}))

    def test_live_requires_execute_and_the_env_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(
                    [
                        "--mode",
                        "live",
                        "--env-file",
                        str(env_file),
                    ]
                )
            with self.assertRaises(SystemExit):
                main(
                    [
                        "--mode",
                        "live",
                        "--execute",
                        "--env-file",
                        str(env_file),
                    ]
                )
            with self.assertRaises(SystemExit):
                main(["--execute", "--env-file", str(env_file)])

    def test_live_refuses_a_notional_above_the_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "LIVE_TRADING_ENABLED=1\nSOLANA_PRIVATE_KEY=x\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit):
                main(
                    [
                        "--mode",
                        "live",
                        "--execute",
                        "--env-file",
                        str(env_file),
                        "--notional-sol",
                        "0.05",
                        "--live-max-notional-sol",
                        "0.02",
                    ]
                )


class LiveLaneTests(unittest.TestCase):
    """The live path must prepare, guard, then execute exactly once."""

    def test_guard_rejection_costs_one_quote_and_no_execution(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(impact=-25.0)
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            await asyncio.sleep(0.1)
            self.assertEqual(lane.positions, {})
            self.assertEqual(fake.executed, [])
            self.assertEqual(len(fake.prepare_buy_calls), 1)
            self.assertEqual(lane.skips["entry_quote_impact"], 1)
            self.assertNotIn("MINT", lane.pending)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_live_premium_cap_rejects_before_executing(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                entry_impact_source="price",
                max_entry_price_gap=3.0,
                live_max_entry_premium_pct=0.50,
            )
            fake = _FakeLiveExecutor(entry=_prepared_order(price_sol=2e-6))
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            await asyncio.sleep(0.1)
            self.assertEqual(lane.positions, {})
            self.assertEqual(fake.executed, [])
            self.assertEqual(len(fake.prepare_buy_calls), 1)
            self.assertEqual(lane.skips["entry_quote_premium_cap"], 1)
            self.assertNotIn("MINT", lane.pending)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_prepares_once_then_executes_and_journals(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.2e-6)))
            await asyncio.sleep(0.1)

            position = lane.positions["MINT"]
            self.assertTrue(position.live)
            self.assertEqual(position.entry_ts, 1_000_200)
            self.assertEqual(position.entry_px, 0.02 / 1000.0)
            self.assertEqual(position.entry_out_amount, 1_000_000_000)
            self.assertEqual(position.entry_signature, "sig-entry")
            self.assertEqual(fake.prepare_buy_calls, [("MINT", 0.02)])
            self.assertEqual(fake.executed, ["entry"])
            self.assertAlmostEqual(lane._live_balance or 0.0, 0.98)

            events = [row["event"] for row in _intents(tmp)]
            self.assertEqual(events, ["prepared", "broadcast", "confirmed"])
            confirmed = _intents(tmp)[-1]
            self.assertEqual(confirmed["signature"], "sig-entry")
            self.assertAlmostEqual(confirmed["value_sol"], 0.02)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_confirmed_entry_books_actual_wallet_value_including_transfer(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_jito_tip_lamports=10_000)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                entry=_prepared_order(),
                deltas={
                    "sol_delta": -0.02209233,
                    "token_delta": 1_000_000_000,
                    "fee_sol": 0.000007,
                    "tip_sol": 0.00001,
                    "rent_sol": 0.00203928,
                    "rent_known": True,
                },
            )
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)

            position = lane.positions["MINT"]
            self.assertAlmostEqual(position.entry_value_sol or 0.0, 0.02003605)
            self.assertAlmostEqual(
                position.entry_px, 0.02003605 / 1000.0
            )
            self.assertAlmostEqual(position.entry_fee_sol or 0.0, 0.000017)
            self.assertAlmostEqual(position.entry_rent_sol or 0.0, 0.00203928)
            self.assertTrue(position.entry_fee_known)
            self.assertTrue(position.entry_rent_known)
            self.assertAlmostEqual(
                lane._live_balance or 0.0,
                1.0 - 0.02003605 - 0.000017 - 0.00203928,
            )
            confirmed = _intents(tmp)[-1]
            self.assertEqual(confirmed["event"], "confirmed")
            self.assertAlmostEqual(confirmed["value_sol"], 0.02003605)
            self.assertAlmostEqual(confirmed["fee_sol"], 0.000017)
            self.assertAlmostEqual(confirmed["rent_sol"], 0.00203928)
            self.assertEqual(confirmed["in_amount"], 20_036_050)
            self.assertEqual(confirmed["out_amount"], 1_000_000_000)
            self.assertAlmostEqual(
                confirmed["price_sol"], 0.02003605 / 1000.0
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_confirmed_round_trip_books_chain_values_for_entry_and_exit(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_jito_tip_lamports=10_000)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                entry=_prepared_order(),
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                ),
                deltas_by_signature={
                    "sig-entry": {
                        "sol_delta": -0.02209233,
                        "token_delta": 1_000_000_000,
                        "fee_sol": 0.000007,
                        "tip_sol": 0.00001,
                        "rent_sol": 0.00203928,
                        "rent_known": True,
                    },
                    "sig-exit": {
                        "sol_delta": 0.029983,
                        "token_delta": -1_000_000_000,
                        "fee_sol": 0.000007,
                        "tip_sol": 0.00001,
                        "rent_sol": 0.0,
                        "rent_known": True,
                    },
                },
            )
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            lane.close_due(1_060_201)
            await asyncio.sleep(0.1)

            self.assertEqual(lane.positions, {})
            trade = lane.trades[0]
            self.assertAlmostEqual(trade["entry_value_sol"], 0.02003605)
            self.assertAlmostEqual(trade["exit_value_sol"], 0.03)
            self.assertAlmostEqual(trade["entry_fee_sol"], 0.000017)
            self.assertAlmostEqual(trade["exit_fee_sol"], 0.000017)
            self.assertAlmostEqual(trade["fees_sol"], 0.000034)
            self.assertAlmostEqual(trade["pnl_sol"], 0.00992995)
            self.assertAlmostEqual(
                trade["return_pct"],
                0.029983 / (0.02003605 + 0.000017) - 1.0,
            )
            self.assertTrue(trade["fees_known"])
            self.assertTrue(trade["rent_known"])
            self.assertAlmostEqual(trade["entry_rent_sol"], 0.00203928)
            self.assertAlmostEqual(
                lane._live_balance or 0.0,
                1.0
                - 0.02003605
                - 0.000017
                - 0.00203928
                + 0.029983,
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_horizon_sells_the_exact_raw_amount(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                ),
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)

            lane.close_due(1_060_201)
            await asyncio.sleep(0.1)

            self.assertEqual(fake.prepare_sell_calls, [("MINT", 1_000_000_000)])
            self.assertEqual(fake.executed, ["entry", "exit"])
            self.assertEqual(len(lane.trades), 1)
            trade = lane.trades[0]
            self.assertTrue(trade["live"])
            self.assertEqual(trade["exit_reason"], "horizon")
            self.assertAlmostEqual(trade["pnl_sol"], 0.01)
            self.assertAlmostEqual(trade["return_pct"], 0.5)
            self.assertAlmostEqual(lane._live_balance or 0.0, 1.01)
            self.assertEqual(lane.positions, {})

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_a_timed_out_execute_is_reconciled_not_retried(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                reconcile_state="confirmed",
                execute_error=LiveExecutionError(
                    "live_execute_timeout", "no response"
                ),
                deltas={
                    "sol_delta": -0.0201,
                    "token_delta": 1_000_000_000,
                    "fee_sol": 0.0001,
                },
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)

            self.assertIn("MINT", lane.positions)
            self.assertEqual(fake.executed, ["entry"])
            self.assertEqual(fake.reconciled, ["sig-entry"])
            self.assertIsNone(lane.live_blocked_reason)
            confirmed = _intents(tmp)[-1]
            self.assertEqual(confirmed["event"], "confirmed")
            self.assertEqual(confirmed["reconcile"], "confirmed")
            self.assertAlmostEqual(
                lane.positions["MINT"].entry_value_sol or 0.0, 0.02
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_a_confirmed_tx_with_unreadable_deltas_is_unresolved(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                reconcile_state="confirmed",
                execute_error=LiveExecutionError(
                    "live_execute_timeout", "no response"
                ),
                deltas=None,
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)

            # The signature proves the swap ran, but without the balance
            # deltas the fill is unknown: do not book the prepared amount.
            self.assertEqual(lane.positions, {})
            self.assertEqual(lane.trades, [])
            self.assertEqual(
                lane.live_blocked_reason, "unresolved_live_execute_timeout"
            )
            last = _intents(tmp)[-1]
            self.assertEqual(last["event"], "unknown")
            self.assertEqual(last["reconcile"], "confirmed_unverified")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_recovered_exit_keeps_the_executed_fee_and_rent(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_jito_tip_lamports=100_000)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                reconcile_state="confirmed",
                execute_error=LiveExecutionError(
                    "live_execute_timeout", "no response"
                ),
                deltas={
                    "sol_delta": 0.03 - 0.000105 + 0.00203928,
                    "token_delta": -1_000_000_000,
                    "fee_sol": 0.000005,
                    "tip_sol": 0.0001,
                    "rent_sol": -0.00203928,
                    "rent_known": True,
                },
            )
            prepared = _prepared_order(
                action="exit",
                side="sell",
                in_amount=1_000_000_000,
                out_amount=30_000_000,
            )
            fill = await lane._execute_live_prepared(
                prepared, action="exit", mint="MINT"
            )
            assert fill is not None
            # A recovered exit must carry the real fee and rent, not zero.
            self.assertTrue(fill.fee_known)
            self.assertTrue(fill.rent_known)
            self.assertAlmostEqual(fill.fee_sol, 0.000105)
            self.assertAlmostEqual(fill.rent_sol, -ATA_RENT_SOL)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "confirmed")
            self.assertEqual(row["signature"], "sig-exit")
            self.assertAlmostEqual(row["fee_sol"], 0.000105)
            self.assertAlmostEqual(row["rent_sol"], -ATA_RENT_SOL)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_confirmed_deltas_give_the_executed_size_and_ratio(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                reconcile_state="confirmed",
                deltas={
                    "sol_delta": -0.1001,
                    "token_delta": 500_000_000,
                    "fee_sol": 0.0001,
                },
            )
            state, fill = await lane._reconcile_broadcast(
                _prepared_order(), "sig"
            )
            self.assertEqual(state, "confirmed")
            self.assertEqual(lane.live.reconciled, ["sig"])  # type: ignore[union-attr]
            assert fill is not None
            self.assertAlmostEqual(fill.size, 500.0)
            self.assertAlmostEqual(fill.value_sol, 0.1)
            self.assertAlmostEqual(fill.fill_ratio or 0.0, 0.5)
            self.assertEqual(fill.quote.source, "solana_confirmed_deltas")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_confirmed_deltas_exclude_tip_and_rent_from_value(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_jito_tip_lamports=100_000)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                reconcile_state="confirmed",
                fee_sol=0.000005,
                deltas={
                    "sol_delta": -0.02214428,
                    "token_delta": 1_000_000_000,
                    "fee_sol": 0.000005,
                    "tip_sol": 0.0001,
                    "rent_sol": 0.00203928,
                    "rent_known": True,
                },
            )
            state, fill = await lane._reconcile_broadcast(
                _prepared_order(), "sig"
            )
            self.assertEqual(state, "confirmed")
            assert fill is not None
            # Swap value is 0.02 SOL; fee, tip and rent are not trade value.
            self.assertAlmostEqual(fill.value_sol, 0.02)
            fill = await lane._attach_fee(fill, "MINT")
            self.assertTrue(fill.fee_known)
            # Fee ledger books cluster fee + tip once, not twice.
            self.assertAlmostEqual(fill.fee_sol, 0.000105)
            self.assertAlmostEqual(fill.value_sol + fill.fee_sol, 0.020105)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_confirmed_sell_deltas_strip_fee_tip_and_rent_refund(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_jito_tip_lamports=100_000)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                reconcile_state="confirmed",
                deltas={
                    "sol_delta": 0.03 - 0.000005 - 0.0001 + 0.00203928,
                    "token_delta": -1_000_000_000,
                    "fee_sol": 0.000005,
                    "tip_sol": 0.0001,
                    "rent_sol": -0.00203928,
                    "rent_known": True,
                },
            )
            prepared = _prepared_order(
                action="exit",
                side="sell",
                in_amount=1_000_000_000,
                out_amount=30_000_000,
            )
            state, fill = await lane._reconcile_broadcast(prepared, "sig")
            self.assertEqual(state, "confirmed")
            assert fill is not None
            self.assertAlmostEqual(fill.value_sol, 0.03)
            self.assertAlmostEqual(fill.size, 1_000.0)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_an_unknown_execute_blocks_new_entries(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                reconcile_state="not_found",
                execute_error=LiveExecutionError(
                    "live_execute_timeout", "no response"
                ),
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            self.assertEqual(lane.positions, {})
            self.assertEqual(
                lane.live_blocked_reason, "unresolved_live_execute_timeout"
            )
            self.assertEqual(_intents(tmp)[-1]["event"], "unknown")

            blocked_before = lane.skips["live_blocked"]
            lane.handle_raw(json.dumps(migrate(mint="OTHER")))
            self.assertEqual(lane.skips["live_blocked"], blocked_before + 1)
            self.assertEqual(len(fake.prepare_buy_calls), 1)
            self.assertNotIn("OTHER", lane.pending)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_resume_never_writes_off_a_live_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane.handle_raw(json.dumps(migrate()))
            lane._open(lane.pending["MINT"], 1_000_100, 1e-6)
            lane.persist_state()
            self.assertEqual(lane.trades, [])

            restored = _live_lane(tmp)
            restored.load_state(now_ms=1_100_000)
            self.assertIn("MINT", restored.positions)
            self.assertEqual(restored.trades, [])
            self.assertEqual(
                restored.live_blocked_reason, "resumed_open_position"
            )

    def test_confirmed_entry_is_recovered_after_a_crash(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            # Simulate a crash after the broadcast was confirmed but before
            # the position was written to state.json.
            lane.positions.clear()
            lane.persist_state()

            restored = _live_lane(tmp)
            restored.load_state(now_ms=1_000_300)
            restored.recover_live_intents()

            position = restored.positions["MINT"]
            self.assertTrue(position.live)
            self.assertEqual(position.entry_out_amount, 1_000_000_000)
            self.assertEqual(position.entry_signature, "sig-entry")
            self.assertEqual(
                restored.live_blocked_reason, "resumed_open_position"
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_live_entry_journal_preserves_provenance_for_recovery(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            prepared = _prepared_order(impact=-2.5)
            fill = _fill_for(prepared)
            fill.quote.price_impact_pct = -2.5
            fake = _FakeLiveExecutor(entry=prepared, entry_fill=fill)
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(
                json.dumps(migrate(poolId="POOL-A", poolFeeRate=0.003))
            )
            lane.handle_raw(
                json.dumps(
                    buy(
                        1_000_100,
                        1.2e-6,
                        notional=0.06,
                        pool_id="POOL-A",
                    )
                )
            )
            await asyncio.sleep(0.1)

            position = lane.positions["MINT"]
            self.assertEqual(position.entry_impact_pct, -2.5)
            self.assertEqual(position.entry_quote_attempts, 1)
            self.assertAlmostEqual(position.entry_notional_sol or 0.0, 0.06)
            self.assertEqual(position.signal_ts, 1_000_100)
            self.assertAlmostEqual(position.signal_px or 0.0, 1.2e-6)
            self.assertEqual(position.pool_id, "POOL-A")
            self.assertAlmostEqual(position.pool_fee_rate or 0.0, 0.003)
            self.assertEqual(position.entry_pool_id, "POOL-A")
            self.assertTrue(position.entry_pool_locked)

            rows = _intents(tmp)
            prepared = rows[0]
            confirmed = rows[-1]
            for row in (prepared, confirmed):
                self.assertEqual(row["signal_ts"], 1_000_100)
                self.assertAlmostEqual(row["signal_px"], 1.2e-6)
                self.assertEqual(row["entry_quote_attempts"], 1)
                self.assertAlmostEqual(row["entry_notional_sol"], 0.06)
                self.assertEqual(row["pool_id"], "POOL-A")
                self.assertAlmostEqual(row["pool_fee_rate"], 0.003)
                self.assertEqual(row["entry_pool_id"], "POOL-A")
                self.assertTrue(row["entry_pool_locked"])
            self.assertEqual(confirmed["entry_impact_pct"], -2.5)

            # Simulate a crash after confirmation but before state.json.
            lane.positions.clear()
            lane.persist_state()
            restored = _live_lane(tmp)
            restored.load_state(now_ms=1_000_300)
            restored.recover_live_intents()

            recovered = restored.positions["MINT"]
            self.assertEqual(recovered.entry_impact_pct, -2.5)
            self.assertEqual(recovered.entry_quote_attempts, 1)
            self.assertAlmostEqual(
                recovered.entry_notional_sol or 0.0, 0.06
            )
            self.assertEqual(recovered.signal_ts, 1_000_100)
            self.assertAlmostEqual(recovered.signal_px or 0.0, 1.2e-6)
            self.assertEqual(recovered.pool_id, "POOL-A")
            self.assertAlmostEqual(recovered.pool_fee_rate or 0.0, 0.003)
            self.assertEqual(recovered.entry_pool_id, "POOL-A")
            self.assertTrue(recovered.entry_pool_locked)
            self.assertEqual(recovered.locked_marks_n, 1)
            self.assertTrue(recovered.locked_marks_timestamp_valid)
            self.assertEqual(
                list(restored.locked_prints["MINT"]),
                [(recovered.entry_ts, recovered.entry_px)],
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_repeated_exit_failures_alert_once(self) -> None:
        """A stuck live exit must reach the operator, once, not per attempt."""

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_exit_alert_attempts=2)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                exit_order=LiveExecutionError("quote_not_ready", "no route"),
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)

            alerts: list[str] = []
            lane._notify = lambda text, **kwargs: alerts.append(text)  # type: ignore[method-assign]
            position = lane.positions["MINT"]
            await lane._close_live(position)
            self.assertEqual(alerts, [])
            await lane._close_live(position)
            self.assertEqual(len(alerts), 1)
            self.assertIn("Live exit is not landing", alerts[0])
            self.assertTrue(position.exit_alerted)
            await lane._close_live(position)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(lane.skips["live_exit_prepare_failed"], 3)
            # The position stays on the book and is retried, not dropped.
            self.assertIn("MINT", lane.positions)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_retries_route_not_migrated_until_amm_quotes(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            prepared = _prepared_order()

            class _WaitingRoute(_FakeLiveExecutor):
                async def prepare_buy(
                    self, mint: str, notional_sol: float, **_kwargs: object
                ):
                    self.prepare_buy_calls.append((mint, notional_sol))
                    if len(self.prepare_buy_calls) == 1:
                        raise LiveExecutionError(
                            "live_route_not_migrated",
                            "route uses the completed Pump.fun bonding curve",
                        )
                    return prepared

            fake = _WaitingRoute(entry=prepared)
            lane.live = fake  # type: ignore[assignment]
            now_ms = int(time.time() * 1000)
            pending = PendingEntry(
                mint="MINT",
                trigger_ts=now_ms,
                expires_ts=now_ms + 5_000,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=None,
            )
            pending.accepted_ts = now_ms
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertEqual(len(fake.prepare_buy_calls), 2)
            self.assertIn("MINT", lane.positions)
            self.assertEqual(lane.skips["live_route_not_migrated"], 0)
            prepared_row = _intents(tmp)[0]
            self.assertEqual(prepared_row["event"], "prepared")
            self.assertEqual(prepared_row["router"], "metis")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_route_not_migrated_exhaustion_reports_reason(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, entry_quote_not_ready_retries=0)
            fake = _FakeLiveExecutor(
                entry=LiveExecutionError(
                    "live_route_not_migrated",
                    "route uses the completed Pump.fun bonding curve",
                ),
            )
            lane.live = fake  # type: ignore[assignment]
            pending = LiveRaceTests._pending()
            pending.accepted_ts = 1
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.skips["live_route_not_migrated"], 1)
            self.assertEqual(lane.skips["entry_quote_not_ready"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_firstquote_skips_once_in_live_too(self) -> None:
        """The rule is shared with the live path, not a paper-only overlay."""

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, entry_quote_not_ready_retries=0)
            fake = _FakeLiveExecutor(
                entry=LiveExecutionError("quote_not_ready", "not indexed"),
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            self.assertEqual(len(fake.prepare_buy_calls), 1)
            self.assertEqual(lane.skips["entry_quote_not_ready"], 1)
            self.assertEqual(lane.positions, {})

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_fees_are_subtracted_and_latency_is_recorded(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane._live_balance = 1.0
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                ),
                fee_sol=0.00001,
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            lane.close_due(1_060_201)
            await asyncio.sleep(0.1)

            trade = lane.trades[0]
            self.assertAlmostEqual(trade["entry_fee_sol"], 0.00001)
            self.assertAlmostEqual(trade["exit_fee_sol"], 0.00001)
            self.assertAlmostEqual(trade["fees_sol"], 0.00002)
            self.assertTrue(trade["fees_known"])
            self.assertAlmostEqual(trade["pnl_sol"], 0.01 - 0.00002)
            expected_ret = (0.03 - 0.00001) / (0.02 + 0.00001) - 1.0
            self.assertAlmostEqual(trade["return_pct"], expected_ret)
            self.assertFalse(trade["partial"])
            self.assertAlmostEqual(lane._live_balance or 0.0, 1.00998)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_jito_tip_is_counted_in_the_fee(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_jito_tip_lamports=1_000_000)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                ),
                fee_sol=0.00001,
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            lane.close_due(1_060_201)
            await asyncio.sleep(0.1)

            trade = lane.trades[0]
            self.assertAlmostEqual(trade["entry_fee_sol"], 0.00101)
            self.assertAlmostEqual(trade["fees_sol"], 0.00202)
            self.assertTrue(trade["fees_known"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_wallet_drift_blocks_entries_until_reconciled(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(balance=1.0)
            lane.live = fake  # type: ignore[assignment]
            lane._live_starting_balance = 1.0
            lane._started_at = 0
            fake.balance = 0.5
            await lane._reconcile_wallet()
            self.assertTrue(lane.wallet_mismatch)
            self.assertEqual(lane.live_blocked_reason, "wallet_mismatch")

            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            self.assertEqual(fake.prepare_buy_calls, [])
            self.assertEqual(lane.skips["live_blocked"], 1)

            fake.balance = 1.0
            await lane._reconcile_wallet()
            self.assertFalse(lane.wallet_mismatch)
            self.assertIsNone(lane.live_blocked_reason)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_stop_closes_open_live_positions(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                ),
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)
            self.assertIn("MINT", lane.positions)

            await lane.shutdown()
            self.assertEqual(lane.positions, {})
            self.assertEqual(len(lane.trades), 1)
            self.assertEqual(lane.trades[0]["exit_reason"], "stop")
            self.assertEqual(fake.executed, ["entry", "exit"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_stop_keeps_a_position_it_cannot_sell(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                exit_order=LiveExecutionError(
                    "live_exit_prepare_failed", "no route"
                ),
            )
            lane.live = fake  # type: ignore[assignment]
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1.0e-6)))
            await asyncio.sleep(0.1)

            await lane.shutdown()
            self.assertIn("MINT", lane.positions)
            self.assertEqual(lane.trades, [])
            self.assertEqual(fake.executed, ["entry"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_state_from_the_wrong_mode_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paper = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            paper.persist_state()
            live = _live_lane(tmp)
            with self.assertRaises(SystemExit):
                live.load_state(now_ms=1_000_200)


class LiveRiskControlsTests(unittest.TestCase):
    """Live-only stop-loss and entry premium controls stay off by default."""

    @staticmethod
    def _position(**overrides) -> Position:
        values = {
            "mint": "MINT",
            "trigger_ts": 10_000_000,
            "entry_ts": 10_000_000,
            "entry_px": 1e-6,
            "notional_sol": 0.02,
            "liquidity_sol": 40.0,
            "pool": "pump-amm",
            "mcap_sol": 200.0,
            "delay_ms": 0,
            "last_px": 1e-6,
            "last_ts": 10_000_000,
            "quote_mint": WSOL_MINT,
            "entry_out_amount": 1_000_000_000,
            "entry_signature": "sig-entry",
            "entry_value_sol": 0.02,
            "live": True,
            "signal_ts": 10_000_000,
            "signal_px": 1e-6,
        }
        values.update(overrides)
        return Position(**values)

    @staticmethod
    def _exit_order() -> PreparedOrder:
        return _prepared_order(
            action="exit",
            side="sell",
            in_amount=1_000_000_000,
            out_amount=30_000_000,
        )

    def test_live_entry_retry_uses_configured_delay(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                entry_quote_not_ready_retries=1,
                live_entry_retry_s=0.15,
            )
            prepared = _prepared_order()

            class _RetryOnce(_FakeLiveExecutor):
                async def prepare_buy(self, mint: str, notional_sol: float, **_kwargs):
                    self.prepare_buy_calls.append((mint, notional_sol))
                    if len(self.prepare_buy_calls) == 1:
                        raise LiveExecutionError("quote_not_ready", "not indexed")
                    return prepared

            fake = _RetryOnce(entry=prepared)
            lane.live = fake  # type: ignore[assignment]
            now_ms = int(time.time() * 1000)
            pending = PendingEntry(
                mint="MINT",
                trigger_ts=now_ms,
                expires_ts=now_ms + 5_000,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=None,
            )
            pending.accepted_ts = now_ms
            lane.pending[pending.mint] = pending
            slept: list[float] = []

            async def fake_sleep(delay: float) -> None:
                slept.append(delay)

            with mock.patch("stream_lane.live.asyncio.sleep", new=fake_sleep):
                await lane._quoted_open_live(pending, now_ms, 1e-6)
            self.assertEqual(slept, [0.15])
            self.assertIn("MINT", lane.positions)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_scheduler_fast_retries_only_after_definitive_failure(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_close_retry_s=5.0,
                live_exit_retry_s=0.5,
            )
            calls: list[str] = []

            async def fake_close(position, reason: str = "horizon") -> None:
                calls.append(reason)

            lane._close_live = fake_close  # type: ignore[method-assign]
            position = self._position(exit_last_attempt_ms=99_400)
            lane.positions[position.mint] = position
            with mock.patch("stream_lane.live.time.time", return_value=100.0):
                lane._schedule_live_close(position)
                self.assertEqual(lane._live_close_tasks, set())
                await asyncio.sleep(0.01)
                self.assertEqual(calls, [])

                position.exit_last_failure_reason = "live_swap_failed"
                lane._schedule_live_close(position)
                await asyncio.sleep(0.01)
                self.assertEqual(calls, ["horizon"])

                # A non-definitive failure keeps the normal 5 s retry interval.
                position.exit_last_failure_reason = None
                position.exit_attempts = 0
                position.exit_last_attempt_ms = 99_400
                lane._schedule_live_close(position)
                self.assertEqual(lane._live_close_tasks, set())

                # Without an explicit fast retry, even a failure keeps 5 s.
                position.exit_last_failure_reason = "live_swap_failed"
                lane.config.live_exit_retry_s = 0.0
                lane._schedule_live_close(position)
                self.assertEqual(lane._live_close_tasks, set())

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_definitive_exit_failure_fast_retries_and_escalates_slippage(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_slippage_bps=500,
                live_max_slippage_bps=1000,
                live_close_retry_s=5.0,
                live_exit_retry_s=0.5,
                live_exit_slippage_escalation=True,
            )
            position = self._position(
                exit_trigger_ts=10_001_000,
                exit_trigger_reason="stop_loss",
            )
            lane.positions[position.mint] = position
            first = _FakeLiveExecutor(
                exit_order=self._exit_order(),
                execute_error=LiveExecutionError(
                    "live_swap_failed",
                    "status=Failed code=6001 error=Slippage tolerance exceeded",
                ),
            )
            lane.live = first  # type: ignore[assignment]
            await lane._close_live(position)
            self.assertIn(position.mint, lane.positions)
            self.assertEqual(position.exit_slippage_bps, 1000)
            self.assertEqual(
                position.exit_last_failure_reason, "live_swap_failed"
            )
            self.assertEqual(first.prepare_sell_slippage_calls, [None])
            self.assertEqual(first.executed, ["exit"])
            self.assertEqual(first.reconciled, [])
            self.assertIsNone(lane.live_blocked_reason)
            failed_row = _intents(tmp)[-1]
            self.assertEqual(failed_row["event"], "failed")
            self.assertEqual(failed_row["reason"], "live_swap_failed")
            self.assertIn(
                "Slippage tolerance exceeded", failed_row["detail"]
            )
            state = json.loads(
                (Path(tmp) / "state.json").read_text(encoding="utf-8")
            )
            persisted = next(
                row for row in state["positions"] if row["mint"] == "MINT"
            )
            self.assertEqual(persisted["exit_slippage_bps"], 1000)
            self.assertEqual(
                persisted["exit_last_failure_reason"], "live_swap_failed"
            )

            second = _FakeLiveExecutor(exit_order=self._exit_order())
            lane.live = second  # type: ignore[assignment]
            await lane._close_live(position)
            self.assertEqual(second.prepare_sell_slippage_calls, [1000])
            self.assertEqual(second.executed, ["exit"])
            self.assertNotIn(position.mint, lane.positions)
            self.assertEqual(len(lane.trades), 1)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_ambiguous_exit_failure_does_not_escalate_or_schedule_retry(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_slippage_bps=500,
                live_max_slippage_bps=1000,
                live_close_retry_s=5.0,
                live_exit_retry_s=0.5,
                live_exit_slippage_escalation=True,
            )
            position = self._position(exit_trigger_ts=10_001_000)
            lane.positions[position.mint] = position
            fake = _FakeLiveExecutor(
                exit_order=self._exit_order(),
                execute_error=LiveExecutionError(
                    "live_execute_timeout", "no response"
                ),
                reconcile_state="unknown",
            )
            lane.live = fake  # type: ignore[assignment]
            await lane._close_live(position)
            self.assertIsNone(position.exit_slippage_bps)
            self.assertIsNone(position.exit_last_failure_reason)
            self.assertEqual(fake.prepare_sell_slippage_calls, [None])
            self.assertEqual(fake.executed, ["exit"])
            self.assertEqual(fake.reconciled, ["sig-exit"])
            self.assertEqual(
                lane.live_blocked_reason, "unresolved_live_execute_timeout"
            )
            self.assertEqual(_intents(tmp)[-1]["event"], "unknown")
            self.assertIn(position.mint, lane.positions)
            with mock.patch(
                "stream_lane.live.time.time", return_value=1_000.0
            ):
                lane._schedule_live_close(position)
                self.assertEqual(lane._live_close_tasks, set())
            await asyncio.sleep(0.01)
            self.assertEqual(fake.executed, ["exit"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_exit_slippage_escalation_is_capped_at_the_ladder_max(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(
                tmp,
                live_slippage_bps=500,
                live_max_slippage_bps=1000,
                live_exit_slippage_escalation=True,
            )
            position = self._position()
            self.assertEqual(lane._next_live_exit_slippage(position), 1000)
            position.exit_slippage_bps = 1000
            self.assertEqual(lane._next_live_exit_slippage(position), 1000)
            lane.config.live_exit_slippage_escalation = False
            self.assertIsNone(lane._next_live_exit_slippage(position))

    def test_live_exit_horizon_can_anchor_to_signal_time(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_exit_from_signal=True,
                live_close_retry_s=0.0,
            )
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=9_999_000,
                last_ts=10_000_000,
            )
            lane.positions["MINT"] = position
            order = self._exit_order()
            fake = _FakeLiveExecutor(
                exit_order=order,
                exit_fill=_fill_for(order, confirmed_at_ms=10_059_200),
            )
            lane.live = fake  # type: ignore[assignment]

            # Signal-anchored deadline is 10_059_000; fill-anchored would be
            # 10_060_000, so only the signal anchor is due here.
            lane.close_due(10_059_100)
            await asyncio.sleep(0.1)
            self.assertEqual(fake.executed, ["exit"])
            self.assertEqual(lane.trades[0]["exit_reason"], "horizon")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_live_exit_horizon_default_stays_on_fill_time(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_exit_from_signal=False,
                live_close_retry_s=0.0,
            )
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=9_999_000,
                last_ts=10_000_000,
            )
            lane.positions["MINT"] = position
            fake = _FakeLiveExecutor(exit_order=self._exit_order())
            lane.live = fake  # type: ignore[assignment]

            lane.close_due(10_059_100)
            await asyncio.sleep(0.05)
            self.assertEqual(fake.executed, [])
            self.assertIn("MINT", lane.positions)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_signal_exit_anchor_bounds_locked_marks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_exit_from_signal=True)
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=9_999_000,
                last_ts=10_000_000,
                pool_id="POOL-A",
                entry_pool_locked=True,
            )
            lane._track_pool_lock(
                position, {"poolId": "POOL-A"}, 10_059_001, 2e-6
            )
            self.assertEqual(position.locked_marks_n, 0)
            lane._track_pool_lock(
                position, {"poolId": "POOL-A"}, 10_058_999, 1.5e-6
            )
            self.assertEqual(position.locked_marks_n, 1)
            self.assertEqual(position.locked_last_ts, 10_058_999)

    def test_signal_exit_anchor_bounds_restored_locked_marks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_exit_from_signal=True)
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=9_999_000,
                last_ts=10_000_000,
                pool_id="POOL-A",
                entry_pool_locked=True,
                locked_marks_n=1,
                locked_marks_timestamp_valid=True,
                locked_last_ts=10_059_500,
                locked_last_px=2e-6,
                locked_mark_min_px=1e-6,
                locked_mark_min_ts=10_000_000,
                locked_mark_max_px=1.5e-6,
                locked_mark_max_ts=10_058_000,
            )
            lane.positions["MINT"] = position
            lane.persist_state()

            restored = _live_lane(tmp, live_exit_from_signal=True)
            restored.load_state(now_ms=10_001_000)
            restored_pos = restored.positions["MINT"]
            # The stale post-anchor mark is discarded; the newest mark inside
            # the signal-anchored window becomes the restored tail.
            self.assertEqual(restored_pos.locked_last_ts, 10_058_000)
            self.assertEqual(restored_pos.locked_last_px, 1.5e-6)
            self.assertEqual(restored_pos.locked_mark_min_ts, 10_000_000)
            self.assertEqual(restored_pos.locked_mark_max_ts, 10_058_000)

    def test_signal_exit_anchor_ignores_future_or_malformed_signal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_exit_from_signal=True)
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=10_001_000,
                last_ts=10_000_000,
            )
            self.assertEqual(lane._exit_deadline(position), 10_060_000)
            position.signal_ts = "malformed"  # type: ignore[assignment]
            self.assertEqual(lane._exit_deadline(position), 10_060_000)

    def test_startup_live_exit_honors_signal_anchor(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_exit_from_signal=True,
                live_close_retry_s=0.0,
            )
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=9_999_000,
                last_ts=10_000_000,
            )
            lane.positions["MINT"] = position
            order = self._exit_order()
            fake = _FakeLiveExecutor(
                exit_order=order,
                exit_fill=_fill_for(order, confirmed_at_ms=10_059_200),
            )
            lane.live = fake  # type: ignore[assignment]

            lane._schedule_startup_live_exits(10_059_100)
            await asyncio.sleep(0.1)
            self.assertEqual(fake.executed, ["exit"])
            self.assertEqual(lane.trades[0]["exit_reason"], "horizon")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_signal_exit_anchor_is_ignored_in_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(
                    run_dir=Path(tmp),
                    record_filters=False,
                    horizon_ms=60_000,
                    live_exit_from_signal=True,
                ),
                {},
            )
            position = self._position(
                entry_ts=10_000_000,
                signal_ts=9_990_000,
                last_ts=10_000_000,
                live=False,
            )
            lane.positions["MINT"] = position
            # Paper still closes at entry_ts + horizon, not signal_ts + horizon.
            lane.close_due(10_055_000)
            self.assertIn("MINT", lane.positions)

    def test_stop_loss_exits_on_fresh_mark_before_horizon(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_stop_loss_pct=0.40)
            position = self._position(
                entry_px=1e-6,
                last_px=0.60e-6,
                last_ts=10_001_000,
            )
            lane.positions["MINT"] = position
            order = self._exit_order()
            fake = _FakeLiveExecutor(
                exit_order=order,
                exit_fill=_fill_for(order, confirmed_at_ms=10_001_100),
            )
            lane.live = fake  # type: ignore[assignment]

            lane.close_due(10_001_000)
            await asyncio.sleep(0.1)

            self.assertEqual(fake.executed, ["exit"])
            self.assertEqual(lane.positions, {})
            self.assertEqual(len(lane.trades), 1)
            self.assertEqual(lane.trades[0]["exit_reason"], "stop_loss")
            self.assertEqual(position.exit_trigger_ts, 10_001_000)
            self.assertEqual(position.exit_trigger_reason, "stop_loss")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_stop_loss_ignores_a_stale_mark(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp, live_stop_loss_pct=0.40)
            lane.config.freshness_ms = 10_000
            position = self._position(
                entry_ts=10_000_000,
                last_px=0.50e-6,
                last_ts=10_000_000,
            )
            lane.positions["MINT"] = position
            fake = _FakeLiveExecutor(exit_order=self._exit_order())
            lane.live = fake  # type: ignore[assignment]

            # Before the 60 s horizon, but the mark is 20 s old (> 10 s).
            lane.close_due(10_020_000)
            await asyncio.sleep(0.05)

            self.assertEqual(fake.executed, [])
            self.assertIsNone(position.exit_trigger_ts)
            self.assertIn("MINT", lane.positions)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_stop_loss_is_off_by_default(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            position = self._position(
                last_px=0.10e-6,
                last_ts=10_001_000,
            )
            lane.positions["MINT"] = position
            fake = _FakeLiveExecutor(exit_order=self._exit_order())
            lane.live = fake  # type: ignore[assignment]

            lane.close_due(10_001_000)
            await asyncio.sleep(0.05)

            self.assertEqual(fake.executed, [])
            self.assertIsNone(position.exit_trigger_ts)
            self.assertIn("MINT", lane.positions)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_stop_loss_threshold_and_freshness_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_stop_loss_pct=0.40)
            lane.config.freshness_ms = 1_000
            position = self._position(
                entry_px=1e-6,
                last_px=0.60e-6,
                last_ts=10_001_000,
            )
            # Exactly -40% triggers; one tick above the threshold does not.
            self.assertTrue(lane._live_stop_loss_due(position, 10_001_000))
            position.last_px = 0.61e-6
            self.assertFalse(lane._live_stop_loss_due(position, 10_001_000))
            # A mark exactly freshness_ms old is still fresh; 1 ms stale is not.
            position.last_px = 0.60e-6
            self.assertTrue(lane._live_stop_loss_due(position, 10_002_000))
            self.assertFalse(lane._live_stop_loss_due(position, 10_002_001))

    def test_stop_loss_is_ignored_in_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(
                    run_dir=Path(tmp),
                    record_filters=False,
                    live_stop_loss_pct=0.40,
                ),
                {},
            )
            position = self._position(
                entry_ts=10_000_000,
                last_px=0.50e-6,
                last_ts=10_001_000,
                live=False,
            )
            lane.positions["MINT"] = position
            lane.close_due(10_001_000)
            self.assertIsNone(position.exit_trigger_ts)
            self.assertIn("MINT", lane.positions)

    def test_summary_records_live_risk_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(
                tmp,
                live_stop_loss_pct=0.40,
                live_max_entry_premium_pct=0.50,
            )
            lane.write_summary(force=True)
            payload = json.loads(
                (Path(tmp) / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["config"]["live_stop_loss_pct"], 0.40)
            self.assertEqual(
                payload["config"]["live_max_entry_premium_pct"], 0.50
            )

    def test_stop_loss_latch_survives_rebound_and_failed_exit(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_stop_loss_pct=0.40,
                live_close_retry_s=0.0,
            )
            position = self._position(
                entry_px=1e-6,
                last_px=0.55e-6,
                last_ts=10_001_000,
            )
            lane.positions["MINT"] = position
            fake = _FakeLiveExecutor(
                exit_order=LiveExecutionError(
                    "quote_not_ready", "temporary route outage"
                )
            )
            lane.live = fake  # type: ignore[assignment]

            lane.close_due(10_001_000)
            await asyncio.sleep(0.1)
            self.assertIn("MINT", lane.positions)
            self.assertEqual(lane.trades, [])
            self.assertEqual(lane.skips["live_exit_prepare_failed"], 1)
            self.assertEqual(position.exit_trigger_ts, 10_001_000)
            self.assertEqual(position.exit_trigger_reason, "stop_loss")

            # A rebound print above the entry must not cancel the latched
            # stop-loss retry.
            position.last_px = 1.5e-6
            position.last_ts = 10_002_000
            order = self._exit_order()
            fake.exit_order = order  # type: ignore[assignment]
            fake.exit_fill = _fill_for(order, confirmed_at_ms=10_002_100)
            lane.close_due(10_002_000)
            await asyncio.sleep(0.1)

            self.assertEqual(position.exit_attempts, 2)
            self.assertEqual(lane.positions, {})
            self.assertEqual(len(lane.trades), 1)
            self.assertEqual(lane.trades[0]["exit_reason"], "stop_loss")
            self.assertEqual(position.exit_trigger_ts, 10_001_000)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_latched_stop_loss_persists_and_schedules_after_restart(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp,
                live_stop_loss_pct=0.40,
                live_close_retry_s=0.0,
            )
            position = self._position(
                entry_px=1e-6,
                last_px=0.55e-6,
                last_ts=10_001_000,
            )
            lane.positions["MINT"] = position
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                exit_order=LiveExecutionError(
                    "quote_not_ready", "temporary route outage"
                )
            )
            lane.close_due(10_001_000)
            await asyncio.sleep(0.1)
            self.assertIn("MINT", lane.positions)

            restored = _live_lane(
                tmp,
                live_stop_loss_pct=0.40,
                live_close_retry_s=0.0,
            )
            restored.load_state(now_ms=10_002_000)
            recovered = restored.positions["MINT"]
            self.assertEqual(recovered.exit_trigger_ts, 10_001_000)
            self.assertEqual(recovered.exit_trigger_reason, "stop_loss")
            # A rebound mark beyond the horizon is irrelevant to the latched
            # trigger; startup must still schedule the exit.
            recovered.last_px = 1.5e-6
            recovered.last_ts = 10_001_500
            order = self._exit_order()
            fake = _FakeLiveExecutor(
                exit_order=order,
                exit_fill=_fill_for(order, confirmed_at_ms=10_002_100),
            )
            restored.live = fake  # type: ignore[assignment]

            restored._schedule_startup_live_exits(10_002_000)
            await asyncio.sleep(0.1)

            self.assertEqual(fake.executed, ["exit"])
            self.assertEqual(restored.positions, {})
            self.assertEqual(len(restored.trades), 1)
            self.assertEqual(restored.trades[0]["exit_reason"], "stop_loss")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_close_message_labels_live_risk_exits(self) -> None:
        stats = {
            "closed": 1,
            "pnl_sol": -0.02,
            "win_rate": 0.0,
            "median_return": -0.4,
        }
        for reason, label in (
            ("stop_loss", "Stop loss"),
            ("stop", "Shutdown"),
        ):
            with self.subTest(reason=reason):
                trade = {
                    "mint": "MINT",
                    "pool": "pump-amm",
                    "exit_reason": reason,
                    "return_pct": -0.4,
                    "pnl_sol": -0.02,
                    "entry_ts": 10_000_000,
                    "exit_ts": 10_010_000,
                    "liquidity_sol": 40.0,
                }
                message = format_close_message(
                    trade, stats=stats, open_count=0
                )
                self.assertIn(label, message)


class LiveAccountingTests(unittest.TestCase):
    """Wallet accounting must separate trade PnL from fees, tips and rent."""

    @staticmethod
    def _open_position() -> Position:
        return Position(
            mint="MINT",
            trigger_ts=1,
            entry_ts=1,
            entry_px=1e-6,
            notional_sol=0.02,
            liquidity_sol=40.0,
            pool="pump-amm",
            mcap_sol=200.0,
            delay_ms=0,
            last_px=1e-6,
            last_ts=1,
            quote_mint=WSOL_MINT,
            live=True,
            entry_value_sol=0.02,
            entry_fee_sol=0.0001,
            entry_fee_known=True,
            entry_rent_sol=ATA_RENT_SOL,
            entry_rent_known=True,
        )

    def test_locked_rent_leaves_pnl_but_stays_in_the_wallet_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane._live_starting_balance = 1.0
            lane._started_at = 0
            position = self._open_position()
            lane.positions["MINT"] = position
            self.assertAlmostEqual(
                lane._ledger_balance(), 1.0 - 0.0201 - ATA_RENT_SOL
            )

            lane._record_live_trade(
                position,
                exit_px=1e-6,
                exit_value_sol=0.03,
                exit_signature="sig-exit",
                exit_ts=2,
                reason="horizon",
                exit_fee_sol=0.0001,
                exit_fee_known=True,
                exit_rent_sol=-ATA_RENT_SOL,
                exit_rent_known=True,
            )
            trade = lane.trades[0]
            self.assertAlmostEqual(trade["pnl_sol"], 0.0098)
            self.assertTrue(trade["rent_known"])
            # Rent nets to zero when the account is closed on the exit.
            self.assertAlmostEqual(lane._ledger_balance(), 1.0098)

    def test_rent_that_stays_locked_remains_a_wallet_deduction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane._live_starting_balance = 1.0
            lane._started_at = 0
            position = self._open_position()
            lane._record_live_trade(
                position,
                exit_px=1e-6,
                exit_value_sol=0.03,
                exit_signature="sig-exit",
                exit_ts=2,
                reason="horizon",
                exit_fee_sol=0.0001,
                exit_fee_known=True,
                # The ATA stayed open, so no rent refund.
                exit_rent_sol=0.0,
                exit_rent_known=True,
            )
            self.assertAlmostEqual(lane.trades[0]["pnl_sol"], 0.0098)
            self.assertAlmostEqual(
                lane._ledger_balance(), 1.0 + 0.0098 - ATA_RENT_SOL
            )

    def test_entry_preflight_covers_fees_tip_and_rent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(
                tmp,
                live_priority_fee_lamports=2_000,
                live_jito_tip_lamports=100_000,
            )
            required = lane._live_entry_requirement(0.1)
            self.assertAlmostEqual(
                required, 0.1 + 0.05 + 0.000002 + 0.0001 + 0.000005 + ATA_RENT_SOL
            )
            lane.live = _FakeLiveExecutor(balance=required - 1e-9)
            self.assertFalse(asyncio.run(lane._live_balance_ok(0.1)))
            lane.live.balance = required
            self.assertTrue(asyncio.run(lane._live_balance_ok(0.1)))

    def test_missing_executed_amounts_are_rebuilt_from_chain(self) -> None:
        async def scenario(tmp: str) -> StreamMigrateLane:
            lane = _live_lane(tmp)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                execute_error=LiveExecutionError(
                    "live_missing_executed_amounts",
                    "outputAmountResult missing",
                ),
                reconcile_state="confirmed",
                deltas={
                    "sol_delta": -0.02004428,
                    "token_delta": 500_000_000,
                    "fee_sol": 0.000005,
                    "tip_sol": 0.0,
                    "rent_sol": ATA_RENT_SOL,
                    "rent_known": True,
                },
            )
            fill = await lane._execute_live_prepared(
                _prepared_order(), action="entry", mint="MINT"
            )
            assert fill is not None
            self.assertEqual(fill.quote.source, "solana_confirmed_deltas")
            self.assertAlmostEqual(fill.size, 500.0)
            self.assertAlmostEqual(fill.value_sol, 0.018)
            self.assertAlmostEqual(fill.rent_sol, ATA_RENT_SOL)
            self.assertIsNone(lane.live_blocked_reason)
            return lane

        with tempfile.TemporaryDirectory() as tmp:
            lane = asyncio.run(scenario(tmp))
        self.assertEqual(lane.live.reconciled, ["sig-entry"])  # type: ignore[union-attr]


class IntegrityTests(unittest.TestCase):
    """The sample is only valid if every trade used the same contract."""

    def test_changed_strategy_is_refused_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = dict(run_dir=Path(tmp), record_filters=False)
            StreamMigrateLane(LaneConfig(**base), {}).persist_state()
            changed = StreamMigrateLane(
                LaneConfig(**base, min_first_print_sol=1.0), {}
            )
            with self.assertRaises(SystemExit) as raised:
                changed.load_state(now_ms=1_000_000)
            self.assertIn("min_first_print_sol", str(raised.exception))

    def test_identical_strategy_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            ).persist_state()
            resumed = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            resumed.load_state(now_ms=1_000_000)
            self.assertEqual(resumed.trades, [])

    def test_legacy_state_without_a_fingerprint_still_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "state.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "mode": "paper",
                        "config": {"min_liquidity_sol": 30.0},
                        "positions": [],
                        "stats": {},
                    }
                ),
                encoding="utf-8",
            )
            lane = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            with self.assertLogs("stream_migrate", level="WARNING") as logs:
                lane.load_state(now_ms=1_000_000)
            self.assertTrue(
                any("predates" in line for line in logs.output), logs.output
            )

    def test_first_print_counter_survives_a_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            lane.first_print_accepted = 7
            lane.skips["first_print_too_small"] = 3
            lane.persist_state()
            resumed = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            resumed.load_state(now_ms=1_000_000)
            self.assertEqual(resumed.first_print_accepted, 7)
            self.assertEqual(resumed.skips["first_print_too_small"], 3)

    def test_paper_run_holds_the_run_directory_lock(self) -> None:
        async def scenario(tmp: str) -> dict[str, bool]:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            seen = {"held": False, "blocked": False}

            async def check_lock() -> None:
                seen["held"] = lane._lock_handle is not None
                other = StreamMigrateLane(
                    LaneConfig(run_dir=Path(tmp), record_filters=False), {}
                )
                try:
                    other.acquire_instance_lock()
                except SystemExit:
                    seen["blocked"] = True
                else:
                    other.release_instance_lock()

            lane.start_notifier = check_lock  # type: ignore[method-assign]
            lane.log_banner = lambda: None  # type: ignore[method-assign]
            lane._stop.set()
            await lane.run()
            return seen

        with tempfile.TemporaryDirectory() as tmp:
            seen = asyncio.run(scenario(tmp))
        self.assertTrue(seen["held"])
        self.assertTrue(seen["blocked"])

    def test_changed_quote_config_is_refused_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = dict(run_dir=Path(tmp), record_filters=False)
            StreamMigrateLane(LaneConfig(**base), {}).persist_state()
            changed = StreamMigrateLane(
                LaneConfig(**base, quote_slippage_bps=250), {}
            )
            with self.assertRaises(SystemExit) as raised:
                changed.load_state(now_ms=1_000_000)
            self.assertIn("quote_slippage_bps", str(raised.exception))

    def test_changed_feed_url_is_refused_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = dict(run_dir=Path(tmp), record_filters=False)
            StreamMigrateLane(LaneConfig(**base), {}).persist_state()
            changed = StreamMigrateLane(
                LaneConfig(**base, url="wss://other.invalid"), {}
            )
            with self.assertRaises(SystemExit) as raised:
                changed.load_state(now_ms=1_000_000)
            self.assertIn("url", str(raised.exception))

    def test_changed_live_execution_setting_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _live_lane(tmp).persist_state()
            changed = _live_lane(tmp, live_priority_fee_lamports=5_000)
            with self.assertRaises(SystemExit) as raised:
                changed.load_state(now_ms=1_000_000)
            self.assertIn("live_priority_fee_lamports", str(raised.exception))

    def test_incomplete_live_fingerprint_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane.persist_state()
            path = Path(tmp) / "state.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            del payload["strategy"]["live_jito_tip_lamports"]
            path.write_text(json.dumps(payload), encoding="utf-8")
            resumed = _live_lane(tmp)
            with self.assertRaises(SystemExit) as raised:
                resumed.load_state(now_ms=1_000_000)
            self.assertIn("live_jito_tip_lamports", str(raised.exception))

    def test_missing_state_with_history_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "trades.jsonl").write_text(
                json.dumps({"mint": "MINT", "entry_ts": 1}) + "\n",
                encoding="utf-8",
            )
            lane = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            with self.assertRaises(SystemExit) as raised:
                lane.load_state(now_ms=1_000_000)
            self.assertIn("state.json is missing", str(raised.exception))

    def test_corrupt_state_with_history_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "trades.jsonl").write_text(
                json.dumps({"mint": "MINT", "entry_ts": 1}) + "\n",
                encoding="utf-8",
            )
            (run / "state.json").write_text("{not json", encoding="utf-8")
            lane = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            with self.assertRaises(SystemExit) as raised:
                lane.load_state(now_ms=1_000_000)
            self.assertIn("unreadable", str(raised.exception))

    def test_corrupt_state_without_history_starts_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "state.json").write_text("{not json", encoding="utf-8")
            lane = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            lane.load_state(now_ms=1_000_000)
            self.assertEqual(lane.trades, [])

    def test_legacy_state_with_history_requires_the_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "trades.jsonl").write_text(
                json.dumps(
                    {
                        "mint": "MINT",
                        "entry_ts": 1,
                        "exit_ts": 2,
                        "pnl_sol": 0.01,
                        "return_pct": 1.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "state.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "mode": "paper",
                        "config": {"min_liquidity_sol": 30.0},
                        "positions": [],
                        "stats": {},
                    }
                ),
                encoding="utf-8",
            )
            refused = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            with self.assertRaises(SystemExit):
                refused.load_state(now_ms=1_000_000)

            allowed = StreamMigrateLane(
                LaneConfig(
                    run_dir=run,
                    record_filters=False,
                    allow_legacy_state=True,
                ),
                {},
            )
            allowed.load_state(now_ms=1_000_000)
            self.assertEqual(len(allowed.trades), 1)

    def test_gate_counters_recover_from_a_newer_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            ).persist_state()
            (run / "summary.json").write_text(
                json.dumps(
                    {
                        "stats": {
                            "closed": 1,
                            "first_print_accepted": 12,
                            "skips": {"first_print_too_small": 8},
                        }
                    }
                ),
                encoding="utf-8",
            )
            resumed = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            resumed.load_state(now_ms=1_000_000)
            self.assertEqual(resumed.first_print_accepted, 12)
            self.assertEqual(resumed.skips["first_print_too_small"], 8)

    def test_summary_persists_counters_while_flat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            lane.first_print_accepted = 5
            lane.skips["first_print_too_small"] = 2
            lane.write_summary(force=True)
            payload = json.loads(
                (Path(tmp) / "state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["first_print_accepted"], 5)
            self.assertEqual(payload["skips"]["first_print_too_small"], 2)

    def test_summary_throttle_retries_after_failed_state_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            lane.first_print_accepted = 3
            real_persist = lane.persist_state
            calls = {"n": 0}

            def flaky_persist() -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("disk full")
                real_persist()

            lane.persist_state = flaky_persist  # type: ignore[method-assign]
            with self.assertRaises(OSError):
                lane.write_summary()
            self.assertIsNone(lane._last_summary)
            # The failed tick must not start the 15 s throttle window.
            lane.write_summary()
            self.assertEqual(calls["n"], 2)
            self.assertGreater(lane._last_summary, 0.0)
            payload = json.loads(
                (Path(tmp) / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["stats"]["first_print_accepted"], 3)

    def test_summary_throttle_retries_after_failed_summary_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            from stream_lane import persistence

            real_atomic = persistence.atomic_write_json
            calls = {"n": 0}

            def flaky_atomic(path: Path, payload: object) -> None:
                if path.name == "summary.json":
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise OSError("disk full")
                real_atomic(path, payload)

            with mock.patch(
                "stream_lane.persistence.atomic_write_json",
                side_effect=flaky_atomic,
            ):
                with self.assertRaises(OSError):
                    lane.write_summary()
                self.assertIsNone(lane._last_summary)
                lane.write_summary()
                self.assertEqual(calls["n"], 2)
                self.assertGreater(lane._last_summary, 0.0)
            payload = json.loads(
                (Path(tmp) / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["mode"], "paper")

    def test_failed_forced_summary_invalidates_previous_throttle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = StreamMigrateLane(
                LaneConfig(run_dir=Path(tmp), record_filters=False), {}
            )
            # Establish a recent successful summary write.
            lane.write_summary(force=True)
            self.assertIsNotNone(lane._last_summary)
            lane._last_summary = time.monotonic() - 5.0
            from stream_lane import persistence

            real_atomic = persistence.atomic_write_json
            calls = {"n": 0}

            def flaky_atomic(path: Path, payload: object) -> None:
                if path.name == "summary.json":
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise OSError("disk full")
                real_atomic(path, payload)

            with mock.patch(
                "stream_lane.persistence.atomic_write_json",
                side_effect=flaky_atomic,
            ):
                with self.assertRaises(OSError):
                    lane.write_summary(force=True)
                self.assertIsNone(lane._last_summary)
                # The next normal tick must retry immediately, not wait out the
                # previous successful write's 15 s window.
                lane.write_summary()
                self.assertEqual(calls["n"], 2)
                self.assertGreater(lane._last_summary, 0.0)
                # A successful write still starts a fresh throttle window.
                lane.write_summary()
                self.assertEqual(calls["n"], 2)

    def test_summary_with_candidates_is_history_without_state(self) -> None:
        cases = [
            {"first_print_accepted": 4},
            {"skips": {"first_print_too_small": 2}},
            {"migrations_seen": 3},
            {"quotes_ok": {"entry": 1}},
        ]
        for stats in cases:
            with self.subTest(stats=stats):
                with tempfile.TemporaryDirectory() as tmp:
                    run = Path(tmp)
                    (run / "summary.json").write_text(
                        json.dumps(
                            {"stats": {"closed": 0, "open": 0, **stats}}
                        ),
                        encoding="utf-8",
                    )
                    lane = StreamMigrateLane(
                        LaneConfig(run_dir=run, record_filters=False), {}
                    )
                    with self.assertRaises(SystemExit) as raised:
                        lane.load_state(now_ms=1_000_000)
                    self.assertIn("state.json is missing", str(raised.exception))

    def test_live_fingerprint_includes_signer_and_provider(self) -> None:
        from solders.keypair import Keypair

        key = Keypair()
        env = {
            "LIVE_TRADING_ENABLED": "1",
            "SOLANA_PRIVATE_KEY": str(key),
            "SOLANA_RPC_URL": "https://rpc.invalid",
            "LIVE_MINT_ALLOWLIST": "M1,M2",
            "JUPITER_BASE_URL": "https://jup.invalid",
            "LIVE_HTTP_TIMEOUT_S": "9",
            "LIVE_HTTP_RETRIES": "1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            cfg = LaneConfig(
                run_dir=Path(tmp),
                record_filters=False,
                mode="live",
                live_priority_fee_lamports=2_000,
                live_jito_tip_lamports=0,
            )
            lane = StreamMigrateLane(cfg, env)
            fingerprint = lane.strategy_config()
            self.assertEqual(fingerprint["live_signer"], str(key.pubkey()))
            self.assertEqual(fingerprint["live_allowlist"], ["M1", "M2"])
            self.assertEqual(
                fingerprint["live_base_url"], "https://jup.invalid"
            )
            self.assertEqual(fingerprint["live_timeout_s"], 9.0)
            self.assertEqual(fingerprint["live_retries"], 1)
            lane.persist_state()

            changed_allowlist = StreamMigrateLane(
                cfg, {**env, "LIVE_MINT_ALLOWLIST": "M3"}
            )
            with self.assertRaises(SystemExit) as raised:
                changed_allowlist.load_state(now_ms=1_000_000)
            self.assertIn("live_allowlist", str(raised.exception))

            changed_signer = StreamMigrateLane(
                cfg,
                {
                    **env,
                    "SOLANA_PRIVATE_KEY": str(Keypair()),
                },
            )
            with self.assertRaises(SystemExit) as raised:
                changed_signer.load_state(now_ms=1_000_000)
            self.assertIn("live_signer", str(raised.exception))


    def test_append_trade_failure_keeps_position_for_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = LaneConfig(run_dir=run, record_filters=False)
            lane = StreamMigrateLane(config, {})
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            position = lane.positions["MINT"]
            with mock.patch(
                "stream_lane.persistence.append_jsonl",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    lane._close(position, 2e-6, 1_060_100, "horizon")
            self.assertIn("MINT", lane.positions)
            self.assertEqual(lane.trades, [])
            self.assertNotIn(("MINT", 1_000_100), lane.seen_trades)
            self.assertFalse((run / "trades.jsonl").exists())

            lane._close(position, 2e-6, 1_060_100, "horizon")
            self.assertNotIn("MINT", lane.positions)
            self.assertEqual(len(lane.trades), 1)
            self.assertEqual(
                len(
                    (run / "trades.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ),
                1,
            )

    def test_load_state_dedups_trade_rows_and_skips_corrupt_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = LaneConfig(run_dir=run, record_filters=False)
            StreamMigrateLane(config, {}).persist_state()
            trade = {
                "mint": "MINT",
                "entry_ts": 100,
                "exit_ts": 200,
                "pnl_sol": 1.0,
                "return_pct": 1.0,
            }
            (run / "trades.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(trade),
                        json.dumps(trade),
                        "[]",
                        json.dumps({"mint": "MINT", "entry_ts": "bad"}),
                        '{"torn"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            restored = StreamMigrateLane(config, {})
            restored.load_state(now_ms=1_000)
            self.assertEqual(len(restored.trades), 1)
            self.assertEqual(restored.seen_trades, {("MINT", 100)})
            self.assertAlmostEqual(restored.stats()["pnl_sol"], 1.0)

    def test_stale_position_already_in_trades_is_not_restored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = LaneConfig(run_dir=run, record_filters=False)
            lane = StreamMigrateLane(config, {})
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            lane.persist_state()
            closed = {
                "mint": "MINT",
                "entry_ts": 1_000_100,
                "exit_ts": 1_030_000,
                "pnl_sol": 0.01,
                "return_pct": 0.5,
            }
            (run / "trades.jsonl").write_text(
                json.dumps(closed) + "\n", encoding="utf-8"
            )
            restored = StreamMigrateLane(config, {})
            restored.load_state(now_ms=1_000_200)
            self.assertEqual(restored.positions, {})
            self.assertEqual(len(restored.trades), 1)

    def test_corrupt_utf8_or_non_object_state_with_history_is_refused(self) -> None:
        for raw in (b"\xff\xfe", b"[]"):
            with self.subTest(raw=raw):
                with tempfile.TemporaryDirectory() as tmp:
                    run = Path(tmp)
                    (run / "trades.jsonl").write_text(
                        json.dumps({"mint": "MINT", "entry_ts": 1}) + "\n",
                        encoding="utf-8",
                    )
                    (run / "state.json").write_bytes(raw)
                    lane = StreamMigrateLane(
                        LaneConfig(run_dir=run, record_filters=False), {}
                    )
                    with self.assertRaises(SystemExit) as raised:
                        lane.load_state(now_ms=1_000_000)
                    self.assertIn("unreadable", str(raised.exception))

    def test_malformed_summary_without_state_is_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "summary.json").write_text("[]", encoding="utf-8")
            lane = StreamMigrateLane(
                LaneConfig(run_dir=run, record_filters=False), {}
            )
            with self.assertRaises(SystemExit) as raised:
                lane.load_state(now_ms=1_000_000)
            self.assertIn("state.json is missing", str(raised.exception))

    def test_quote_counters_recover_from_state_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = LaneConfig(run_dir=run, record_filters=False)
            lane = StreamMigrateLane(config, {})
            lane.quote_ok["entry"] = 5
            lane.quote_errors["roundtrip"] = 3
            lane.persist_state()
            (run / "summary.json").write_text(
                json.dumps(
                    {
                        "stats": {
                            "quotes_ok": {"entry": 5, "exit": 7},
                            "quotes_failed": {"roundtrip": 3, "exit": 2},
                        }
                    }
                ),
                encoding="utf-8",
            )
            restored = StreamMigrateLane(config, {})
            restored.load_state(now_ms=1_000)
            self.assertEqual(restored.quote_ok["entry"], 5)
            self.assertEqual(restored.quote_ok["exit"], 7)
            self.assertEqual(restored.quote_errors["roundtrip"], 3)
            self.assertEqual(restored.quote_errors["exit"], 2)

    def test_mark_log_failure_does_not_block_paper_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = LaneConfig(
                run_dir=Path(tmp), record_filters=False, mark_log=True
            )
            lane = StreamMigrateLane(config, {})
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            with mock.patch(
                "stream_lane.quote_handling.append_jsonl",
                side_effect=OSError("disk full"),
            ) as failing:
                lane.close_due(1_060_100)
            self.assertTrue(failing.called)
            self.assertNotIn("MINT", lane.positions)
            self.assertEqual(len(lane.trades), 1)

    def test_live_resume_before_horizon_keeps_entries_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane.handle_raw(json.dumps(migrate()))
            lane._open(lane.pending["MINT"], 1_000_100, 1e-6)
            restored = _live_lane(tmp)
            restored.load_state(now_ms=1_000_200)
            self.assertIn("MINT", restored.positions)
            self.assertEqual(
                restored.live_blocked_reason, "resumed_open_position"
            )

    def test_recovered_confirmed_exit_does_not_double_count_balance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            lane = _live_lane(tmp)
            lane.handle_raw(json.dumps(migrate()))
            lane._open(lane.pending["MINT"], 1_000_100, 1e-6)
            restored = _live_lane(tmp)
            restored._live_balance = 0.98
            restored._live_starting_balance = 0.98
            restored._started_at = 5_000_000
            restored.load_state(now_ms=5_000_000)
            with (run / "intents.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "event": "confirmed",
                            "intent_id": "exit-1",
                            "action": "exit",
                            "mint": "MINT",
                            "signature": "sig-exit",
                            "price_sol": 2e-6,
                            "value_sol": 0.03,
                            "fee_sol": 0.0,
                            "fee_known": True,
                            "rent_sol": 0.0,
                            "rent_known": True,
                            "at": 1_000_200,
                        }
                    )
                    + "\n"
                )
            restored.recover_live_intents()
            self.assertEqual(restored.positions, {})
            self.assertEqual(len(restored.trades), 1)
            self.assertEqual(
                restored.trades[0]["exit_signature"], "sig-exit"
            )
            self.assertAlmostEqual(restored._live_balance or 0.0, 0.98)
            self.assertAlmostEqual(restored._ledger_balance(), 0.98)
            self.assertIsNone(restored.live_blocked_reason)

    def test_recovered_confirmed_entry_and_exit_without_state_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            lane = _live_lane(tmp)
            lane.persist_state()
            rows = [
                {
                    "event": "confirmed",
                    "intent_id": "entry-1",
                    "action": "entry",
                    "mint": "MINT",
                    "signature": "sig-entry",
                    "price_sol": 1e-6,
                    "value_sol": 0.02,
                    "fee_sol": 0.0,
                    "fee_known": True,
                    "rent_sol": 0.0,
                    "rent_known": True,
                    "trigger_ts": 1_000_000,
                    "liquidity_sol": 40.0,
                    "pool": "pump-amm",
                    "quote_mint": WSOL_MINT,
                    "out_amount": 20_000_000,
                    "at": 1_000_100,
                },
                {
                    "event": "confirmed",
                    "intent_id": "exit-1",
                    "action": "exit",
                    "mint": "MINT",
                    "signature": "sig-exit",
                    "price_sol": 2e-6,
                    "value_sol": 0.03,
                    "fee_sol": 0.0,
                    "fee_known": True,
                    "rent_sol": 0.0,
                    "rent_known": True,
                    "at": 1_000_200,
                },
            ]
            (run / "intents.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            restored = _live_lane(tmp)
            restored._live_balance = 0.98
            restored._live_starting_balance = 0.98
            restored._started_at = 5_000_000
            restored.load_state(now_ms=5_000_000)
            restored.recover_live_intents()
            self.assertEqual(restored.positions, {})
            self.assertEqual(len(restored.trades), 1)
            trade = restored.trades[0]
            self.assertEqual(trade["entry_signature"], "sig-entry")
            self.assertEqual(trade["exit_signature"], "sig-exit")
            self.assertAlmostEqual(restored._live_balance or 0.0, 0.98)
            self.assertIsNone(restored.live_blocked_reason)
            # Running recovery again must not duplicate the recovered trade.
            restored.recover_live_intents()
            self.assertEqual(len(restored.trades), 1)

    def test_recover_live_intents_read_failure_blocks_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            (Path(tmp) / "intents.jsonl").write_text("", encoding="utf-8")
            with mock.patch(
                "stream_lane.persistence.read_jsonl",
                side_effect=OSError("disk full"),
            ):
                lane.recover_live_intents()
            self.assertEqual(lane.live_blocked_reason, "intents_unreadable")

    def test_unreadable_intents_blocks_live_exit_retries(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor()
            lane.live = fake  # type: ignore[assignment]
            position = Position(
                mint="MINT",
                trigger_ts=1,
                entry_ts=1,
                entry_px=1e-6,
                notional_sol=0.02,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=200.0,
                delay_ms=0,
                last_px=1e-6,
                last_ts=1,
                quote_mint=WSOL_MINT,
                entry_out_amount=1_000_000_000,
                entry_signature="sig-entry",
                entry_value_sol=0.02,
                live=True,
            )
            lane.positions["MINT"] = position
            (Path(tmp) / "intents.jsonl").write_text("", encoding="utf-8")
            with mock.patch(
                "stream_lane.persistence.read_jsonl",
                side_effect=OSError("disk full"),
            ):
                lane.recover_live_intents()
            self.assertEqual(lane.live_blocked_reason, "intents_unreadable")
            lane._schedule_live_close(position)
            self.assertEqual(lane._live_close_tasks, set())
            await lane._close_on_stop()
            self.assertEqual(fake.executed, [])
            self.assertIn("MINT", lane.positions)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_malformed_confirmed_intents_block_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            lane = _live_lane(tmp)
            position = Position(
                mint="MINT",
                trigger_ts=1,
                entry_ts=1,
                entry_px=1e-6,
                notional_sol=0.02,
                liquidity_sol=40.0,
                pool="pump-amm",
                mcap_sol=200.0,
                delay_ms=0,
                last_px=1e-6,
                last_ts=1,
                quote_mint=WSOL_MINT,
                entry_out_amount=1_000_000_000,
                entry_signature="sig-entry",
                entry_value_sol=0.02,
                live=True,
            )
            lane.positions["MINT"] = position
            lane.persist_state()
            rows = [
                {
                    "event": "confirmed",
                    "intent_id": "exit-1",
                    "action": "exit",
                    "mint": "MINT",
                    "signature": "sig-exit",
                    "price_sol": 2e-6,
                    "value_sol": "not-a-number",
                    "at": 1_000_200,
                },
                {
                    "event": "confirmed",
                    "intent_id": "entry-bad",
                    "action": "entry",
                    "mint": "OTHER",
                    "signature": "sig-other",
                    "price_sol": 1e-6,
                    "value_sol": 0.02,
                    "at": "not-a-number",
                },
            ]
            (run / "intents.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            restored = _live_lane(tmp)
            restored.load_state(now_ms=1_000_300)
            restored.recover_live_intents()
            self.assertEqual(
                restored.live_blocked_reason, "unresolved_intents_malformed"
            )
            self.assertIn("MINT", restored.positions)
            self.assertNotIn("OTHER", restored.positions)
            restored._schedule_live_close(restored.positions["MINT"])
            self.assertEqual(restored._live_close_tasks, set())

    def test_wallet_mismatch_block_survives_restart_until_reconciled(self) -> None:
        async def scenario(tmp: str) -> StreamMigrateLane:
            lane = _live_lane(tmp)
            lane.live_blocked_reason = "wallet_mismatch"
            lane.persist_state()
            restored = _live_lane(tmp)
            restored.load_state(now_ms=1_000_200)
            self.assertEqual(restored.live_blocked_reason, "wallet_mismatch")
            self.assertTrue(restored.wallet_mismatch)
            restored.live = _FakeLiveExecutor(balance=1.0)  # type: ignore[assignment]
            restored._live_starting_balance = 1.0
            restored._started_at = 0
            await restored._reconcile_wallet()
            self.assertFalse(restored.wallet_mismatch)
            self.assertIsNone(restored.live_blocked_reason)
            return restored

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))


class LiveRaceTests(unittest.TestCase):
    """A confirmed live buy must be booked even if expiry races it."""

    @staticmethod
    def _pending() -> PendingEntry:
        return PendingEntry(
            mint="MINT",
            trigger_ts=1,
            expires_ts=2,
            liquidity_sol=40.0,
            pool="pump-amm",
            mcap_sol=None,
        )

    def test_in_flight_entry_is_not_expired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            pending = self._pending()
            pending.in_flight = True
            lane.pending[pending.mint] = pending
            lane.expire_pending(now_ms=10_000)
            self.assertIs(lane.pending.get(pending.mint), pending)
            pending.in_flight = False
            lane.expire_pending(now_ms=10_000)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.skips["entry_window_expired"], 1)

    def test_confirmed_fill_books_after_the_pending_disappeared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            prepared = _prepared_order()
            pending = self._pending()
            lane.pending[pending.mint] = pending
            # Simulate the pre-fix race: expiry removes the pending while the
            # broadcast is awaiting, then the confirmed fill returns.
            lane.pending.pop(pending.mint, None)
            fill = _fill_for(prepared)
            lane._open_live(
                pending, entry_ts=pending.trigger_ts, entry_px=1e-6, fill=fill
            )
            self.assertIn(pending.mint, lane.positions)
            self.assertEqual(
                lane.positions[pending.mint].entry_signature, fill.signature
            )
            self.assertEqual(len(lane.prints[pending.mint]), 1)
            # A duplicate callback for the same signature must not reopen it.
            lane._open_live(
                pending, entry_ts=pending.trigger_ts, entry_px=1e-6, fill=fill
            )
            self.assertEqual(len(lane.prints[pending.mint]), 1)

    def test_live_open_notification_reports_routed_quote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            prepared = _prepared_order()
            fill = _fill_for(prepared)
            fill.quote = FillQuote(
                price_sol=prepared.price_sol,
                source="jupiter_live",
                in_amount=prepared.in_amount,
                out_amount=prepared.out_amount,
                price_impact_pct=-0.4,
                router="jupiter",
                latency_ms=120,
                slippage_bps=50,
            )
            messages: list[str] = []
            lane._notify = lambda text, **kwargs: messages.append(text)  # type: ignore[method-assign]
            pending = LiveRaceTests._pending()
            lane._open_live(
                pending, entry_ts=pending.trigger_ts, entry_px=1e-6, fill=fill
            )
            self.assertEqual(len(messages), 1)
            self.assertIn("✅ routed", messages[0])
            self.assertIn("120 ms", messages[0])
            self.assertIn("jupiter", messages[0])
            self.assertIn("50 bps", messages[0])
            self.assertIn("impact -0.40%", messages[0])
            self.assertNotIn("❌ failed", messages[0])

    def test_ambiguous_broadcast_reconciles_its_own_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane.live = _FakeLiveExecutor(  # type: ignore[assignment]
                reconcile_state="confirmed_unverified",
                execute_error=LiveExecutionError(
                    "live_execute_network", "HTTP 502"
                ),
            )
            fill = asyncio.run(
                lane._execute_live_prepared(
                    _prepared_order(), action="entry", mint="MINT"
                )
            )
            self.assertIsNone(fill)
            self.assertEqual(lane.live.reconciled, ["sig-entry"])  # type: ignore[union-attr]
            self.assertEqual(_intents(tmp)[-1]["signature"], "sig-entry")


class BackgroundTaskTests(unittest.TestCase):
    def test_quote_task_releases_the_inflight_slot_on_error(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            pending = LiveRaceTests._pending()
            lane.pending[pending.mint] = pending

            async def boom(*_args: object) -> None:
                raise RuntimeError("quote crashed")

            lane._quoted_open = boom  # type: ignore[assignment]
            lane._begin_quoted_open(pending, 1, 1e-6)
            await asyncio.sleep(0.05)
            self.assertNotIn(pending.mint, lane.quote_inflight)
            self.assertFalse(lane.quote_tasks)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_shutdown_cancels_tracked_rpc_tasks(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            started = asyncio.Event()

            async def forever() -> None:
                started.set()
                await asyncio.sleep(3600)

            task = lane._spawn_rpc(forever())
            await asyncio.wait_for(started.wait(), timeout=1)
            await lane.shutdown()
            self.assertTrue(task.cancelled())
            self.assertFalse(lane._rpc_tasks)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_background_task_exception_is_consumed_and_logged(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)

            async def boom() -> None:
                raise RuntimeError("rpc crashed")

            task = lane._spawn_rpc(boom())
            await asyncio.sleep(0.02)
            self.assertTrue(task.done())
            self.assertIsInstance(task.exception(), RuntimeError)
            self.assertFalse(lane._rpc_tasks)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))


class LiveHardeningTests(unittest.TestCase):
    """Live errors are normalized and never leak out of lane tasks."""

    @staticmethod
    def _position() -> Position:
        return Position(
            mint="MINT",
            trigger_ts=1,
            entry_ts=1,
            entry_px=1e-6,
            notional_sol=0.02,
            liquidity_sol=40.0,
            pool="pump-amm",
            mcap_sol=200.0,
            delay_ms=0,
            last_px=1e-6,
            last_ts=1,
            quote_mint=WSOL_MINT,
            entry_out_amount=1_000_000_000,
            entry_signature="sig-entry",
            entry_value_sol=0.02,
            live=True,
        )

    def test_balance_helpers_catch_unexpected_errors(self) -> None:
        class _BrokenBalance(_FakeLiveExecutor):
            async def sol_balance(self) -> float:
                raise RuntimeError("rpc socket exploded")

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane.live = _BrokenBalance()  # type: ignore[assignment]
            self.assertFalse(await lane._live_balance_ok(0.02))
            await lane._refresh_live_balance()
            await lane._reconcile_wallet()
            self.assertIsNone(lane._live_balance)
            self.assertFalse(lane.wallet_mismatch)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_prepare_unexpected_error_is_a_skip_not_a_crash(self) -> None:
        class _BrokenPrepare(_FakeLiveExecutor):
            async def prepare_buy(
                self, mint: str, notional_sol: float, **_kwargs: object
            ):
                raise RuntimeError("prepare crashed")

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane.live = _BrokenPrepare()  # type: ignore[assignment]
            pending = LiveRaceTests._pending()
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.skips["entry_quote_unavailable"], 1)
            self.assertEqual(lane.positions, {})

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_guard_crash_is_a_skip_not_a_task_exception(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]

            def explode(*_args: object, **_kwargs: object) -> str | None:
                raise RuntimeError("guard exploded")

            lane._entry_quote_rejection = explode  # type: ignore[method-assign]
            pending = LiveRaceTests._pending()
            pending.accepted_ts = 1
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.skips["entry_quote_invalid"], 1)
            self.assertEqual(lane.positions, {})
            self.assertEqual(fake.executed, [])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_malformed_daily_pnl_rows_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            now = int(time.time() * 1000)
            lane.trades = [
                {"live": True, "exit_ts": now, "pnl_sol": "not-a-number"},
                {"live": True, "exit_ts": now, "pnl_sol": 0.25},
                {"live": False, "exit_ts": now, "pnl_sol": -1.0},
            ]
            self.assertAlmostEqual(lane._live_daily_pnl(), 0.25)

    def test_invalid_exit_amount_keeps_the_position_and_skips(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            position = self._position()
            position.entry_out_amount = "not-a-number"  # type: ignore[assignment]
            lane.positions[position.mint] = position
            fake = _FakeLiveExecutor(
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                )
            )
            lane.live = fake  # type: ignore[assignment]
            await lane._close_live(position)
            self.assertIs(lane.positions.get(position.mint), position)
            self.assertEqual(lane.skips["live_exit_bad_amount"], 1)
            self.assertEqual(fake.executed, [])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_execution_backstop_blocks_and_drops_pending(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]

            async def explode(*_args: object, **_kwargs: object):
                raise RuntimeError("execution exploded")

            lane._execute_live_prepared = explode  # type: ignore[method-assign]
            pending = LiveRaceTests._pending()
            pending.accepted_ts = 1
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(
                lane.live_blocked_reason, "unresolved_live_execute_error"
            )
            self.assertEqual(lane.skips["live_execute_error"], 1)
            self.assertEqual(fake.executed, [])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_definitive_entry_failure_reports_the_real_reason(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                execute_error=LiveExecutionError(
                    "live_swap_failed",
                    "status=Failed code=15001 error=Slippage tolerance exceeded",
                ),
            )
            lane.live = fake  # type: ignore[assignment]
            pending = LiveRaceTests._pending()
            pending.accepted_ts = 1
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.positions, {})
            self.assertIsNone(lane.live_blocked_reason)
            self.assertEqual(lane.skips["live_swap_failed"], 1)
            self.assertEqual(lane.skips["entry_quote_unavailable"], 0)
            self.assertEqual(fake.reconciled, [])
            intents = _intents(tmp)
            self.assertEqual(
                [row["event"] for row in intents],
                ["prepared", "broadcast", "failed"],
            )
            self.assertEqual(intents[0]["slippage_bps"], 50)
            self.assertEqual(intents[1]["signature"], "sig-entry")
            self.assertEqual(intents[-1]["reason"], "live_swap_failed")
            self.assertIn(
                "Slippage tolerance exceeded", intents[-1]["detail"]
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_record_failure_blocks_entries_and_keeps_fill_out_of_book(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]

            def explode(*_args: object, **_kwargs: object) -> None:
                raise RuntimeError("state write failed")

            lane._open_live = explode  # type: ignore[method-assign]
            pending = LiveRaceTests._pending()
            pending.accepted_ts = 1
            lane.pending[pending.mint] = pending
            await lane._quoted_open_live(pending, 1_000_100, 1e-6)
            self.assertNotIn(pending.mint, lane.pending)
            self.assertEqual(lane.positions, {})
            self.assertEqual(
                lane.live_blocked_reason, "live_entry_record_failed"
            )
            self.assertEqual(lane.skips["live_entry_record_failed"], 1)
            self.assertEqual(fake.executed, ["entry"])
            self.assertEqual(_intents(tmp)[-1]["event"], "confirmed")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_unwritable_prepared_intent_prevents_broadcast(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]

            def fail(_row: dict) -> None:
                raise OSError("disk full")

            lane._append_intent = fail  # type: ignore[method-assign]
            fill = await lane._execute_live_prepared(
                _prepared_order(), action="entry", mint="MINT"
            )
            self.assertIsNone(fill)
            self.assertEqual(fake.executed, [])
            self.assertEqual(lane.live_blocked_reason, "live_journal_failed")
            self.assertEqual(_intents(tmp), [])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_journal_callback_failure_is_not_ambiguous(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]
            original_append = lane._append_intent

            def fail_broadcast(row: dict) -> None:
                if row.get("event") == "broadcast":
                    raise OSError("disk full")
                original_append(row)

            lane._append_intent = fail_broadcast  # type: ignore[method-assign]
            fill = await lane._execute_live_prepared(
                _prepared_order(), action="entry", mint="MINT"
            )
            self.assertIsNone(fill)
            self.assertEqual(fake.reconciled, [])
            self.assertEqual(lane.live_blocked_reason, "live_journal_failed")
            events = [row["event"] for row in _intents(tmp)]
            self.assertNotIn("broadcast", events)
            self.assertEqual(events, ["prepared", "failed"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_unexpected_execute_error_after_broadcast_is_reconciled(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(
                entry=_prepared_order(),
                execute_error=RuntimeError("transport exploded"),
            )
            lane.live = fake  # type: ignore[assignment]
            fill = await lane._execute_live_prepared(
                _prepared_order(), action="entry", mint="MINT"
            )
            self.assertIsNone(fill)
            self.assertEqual(fake.executed, ["entry"])
            self.assertEqual(fake.reconciled, ["sig-entry"])
            self.assertEqual(
                lane.live_blocked_reason,
                "unresolved_live_execute_unexpected",
            )
            last = _intents(tmp)[-1]
            self.assertEqual(last["event"], "unknown")
            self.assertEqual(last["reason"], "live_execute_unexpected")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_fee_lookup_failure_after_confirmed_fill_keeps_fill(self) -> None:
        class _BrokenFeeExecutor(_FakeLiveExecutor):
            async def transaction_deltas(self, signature, mint):
                raise RuntimeError("rpc failed")

            async def transaction_fee(self, signature):
                raise RuntimeError("rpc failed")

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _BrokenFeeExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]
            fill = await lane._execute_live_prepared(
                _prepared_order(), action="entry", mint="MINT"
            )
            self.assertIsNotNone(fill)
            assert fill is not None
            self.assertFalse(fill.fee_known)
            self.assertIsNone(lane.live_blocked_reason)
            self.assertEqual(_intents(tmp)[-1]["event"], "confirmed")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_confirmed_fill_journal_failure_still_returns_fill_and_blocks(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _FakeLiveExecutor(entry=_prepared_order())
            lane.live = fake  # type: ignore[assignment]
            original_append = lane._append_intent

            def fail_confirmed(row: dict) -> None:
                if row.get("event") == "confirmed":
                    raise OSError("disk full")
                original_append(row)

            lane._append_intent = fail_confirmed  # type: ignore[method-assign]
            fill = await lane._execute_live_prepared(
                _prepared_order(), action="entry", mint="MINT"
            )
            self.assertIsNotNone(fill)
            self.assertEqual(lane.live_blocked_reason, "live_journal_failed")
            events = [row["event"] for row in _intents(tmp)]
            self.assertEqual(events, ["prepared", "broadcast"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_live_exit_unexpected_prepare_or_execute_keeps_position(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            position = self._position()
            lane.positions[position.mint] = position
            fake = _FakeLiveExecutor(
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                )
            )
            lane.live = fake  # type: ignore[assignment]

            async def broken_prepare(*_args: object, **_kwargs: object):
                raise RuntimeError("prepare exploded")

            fake.prepare_sell_raw = broken_prepare  # type: ignore[method-assign]
            await lane._close_live(position)
            self.assertIs(lane.positions.get(position.mint), position)
            self.assertEqual(lane.skips["live_exit_prepare_failed"], 1)
            self.assertEqual(fake.executed, [])

            async def broken_execute(*_args: object, **_kwargs: object):
                raise RuntimeError("execute exploded")

            fake.prepare_sell_raw = (  # type: ignore[method-assign]
                _FakeLiveExecutor.prepare_sell_raw.__get__(fake)
            )
            lane._execute_live_prepared = (  # type: ignore[method-assign]
                broken_execute
            )
            position.exit_last_attempt_ms = 0
            await lane._close_live(position)
            self.assertIs(lane.positions.get(position.mint), position)
            self.assertEqual(lane.skips["live_exit_execute_failed"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_live_exit_persist_failure_still_sells_and_records(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            position = self._position()
            lane.positions[position.mint] = position
            fake = _FakeLiveExecutor(
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                )
            )
            lane.live = fake  # type: ignore[assignment]
            original_persist = lane.persist_state
            calls = {"n": 0}

            def flaky_persist() -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("disk full")
                original_persist()

            lane.persist_state = flaky_persist  # type: ignore[method-assign]
            await lane._close_live(position)
            self.assertEqual(fake.executed, ["exit"])
            self.assertNotIn(position.mint, lane.positions)
            self.assertEqual(len(lane.trades), 1)
            self.assertEqual(lane.trades[0]["exit_signature"], "sig-exit")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_exit_record_failure_blocks_retry_and_prevents_double_sell(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            position = self._position()
            lane.positions[position.mint] = position
            fake = _FakeLiveExecutor(
                exit_order=_prepared_order(
                    action="exit",
                    side="sell",
                    in_amount=1_000_000_000,
                    out_amount=30_000_000,
                )
            )
            lane.live = fake  # type: ignore[assignment]

            def broken_record(*_args: object, **_kwargs: object) -> None:
                raise RuntimeError("state write failed")

            lane._close_live_position = broken_record  # type: ignore[method-assign]
            await lane._close_live(position)
            self.assertIs(lane.positions.get(position.mint), position)
            self.assertEqual(
                lane.live_blocked_reason, "unresolved_live_exit_record"
            )
            self.assertEqual(fake.executed, ["exit"])
            # The unresolved prefix blocks a scheduled retry.
            lane._schedule_live_close(position)
            self.assertEqual(lane._live_close_tasks, set())
            self.assertEqual(fake.executed, ["exit"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_reclaim_journal_failure_does_not_crash_task(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(
                tmp, live_reclaim_ata_rent=True
            )
            result = CloseResult(
                mint=AtaReclaimTests.MINT,
                state="closed",
                signature="SIG",
                slot=42,
                fee_sol=NETWORK_FEE_SOL,
                refund_sol=ATA_RENT_SOL,
                net_sol=ATA_RENT_SOL - NETWORK_FEE_SOL,
            )

            async def fake_close(mint: str, *, timeout_s: float = 30.0):
                return result

            lane.live.close_account_and_confirm = fake_close  # type: ignore[method-assign]

            def fail(_row: dict) -> None:
                raise OSError("disk full")

            lane._append_intent = fail  # type: ignore[method-assign]
            lane._schedule_live_reclaim(AtaReclaimTests.MINT, 1.0)
            await asyncio.gather(*list(lane._reclaim_handles))
            self.assertEqual(lane._reclaim_tasks, set())

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_run_converts_startup_failures_to_clean_system_exit(self) -> None:
        class _BrokenBalance(_FakeLiveExecutor):
            async def sol_balance(self) -> float:
                raise RuntimeError("rpc down")

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane.live = _BrokenBalance()  # type: ignore[assignment]
            with self.assertRaises(SystemExit) as raised:
                await lane.run()
            self.assertIn("live startup balance check failed", str(raised.exception))
            self.assertIn("RuntimeError: rpc down", str(raised.exception))
            self.assertIsNone(lane._lock_handle)

            lane2 = _live_lane(tmp)
            lane2.live = _FakeLiveExecutor(balance=1.0)  # type: ignore[assignment]

            def broken_recover() -> None:
                raise RuntimeError("intents unreadable")

            lane2.recover_live_intents = broken_recover  # type: ignore[method-assign]
            with self.assertRaises(SystemExit) as raised:
                await lane2.run()
            self.assertIn("live intent recovery failed", str(raised.exception))
            self.assertIn("RuntimeError: intents unreadable", str(raised.exception))
            self.assertIsNone(lane2._lock_handle)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_shutdown_survives_state_write_failure(self) -> None:
        class _ClosableLive(_FakeLiveExecutor):
            def __init__(self) -> None:
                super().__init__()
                self.closed = False

            async def close(self) -> None:
                self.closed = True

        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            fake = _ClosableLive()
            lane.live = fake  # type: ignore[assignment]

            def broken(*_args: object, **_kwargs: object) -> None:
                raise OSError("disk full")

            lane.persist_state = broken  # type: ignore[method-assign]
            lane.write_summary = broken  # type: ignore[method-assign]
            await lane.shutdown()
            self.assertTrue(fake.closed)
            self.assertIsNone(lane._lock_handle)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_tick_loop_survives_summary_io_failure(self) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane.config.tick_ms = 5
            calls = {"n": 0}

            def broken(*_args: object, **_kwargs: object) -> None:
                calls["n"] += 1
                if calls["n"] >= 3:
                    lane._stop.set()
                raise OSError("disk full")

            lane.write_summary = broken  # type: ignore[method-assign]
            await asyncio.wait_for(lane.tick_loop(), timeout=2)
            self.assertGreaterEqual(calls["n"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_run_converts_startup_persist_failure_to_clean_system_exit(
        self,
    ) -> None:
        async def scenario(tmp: str) -> None:
            lane = _live_lane(tmp)
            lane.live = _FakeLiveExecutor(balance=1.0)  # type: ignore[assignment]

            def broken(*_args: object, **_kwargs: object) -> None:
                raise OSError("disk full")

            lane.persist_state = broken  # type: ignore[method-assign]
            with self.assertRaises(SystemExit) as raised:
                await lane.run()
            self.assertIn("startup failed", str(raised.exception))
            self.assertIn("disk full", str(raised.exception))
            self.assertIsNone(lane._lock_handle)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_main_clean_exit_for_malformed_env_and_constructor_crash(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "LIVE_TRADING_ENABLED=1\nSOLANA_PRIVATE_KEY=x\n"
                "LIVE_HTTP_TIMEOUT_S=nan\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--mode",
                        "live",
                        "--execute",
                        "--notional-sol",
                        "0.02",
                        "--run-dir",
                        tmp,
                        "--env-file",
                        str(env_file),
                    ]
                )
            self.assertIn("invalid live configuration", str(raised.exception))
            self.assertIn("LIVE_HTTP_TIMEOUT_S", str(raised.exception))

            env_file.write_text("", encoding="utf-8")
            with mock.patch(
                "stream_migrate_lane.StreamMigrateLane",
                side_effect=RuntimeError("constructor exploded"),
            ):
                with self.assertRaises(SystemExit) as raised:
                    main(
                        [
                            "--run-dir",
                            tmp,
                            "--env-file",
                            str(env_file),
                            "--no-notify",
                            "--status-every-s",
                            "0",
                        ]
                    )
            self.assertIn("startup failed", str(raised.exception))
            self.assertIn("constructor exploded", str(raised.exception))


class CliValidationTests(unittest.TestCase):
    def test_rejects_unusable_ranges(self) -> None:
        cases = [
            ["--horizon-s", "0"],
            ["--tick-ms", "0"],
            ["--entry-window-ms", "0"],
            ["--max-open", "0"],
            ["--fee", "1.5"],
            ["--min-notional-sol", "0"],
            ["--min-first-print-sol", "-1"],
            ["--min-liquidity-sol", "-1"],
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(SystemExit):
                        main(
                            [
                                "--run-dir",
                                tmp,
                                "--no-notify",
                                "--status-every-s",
                                "0",
                                *extra,
                            ]
                        )


class EnvironmentFeeTests(unittest.TestCase):
    """Fees resolved from .env must drive safety maths and the fingerprint."""

    ENV = {
        "LIVE_PRIORITY_FEE_LAMPORTS": "1000000",
        "LIVE_JITO_TIP_LAMPORTS": "2000000",
        "SOLANA_RPC_URL": "https://rpc.example.invalid/secret-key",
    }

    def test_entry_requirement_uses_resolved_environment_fees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane_with_env(tmp, dict(self.ENV))
            expected = (
                0.1
                + 0.05
                + 0.001
                + 0.002
                + NETWORK_FEE_SOL
                + ATA_RENT_SOL
            )
            self.assertAlmostEqual(lane._live_entry_requirement(0.1), expected)
            # The raw CLI fields stay None; the effective values do not.
            self.assertIsNone(lane.config.live_priority_fee_lamports)
            self.assertEqual(
                lane._effective_priority_fee_lamports(), 1_000_000
            )
            self.assertEqual(lane._effective_jito_tip_lamports(), 2_000_000)

    def test_environment_fees_are_fingerprinted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane_with_env(tmp, dict(self.ENV))
            frozen = lane.strategy_config()
            self.assertEqual(frozen["live_priority_fee_lamports"], 1_000_000)
            self.assertEqual(frozen["live_jito_tip_lamports"], 2_000_000)
            self.assertEqual(
                frozen["live_rpc_url_sha256"],
                hashlib.sha256(
                    self.ENV["SOLANA_RPC_URL"].encode("utf-8")
                ).hexdigest(),
            )
            # The secret-bearing URL itself must never reach state.json.
            self.assertNotIn(
                "secret-key", json.dumps(frozen, sort_keys=True)
            )

    def test_a_changed_rpc_endpoint_changes_the_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = _live_lane_with_env(tmp, dict(self.ENV))
            other = dict(self.ENV)
            other["SOLANA_RPC_URL"] = "https://other.example.invalid/key"
            second = _live_lane_with_env(tmp, other)
            self.assertNotEqual(
                first.strategy_config()["live_rpc_url_sha256"],
                second.strategy_config()["live_rpc_url_sha256"],
            )

    def test_cli_fee_still_wins_over_the_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane_with_env(
                tmp,
                dict(self.ENV),
                live_priority_fee_lamports=0,
                live_jito_tip_lamports=0,
            )
            self.assertEqual(lane._effective_priority_fee_lamports(), 0)
            self.assertEqual(lane._effective_jito_tip_lamports(), 0)

    def test_main_rejects_environment_fees_over_the_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "LIVE_TRADING_ENABLED=1",
                        "LIVE_PRIORITY_FEE_LAMPORTS=1000000",
                        "LIVE_JITO_TIP_LAMPORTS=2000000",
                        f"SOLANA_PRIVATE_KEY={'1' * 64}",
                        "SOLANA_RPC_URL=https://rpc.example.invalid/key",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--mode",
                        "live",
                        "--execute",
                        "--run-dir",
                        str(Path(tmp) / "run"),
                        "--env-file",
                        str(env_file),
                        "--notional-sol",
                        "0.02",
                        "--live-max-fee-sol",
                        "0.002",
                    ]
                )
            self.assertIn("exceeds --live-max-fee-sol", str(raised.exception))


class CanaryPresetTests(unittest.TestCase):
    """--preset canary-v8 must match the preregistration exactly."""

    @staticmethod
    def _args(*extra: str):
        return build_parser().parse_args(
            [
                "--preset",
                "canary-v8",
                "--run-dir",
                "/tmp/canary",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
                *extra,
            ]
        )

    def test_canary_preset_matches_preregistration(self) -> None:
        self.assertEqual(CANARY_V8["mode"], "live")
        self.assertEqual(CANARY_V8["min_liquidity_sol"], 30.0)
        self.assertEqual(CANARY_V8["allowed_pools"], frozenset({"pump-amm"}))
        self.assertEqual(CANARY_V8["horizon_s"], 30.0)
        self.assertEqual(CANARY_V8["entry_deadline_ms"], 150)
        self.assertEqual(CANARY_V8["min_first_print_sol"], 0.5)
        self.assertEqual(CANARY_V8["max_first_print_sol"], 0.0)
        self.assertEqual(CANARY_V8["notional_sol"], 0.1)
        self.assertEqual(CANARY_V8["max_open"], 1)
        self.assertEqual(CANARY_V8["max_entry_price_impact_pct"], 25.0)
        self.assertEqual(CANARY_V8["max_entry_price_gap"], 3.0)
        # Amendment 1 (2026-12-14, no fills): the aggregator impact field is
        # dead on fresh pump-amm mints, so the canary guards on the price gap.
        self.assertEqual(CANARY_V8["entry_impact_source"], "price")
        self.assertEqual(CANARY_V8["live_max_notional_sol"], 0.1)
        self.assertEqual(CANARY_V8["live_max_daily_loss_sol"], 0.15)
        # Safety envelope: these must not be weakenable by a forwarded flag.
        self.assertEqual(CANARY_V8["live_min_sol_reserve"], 0.05)
        self.assertEqual(CANARY_V8["live_wallet_drift_sol"], 0.05)
        self.assertEqual(CANARY_V8["live_reconcile_interval_s"], 300.0)
        self.assertEqual(CANARY_V8["live_close_on_stop"], True)
        self.assertEqual(CANARY_V8["live_stop_close_s"], 30.0)
        self.assertEqual(CANARY_V8["live_close_retry_s"], 5.0)
        self.assertEqual(CANARY_V8["live_reclaim_ata_rent"], False)
        # Frozen off in the original canary: a new preset is required to
        # change its exit or entry-guard rules.
        self.assertEqual(CANARY_V8["live_stop_loss_pct"], 0.0)
        self.assertEqual(CANARY_V8["live_max_entry_premium_pct"], 0.0)
        self.assertEqual(CANARY_V8["live_entry_retry_s"], 0.4)
        self.assertFalse(CANARY_V8["live_exit_from_signal"])

    def test_canary_preset_overwrites_cli_defaults(self) -> None:
        args = self._args()
        apply_preset(args)
        for key, value in CANARY_V8.items():
            self.assertEqual(getattr(args, key), value)
        self.assertEqual(args.run_dir, Path("/tmp/canary"))
        self.assertEqual(args.live_priority_fee_lamports, 2000)
        self.assertEqual(args.live_jito_tip_lamports, 0)

    def test_canary_preset_overrides_weakening_flags(self) -> None:
        args = self._args(
            "--live-reconcile-interval-s", "0", "--no-live-close-on-stop"
        )
        apply_preset(args)
        self.assertEqual(args.live_reconcile_interval_s, 300.0)
        self.assertTrue(args.live_close_on_stop)

    def test_canary_preset_requires_an_explicit_run_dir(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        with self.assertRaises(SystemExit):
            apply_preset(args)

    def test_canary_preset_requires_an_explicit_priority_fee(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8",
                "--run-dir",
                "/tmp/canary",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        with self.assertRaises(SystemExit) as raised:
            apply_preset(args)
        self.assertIn("priority-fee", str(raised.exception))

    def test_canary_preset_requires_an_explicit_tip_policy(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8",
                "--run-dir",
                "/tmp/canary",
                "--live-priority-fee-lamports",
                "2000",
            ]
        )
        with self.assertRaises(SystemExit) as raised:
            apply_preset(args)
        self.assertIn("jito-tip", str(raised.exception))

    def test_canary_preset_does_not_arm_execution(self) -> None:
        args = self._args()
        apply_preset(args)
        self.assertEqual(args.mode, "live")
        self.assertFalse(args.execute)

    def test_live_risk_controls_parse_env_defaults_and_validate(self) -> None:
        args = build_parser(
            {
                "LANE_LIVE_STOP_LOSS_PCT": "0.4",
                "LANE_LIVE_MAX_ENTRY_PREMIUM_PCT": "0.5",
                "LANE_LIVE_ENTRY_RETRY_S": "0.15",
                "LANE_LIVE_EXIT_FROM_SIGNAL": "1",
                "LANE_LIVE_EXIT_RETRY_S": "0.5",
                "LANE_LIVE_EXIT_SLIPPAGE_ESCALATION": "1",
            }
        ).parse_args([])
        self.assertAlmostEqual(args.live_stop_loss_pct, 0.4)
        self.assertAlmostEqual(args.live_max_entry_premium_pct, 0.5)
        self.assertAlmostEqual(args.live_entry_retry_s, 0.15)
        self.assertTrue(args.live_exit_from_signal)
        self.assertAlmostEqual(args.live_exit_retry_s, 0.5)
        self.assertTrue(args.live_exit_slippage_escalation)

        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("LIVE_TRADING_ENABLED=1\n", encoding="utf-8")
            base = [
                "--mode",
                "live",
                "--execute",
                "--env-file",
                str(env),
                "--run-dir",
                str(Path(tmp) / "run"),
                "--notional-sol",
                "0.02",
                "--no-notify",
            ]
            for extra in (
                ["--live-stop-loss-pct", "-0.01"],
                ["--live-stop-loss-pct", "1.0"],
                ["--live-max-entry-premium-pct", "-0.01"],
                ["--live-entry-retry-s", "0"],
                ["--live-entry-retry-s", "-0.1"],
                ["--live-exit-retry-s", "-0.1"],
            ):
                with self.subTest(extra=extra):
                    with self.assertRaises(SystemExit) as raised:
                        main(base + extra)
                    self.assertIn("live-", str(raised.exception))

    def test_live_fee_budget_is_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("LIVE_TRADING_ENABLED=1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--mode",
                        "live",
                        "--execute",
                        "--env-file",
                        str(env),
                        "--run-dir",
                        tmp,
                        "--notional-sol",
                        "0.02",
                        "--live-max-notional-sol",
                        "0.02",
                        "--live-priority-fee-lamports",
                        "3000000",
                        "--live-jito-tip-lamports",
                        "0",
                        "--live-max-fee-sol",
                        "0.0025",
                        "--no-notify",
                    ]
                )
            self.assertIn("live-max-fee-sol", str(raised.exception))

    def test_printcap10_preset_matches_preregistration(self) -> None:
        overrides = {
            "max_first_print_sol": 10.0,
            "live_reclaim_ata_rent": True,
            "live_stop_loss_pct": 0.40,
            "live_max_entry_premium_pct": 0.50,
        }
        for key, value in CANARY_V8.items():
            if key in overrides:
                continue
            self.assertEqual(
                CANARY_V8_PRINTCAP10[key], value, f"unexpected drift in {key}"
            )
        for key, value in overrides.items():
            self.assertEqual(CANARY_V8_PRINTCAP10[key], value)
        self.assertEqual(
            set(CANARY_V8_PRINTCAP10), set(CANARY_V8)
        )

    def test_printcap10_preset_overrides_cli_and_weakening_flags(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10",
                "--run-dir",
                "/tmp/canary-printcap10",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
                "--max-first-print-sol",
                "0",
                "--no-live-reclaim-ata-rent",
                "--live-stop-loss-pct",
                "0",
                "--live-max-entry-premium-pct",
                "0",
            ]
        )
        apply_preset(args)
        for key, value in CANARY_V8_PRINTCAP10.items():
            self.assertEqual(getattr(args, key), value)
        self.assertEqual(args.run_dir, Path("/tmp/canary-printcap10"))
        self.assertEqual(args.live_priority_fee_lamports, 2000)
        self.assertEqual(args.live_jito_tip_lamports, 0)
        self.assertFalse(args.execute)

    def test_printcap10_preset_requires_run_dir_and_explicit_fees(self) -> None:
        cases = [
            [
                "--preset",
                "canary-v8-printcap10",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ],
            [
                "--preset",
                "canary-v8-printcap10",
                "--run-dir",
                "/tmp/canary-printcap10",
                "--live-jito-tip-lamports",
                "0",
            ],
            [
                "--preset",
                "canary-v8-printcap10",
                "--run-dir",
                "/tmp/canary-printcap10",
                "--live-priority-fee-lamports",
                "2000",
            ],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                args = build_parser().parse_args(argv)
                with self.assertRaises(SystemExit):
                    apply_preset(args)

    def test_printcap10_preset_freezes_the_new_risk_fingerprint(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10",
                "--run-dir",
                "/tmp/canary-printcap10",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        apply_preset(args)
        lane = StreamMigrateLane(lane_config_from_args(args), {})
        config = lane.strategy_config()
        self.assertEqual(config["max_first_print_sol"], 10.0)
        self.assertTrue(config["live_reclaim_ata_rent"])
        self.assertEqual(config["live_stop_loss_pct"], 0.40)
        self.assertEqual(config["live_max_entry_premium_pct"], 0.50)
        self.assertEqual(config["entry_impact_source"], "price")
        self.assertEqual(config["live_max_fee_sol"], 0.0025)
        self.assertEqual(config["live_max_notional_sol"], 0.1)
        self.assertEqual(config["live_max_daily_loss_sol"], 0.15)

    def test_printcap10_small_preset_matches_preregistration(self) -> None:
        overrides = {
            "notional_sol": 0.04,
            "live_max_notional_sol": 0.04,
            "quote_slippage_bps": 500,
            "quote_max_slippage_bps": 1000,
            "live_slippage_bps": 500,
            "live_max_slippage_bps": 1000,
        }
        for key, value in CANARY_V8_PRINTCAP10.items():
            if key in overrides:
                continue
            self.assertEqual(
                CANARY_V8_PRINTCAP10_SMALL[key],
                value,
                f"unexpected drift in {key}",
            )
        for key, value in overrides.items():
            self.assertEqual(CANARY_V8_PRINTCAP10_SMALL[key], value)
        self.assertEqual(
            set(CANARY_V8_PRINTCAP10_SMALL),
            set(CANARY_V8_PRINTCAP10),
        )

    def test_printcap10_small_preset_overrides_cli_and_weakening_flags(
        self,
    ) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small",
                "--run-dir",
                "/tmp/canary-printcap10-small",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
                "--notional-sol",
                "0.1",
                "--live-max-notional-sol",
                "0.1",
                "--live-slippage-bps",
                "50",
                "--live-max-slippage-bps",
                "100",
                "--live-stop-loss-pct",
                "0",
            ]
        )
        apply_preset(args)
        for key, value in CANARY_V8_PRINTCAP10_SMALL.items():
            self.assertEqual(getattr(args, key), value)
        self.assertEqual(
            args.run_dir, Path("/tmp/canary-printcap10-small")
        )
        self.assertEqual(args.live_priority_fee_lamports, 2000)
        self.assertEqual(args.live_jito_tip_lamports, 0)
        self.assertFalse(args.execute)

    def test_printcap10_small_preset_freezes_the_small_fingerprint(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small",
                "--run-dir",
                "/tmp/canary-printcap10-small",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        apply_preset(args)
        lane = StreamMigrateLane(lane_config_from_args(args), {})
        config = lane.strategy_config()
        self.assertEqual(config["notional_sol"], 0.04)
        self.assertEqual(config["live_max_notional_sol"], 0.04)
        self.assertEqual(config["quote_slippage_bps"], 500)
        self.assertEqual(config["quote_max_slippage_bps"], 1000)
        self.assertEqual(config["live_slippage_bps"], 500)
        self.assertEqual(config["live_max_slippage_bps"], 1000)
        self.assertEqual(config["max_first_print_sol"], 10.0)
        self.assertTrue(config["live_reclaim_ata_rent"])
        self.assertEqual(config["live_stop_loss_pct"], 0.40)
        self.assertEqual(config["live_max_entry_premium_pct"], 0.50)
        self.assertEqual(config["live_entry_retry_s"], 0.4)
        self.assertFalse(config["live_exit_from_signal"])
        self.assertEqual(config["entry_impact_source"], "price")

    def test_printcap10_small_v4_preset_matches_preregistration(self) -> None:
        overrides = {
            "live_max_entry_premium_pct": 0.15,
            "live_entry_retry_s": 0.15,
            "live_exit_from_signal": True,
        }
        for key, value in CANARY_V8_PRINTCAP10_SMALL.items():
            if key in overrides:
                continue
            self.assertEqual(
                CANARY_V8_PRINTCAP10_SMALL_V4[key],
                value,
                f"unexpected drift in {key}",
            )
        for key, value in overrides.items():
            self.assertEqual(CANARY_V8_PRINTCAP10_SMALL_V4[key], value)
        self.assertEqual(
            set(CANARY_V8_PRINTCAP10_SMALL_V4),
            set(CANARY_V8_PRINTCAP10_SMALL),
        )

    def test_printcap10_small_v4_preset_overrides_cli_and_weakening_flags(
        self,
    ) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v4",
                "--run-dir",
                "/tmp/canary-printcap10-small-v4",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
                "--live-max-entry-premium-pct",
                "0.50",
                "--live-entry-retry-s",
                "0.4",
                "--no-live-exit-from-signal",
            ]
        )
        apply_preset(args)
        for key, value in CANARY_V8_PRINTCAP10_SMALL_V4.items():
            self.assertEqual(getattr(args, key), value)
        self.assertEqual(
            args.run_dir, Path("/tmp/canary-printcap10-small-v4")
        )
        self.assertFalse(args.execute)

    def test_printcap10_small_v4_preset_freezes_the_v4_fingerprint(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v4",
                "--run-dir",
                "/tmp/canary-printcap10-small-v4",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        apply_preset(args)
        lane = StreamMigrateLane(lane_config_from_args(args), {})
        config = lane.strategy_config()
        self.assertEqual(config["notional_sol"], 0.04)
        self.assertEqual(config["live_max_notional_sol"], 0.04)
        self.assertEqual(config["quote_slippage_bps"], 500)
        self.assertEqual(config["quote_max_slippage_bps"], 1000)
        self.assertEqual(config["live_slippage_bps"], 500)
        self.assertEqual(config["live_max_slippage_bps"], 1000)
        self.assertEqual(config["max_first_print_sol"], 10.0)
        self.assertTrue(config["live_reclaim_ata_rent"])
        self.assertEqual(config["live_stop_loss_pct"], 0.40)
        self.assertEqual(config["live_max_entry_premium_pct"], 0.15)
        self.assertEqual(config["live_entry_retry_s"], 0.15)
        self.assertTrue(config["live_exit_from_signal"])
        self.assertEqual(config["entry_impact_source"], "price")

    def test_printcap10_small_v5_preset_matches_preregistration(self) -> None:
        overrides = {
            "live_exit_retry_s": 0.5,
            "live_exit_slippage_escalation": True,
        }
        for key, value in CANARY_V8_PRINTCAP10_SMALL_V4.items():
            if key in overrides:
                continue
            self.assertEqual(
                CANARY_V8_PRINTCAP10_SMALL_V5[key],
                value,
                f"unexpected drift in {key}",
            )
        for key, value in overrides.items():
            self.assertEqual(CANARY_V8_PRINTCAP10_SMALL_V5[key], value)
        self.assertEqual(
            set(CANARY_V8_PRINTCAP10_SMALL_V5),
            set(CANARY_V8_PRINTCAP10_SMALL_V4),
        )

    def test_printcap10_small_v5_preset_overrides_cli_and_weakening_flags(
        self,
    ) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v5",
                "--run-dir",
                "/tmp/canary-printcap10-small-v5",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
                "--live-exit-retry-s",
                "5",
                "--no-live-exit-slippage-escalation",
            ]
        )
        apply_preset(args)
        for key, value in CANARY_V8_PRINTCAP10_SMALL_V5.items():
            self.assertEqual(getattr(args, key), value)
        self.assertEqual(
            args.run_dir, Path("/tmp/canary-printcap10-small-v5")
        )
        self.assertFalse(args.execute)

    def test_printcap10_small_v5_preset_freezes_the_v5_fingerprint(self) -> None:
        args = build_parser().parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v5",
                "--run-dir",
                "/tmp/canary-printcap10-small-v5",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        apply_preset(args)
        lane = StreamMigrateLane(lane_config_from_args(args), {})
        config = lane.strategy_config()
        self.assertEqual(config["live_max_entry_premium_pct"], 0.15)
        self.assertEqual(config["live_entry_retry_s"], 0.15)
        self.assertTrue(config["live_exit_from_signal"])
        self.assertEqual(config["live_exit_retry_s"], 0.5)
        self.assertTrue(config["live_exit_slippage_escalation"])
        self.assertEqual(config["live_slippage_bps"], 500)
        self.assertEqual(config["live_max_slippage_bps"], 1000)
        self.assertTrue(config["live_reclaim_ata_rent"])
        self.assertEqual(config["live_stop_loss_pct"], 0.40)

    def test_canary_preset_freezes_the_whole_fingerprint(self) -> None:
        """Adding a fingerprint field without pinning it here must fail."""
        args = self._args()
        apply_preset(args)
        lane = StreamMigrateLane(lane_config_from_args(args), {})
        self.assertEqual(
            lane.strategy_config(),
            {
                "url": DEFAULT_URL,
                "min_liquidity_sol": 30.0,
                "allowed_pools": ["pump-amm"],
                "horizon_ms": 30_000,
                "tick_ms": 250,
                "freshness_ms": 60_000,
                "entry_window_ms": 5_000,
                "entry_deadline_ms": 150,
                "min_notional_sol": 0.01,
                "min_first_print_sol": 0.5,
                "max_first_print_sol": 0.0,
                "notional_sol": 0.1,
                "starting_sol": 0.4,
                "fee": 0.0125,
                "max_open": 1,
                "quote_checks": True,
                "entry_quote_required": True,
                "quote_slippage_bps": 50,
                "quote_max_slippage_bps": 100,
                "quote_timeout_s": 8.0,
                "max_entry_price_impact_pct": 25.0,
                "max_entry_price_gap": 3.0,
                "entry_impact_fallback": False,
                "entry_quote_not_ready_retries": 8,
                "entry_impact_source": "price",
                "live_max_notional_sol": 0.1,
                "live_min_sol_reserve": 0.05,
                "live_max_daily_loss_sol": 0.15,
                "live_slippage_bps": 50,
                "live_max_slippage_bps": 100,
                "live_priority_fee_lamports": 2000,
                "live_jito_tip_lamports": 0,
                "live_close_retry_s": 5.0,
                "live_close_on_stop": True,
                "live_stop_close_s": 30.0,
                "live_reclaim_ata_rent": False,
                "live_wallet_drift_sol": 0.05,
                "live_reconcile_interval_s": 300.0,
                "live_max_fee_sol": 0.0025,
                "live_stop_loss_pct": 0.0,
                "live_max_entry_premium_pct": 0.0,
                "live_entry_retry_s": 0.4,
                "live_exit_from_signal": False,
                "live_exit_retry_s": 0.0,
                "live_exit_slippage_escalation": False,
                "live_base_url": DEFAULT_BASE_URL,
                "live_allowlist": [],
                "live_exclude_routers": ["dflow", "okx", "jupiterz"],
                "live_exclude_dexes": ["Pump.fun"],
                "live_allowed_route_labels": ["Pump.fun Amm"],
                "live_timeout_s": 30.0,
                "live_retries": 2,
                "live_signer": None,
                "live_rpc_url_sha256": None,
            },
        )
        self.assertLessEqual(
            set(STRATEGY_KEYS) | set(LIVE_STRATEGY_KEYS),
            set(lane.strategy_config()),
        )


class AtaReclaimTests(unittest.IsolatedAsyncioTestCase):
    """The post-exit rent reclaim is off by default and never touches PnL."""

    MINT = "ReclaimMint111111111111111111111111111111"

    async def _run(self, lane: StreamMigrateLane, result: CloseResult) -> None:
        async def fake_close(mint: str, *, timeout_s: float = 30.0) -> CloseResult:
            self.assertEqual(mint, self.MINT)
            return result

        lane.live.close_account_and_confirm = fake_close  # type: ignore[method-assign]
        lane._schedule_live_reclaim(self.MINT, 1.0)
        self.assertEqual(len(lane._reclaim_handles), 1)
        await asyncio.gather(*list(lane._reclaim_handles))

    async def test_off_by_default_does_not_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            self.assertFalse(lane.config.live_reclaim_ata_rent)
            lane._schedule_live_reclaim(self.MINT, 1.0)
            self.assertEqual(lane._reclaim_tasks, set())
            self.assertEqual(_intents(tmp), [])

    async def test_partial_exit_is_never_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane._schedule_live_reclaim(self.MINT, 0.5)
            self.assertEqual(lane._reclaim_tasks, set())
            self.assertEqual(_intents(tmp), [])

    async def test_closed_exit_journals_the_real_refund(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            result = CloseResult(
                mint=self.MINT,
                state="closed",
                signature="SIG",
                slot=42,
                fee_sol=NETWORK_FEE_SOL,
                refund_sol=ATA_RENT_SOL,
                net_sol=ATA_RENT_SOL - NETWORK_FEE_SOL,
            )
            await self._run(lane, result)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_closed")
            self.assertEqual(row["signature"], "SIG")
            self.assertTrue(row["refund_known"])
            self.assertAlmostEqual(row["refund_sol"], ATA_RENT_SOL, places=9)

    async def test_not_empty_is_journaled_as_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            result = CloseResult(
                mint=self.MINT, state="not_empty", detail="5 raw units"
            )
            await self._run(lane, result)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_close_skipped")
            self.assertEqual(row["state"], "not_empty")
            self.assertFalse(row["refund_known"])

    async def test_failed_close_journals_reason_detail_and_retries_on_restart(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane.trades = [{"mint": self.MINT}]
            result = CloseResult(
                mint=self.MINT,
                state="failed",
                signature="SIG",
                reason="live_rpc_error",
                detail="sendTransaction failed: blockhash expired",
                attempts=3,
            )
            await self._run(lane, result)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_close_failed")
            self.assertEqual(row["state"], "failed")
            self.assertEqual(row["reason"], "live_rpc_error")
            self.assertIn("blockhash expired", row["detail"])
            self.assertEqual(row["attempts"], 3)
            self.assertEqual(lane._pending_reclaim_mints(), [self.MINT])

            closed = CloseResult(
                mint=self.MINT,
                state="closed",
                signature="SIG-OK",
                slot=7,
                fee_sol=NETWORK_FEE_SOL,
                refund_sol=ATA_RENT_SOL,
                net_sol=ATA_RENT_SOL - NETWORK_FEE_SOL,
                attempts=1,
            )
            await self._run(lane, closed)
            self.assertEqual(_intents(tmp)[-1]["event"], "ata_closed")
            self.assertEqual(lane._pending_reclaim_mints(), [])

    async def test_unconfirmed_close_is_failed_and_retried_on_restart(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane.trades = [{"mint": self.MINT}]
            result = CloseResult(
                mint=self.MINT,
                state="unconfirmed",
                signature="SIG",
                detail="not_found",
                reason="live_close_unconfirmed",
                attempts=1,
            )
            await self._run(lane, result)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_close_failed")
            self.assertEqual(row["state"], "unconfirmed")
            self.assertEqual(row["reason"], "live_close_unconfirmed")
            self.assertEqual(row["detail"], "not_found")
            self.assertEqual(lane._pending_reclaim_mints(), [self.MINT])

    async def test_already_closed_and_not_empty_are_terminal_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane.trades = [{"mint": self.MINT}]
            closed = CloseResult(
                mint=self.MINT,
                state="already_closed",
                detail="could not find account",
                reason="live_rpc_error",
                attempts=2,
            )
            await self._run(lane, closed)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_close_skipped")
            self.assertEqual(row["state"], "already_closed")
            self.assertEqual(row["reason"], "live_rpc_error")
            self.assertEqual(row["detail"], "could not find account")
            self.assertEqual(lane._pending_reclaim_mints(), [])

            not_empty = CloseResult(
                mint=self.MINT,
                state="not_empty",
                detail="5 raw units",
                reason="not_empty",
                attempts=1,
            )
            await self._run(lane, not_empty)
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_close_skipped")
            self.assertEqual(row["state"], "not_empty")
            self.assertEqual(row["reason"], "not_empty")
            self.assertEqual(row["detail"], "5 raw units")
            self.assertEqual(lane._pending_reclaim_mints(), [])

    async def test_reclaim_exception_journals_detail_and_retries_on_restart(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane.trades = [{"mint": self.MINT}]

            async def broken_close(mint: str, *, timeout_s: float = 30.0):
                raise LiveExecutionError(
                    "live_rpc_network", "connection reset"
                )

            lane.live.close_account_and_confirm = broken_close  # type: ignore[method-assign]
            lane._schedule_live_reclaim(self.MINT, 1.0)
            await asyncio.gather(*list(lane._reclaim_handles))
            row = _intents(tmp)[-1]
            self.assertEqual(row["event"], "ata_close_failed")
            self.assertEqual(row["state"], "failed")
            self.assertEqual(row["reason"], "live_rpc_network")
            self.assertIn("connection reset", row["detail"])
            self.assertEqual(lane._pending_reclaim_mints(), [self.MINT])

    async def test_legacy_failed_skip_rows_retry_but_terminal_latest_wins(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane.trades = [{"mint": "A"}, {"mint": "B"}]
            rows = [
                # Legacy normal path journaled a failed reclaim as a skip.
                {
                    "event": "ata_close_skipped",
                    "mint": "A",
                    "state": "failed",
                    "detail": "live_rpc_error",
                },
                {
                    "event": "ata_close_skipped",
                    "mint": "B",
                    "state": "unconfirmed",
                    "detail": "not_found",
                },
            ]
            for row in rows:
                lane._append_intent(row)
            self.assertEqual(lane._pending_reclaim_mints(), ["A", "B"])

            # A later confirmed close for A completes it despite the old row.
            lane._append_intent(
                {
                    "event": "ata_closed",
                    "mint": "A",
                    "state": "closed",
                    "signature": "SIG",
                }
            )
            self.assertEqual(lane._pending_reclaim_mints(), ["B"])

    def test_pending_reclaim_skips_done_and_open_mints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp, live_reclaim_ata_rent=True)
            lane.trades = [
                {"mint": "A"},
                {"mint": "B"},
                {"mint": "C"},
                {"mint": "C"},
            ]
            lane.positions = {"B": None}  # type: ignore[dict-item]
            lane._append_intent({"event": "ata_closed", "mint": "A"})
            self.assertEqual(lane._pending_reclaim_mints(), ["C"])

    def test_pending_reclaim_is_empty_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = _live_lane(tmp)
            lane.trades = [{"mint": "A"}]
            self.assertEqual(lane._pending_reclaim_mints(), [])


class DirectRouteMeasurementTests(unittest.TestCase):
    """The paper quote row carries the direct pool quote beside the route."""

    def _lane(self, tmp: str, *, quotes) -> StreamMigrateLane:
        config = LaneConfig(
            run_dir=Path(tmp),
            record_filters=False,
            quote_checks=True,
            entry_quote_required=True,
            quote_timeout_s=0.5,
        )
        lane = StreamMigrateLane(config, {})
        lane.quotes = quotes  # type: ignore[assignment]
        return lane

    def test_entry_quote_records_direct_pool_and_route_edge(self) -> None:
        class Routed:
            async def entry_quote(
                self, mint, notional_sol, reference_price_sol, **kwargs
            ):
                return FillQuote(
                    price_sol=2e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=100_000_000_000,
                    price_impact_pct=-0.5,
                    router="dflow",
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=2e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=100_000_000,
                    router="dflow",
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=Routed())
            raw = migrate(
                poolId="POOL",
                tokensInPool=1_000_000.0,
                quoteInPool=40.0,
                virtualQuoteInPool=0.0,
                poolFeeRate=0.003,
                solRouteFeeRate=0.003,
            )
            lane.handle_raw(json.dumps(raw))
            self.assertIn("MINT", lane._direct_snapshots)
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            await asyncio.sleep(0.15)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            entry = next(row for row in rows if row["kind"] == "entry")
            self.assertTrue(entry["direct"]["ok"])
            self.assertEqual(
                entry["direct"]["source"], "pump-amm-reserves"
            )
            self.assertAlmostEqual(entry["direct"]["fee_rate"], 0.003)
            self.assertIn("route", entry)
            self.assertEqual(entry["route"]["aggregator_router"], "dflow")
            self.assertIn("aggregator_edge_pct", entry["route"])
            self.assertAlmostEqual(
                entry["route"]["aggregator_price_sol"], 2e-6
            )
            self.assertTrue(entry["direct_locked"]["ok"])
            self.assertEqual(entry["direct_locked"]["pool_id"], "POOL")
            self.assertIn("route_locked", entry)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_exit_quote_records_direct_pool_and_route_edge(self) -> None:
        class Routed:
            async def entry_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=2e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=100_000_000_000,
                    router="dflow",
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=2.5e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=300_000_000,
                    router="okx",
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=Routed())
            raw = migrate(
                poolId="POOL",
                tokensInPool=1_000_000.0,
                quoteInPool=40.0,
                virtualQuoteInPool=0.0,
                poolFeeRate=0.003,
                solRouteFeeRate=0.003,
            )
            lane.handle_raw(json.dumps(raw))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            await asyncio.sleep(0.15)
            # In-window selected-pool snapshot for the exit measurement.
            snapshot_event = buy(1_030_000, 2e-6)
            snapshot_event.update(
                {
                    "poolId": "POOL",
                    "pool": "pump-amm",
                    "tokensInPool": 900_000.0,
                    "quoteInPool": 50.0,
                    "virtualQuoteInPool": 0.0,
                    "poolFeeRate": 0.003,
                    "solRouteFeeRate": 0.003,
                }
            )
            lane.handle_raw(json.dumps(snapshot_event))
            lane.close_due(1_060_100)
            await asyncio.sleep(0.15)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            exit_row = next(row for row in rows if row["kind"] == "exit")
            self.assertTrue(exit_row["direct"]["ok"])
            self.assertEqual(
                exit_row["direct"]["source"], "pump-amm-reserves"
            )
            self.assertEqual(exit_row["direct"]["side"], "sell")
            self.assertIn("route", exit_row)
            self.assertEqual(exit_row["route"]["side"], "sell")
            self.assertEqual(
                exit_row["route"]["aggregator_router"], "okx"
            )
            self.assertTrue(exit_row["direct_locked"]["ok"])
            self.assertEqual(exit_row["direct_locked"]["pool_id"], "POOL")
            self.assertEqual(
                exit_row["direct_locked"]["snapshot_ts"], 1_030_000
            )
            self.assertIn("route_locked", exit_row)
            self.assertNotIn("MINT", lane._direct_snapshots)
            self.assertNotIn("MINT", lane._direct_locked_snapshots)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_locked_snapshot_survives_foreign_pool_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = self._lane(tmp, quotes=None)
            lane.handle_raw(
                json.dumps(
                    migrate(
                        poolId="POOL-A",
                        tokensInPool=1_000_000.0,
                        quoteInPool=40.0,
                        virtualQuoteInPool=0.0,
                        poolFeeRate=0.003,
                        solRouteFeeRate=0.003,
                    )
                )
            )
            foreign = buy(1_000_100, 1e-6)
            foreign.update(
                {
                    "poolId": "POOL-B",
                    "pool": "pump-amm",
                    "tokensInPool": 2_000_000.0,
                    "quoteInPool": 80.0,
                    "virtualQuoteInPool": 0.0,
                    "poolFeeRate": 0.003,
                    "solRouteFeeRate": 0.003,
                }
            )
            lane.handle_raw(json.dumps(foreign))
            self.assertEqual(
                lane._direct_snapshots["MINT"].pool_id, "POOL-B"
            )
            self.assertEqual(
                lane._direct_locked_snapshots["MINT"].pool_id, "POOL-A"
            )
            direct = lane._direct_row(
                "MINT", notional_sol=0.1, token_in=None
            )
            locked = lane._direct_row(
                "MINT", notional_sol=0.1, token_in=None, locked=True
            )
            self.assertEqual(direct["pool_id"], "POOL-B")
            self.assertEqual(locked["pool_id"], "POOL-A")
            self.assertNotEqual(
                direct["price_sol"], locked["price_sol"]
            )

    @staticmethod
    def _pool_event(
        ts: int,
        px: float,
        *,
        tokens: float = 1_000_000.0,
        quote: float = 40.0,
    ) -> dict:
        event = buy(ts, px, pool_id="POOL-A")
        event.update(
            {
                "pool": "pump-amm",
                "tokensInPool": tokens,
                "quoteInPool": quote,
                "virtualQuoteInPool": 0.0,
                "poolFeeRate": 0.003,
                "solRouteFeeRate": 0.003,
            }
        )
        return event

    def test_post_horizon_locked_snapshot_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = self._lane(tmp, quotes=None)
            lane.handle_raw(
                json.dumps(
                    migrate(
                        poolId="POOL-A",
                        tokensInPool=1_000_000.0,
                        quoteInPool=40.0,
                        virtualQuoteInPool=0.0,
                        poolFeeRate=0.003,
                        solRouteFeeRate=0.003,
                    )
                )
            )
            lane.handle_raw(
                json.dumps(buy(1_000_100, 1e-6, pool_id="POOL-A"))
            )
            lane.handle_raw(
                json.dumps(
                    self._pool_event(1_030_000, 2e-6, tokens=900_000.0, quote=50.0)
                )
            )
            self.assertEqual(
                lane._direct_locked_snapshots["MINT"].timestamp_ms, 1_030_000
            )
            # Arrives while the position is still open but is timestamped past
            # the 60 s holding horizon.
            lane.handle_raw(
                json.dumps(
                    self._pool_event(
                        1_060_101, 9e-6, tokens=500_000.0, quote=80.0
                    )
                )
            )
            locked = lane._direct_locked_snapshots["MINT"]
            self.assertEqual(locked.timestamp_ms, 1_030_000)
            self.assertEqual(locked.token_reserve, 900_000.0)
            self.assertEqual(locked.quote_reserve, 50.0)
            # The unfiltered direct view still tracks the latest event.
            self.assertEqual(
                lane._direct_snapshots["MINT"].timestamp_ms, 1_060_101
            )

    def test_older_in_window_locked_snapshot_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane = self._lane(tmp, quotes=None)
            lane.handle_raw(
                json.dumps(
                    migrate(
                        poolId="POOL-A",
                        tokensInPool=1_000_000.0,
                        quoteInPool=40.0,
                        virtualQuoteInPool=0.0,
                        poolFeeRate=0.003,
                        solRouteFeeRate=0.003,
                    )
                )
            )
            lane.handle_raw(
                json.dumps(buy(1_000_100, 1e-6, pool_id="POOL-A"))
            )
            lane.handle_raw(
                json.dumps(
                    self._pool_event(1_030_000, 2e-6, tokens=900_000.0, quote=50.0)
                )
            )
            # In-window but older than the stored selected-pool snapshot.
            lane.handle_raw(
                json.dumps(
                    self._pool_event(1_020_000, 1.5e-6, tokens=950_000.0, quote=45.0)
                )
            )
            locked = lane._direct_locked_snapshots["MINT"]
            self.assertEqual(locked.timestamp_ms, 1_030_000)
            self.assertEqual(locked.token_reserve, 900_000.0)
            self.assertEqual(locked.quote_reserve, 50.0)
            self.assertEqual(
                lane._direct_snapshots["MINT"].timestamp_ms, 1_020_000
            )

    def test_migration_snapshot_predating_entry_cannot_be_exit_locked_snapshot(
        self,
    ) -> None:
        class Routed:
            async def entry_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=200_000_000_000,
                    router="dflow",
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=300_000_000,
                    router="okx",
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=Routed())
            lane.handle_raw(
                json.dumps(
                    migrate(
                        poolId="POOL-A",
                        tokensInPool=1_000_000.0,
                        quoteInPool=40.0,
                        virtualQuoteInPool=0.0,
                        poolFeeRate=0.003,
                        solRouteFeeRate=0.003,
                    )
                )
            )
            lane.handle_raw(
                json.dumps(buy(1_000_100, 1e-6, pool_id="POOL-A"))
            )
            await asyncio.sleep(0.15)
            lane.close_due(1_060_100)
            await asyncio.sleep(0.15)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            entry = next(row for row in rows if row["kind"] == "entry")
            self.assertTrue(entry["direct_locked"]["ok"])
            self.assertEqual(
                entry["direct_locked"]["snapshot_ts"], 1_000_000
            )
            exit_row = next(row for row in rows if row["kind"] == "exit")
            self.assertFalse(exit_row["direct_locked"]["ok"])
            self.assertEqual(
                exit_row["direct_locked"]["error"],
                "direct_locked_snapshot_outside_holding_window",
            )
            self.assertFalse(exit_row["direct"]["ok"])
            self.assertNotIn("route_locked", exit_row)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_delayed_quote_cannot_store_post_horizon_locked_snapshot(
        self,
    ) -> None:
        class Delayed:
            def __init__(self) -> None:
                self.entry_started = asyncio.Event()
                self.release = asyncio.Event()

            async def entry_quote(self, *args, **kwargs):
                self.entry_started.set()
                await self.release.wait()
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=200_000_000_000,
                    router="dflow",
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=amount_raw,
                    out_amount=300_000_000,
                    router="okx",
                )

        async def scenario(tmp: str) -> None:
            quotes = Delayed()
            lane = self._lane(tmp, quotes=quotes)
            lane.handle_raw(
                json.dumps(
                    migrate(
                        poolId="POOL-A",
                        tokensInPool=1_000_000.0,
                        quoteInPool=40.0,
                        virtualQuoteInPool=0.0,
                        poolFeeRate=0.003,
                        solRouteFeeRate=0.003,
                    )
                )
            )
            lane.handle_raw(
                json.dumps(
                    self._pool_event(
                        1_000_100, 1e-6, tokens=900_000.0, quote=50.0
                    )
                )
            )
            await asyncio.wait_for(quotes.entry_started.wait(), timeout=1.0)
            # The accepted entry is still waiting on its Jupiter quote. A
            # post-horizon selected-pool snapshot must not update the snapshot
            # reserved for the eventual exit comparison.
            lane.handle_raw(
                json.dumps(
                    self._pool_event(
                        1_060_101, 9e-6, tokens=500_000.0, quote=80.0
                    )
                )
            )
            self.assertEqual(
                lane._direct_locked_snapshots["MINT"].timestamp_ms, 1_000_100
            )
            quotes.release.set()
            await asyncio.sleep(0.15)
            self.assertEqual(
                lane.positions["MINT"].entry_ts, 1_000_100
            )
            lane.close_due(1_060_100)
            await asyncio.sleep(0.15)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            exit_row = next(row for row in rows if row["kind"] == "exit")
            self.assertTrue(exit_row["direct_locked"]["ok"])
            self.assertEqual(
                exit_row["direct_locked"]["snapshot_ts"], 1_000_100
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_entry_without_pool_reserves_is_marked_unknown(self) -> None:
        class Routed:
            async def entry_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=100_000_000,
                    out_amount=100_000_000_000,
                    router="okx",
                )

            async def sell_quote_raw(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="jupiter",
                    in_amount=1,
                    out_amount=1,
                )

        async def scenario(tmp: str) -> None:
            lane = self._lane(tmp, quotes=Routed())
            lane.handle_raw(json.dumps(migrate()))
            lane.handle_raw(json.dumps(buy(1_000_100, 1e-6)))
            await asyncio.sleep(0.15)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "quotes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            entry = next(row for row in rows if row["kind"] == "entry")
            self.assertFalse(entry["direct"]["ok"])
            self.assertNotIn("route", entry)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))


class ExecutionAwarePaperTests(unittest.TestCase):
    """Paper-only execution-aware observer: three PnL metrics side by side."""

    PRIMARY_OUT = 100_000_000_000
    EXEC_OUT = 98_000_000_000
    EXEC_THRESHOLD = 97_510_000_000  # 50 bps below EXEC_OUT
    PRIMARY_SELL_OUT = 105_000_000
    EXEC_SELL_OUT = 102_000_000

    @staticmethod
    def _threshold(out: int, bps: int = 50) -> int:
        return (out * (10_000 - bps)) // 10_000

    def _fill(
        self,
        *,
        in_amount: int,
        out_amount: int,
        threshold: int | None = None,
    ) -> FillQuote:
        raw = {
            "outAmount": str(out_amount),
            "routePlan": [
                {
                    "swapInfo": {
                        "label": "pump-amm",
                        "ammKey": "POOL-1",
                        "inAmount": str(in_amount),
                        "outAmount": str(out_amount),
                    },
                    "bps": 10_000,
                }
            ],
        }
        if threshold is not None:
            raw["otherAmountThreshold"] = str(threshold)
        return FillQuote(
            price_sol=out_amount / 1_000_000_000,
            source="jupiter",
            in_amount=in_amount,
            out_amount=out_amount,
            price_impact_pct=0.1,
            router="jupiterz",
            request_id="req-1",
            latency_ms=25,
            quoted_at_ms=int(time.time() * 1000),
            slippage_bps=50,
            raw=raw,
        )

    def _quotes(self, *, entry_out: int | None = None):
        class FakeQuotes:
            def __init__(self) -> None:
                self.entry_calls = 0
                self.entry_kwargs: list[dict] = []
                self.sell_calls: list[int] = []
                self.sell_kwargs: list[dict] = []

            async def entry_quote(
                self, mint, notional_sol, reference_price_sol, **kwargs
            ):
                self.entry_calls += 1
                self.entry_kwargs.append(dict(kwargs))
                out = (
                    entry_out
                    if entry_out is not None
                    else (
                        ExecutionAwarePaperTests.PRIMARY_OUT
                        if self.entry_calls == 1
                        else ExecutionAwarePaperTests.EXEC_OUT
                    )
                )
                return self._fill(
                    in_amount=int(round(notional_sol * 1_000_000_000)),
                    out_amount=out,
                    threshold=ExecutionAwarePaperTests._threshold(out),
                )

            async def exit_quote(self, *args, **kwargs):
                return self._fill(
                    in_amount=ExecutionAwarePaperTests.PRIMARY_OUT,
                    out_amount=ExecutionAwarePaperTests.PRIMARY_SELL_OUT,
                    threshold=ExecutionAwarePaperTests._threshold(
                        ExecutionAwarePaperTests.PRIMARY_SELL_OUT
                    ),
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                self.sell_calls.append(int(amount_raw))
                self.sell_kwargs.append(dict(kwargs))
                if int(amount_raw) == ExecutionAwarePaperTests.PRIMARY_OUT:
                    out = ExecutionAwarePaperTests.PRIMARY_SELL_OUT
                else:
                    out = ExecutionAwarePaperTests.EXEC_SELL_OUT
                return self._fill(
                    in_amount=int(amount_raw),
                    out_amount=out,
                    threshold=ExecutionAwarePaperTests._threshold(out),
                )

            async def close(self) -> None:
                return None

            _fill = staticmethod(self._fill)

        return FakeQuotes()

    def _config(self, tmp: str, **overrides) -> LaneConfig:
        values = dict(
            run_dir=Path(tmp),
            record_filters=False,
            quote_checks=True,
            entry_quote_required=True,
            quote_timeout_s=0.2,
            execution_aware_paper=True,
            execution_priority_fee_lamports=2_000,
            execution_jito_tip_lamports=10_000,
            execution_retry_delay_ms=0,
        )
        values.update(overrides)
        return LaneConfig(**values)

    @staticmethod
    @contextmanager
    def _zero_latency():
        with mock.patch(
            "stream_lane.execution_aware.sample_entry_latency_ms",
            return_value=0,
        ), mock.patch(
            "stream_lane.execution_aware.sample_exit_latency_ms",
            return_value=0,
        ):
            yield

    async def _drain(self, lane: StreamMigrateLane) -> None:
        for _ in range(100):
            tasks = [t for t in list(lane.quote_tasks) if not t.done()]
            if not tasks:
                await asyncio.sleep(0)
                if not [t for t in list(lane.quote_tasks) if not t.done()]:
                    return
                continue
            await asyncio.gather(*tasks, return_exceptions=True)

    def _run_closed_trade_async(
        self,
        tmp: str,
        *,
        config_overrides: dict | None = None,
        failure_probability: float = 0.0,
        max_attempts: int = 3,
        quotes=None,
    ) -> tuple[StreamMigrateLane, dict]:
        overrides = dict(config_overrides or {})
        overrides.setdefault(
            "execution_failure_probability", failure_probability
        )
        overrides.setdefault("execution_max_attempts", max_attempts)

        async def scenario() -> tuple[StreamMigrateLane, dict]:
            lane = StreamMigrateLane(self._config(tmp, **overrides), {})
            provider = quotes if quotes is not None else self._quotes()
            lane.quotes = provider
            base = int(time.time() * 1000)
            with self._zero_latency():
                lane.handle_raw(json.dumps(migrate(timestamp=base)))
                lane.handle_raw(
                    json.dumps(buy(base + 100, 1e-6, notional=0.1))
                )
                for _ in range(100):
                    if "MINT" in lane.positions:
                        break
                    await asyncio.sleep(0)
                self.assertIn("MINT", lane.positions)
                await self._drain(lane)
                lane.handle_raw(
                    json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                )
                lane.close_due(base + 60_100)
                await self._drain(lane)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "execution.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 1)
            return lane, rows[0]

        return asyncio.run(scenario())

    def test_three_pnl_metrics_are_recorded_side_by_side(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lane, row = self._run_closed_trade_async(tmp)
            trade = lane.trades[0]
            expected_mark = trade["pnl_sol"]
            expected_mark_ret = trade["return_pct"]
            expected_quoted_ret, expected_quoted = quote_return(
                0.1, self.PRIMARY_SELL_OUT
            )
            entry_fee = NETWORK_FEE_SOL + 2_000 / 1_000_000_000 + 10_000 / 1_000_000_000
            exit_value = self._threshold(self.EXEC_SELL_OUT) / 1_000_000_000
            expected_exec = (
                exit_value - entry_fee
            ) - (0.1 + entry_fee)
            expected_exec_ret = (
                (exit_value - entry_fee) / (0.1 + entry_fee) - 1.0
            )
            expected_exit_expected = (
                self.EXEC_SELL_OUT / 1_000_000_000
            )
            expected_expected_pnl = (
                expected_exit_expected - entry_fee
            ) - (0.1 + entry_fee)
            expected_expected_ret = (
                (expected_exit_expected - entry_fee) / (0.1 + entry_fee)
                - 1.0
            )
            self.assertAlmostEqual(row["mark_pnl"], expected_mark)
            self.assertAlmostEqual(row["mark_pnl_sol"], expected_mark)
            self.assertAlmostEqual(row["mark_return"], expected_mark_ret)
            self.assertAlmostEqual(row["quoted_pnl"], expected_quoted)
            self.assertAlmostEqual(row["quoted_pnl_sol"], expected_quoted)
            self.assertAlmostEqual(row["quoted_return"], expected_quoted_ret)
            self.assertAlmostEqual(
                row["execution_adjusted_pnl"], expected_exec
            )
            self.assertAlmostEqual(
                row["execution_adjusted_pnl_sol"], expected_exec
            )
            self.assertAlmostEqual(
                row["execution_adjusted_return"], expected_exec_ret
            )
            self.assertAlmostEqual(
                row["execution_expected_pnl"], expected_expected_pnl
            )
            self.assertAlmostEqual(
                row["execution_expected_pnl_sol"], expected_expected_pnl
            )
            self.assertAlmostEqual(
                row["execution_expected_return"], expected_expected_ret
            )
            self.assertGreater(
                row["execution_expected_pnl"], row["execution_adjusted_pnl"]
            )
            self.assertEqual(row["quoted_status"], "ok")
            self.assertEqual(row["execution_status"], "ok")
            self.assertEqual(
                row["entry_execution"]["entry_quote_out_amount"],
                self.EXEC_OUT,
            )
            self.assertEqual(
                row["entry_execution"]["exec_out_amount"],
                self.EXEC_THRESHOLD,
            )
            self.assertAlmostEqual(
                row["entry_execution"]["entry_fee_sol"], entry_fee
            )
            self.assertAlmostEqual(
                row["entry_execution"]["entry_fee_components"][
                    "network_fee_sol"
                ],
                NETWORK_FEE_SOL,
            )
            self.assertEqual(
                row["entry_execution"]["entry_fee_components"][
                    "priority_fee_lamports"
                ],
                2_000,
            )
            self.assertEqual(
                row["entry_execution"]["entry_fee_components"][
                    "jito_tip_lamports"
                ],
                10_000,
            )
            self.assertEqual(
                row["quoted_exit"]["exit_out_amount"], self.PRIMARY_SELL_OUT
            )
            self.assertEqual(
                row["execution_exit"]["exit_threshold_out_amount"],
                self._threshold(self.EXEC_SELL_OUT),
            )
            self.assertEqual(
                row["execution_expected_exit"]["exit_out_amount"],
                self.EXEC_SELL_OUT,
            )
            self.assertEqual(
                row["execution_expected_exit"]["entry_out_amount"],
                self.EXEC_OUT,
            )
            self.assertEqual(
                row["model"]["execution_adjusted_basis"],
                "slippage_threshold",
            )
            self.assertEqual(
                row["model"]["execution_expected_basis"],
                "quote_out_amount",
            )
            self.assertFalse(row["model"]["failure_modeling_enabled"])
            self.assertIsNone(row["confirmed_entry_fill_out_amount"])
            self.assertIsNone(row["confirmed_exit_fill_out_amount"])
            self.assertTrue(row["execution_exit"]["exit_fill_is_simulated"])
            self.assertIn("route_plan", row["entry_execution"]["entry_quote"])
            self.assertEqual(
                row["model"]["entry_latency_ms"], 0
            )
            self.assertEqual(row["model"]["exit_latency_ms"], 0)
            self.assertEqual(row["model"]["priority_fee_lamports"], 2_000)
            self.assertEqual(row["model"]["jito_tip_lamports"], 10_000)

    def test_observation_does_not_change_primary_trade_or_balance(self) -> None:
        with tempfile.TemporaryDirectory() as off_tmp, tempfile.TemporaryDirectory() as on_tmp:
            def run(tmp: str, enabled: bool) -> tuple[dict, float]:
                async def scenario() -> tuple[dict, float]:
                    lane = StreamMigrateLane(
                        self._config(
                            tmp,
                            execution_aware_paper=enabled,
                            execution_failure_probability=0.0,
                            execution_max_attempts=1,
                        ),
                        {},
                    )
                    lane.quotes = self._quotes()
                    base = int(time.time() * 1000)
                    with self._zero_latency():
                        lane.handle_raw(json.dumps(migrate(timestamp=base)))
                        lane.handle_raw(
                            json.dumps(buy(base + 100, 1e-6, notional=0.1))
                        )
                        for _ in range(100):
                            if "MINT" in lane.positions:
                                break
                            await asyncio.sleep(0)
                        await self._drain(lane)
                        lane.handle_raw(
                            json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                        )
                        lane.close_due(base + 60_100)
                        await self._drain(lane)
                    trade = dict(lane.trades[0])
                    trade.pop("entry_ts", None)
                    trade.pop("exit_ts", None)
                    trade.pop("trigger_ts", None)
                    return trade, lane.balance_sol()

                return asyncio.run(scenario())

            off_trade, off_balance = run(off_tmp, False)
            on_trade, on_balance = run(on_tmp, True)
            self.assertEqual(on_trade, off_trade)
            self.assertAlmostEqual(on_balance, off_balance)
            self.assertFalse((Path(off_tmp) / "execution.jsonl").exists())
            self.assertTrue((Path(on_tmp) / "execution.jsonl").exists())

    def test_quote_failures_and_retries_are_modeled_with_fees(self) -> None:
        row_holder: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            lane, row = self._run_closed_trade_async(
                tmp,
                failure_probability=1.0,
                max_attempts=2,
            )
            row_holder = row
            self.assertEqual(row["execution_status"], "execution_failure_exhausted")
            self.assertEqual(row["quoted_status"], "ok")
            self.assertIsNotNone(row["quoted_pnl"])
            self.assertGreater(row["quoted_pnl"], 0.0)
            attempts = row["entry_execution"]["attempts"]
            self.assertEqual(len(attempts), 2)
            self.assertTrue(
                all(
                    attempt["status"] == "modeled_execution_failure"
                    for attempt in attempts
                )
            )
            # Failed transactions pay network + priority, not the Jito tip.
            failed_fee = NETWORK_FEE_SOL + 2_000 / 1_000_000_000
            self.assertAlmostEqual(
                row["entry_execution"]["entry_fee_sol"], 2 * failed_fee
            )
            self.assertAlmostEqual(
                row["execution_adjusted_pnl"], -2 * failed_fee
            )
            self.assertAlmostEqual(
                row["execution_adjusted_return"], -(2 * failed_fee) / 0.1
            )
            self.assertEqual(len(lane.trades), 1)

    def test_failed_entry_quote_is_recorded_without_nulling_other_metrics(self) -> None:
        class EntryFails:
            async def entry_quote(self, *args, **kwargs):
                raise QuoteError("quote_no_route", "not indexed")

            async def exit_quote(self, *args, **kwargs):
                raise QuoteError("quote_no_route", "not indexed")

            async def sell_quote_raw(self, *args, **kwargs):
                raise QuoteError("quote_no_route", "not indexed")

        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> StreamMigrateLane:
                lane = StreamMigrateLane(
                    self._config(tmp, execution_max_attempts=1), {}
                )
                # Primary paper entry requires a quote, so open directly to
                # isolate the execution-aware observer's quote failure path.
                lane.quotes = EntryFails()
                base = int(time.time() * 1000)
                with self._zero_latency():
                    pending = PendingEntry(
                        mint="MINT",
                        trigger_ts=base,
                        expires_ts=base + 5_000,
                        liquidity_sol=40.0,
                        pool="pump-amm",
                        mcap_sol=None,
                        accepted_ts=base + 100,
                        accepted_notional_sol=0.1,
                    )
                    lane.pending[pending.mint] = pending
                    lane._open(
                        pending,
                        base + 100,
                        1e-6,
                        entry_quote={"out_amount": self.PRIMARY_OUT},
                    )
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                    )
                    lane.close_due(base + 60_100)
                    await self._drain(lane)
                return lane

            lane = asyncio.run(scenario())
            row = json.loads(
                (Path(tmp) / "execution.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertIsNotNone(row["mark_pnl"])
            self.assertEqual(row["quoted_status"], "quote_unavailable")
            self.assertIsNone(row["quoted_pnl"])
            self.assertEqual(
                row["execution_status"], "entry_quote_unavailable"
            )
            self.assertIsNone(row["execution_adjusted_pnl"])
            self.assertEqual(row["entry_execution"]["attempts"][0]["status"], "quote_error")
            self.assertEqual(len(lane.trades), 1)

    def test_non_jupiter_quotes_are_not_accepted_as_actual(self) -> None:
        class ReplayQuotes:
            async def entry_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="replay",
                    in_amount=100_000_000,
                    out_amount=ExecutionAwarePaperTests.PRIMARY_OUT,
                    raw={
                        "outAmount": str(
                            ExecutionAwarePaperTests.PRIMARY_OUT
                        )
                    },
                )

            async def exit_quote(self, *args, **kwargs):
                return FillQuote(
                    price_sol=1e-6,
                    source="replay",
                    in_amount=1,
                    out_amount=ExecutionAwarePaperTests.PRIMARY_SELL_OUT,
                )

            async def sell_quote_raw(self, *args, **kwargs):
                out = ExecutionAwarePaperTests.PRIMARY_SELL_OUT
                return FillQuote(
                    price_sol=1e-6,
                    source="replay",
                    in_amount=1,
                    out_amount=out,
                    raw={"outAmount": str(out)},
                )

        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> None:
                lane = StreamMigrateLane(
                    self._config(tmp, execution_max_attempts=1), {}
                )
                lane.quotes = ReplayQuotes()
                base = int(time.time() * 1000)
                with self._zero_latency():
                    pending = PendingEntry(
                        mint="MINT",
                        trigger_ts=base,
                        expires_ts=base + 5_000,
                        liquidity_sol=40.0,
                        pool="pump-amm",
                        mcap_sol=None,
                        accepted_ts=base + 100,
                        accepted_notional_sol=0.1,
                    )
                    lane.pending[pending.mint] = pending
                    lane._open(
                        pending,
                        base + 100,
                        1e-6,
                        entry_quote={"out_amount": self.PRIMARY_OUT},
                    )
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                    )
                    lane.close_due(base + 60_100)
                    await self._drain(lane)

            asyncio.run(scenario())
            row = json.loads(
                (Path(tmp) / "execution.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(row["execution_status"], "entry_quote_unavailable")
            self.assertEqual(
                row["entry_execution"]["error"], "quote_not_jupiter"
            )
            self.assertEqual(row["quoted_status"], "quote_unavailable")
            self.assertEqual(row["quoted_exit"]["error"], "quote_not_jupiter")

    def test_slippage_override_and_threshold_math(self) -> None:
        from stream_lane.execution_aware import (
            OBSERVED_LIVE_ENTRY_LATENCY_MS,
            OBSERVED_LIVE_EXIT_LATENCY_MS,
            quote_threshold_out_amount,
            sample_entry_latency_ms,
            sample_exit_latency_ms,
            tx_fee_components,
        )

        quote = FillQuote(
            price_sol=1.0,
            source="jupiter",
            in_amount=1,
            out_amount=1_000_000,
            raw={"outAmount": "1000000"},
            slippage_bps=50,
        )
        threshold, bps = quote_threshold_out_amount(quote)
        self.assertEqual(threshold, 995_000)
        self.assertAlmostEqual(bps, 50.0)
        threshold, bps = quote_threshold_out_amount(
            quote, override_slippage_bps=100
        )
        self.assertEqual(threshold, 990_000)
        self.assertAlmostEqual(bps, 100.0)
        raw_threshold = FillQuote(
            price_sol=1.0,
            source="jupiter",
            in_amount=1,
            out_amount=1_000_000,
            raw={
                "outAmount": "1000000",
                "otherAmountThreshold": "999000",
            },
        )
        threshold, bps = quote_threshold_out_amount(raw_threshold)
        self.assertEqual(threshold, 999_000)
        self.assertAlmostEqual(bps, 10.0)

        fee = tx_fee_components(2_000, 10_000, landed=True)
        self.assertAlmostEqual(fee["network_fee_sol"], NETWORK_FEE_SOL)
        self.assertEqual(fee["priority_fee_lamports"], 2_000)
        self.assertEqual(fee["jito_tip_lamports"], 10_000)
        self.assertAlmostEqual(
            fee["total_fee_sol"],
            NETWORK_FEE_SOL + 0.000002 + 0.000010,
        )
        failed = tx_fee_components(2_000, 10_000, landed=False)
        self.assertEqual(failed["jito_tip_lamports"], 0)
        self.assertAlmostEqual(
            failed["total_fee_sol"], NETWORK_FEE_SOL + 0.000002
        )
        self.assertAlmostEqual(failed["ata_rent_sol"], ATA_RENT_SOL)

        first = sample_entry_latency_ms("MINT", 1_000, seed=7)
        again = sample_entry_latency_ms("MINT", 1_000, seed=7)
        self.assertEqual(first, again)
        self.assertIn(first, OBSERVED_LIVE_ENTRY_LATENCY_MS)
        samples = {
            sample_entry_latency_ms("MINT", ts, seed=7)
            for ts in range(50)
        }
        self.assertGreater(len(samples), 1)
        exit_first = sample_exit_latency_ms("MINT", 1_000, seed=7)
        self.assertEqual(
            exit_first, sample_exit_latency_ms("MINT", 1_000, seed=7)
        )
        self.assertIn(exit_first, OBSERVED_LIVE_EXIT_LATENCY_MS)
        self.assertNotEqual(
            exit_first, sample_exit_latency_ms("MINT", 1_000, seed=8)
        )
        exit_samples = {
            sample_exit_latency_ms("MINT", ts, seed=7)
            for ts in range(50)
        }
        self.assertGreater(len(exit_samples), 1)

    def test_paper_only_startup_rejections_and_flags(self) -> None:
        args = build_parser().parse_args([])
        self.assertFalse(args.execution_aware_paper)
        self.assertEqual(args.execution_priority_fee_lamports, 2_000)
        self.assertEqual(args.execution_jito_tip_lamports, 10_000)
        self.assertEqual(args.execution_max_concurrent_quotes, 1)
        self.assertEqual(args.execution_quote_budget_per_trade, 9)
        self.assertEqual(args.execution_max_primary_defer_ms, 2_000)
        self.assertEqual(args.execution_observer_queue_timeout_s, 0.0)
        env_args = build_parser(
            {
                "LANE_EXECUTION_AWARE_PAPER": "1",
                "LANE_EXECUTION_FAILURE_PROBABILITY": "0.25",
                "LANE_EXECUTION_LATENCY_SEED": "9",
                "LANE_EXECUTION_MAX_CONCURRENT_QUOTES": "2",
                "LANE_EXECUTION_QUOTE_BUDGET_PER_TRADE": "6",
                "LANE_EXECUTION_MAX_PRIMARY_DEFER_MS": "1500",
                "LANE_EXECUTION_OBSERVER_QUEUE_TIMEOUT_S": "3",
            }
        ).parse_args([])
        self.assertTrue(env_args.execution_aware_paper)
        self.assertEqual(env_args.execution_failure_probability, 0.25)
        self.assertEqual(env_args.execution_latency_seed, 9)
        self.assertEqual(env_args.execution_max_concurrent_quotes, 2)
        self.assertEqual(env_args.execution_quote_budget_per_trade, 6)
        self.assertEqual(env_args.execution_max_primary_defer_ms, 1_500)
        self.assertEqual(env_args.execution_observer_queue_timeout_s, 3.0)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--execution-aware-paper",
                        "--no-quote-checks",
                        "--run-dir",
                        tmp,
                        "--no-notify",
                        "--status-every-s",
                        "0",
                    ]
                )
            self.assertIn("requires --quote-checks", str(raised.exception))

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("LIVE_TRADING_ENABLED=1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--mode",
                        "live",
                        "--execute",
                        "--execution-aware-paper",
                        "--run-dir",
                        str(Path(tmp) / "run"),
                        "--env-file",
                        str(env_file),
                        "--no-notify",
                        "--status-every-s",
                        "0",
                    ]
                )
            self.assertIn("paper-only", str(raised.exception))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._config(tmp)
            lane = StreamMigrateLane(cfg, {})
            plain = StreamMigrateLane(
                self._config(tmp, execution_aware_paper=False), {}
            )
            self.assertEqual(lane.strategy_config(), plain.strategy_config())
            self.assertNotIn(
                "execution_aware_paper", lane.strategy_config()
            )

        with tempfile.TemporaryDirectory() as tmp:
            quoted = self._quotes()
            lane = StreamMigrateLane(self._config(tmp), {})
            lane.quotes = quoted

            async def scenario() -> None:
                pending = PendingEntry(
                    mint="MINT",
                    trigger_ts=1_000,
                    expires_ts=int(time.time() * 1000) + 60_000,
                    liquidity_sol=40.0,
                    pool="pump-amm",
                    mcap_sol=None,
                )
                lane.pending[pending.mint] = pending
                await lane._quoted_open(pending, 1_000, 1e-6)
                await self._drain(lane)

            # The lane itself also rejects live mode even if constructed
            # outside main's validation.
            with self.assertRaises(ValueError):
                StreamMigrateLane(
                    LaneConfig(
                        run_dir=Path(tmp),
                        mode="live",
                        execution_aware_paper=True,
                        quote_checks=True,
                    ),
                    {},
                )
            with self.assertRaises(ValueError):
                StreamMigrateLane(
                    LaneConfig(
                        run_dir=Path(tmp),
                        execution_aware_paper=True,
                        quote_checks=False,
                    ),
                    {},
                )
            asyncio.run(scenario())
            self.assertEqual(len(lane.positions), 1)

    def test_execution_aware_refuses_an_existing_paper_run_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old = StreamMigrateLane(
                self._config(tmp, execution_aware_paper=False), {}
            )
            old.handle_raw(
                json.dumps(migrate(timestamp=int(time.time() * 1000)))
            )
            old.persist_state()
            restored = StreamMigrateLane(self._config(tmp), {})
            with self.assertRaises(SystemExit) as raised:
                restored.load_state(now_ms=int(time.time() * 1000))
            self.assertIn("fresh --run-dir", str(raised.exception))

    def test_restart_marks_missed_exit_observation_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> StreamMigrateLane:
                lane = StreamMigrateLane(self._config(tmp), {})
                quotes = self._quotes()
                lane.quotes = quotes
                # Place the paper trade's horizon near wall-clock time so a
                # restart ten seconds later is genuinely after its exit target.
                base = int(time.time() * 1000) - 60_000
                with self._zero_latency():
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                    )
                    # Close normally but withhold the observer to simulate a
                    # crash between the trade and its execution observation.
                    with mock.patch.object(
                        lane,
                        "_schedule_execution_close",
                        return_value=None,
                    ):
                        lane.close_due(base + 60_100)
                state = json.loads(
                    (Path(tmp) / "state.json").read_text(encoding="utf-8")
                )
                self.assertIn("execution_pending", state)
                self.assertIn("execution_entries", state)
                self.assertFalse((Path(tmp) / "execution.jsonl").exists())
                await lane.shutdown()
                return lane

            asyncio.run(scenario())
            restored = StreamMigrateLane(self._config(tmp), {})
            restored_quotes = self._quotes()
            restored.quotes = restored_quotes
            resume_now = int(time.time() * 1000) + 10_000

            async def resume() -> None:
                restored.load_state(now_ms=resume_now)
                self.assertEqual(len(restored._execution_pending), 1)
                restored._resume_execution_paper(now_ms=resume_now)
                await self._drain(restored)

            asyncio.run(resume())
            # No current quote may be substituted for the missed history.
            self.assertEqual(restored_quotes.entry_calls, 0)
            self.assertEqual(restored_quotes.sell_calls, [])
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "execution.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertIsNotNone(row["mark_pnl"])
            self.assertIsNone(row["quoted_pnl"])
            self.assertEqual(
                row["quoted_status"],
                "exit_observation_unavailable_after_restart",
            )
            self.assertIsNone(row["execution_adjusted_pnl"])
            self.assertIsNone(row["execution_expected_pnl"])
            self.assertEqual(
                row["execution_status"],
                "exit_observation_unavailable_after_restart",
            )
            self.assertEqual(row["entry_execution"]["status"], "ok")
            self.assertIsNone(row["quoted_exit"]["observed_at_ms"])
            # A second restart restores the durable row and does not duplicate.
            again = StreamMigrateLane(self._config(tmp), {})
            again.load_state(now_ms=int(time.time() * 1000))
            self.assertEqual(len(again.execution_trades), 1)
            summary = again.execution_summary()
            self.assertEqual(summary["primary_closed"], 1)
            self.assertEqual(summary["closed"], 1)
            self.assertEqual(summary["completed_observations"], 1)
            self.assertEqual(summary["pending_observations"], 0)
            self.assertEqual(summary["quoted_closed"], 0)
            self.assertEqual(summary["execution_closed"], 0)
            self.assertEqual(summary["execution_expected_closed"], 0)
            self.assertEqual(summary["quoted_coverage_pct"], 0.0)
            self.assertEqual(summary["execution_coverage_pct"], 0.0)
            self.assertEqual(summary["incomplete_trades"], 1)
            self.assertEqual(summary["unresolved_pending_closes"], 0)
            self.assertEqual(
                summary["skipped_statuses"],
                {"exit_observation_unavailable_after_restart": 1},
            )
            self.assertEqual(len(again._execution_pending), 0)
            again.write_summary(force=True)
            persisted = json.loads(
                (Path(tmp) / "summary.json").read_text(encoding="utf-8")
            )["execution_aware"]
            self.assertEqual(persisted["closed"], 1)
            self.assertEqual(persisted["execution_coverage_pct"], 0.0)

    def test_restart_marks_missed_entry_observation_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> None:
                lane = StreamMigrateLane(self._config(tmp), {})
                lane.quotes = self._quotes()
                base = int(time.time() * 1000)
                # Keep the entry observer unspawned with a defined target in
                # the near past by restart time, while the position horizon is
                # still open.
                with mock.patch(
                    "stream_lane.execution_aware.sample_entry_latency_ms",
                    return_value=500,
                ), mock.patch.object(
                    lane, "_schedule_execution_entry", return_value=None
                ):
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                    self.assertIn("MINT", lane.positions)
                state = json.loads(
                    (Path(tmp) / "state.json").read_text(encoding="utf-8")
                )
                entry = next(iter(state["execution_entries"].values()))
                self.assertEqual(entry["status"], "pending")

            asyncio.run(scenario())
            restored = StreamMigrateLane(self._config(tmp), {})
            restored_quotes = self._quotes()
            restored.quotes = restored_quotes
            resume_now = int(time.time() * 1000) + 2_000

            async def resume() -> None:
                restored.load_state(now_ms=resume_now)
                restored._resume_execution_paper(now_ms=resume_now)
                await self._drain(restored)
                key = next(iter(restored._execution_entries))
                self.assertEqual(
                    restored._execution_entries[key]["status"],
                    "entry_observation_unavailable_after_restart",
                )
                self.assertEqual(
                    restored._execution_entries[key]["error"],
                    "target_ts_passed_before_restart",
                )
                # No current buy quote was fetched for the missed history.
                self.assertEqual(restored_quotes.entry_calls, 0)

            asyncio.run(resume())

    def test_quoted_pnl_reuses_primary_exit_and_observer_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            quotes = self._quotes()
            lane, row = self._run_closed_trade_async(tmp, quotes=quotes)
            # The primary _quote_exit row supplies quoted_pnl; the observer
            # never asks for a second sell quote of the same primary amount.
            # The two PRIMARY_OUT sells are the primary round-trip quote and
            # the primary exit quote, not observer duplicates.
            self.assertEqual(
                quotes.sell_calls,
                [
                    self.PRIMARY_OUT,
                    self.PRIMARY_OUT,
                    self.EXEC_THRESHOLD,
                    self.EXEC_OUT,
                ],
            )
            self.assertEqual(
                len(
                    [
                        kwargs
                        for kwargs in quotes.sell_kwargs
                        if kwargs.get("action") == "exit"
                        and "max_attempts" not in kwargs
                    ]
                ),
                1,
            )
            self.assertTrue(row["quoted_exit_reused_primary_quote"])
            self.assertTrue(row["quoted_exit"]["reused_primary_quote"])
            self.assertEqual(row["model"]["quoted_pnl_source"], "primary_quote_exit")
            self.assertEqual(row["quoted_status"], "ok")
            # Every observer request is pinned to one slippage level and one
            # provider attempt, preventing the multi-level ladder fan-out.
            self.assertTrue(quotes.entry_kwargs)
            self.assertTrue(quotes.sell_kwargs)
            observer_entry_kwargs = [
                kwargs
                for kwargs in quotes.entry_kwargs
                if kwargs.get("max_attempts") == 1
            ]
            self.assertEqual(len(observer_entry_kwargs), 1)
            self.assertEqual(
                observer_entry_kwargs[0].get("single_slippage_bps"), 50
            )
            primary_entry_kwargs = [
                kwargs
                for kwargs in quotes.entry_kwargs
                if "max_attempts" not in kwargs
            ]
            self.assertEqual(len(primary_entry_kwargs), 1)
            observer_sell_kwargs = [
                kwargs
                for kwargs in quotes.sell_kwargs
                if kwargs.get("max_attempts") == 1
            ]
            self.assertEqual(len(observer_sell_kwargs), 2)
            for kwargs in observer_sell_kwargs:
                self.assertEqual(kwargs.get("single_slippage_bps"), 50)
            primary_sell_kwargs = [
                kwargs
                for kwargs in quotes.sell_kwargs
                if kwargs.get("action") == "exit"
                and "max_attempts" not in kwargs
            ]
            self.assertEqual(len(primary_sell_kwargs), 1)
            self.assertEqual(row["model"]["observer_slippage_bps"], 50)
            self.assertEqual(row["model"]["max_concurrent_quotes"], 1)
            self.assertEqual(row["model"]["quote_budget_per_trade"], 9)
            # Queue wait is recorded separately from Jupiter request latency.
            self.assertIsNotNone(
                row["entry_execution"]["attempts"][0]["queue_wait_ms"]
            )
            self.assertIsNotNone(
                row["execution_exit"]["result"]["attempts"][0][
                    "queue_wait_ms"
                ]
            )
            self.assertEqual(len(lane.trades), 1)

    def test_observer_quote_budget_is_not_a_zero_fill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            quotes = self._quotes()
            lane, row = self._run_closed_trade_async(
                tmp,
                quotes=quotes,
                config_overrides={"execution_quote_budget_per_trade": 1},
            )
            # One observer request (the delayed entry quote) exhausted the
            # budget. The exit observation is incomplete, never a zero-fill
            # PnL. Primary round-trip and exit quotes still ran normally.
            self.assertEqual(quotes.entry_calls, 2)
            self.assertEqual(
                quotes.sell_calls, [self.PRIMARY_OUT, self.PRIMARY_OUT]
            )
            self.assertEqual(row["quoted_status"], "ok")
            self.assertIsNotNone(row["quoted_pnl"])
            self.assertEqual(row["execution_status"], "quote_budget_exhausted")
            self.assertIsNone(row["execution_adjusted_pnl"])
            self.assertIsNone(row["execution_expected_pnl"])
            self.assertEqual(
                row["execution_exit"]["status"], "quote_budget_exhausted"
            )
            self.assertEqual(
                row["execution_expected_exit"]["status"],
                "quote_budget_exhausted",
            )
            self.assertEqual(
                row["execution_exit"]["result"]["attempts"][0]["status"],
                "quote_budget_exhausted",
            )
            summary = lane.execution_summary()
            self.assertEqual(summary["primary_closed"], 1)
            self.assertEqual(summary["completed_observations"], 1)
            self.assertEqual(summary["pending_observations"], 0)
            self.assertEqual(summary["quoted_coverage_pct"], 100.0)
            self.assertEqual(summary["execution_coverage_pct"], 0.0)
            self.assertEqual(
                summary["skipped_statuses"],
                {"quote_budget_exhausted": 1},
            )
            self.assertEqual(summary["incomplete_primary_closed"], 1)
            self.assertFalse(summary["failure_modeling_enabled"])
            self.assertEqual(
                summary["result_scope"],
                "execution_aware_without_modeled_onchain_failures",
            )

    def test_time_aligned_quote_request_enforces_earliest_and_latest_window(
        self,
    ) -> None:
        from stream_lane.execution_aware import ExecutionQuoteStartLate

        async def scenario(tmp: str) -> None:
            lane = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_quote_budget_per_trade=4,
                ),
                {},
            )
            called: list[int] = []
            now_ms = int(time.time() * 1000)
            earliest = now_ms + 80
            deadline = now_ms + 260

            async def factory() -> str:
                called.append(int(time.time() * 1000))
                return "quoted"

            result, queue_wait_ms = await lane._execution_quote_request(
                key="MINT:1",
                phase="test",
                factory=factory,
                timeout_s=1.0,
                start_earliest_ts=earliest,
                start_deadline_ts=deadline,
            )
            self.assertEqual(result, "quoted")
            self.assertEqual(len(called), 1)
            self.assertGreaterEqual(called[0], earliest)
            self.assertLessEqual(called[0], deadline)
            self.assertGreaterEqual(queue_wait_ms, 0.0)
            self.assertEqual(
                lane._execution_quote_budget_used("MINT:1"), 1
            )

            impossible_called: list[bool] = []

            async def impossible_factory() -> str:
                impossible_called.append(True)
                return "never"

            bad_now = int(time.time() * 1000)
            with self.assertRaises(ExecutionQuoteStartLate):
                await lane._execution_quote_request(
                    key="MINT:2",
                    phase="test",
                    factory=impossible_factory,
                    timeout_s=1.0,
                    start_earliest_ts=bad_now + 120,
                    start_deadline_ts=bad_now + 20,
                )
            self.assertEqual(impossible_called, [])
            self.assertEqual(
                lane._execution_quote_budget_used("MINT:2"), 0
            )

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_observer_quote_slot_defers_to_primary_and_limits_concurrency(
        self,
    ) -> None:
        from stream_lane.execution_aware import ExecutionQuoteDeferred

        async def scenario(tmp: str) -> None:
            lane = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_max_concurrent_quotes=1,
                    execution_max_primary_defer_ms=20,
                    execution_quote_budget_per_trade=1,
                ),
                {},
            )
            called: list[str] = []

            async def factory() -> str:
                called.append("request")
                return "quoted"

            lane._primary_quote_enter()
            try:
                with self.assertRaises(ExecutionQuoteDeferred) as raised:
                    await lane._execution_quote_request(
                        key="MINT:1",
                        phase="test",
                        factory=factory,
                        timeout_s=1.0,
                    )
                self.assertEqual(
                    raised.exception.reason, "deferred_for_primary_quote"
                )
                self.assertEqual(called, [])
            finally:
                lane._primary_quote_exit()
            success_result, success_wait = await lane._execution_quote_request(
                key="MINT:1",
                phase="test",
                factory=factory,
                timeout_s=1.0,
            )
            self.assertEqual(success_result, "quoted")
            self.assertGreaterEqual(success_wait, 0.0)
            self.assertEqual(called, ["request"])
            with self.assertRaises(ExecutionQuoteDeferred) as raised:
                await lane._execution_quote_request(
                    key="MINT:1",
                    phase="test",
                    factory=factory,
                    timeout_s=1.0,
                )
            self.assertEqual(
                raised.exception.reason, "quote_budget_exhausted"
            )
            self.assertEqual(called, ["request"])

            # A held observer slot makes a second trade's observer defer
            # under the separate (short) queue-wait policy.
            concurrency_lane = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_max_concurrent_quotes=1,
                    execution_max_primary_defer_ms=30,
                    execution_observer_queue_timeout_s=0.05,
                ),
                {},
            )
            held_called: list[str] = []

            async def held_factory() -> str:
                held_called.append("held")
                return "held"

            await concurrency_lane._acquire_execution_quote_slot(
                "A:1", "hold"
            )
            try:
                with self.assertRaises(ExecutionQuoteDeferred) as raised:
                    await concurrency_lane._execution_quote_request(
                        key="B:1",
                        phase="test",
                        factory=held_factory,
                        timeout_s=1.0,
                    )
                self.assertEqual(
                    raised.exception.reason,
                    "observer_quote_concurrency_timeout",
                )
                self.assertEqual(held_called, [])
            finally:
                concurrency_lane._release_execution_quote_slot()

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_observer_exit_defers_to_an_active_primary_exit_quote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> None:
                lane = StreamMigrateLane(
                    self._config(
                        tmp,
                        execution_max_primary_defer_ms=20,
                    ),
                    {},
                )
                base_quotes = self._quotes()
                primary_started = asyncio.Event()
                release_primary = asyncio.Event()

                class SlowPrimary:
                    def __getattr__(self, name):
                        return getattr(base_quotes, name)

                    async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                        if (
                            int(amount_raw)
                            == ExecutionAwarePaperTests.PRIMARY_OUT
                            and kwargs.get("action") == "exit"
                            and "max_attempts" not in kwargs
                        ):
                            primary_started.set()
                            await release_primary.wait()
                        return await base_quotes.sell_quote_raw(
                            mint, amount_raw, **kwargs
                        )

                lane.quotes = SlowPrimary()
                base = int(time.time() * 1000)
                with self._zero_latency():
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                    )
                    lane.close_due(base + 60_100)
                    await asyncio.wait_for(primary_started.wait(), timeout=1.0)
                    await asyncio.sleep(0.06)
                    release_primary.set()
                    await self._drain(lane)
                row = json.loads(
                    (Path(tmp) / "execution.jsonl")
                    .read_text(encoding="utf-8")
                    .strip()
                )
                # The primary quote still ran and supplied quoted_pnl; the
                # observer exit attempts deferred without sending any request.
                self.assertEqual(row["quoted_status"], "ok")
                self.assertTrue(row["quoted_exit_reused_primary_quote"])
                self.assertEqual(
                    row["execution_status"], "deferred_for_primary_quote"
                )
                self.assertIsNone(row["execution_adjusted_pnl"])
                self.assertIsNone(row["execution_expected_pnl"])
                self.assertEqual(
                    base_quotes.sell_calls,
                    [self.PRIMARY_OUT, self.PRIMARY_OUT],
                )
                self.assertEqual(
                    row["execution_exit"]["result"]["attempts"][0]["status"],
                    "deferred_for_primary_quote",
                )

            asyncio.run(scenario())

    def test_primary_defer_timer_starts_on_primary_activity(self) -> None:
        from stream_lane.execution_aware import ExecutionQuoteDeferred

        async def scenario(tmp: str) -> None:
            lane = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_max_concurrent_quotes=1,
                    execution_max_primary_defer_ms=150,
                    execution_observer_queue_timeout_s=2.0,
                    execution_quote_budget_per_trade=4,
                ),
                {},
            )
            order: list[str] = []

            async def release_primary() -> None:
                await asyncio.sleep(0.42)
                lane._primary_quote_exit()

            async def first_factory() -> str:
                order.append("first-start")
                await asyncio.sleep(0.33)
                # A primary quote starts shortly before the slot releases.
                lane._primary_quote_enter()
                await asyncio.sleep(0.02)
                order.append("first-end")
                return "first"

            first = asyncio.create_task(
                lane._execution_quote_request(
                    key="A:1",
                    phase="test",
                    factory=first_factory,
                    timeout_s=2.0,
                )
            )
            async def second_factory() -> str:
                order.append("second-start")
                return "second"

            release_task = asyncio.create_task(release_primary())
            await asyncio.sleep(0.02)
            started = time.monotonic()
            second = await lane._execution_quote_request(
                key="B:1",
                phase="test",
                factory=second_factory,
                timeout_s=2.0,
            )
            elapsed = time.monotonic() - started
            first_result = await first
            await release_task
            # The second observer waited the semaphore queue (~0.33 s) and
            # then the fresh primary-defer window (~0.07 s). The primary-defer
            # timer must not include the queue wait: with the old deadline it
            # would have deferred immediately on acquiring the slot.
            self.assertEqual(first_result[0], "first")
            self.assertEqual(second[0], "second")
            self.assertGreaterEqual(elapsed, 0.35)
            self.assertGreaterEqual(second[1], 300.0)
            self.assertEqual(order[-2:], ["first-end", "second-start"])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_expected_output_failure_is_separately_summarized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_quotes = self._quotes()

            class ExpectedFails:
                def __getattr__(self, name):
                    return getattr(base_quotes, name)

                async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                    if int(amount_raw) == ExecutionAwarePaperTests.EXEC_OUT:
                        raise QuoteError(
                            "quote_no_route", "expected leg missing"
                        )
                    return await base_quotes.sell_quote_raw(
                        mint, amount_raw, **kwargs
                    )

            lane, row = self._run_closed_trade_async(
                tmp,
                quotes=ExpectedFails(),
                config_overrides={"execution_max_attempts": 1},
            )
            # The conservative path succeeded; the expected-output leg failed.
            self.assertEqual(row["execution_status"], "ok")
            self.assertEqual(
                row["execution_expected_status"], "quote_unavailable"
            )
            self.assertIsNotNone(row["execution_adjusted_pnl"])
            self.assertIsNone(row["execution_expected_pnl"])
            summary = lane.execution_summary()
            self.assertEqual(summary["execution_closed"], 1)
            self.assertEqual(summary["execution_expected_closed"], 0)
            self.assertEqual(summary["execution_expected_coverage_pct"], 0.0)
            self.assertEqual(
                summary["execution_expected_statuses"],
                {"quote_unavailable": 1},
            )

    def test_observer_queue_wait_is_separate_from_primary_defer(self) -> None:
        from stream_lane.execution_aware import ExecutionQuoteDeferred

        async def scenario(tmp: str) -> None:
            lane = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_max_concurrent_quotes=1,
                    execution_max_primary_defer_ms=20,
                    execution_observer_queue_timeout_s=2.0,
                    execution_quote_budget_per_trade=4,
                ),
                {},
            )
            order: list[str] = []

            async def slow_factory() -> str:
                order.append("first-start")
                await asyncio.sleep(0.3)
                order.append("first-end")
                return "first"

            async def fast_factory() -> str:
                order.append("second-start")
                return "second"

            first = asyncio.create_task(
                lane._execution_quote_request(
                    key="A:1",
                    phase="test",
                    factory=slow_factory,
                    timeout_s=2.0,
                )
            )
            await asyncio.sleep(0.02)
            started = time.monotonic()
            second = await lane._execution_quote_request(
                key="B:1",
                phase="test",
                factory=fast_factory,
                timeout_s=2.0,
            )
            elapsed = time.monotonic() - started
            first_result = await first
            # The second observer waited for the first to release the slot
            # (0.3 s) instead of timing out after the 20 ms primary defer.
            self.assertEqual(second[0], "second")
            self.assertGreaterEqual(elapsed, 0.25)
            self.assertEqual(
                order, ["first-start", "first-end", "second-start"]
            )
            self.assertEqual(first_result[0], "first")
            self.assertGreaterEqual(first_result[1], 0.0)
            self.assertGreaterEqual(second[1], 250.0)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(tmp))

    def test_summary_denominator_includes_all_primary_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> None:
                lane = StreamMigrateLane(self._config(tmp), {})
                lane.quotes = self._quotes()
                base = int(time.time() * 1000)
                with self._zero_latency():
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                    )
                    with mock.patch.object(
                        lane, "_schedule_execution_close", return_value=None
                    ):
                        lane.close_due(base + 60_100)
                        summary = lane.execution_summary()
                        self.assertEqual(summary["primary_closed"], 1)
                        self.assertEqual(summary["closed"], 1)
                        self.assertEqual(summary["completed_observations"], 0)
                        self.assertEqual(summary["pending_observations"], 1)
                        self.assertEqual(summary["missing_observations"], 0)
                        self.assertEqual(summary["observation_coverage_pct"], 0.0)
                        self.assertEqual(summary["quoted_coverage_pct"], 0.0)
                        self.assertEqual(summary["execution_coverage_pct"], 0.0)
                        self.assertEqual(
                            summary["incomplete_primary_closed"], 1
                        )
                    await self._drain(lane)

            asyncio.run(scenario())

    def test_exit_latency_delays_execution_sell_quote_and_is_audited(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> dict:
                lane = StreamMigrateLane(self._config(tmp), {})
                lane.quotes = self._quotes()
                base = int(time.time() * 1000)
                with mock.patch(
                    "stream_lane.execution_aware.sample_entry_latency_ms",
                    return_value=0,
                ), mock.patch(
                    "stream_lane.execution_aware.sample_exit_latency_ms",
                    return_value=120,
                ):
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(buy(base + 30_000, 2e-6, notional=0.1))
                    )
                    started = time.monotonic()
                    lane.close_due(base + 60_100)
                    await self._drain(lane)
                    elapsed = time.monotonic() - started
                self.assertGreaterEqual(elapsed, 0.08)
                return json.loads(
                    (Path(tmp) / "execution.jsonl")
                    .read_text(encoding="utf-8")
                    .strip()
                )

            row = asyncio.run(scenario())
            self.assertEqual(row["model"]["exit_latency_ms"], 120)
            self.assertEqual(
                row["model"]["exit_target_ts"], row["exit_ts"] + 120
            )
            self.assertEqual(
                len(row["model"]["exit_latency_distribution"]), 16
            )
            self.assertEqual(
                row["model"]["exit_latency_distribution"][0], 433
            )
            self.assertEqual(
                row["model"]["exit_latency_distribution"][-1], 1021
            )
            self.assertEqual(row["execution_status"], "ok")
            self.assertIsNotNone(row["execution_exit"]["observed_at_ms"])
            self.assertIsNotNone(row["quoted_exit"]["observed_at_ms"])
            self.assertIsNotNone(row["execution_expected_pnl"])

    def _sweep_quotes(self, *, fail_entry_call: int | None = None):
        outer = self

        class SweepQuotes:
            def __init__(self) -> None:
                self.entry_calls = 0
                self.entry_kwargs: list[dict] = []
                self.entry_times: list[int] = []
                self.sell_calls: list[int] = []
                self.sell_kwargs: list[dict] = []

            async def entry_quote(
                self, mint, notional_sol, reference_price_sol, **kwargs
            ):
                self.entry_calls += 1
                self.entry_kwargs.append(dict(kwargs))
                self.entry_times.append(int(time.time() * 1000))
                if fail_entry_call == self.entry_calls:
                    raise QuoteError("quote_error", "temporary")
                if self.entry_calls == 1:
                    out = outer.PRIMARY_OUT
                elif self.entry_calls == 2:
                    out = outer.EXEC_OUT
                else:
                    # Distinct output for every distinct quote request.
                    out = outer.EXEC_OUT - (self.entry_calls - 2) * 1_000_000_000
                return self._fill(
                    in_amount=int(round(notional_sol * 1_000_000_000)),
                    out_amount=out,
                    threshold=outer._threshold(out),
                )

            async def exit_quote(self, *args, **kwargs):
                return self._fill(
                    in_amount=outer.PRIMARY_OUT,
                    out_amount=outer.PRIMARY_SELL_OUT,
                    threshold=outer._threshold(outer.PRIMARY_SELL_OUT),
                )

            async def sell_quote_raw(self, mint, amount_raw, **kwargs):
                self.sell_calls.append(int(amount_raw))
                self.sell_kwargs.append(dict(kwargs))
                if int(amount_raw) == outer.PRIMARY_OUT:
                    out = outer.PRIMARY_SELL_OUT
                else:
                    out = outer.EXEC_SELL_OUT
                return self._fill(
                    in_amount=int(amount_raw),
                    out_amount=out,
                    threshold=outer._threshold(out),
                )

            async def close(self) -> None:
                return None

            _fill = staticmethod(outer._fill)

        return SweepQuotes()

    def test_entry_delay_sweep_captures_five_distinct_time_aligned_quotes(
        self,
    ) -> None:
        from stream_lane.execution_aware import ENTRY_DELAY_SWEEP_MS

        self.assertEqual(ENTRY_DELAY_SWEEP_MS, (100, 250, 500, 750, 1_000))
        with tempfile.TemporaryDirectory() as tmp:
            quotes = self._sweep_quotes()
            lane, row = self._run_closed_trade_async(
                tmp,
                config_overrides={
                    "execution_entry_delay_sweep": True,
                    "execution_quote_budget_per_trade": 9,
                },
                quotes=quotes,
            )
            self.assertTrue(row["model"]["entry_delay_sweep_enabled"])
            self.assertEqual(
                row["model"]["entry_delay_sweep_ms"],
                [100, 250, 500, 750, 1_000],
            )
            self.assertEqual(
                row["model"]["entry_delay_sweep_missed_after_restart_policy"],
                "mark_unavailable_never_substitute",
            )
            sweeps = row["entry_delay_sweep"]
            self.assertEqual(
                [item["delay_ms"] for item in sweeps],
                [100, 250, 500, 750, 1_000],
            )
            self.assertEqual(len(quotes.entry_kwargs), 7)  # primary + main + 5
            observer_kwargs = [
                kwargs
                for kwargs in quotes.entry_kwargs
                if kwargs.get("max_attempts") == 1
            ]
            self.assertEqual(len(observer_kwargs), 6)
            self.assertTrue(
                all(kwargs.get("single_slippage_bps") == 50 for kwargs in observer_kwargs)
            )
            outputs = set()
            previous_started = 0
            previous_observed = 0
            for item in sweeps:
                self.assertEqual(item["status"], "ok")
                self.assertIsNone(item["error"])
                self.assertIsNotNone(item["entry_quote"])
                out = int(item["entry_quote_out_amount"])
                outputs.add(out)
                self.assertEqual(
                    item["target_ts"], int(row["entry_ts"]) + item["delay_ms"]
                )
                self.assertGreaterEqual(item["started_at_ms"], item["target_ts"] - 5)
                self.assertGreaterEqual(item["observed_at_ms"], item["started_at_ms"])
                self.assertGreaterEqual(item["observed_at_ms"], item["target_ts"])
                self.assertEqual(
                    item["observation_delay_ms"],
                    max(0, item["observed_at_ms"] - item["target_ts"]),
                )
                self.assertGreaterEqual(item["started_at_ms"], previous_started)
                self.assertGreaterEqual(item["observed_at_ms"], previous_observed)
                previous_started = item["started_at_ms"]
                previous_observed = item["observed_at_ms"]
                self.assertEqual(len(item["attempts"]), 1)
                self.assertEqual(item["attempts"][0]["status"], "ok")
                self.assertAlmostEqual(
                    item["entry_quote_output_ratio_vs_primary"],
                    out / self.PRIMARY_OUT,
                )
                self.assertIsNotNone(item["execution_adjusted_pnl_estimate"])
                self.assertIsNotNone(item["execution_expected_pnl_estimate"])
                self.assertIsNotNone(item["exit_value_sol_estimate"])
            self.assertEqual(len(outputs), 5)
            self.assertNotIn(self.PRIMARY_OUT, outputs)
            self.assertGreaterEqual(
                row["model"]["quote_requests_used"], 6
            )
            summary = lane.execution_summary()["entry_delay_sweep"]
            self.assertTrue(summary["enabled"])
            self.assertEqual(
                summary["intervals_ms"], [100, 250, 500, 750, 1_000]
            )
            for item in sweeps:
                bucket = summary["by_delay_ms"][str(item["delay_ms"])]
                self.assertEqual(bucket["observations"], 1)
                self.assertEqual(bucket["statuses"], {"ok": 1})
                self.assertEqual(bucket["execution_adjusted_estimate_count"], 1)
                self.assertAlmostEqual(
                    bucket["execution_adjusted_pnl_estimate_sol"],
                    item["execution_adjusted_pnl_estimate"],
                )
                self.assertAlmostEqual(
                    bucket["entry_quote_output_ratio_vs_primary_mean"],
                    item["entry_quote_output_ratio_vs_primary"],
                )

    def test_entry_delay_sweep_starts_at_accepted_print_and_marks_late(
        self,
    ) -> None:
        from stream_lane.execution_aware import (
            ENTRY_DELAY_SWEEP_ALIGNMENT_LATE,
            ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME,
            ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
            ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE,
        )

        with tempfile.TemporaryDirectory() as tmp:
            base_quotes = self._sweep_quotes()

            class SlowPrimaryQuotes:
                def __getattr__(self, name):
                    return getattr(base_quotes, name)

                async def entry_quote(
                    self, mint, notional_sol, reference_price_sol, **kwargs
                ):
                    if kwargs.get("max_attempts") != 1:
                        # A slow primary quote holds primary priority long
                        # past the 100/250/500 ms sweep targets.
                        await asyncio.sleep(0.75)
                    return await base_quotes.entry_quote(
                        mint, notional_sol, reference_price_sol, **kwargs
                    )

            async def scenario():
                lane = StreamMigrateLane(
                    self._config(
                        tmp,
                        execution_entry_delay_sweep=True,
                        execution_quote_budget_per_trade=14,
                        execution_max_concurrent_quotes=6,
                        execution_max_primary_defer_ms=5_000,
                        quote_timeout_s=2.0,
                    ),
                    {},
                )
                lane.quotes = SlowPrimaryQuotes()
                base = int(time.time() * 1000)
                with self._zero_latency():
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    deadline = time.monotonic() + 3.0
                    while "MINT" not in lane.positions:
                        self.assertLess(time.monotonic(), deadline)
                        await asyncio.sleep(0.01)
                    await self._drain(lane)
                    lane.handle_raw(
                        json.dumps(
                            buy(base + 30_000, 2e-6, notional=0.1)
                        )
                    )
                    lane.close_due(base + 60_100)
                    await self._drain(lane)
                row = json.loads(
                    (Path(tmp) / "execution.jsonl")
                    .read_text(encoding="utf-8")
                    .strip()
                )
                return lane, row

            lane, row = asyncio.run(scenario())
            sweeps = {
                int(item["delay_ms"]): item
                for item in row["entry_delay_sweep"]
            }
            for delay in (100, 250, 500):
                item = sweeps[delay]
                self.assertEqual(
                    item["status"],
                    ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE,
                    delay,
                )
                self.assertEqual(
                    item["request_alignment"],
                    ENTRY_DELAY_SWEEP_ALIGNMENT_LATE,
                )
                self.assertIsNone(item["request_started_at_ms"])
                self.assertIsNone(item["entry_quote_out_amount"])
                self.assertIsNone(
                    item["entry_quote_output_ratio_vs_primary"]
                )
                self.assertIsNone(
                    item["execution_adjusted_pnl_estimate"]
                )
                self.assertIsNone(
                    item["execution_expected_pnl_estimate"]
                )
                self.assertIsNone(item["entry_quote"])
            for delay in (750, 1_000):
                item = sweeps[delay]
                self.assertEqual(item["status"], "ok", delay)
                self.assertEqual(
                    item["request_alignment"],
                    ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME,
                )
                self.assertIsNotNone(item["request_started_at_ms"])
                self.assertIsNotNone(item["quote_completed_at_ms"])
                self.assertEqual(
                    item["request_earliest_ts"],
                    item["target_ts"]
                    - ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
                )
                self.assertEqual(
                    item["request_deadline_ts"],
                    item["target_ts"]
                    + ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
                )
                self.assertEqual(item["quote_provider_latency_ms"], 25.0)
                self.assertEqual(
                    item["request_start_delay_ms"],
                    item["request_started_at_ms"] - item["target_ts"],
                )
                self.assertLessEqual(
                    abs(item["request_start_delay_ms"]),
                    ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
                )
                self.assertIsNotNone(
                    item["entry_quote_output_ratio_vs_primary"]
                )
                self.assertIsNotNone(
                    item["execution_adjusted_pnl_estimate"]
                )
                self.assertEqual(
                    item["attempts"][0]["request_started_at_ms"],
                    item["request_started_at_ms"],
                )
            model = row["model"]
            self.assertEqual(
                model["entry_delay_sweep_start_alignment_tolerance_ms"],
                ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
            )
            self.assertEqual(
                model["entry_delay_sweep_late_policy"],
                "mark_unavailable_exclude_from_ratios_and_estimates",
            )
            summary = lane.execution_summary()["entry_delay_sweep"]
            self.assertEqual(
                summary["request_start_alignment_tolerance_ms"],
                ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
            )
            self.assertTrue(summary["pnl_estimates_are_approximate"])
            for delay in (100, 250, 500):
                bucket = summary["by_delay_ms"][str(delay)]
                self.assertEqual(
                    bucket["statuses"],
                    {
                        ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE: 1,
                    },
                )
                self.assertEqual(
                    bucket["request_alignment_counts"],
                    {ENTRY_DELAY_SWEEP_ALIGNMENT_LATE: 1},
                )
                self.assertEqual(
                    bucket["execution_adjusted_estimate_count"], 0
                )
                self.assertIsNone(
                    bucket["entry_quote_output_ratio_vs_primary_mean"]
                )
            for delay in (750, 1_000):
                bucket = summary["by_delay_ms"][str(delay)]
                self.assertEqual(bucket["statuses"], {"ok": 1})
                self.assertEqual(
                    bucket["request_alignment_counts"],
                    {ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME: 1},
                )
                self.assertEqual(
                    bucket["execution_adjusted_estimate_count"], 1
                )
                self.assertIsNotNone(
                    bucket["request_start_delay_max_abs_ms"]
                )
                self.assertLessEqual(
                    bucket["request_start_delay_max_abs_ms"],
                    ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
                )
                self.assertEqual(
                    bucket["execution_adjusted_pnl_estimate_basis"],
                    "exit_quote_price_scaled_by_entry_quote_output",
                )

    def test_entry_delay_sweep_default_off_fingerprint_and_primary_unchanged(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as off_tmp, tempfile.TemporaryDirectory() as on_tmp:
            off_lane, off_row = self._run_closed_trade_async(off_tmp)
            self.assertNotIn("entry_delay_sweep", off_row)
            self.assertNotIn(
                "entry_delay_sweep_enabled", off_row["model"]
            )
            self.assertNotIn(
                "entry_delay_sweep", off_lane.execution_summary()
            )
            off_state = json.loads(
                (Path(off_tmp) / "state.json").read_text(encoding="utf-8")
            )
            self.assertNotIn(
                "execution_entry_delay_sweep", off_state
            )
            with mock.patch(
                "stream_lane.execution_aware.ENTRY_DELAY_SWEEP_MS",
                (5, 10, 15, 20, 25),
            ), mock.patch(
                "stream_lane.engine.ENTRY_DELAY_SWEEP_MS",
                (5, 10, 15, 20, 25),
                create=True,
            ):
                on_lane, on_row = self._run_closed_trade_async(
                    on_tmp,
                    config_overrides={
                        "execution_entry_delay_sweep": True,
                        "execution_quote_budget_per_trade": 9,
                    },
                )
            self.assertEqual(len(on_row["entry_delay_sweep"]), 5)
            self.assertEqual(
                on_lane.strategy_config(), off_lane.strategy_config()
            )
            self.assertNotIn(
                "execution_entry_delay_sweep",
                on_lane.strategy_config(),
            )
            off_trade = dict(off_lane.trades[0])
            on_trade = dict(on_lane.trades[0])
            for key in ("entry_ts", "exit_ts", "trigger_ts"):
                off_trade.pop(key, None)
                on_trade.pop(key, None)
            self.assertEqual(on_trade, off_trade)
            self.assertAlmostEqual(
                on_lane.balance_sol(), off_lane.balance_sol()
            )
            on_state = json.loads(
                (Path(on_tmp) / "state.json").read_text(encoding="utf-8")
            )
            self.assertTrue(on_state["execution_entry_delay_sweep"])

    def test_entry_delay_sweep_validation_and_cli_budget(self) -> None:
        from stream_lane.execution_aware import ENTRY_DELAY_SWEEP_MS

        self.assertEqual(ENTRY_DELAY_SWEEP_MS, (100, 250, 500, 750, 1_000))
        args = build_parser().parse_args([])
        self.assertFalse(args.execution_entry_delay_sweep)
        env_args = build_parser(
            {
                "LANE_EXECUTION_AWARE_PAPER": "1",
                "LANE_EXECUTION_ENTRY_DELAY_SWEEP": "1",
                "LANE_EXECUTION_QUOTE_BUDGET_PER_TRADE": "6",
            }
        ).parse_args([])
        self.assertTrue(env_args.execution_entry_delay_sweep)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--execution-entry-delay-sweep",
                        "--run-dir",
                        tmp,
                        "--no-notify",
                        "--status-every-s",
                        "0",
                    ]
                )
            self.assertIn(
                "requires --execution-aware-paper", str(raised.exception)
            )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "--execution-aware-paper",
                        "--quote-checks",
                        "--execution-entry-delay-sweep",
                        "--execution-quote-budget-per-trade",
                        "5",
                        "--run-dir",
                        tmp,
                        "--no-notify",
                        "--status-every-s",
                        "0",
                    ]
                )
            self.assertIn("quote-budget-per-trade >= 6", str(raised.exception))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                StreamMigrateLane(
                    LaneConfig(
                        run_dir=Path(tmp),
                        quote_checks=True,
                        execution_entry_delay_sweep=True,
                    ),
                    {},
                )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                StreamMigrateLane(
                    self._config(
                        tmp,
                        execution_entry_delay_sweep=True,
                        execution_quote_budget_per_trade=5,
                    ),
                    {},
                )

    def test_entry_delay_sweep_respects_isolated_quote_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "stream_lane.execution_aware.ENTRY_DELAY_SWEEP_MS",
            (20, 40, 60, 80, 100),
        ), mock.patch(
            "stream_lane.engine.ENTRY_DELAY_SWEEP_MS",
            (20, 40, 60, 80, 100),
            create=True,
        ):
            quotes = self._sweep_quotes(fail_entry_call=2)
            lane, row = self._run_closed_trade_async(
                tmp,
                config_overrides={
                    "execution_entry_delay_sweep": True,
                    "execution_quote_budget_per_trade": 6,
                    "execution_max_attempts": 2,
                },
                quotes=quotes,
            )
            self.assertEqual(row["entry_execution"]["status"], "ok")
            self.assertEqual(len(row["entry_execution"]["attempts"]), 2)
            self.assertEqual(row["entry_execution"]["attempts"][0]["status"], "quote_error")
            statuses = [item["status"] for item in row["entry_delay_sweep"]]
            self.assertEqual(
                statuses,
                ["ok", "ok", "ok", "ok", "quote_budget_exhausted"],
            )
            exhausted = row["entry_delay_sweep"][-1]
            self.assertEqual(exhausted["error"], "quote_budget_exhausted")
            self.assertIsNone(exhausted["entry_quote_out_amount"])
            self.assertEqual(
                exhausted["attempts"][0]["status"], "quote_budget_exhausted"
            )
            self.assertEqual(row["model"]["quote_requests_used"], 6)
            # The primary trade still closed and its quoted PnL remained
            # available from the primary path; only observer requests stopped
            # at the isolated budget.
            self.assertEqual(len(lane.trades), 1)
            self.assertIsNotNone(row["quoted_pnl"])
            self.assertIsNone(row["execution_adjusted_pnl"])

    def test_entry_delay_sweep_restart_marks_missed_intervals_unavailable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async def scenario() -> None:
                lane = StreamMigrateLane(
                    self._config(
                        tmp,
                        execution_entry_delay_sweep=True,
                        execution_quote_budget_per_trade=9,
                    ),
                    {},
                )
                lane.quotes = self._sweep_quotes()
                base = int(time.time() * 1000)
                with mock.patch(
                    "stream_lane.execution_aware.sample_entry_latency_ms",
                    return_value=0,
                ), mock.patch.object(
                    lane, "_schedule_execution_entry", return_value=None
                ):
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                state = json.loads(
                    (Path(tmp) / "state.json").read_text(encoding="utf-8")
                )
                entry = next(iter(state["execution_entries"].values()))
                self.assertEqual(len(entry["delay_sweep"]), 5)
                self.assertTrue(
                    all(item["status"] == "pending" for item in entry["delay_sweep"])
                )

            asyncio.run(scenario())
            restored = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_entry_delay_sweep=True,
                    execution_quote_budget_per_trade=9,
                ),
                {},
            )
            restored_quotes = self._sweep_quotes()
            restored.quotes = restored_quotes
            resume_now = int(time.time() * 1000) + 2_000

            async def resume() -> None:
                restored.load_state(now_ms=resume_now)
                restored._resume_execution_paper(now_ms=resume_now)
                await self._drain(restored)
                key = next(iter(restored._execution_entries))
                record = restored._execution_entries[key]
                self.assertEqual(
                    record["status"],
                    "entry_observation_unavailable_after_restart",
                )
                for item in record["delay_sweep"]:
                    self.assertEqual(
                        item["status"],
                        "entry_delay_unavailable_after_restart",
                    )
                    self.assertEqual(
                        item["error"], "target_ts_passed_before_restart"
                    )
                    self.assertIsNone(item["entry_quote"])
                self.assertEqual(restored_quotes.entry_calls, 0)

            asyncio.run(resume())

    def test_entry_delay_sweep_partial_restart_only_fetches_future_intervals(
        self,
    ) -> None:
        intervals = (100, 200, 300, 400, 500)
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "stream_lane.execution_aware.ENTRY_DELAY_SWEEP_MS", intervals
        ), mock.patch(
            "stream_lane.engine.ENTRY_DELAY_SWEEP_MS",
            intervals,
            create=True,
        ):
            async def scenario() -> int:
                lane = StreamMigrateLane(
                    self._config(
                        tmp,
                        execution_entry_delay_sweep=True,
                        execution_quote_budget_per_trade=9,
                    ),
                    {},
                )
                lane.quotes = self._sweep_quotes()
                base = int(time.time() * 1000)
                with mock.patch(
                    "stream_lane.execution_aware.sample_entry_latency_ms",
                    return_value=0,
                ), mock.patch.object(
                    lane, "_schedule_execution_entry", return_value=None
                ):
                    lane.handle_raw(json.dumps(migrate(timestamp=base)))
                    lane.handle_raw(
                        json.dumps(buy(base + 100, 1e-6, notional=0.1))
                    )
                    for _ in range(100):
                        if "MINT" in lane.positions:
                            break
                        await asyncio.sleep(0)
                state = json.loads(
                    (Path(tmp) / "state.json").read_text(encoding="utf-8")
                )
                entry = next(iter(state["execution_entries"].values()))
                return int(entry["entry_ts"])

            entry_ts = asyncio.run(scenario())
            restored = StreamMigrateLane(
                self._config(
                    tmp,
                    execution_entry_delay_sweep=True,
                    execution_quote_budget_per_trade=9,
                ),
                {},
            )
            restored_quotes = self._sweep_quotes()
            restored.quotes = restored_quotes
            # 100 and 200 ms targets passed during downtime; 300/400/500 did
            # not and remain eligible for their own time-aligned quote.
            resume_now = entry_ts + 250

            async def resume() -> None:
                restored.load_state(now_ms=resume_now)
                restored._resume_execution_paper(now_ms=resume_now)
                await self._drain(restored)
                key = next(iter(restored._execution_entries))
                record = restored._execution_entries[key]
                self.assertEqual(
                    record["status"],
                    "entry_observation_unavailable_after_restart",
                )
                statuses = {
                    item["delay_ms"]: item for item in record["delay_sweep"]
                }
                for delay in (100, 200):
                    self.assertEqual(
                        statuses[delay]["status"],
                        "entry_delay_unavailable_after_restart",
                    )
                    self.assertIsNone(statuses[delay]["entry_quote"])
                for delay in (300, 400, 500):
                    self.assertEqual(statuses[delay]["status"], "ok")
                    self.assertGreaterEqual(
                        statuses[delay]["observed_at_ms"],
                        statuses[delay]["target_ts"],
                    )
                    self.assertIsNotNone(statuses[delay]["entry_quote"])
                # Only the three future intervals made a quote request.
                self.assertEqual(restored_quotes.entry_calls, 3)

            asyncio.run(resume())


if __name__ == "__main__":
    unittest.main()
