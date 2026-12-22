"""Deterministic end-to-end paper-lane lifecycle and replay validation."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from paper_bot.models import FillQuote, WSOL_MINT
from stream_lane.engine import StreamMigrateLane
from stream_lane.models import LaneConfig
from stream_lane.replay import (
    _reference_pick_exit_price,
    compare_replays,
    frozen_v8_printcap10_config,
    iter_archive_events,
    main,
    replay_lane,
    replay_pair,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "replay_equivalence_events.jsonl"
)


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


def _fixture_events() -> list[dict]:
    return [
        json.loads(line)
        for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _signal_config(run_dir: Path, **overrides) -> LaneConfig:
    config = frozen_v8_printcap10_config(run_dir)
    return dataclasses.replace(config, **overrides) if overrides else config


def _feed_events(lane: StreamMigrateLane, events: list[dict]) -> None:
    """Drive a lane through the same event-time loop as replay_pair."""
    for event in events:
        raw = json.dumps(event)
        action = event.get("action")
        ts = event.get("timestamp")
        if action in ("migrate", "buy", "sell") and isinstance(ts, int):
            lane.expire_pending(ts)
            lane.handle_raw(raw)
            lane.close_due(ts)
        else:
            lane.handle_raw(raw)


class ReplayEquivalenceTests(unittest.TestCase):
    """Fixture replay must match the independent frozen reference reducer."""

    def test_fixture_replay_matches_reference_and_frozen_expectations(self) -> None:
        events = _fixture_events()
        with tempfile.TemporaryDirectory() as tmp:
            lane, reference = replay_pair(
                events, frozen_v8_printcap10_config(Path(tmp))
            )
        self.assertEqual(compare_replays(reference, lane), [])
        self.assertEqual(lane.skips, reference.skips)
        self.assertEqual(
            lane.skips,
            {
                "already_open": 1,
                "entry_window_expired": 1,
                "first_print_too_large": 1,
                "first_print_too_small": 1,
                "liquidity_or_pool": 1,
                "non_wsol_quote": 1,
            },
        )
        self.assertEqual(lane.messages_seen, len(events))
        self.assertEqual(lane.migrations_seen, 9)
        self.assertEqual(lane.first_print_accepted, 3)
        self.assertEqual(
            [trade["mint"] for trade in lane.trades],
            ["MINT_ALPHA", "MINT_EDGE", "MINT_PEND"],
        )
        self.assertEqual(lane.open_positions, [])
        self.assertEqual(lane.pending, [])

        by_mint = {trade["mint"]: trade for trade in lane.trades}
        alpha = by_mint["MINT_ALPHA"]
        self.assertEqual(alpha["entry_ts"], 1_000_050)
        self.assertEqual(alpha["entry_px"], 0.01)
        self.assertEqual(alpha["entry_notional_sol"], 1.0)
        self.assertEqual(alpha["exit_ts"], 1_030_050)
        self.assertEqual(alpha["exit_px"], 0.009)
        self.assertEqual(alpha["exit_reason"], "horizon")
        self.assertAlmostEqual(alpha["return_pct"], -0.1, places=12)
        expected_alpha_pnl = 0.2 * (
            (0.9 * (1 - 0.0125) / (1 + 0.0125)) - 1.0
        )
        self.assertAlmostEqual(
            alpha["pnl_sol"], expected_alpha_pnl, places=12
        )

        edge = by_mint["MINT_EDGE"]
        self.assertEqual(edge["entry_ts"], 1_005_150)
        self.assertEqual(edge["entry_px"], 0.02)
        self.assertEqual(edge["entry_notional_sol"], 0.6)
        self.assertEqual(edge["exit_ts"], 1_035_150)
        self.assertEqual(edge["exit_px"], 0.025)
        self.assertEqual(edge["exit_reason"], "horizon")
        self.assertAlmostEqual(edge["return_pct"], 0.25, places=12)
        expected_edge_pnl = 0.2 * (
            (1.25 * (1 - 0.0125) / (1 + 0.0125)) - 1.0
        )
        self.assertAlmostEqual(
            edge["pnl_sol"], expected_edge_pnl, places=12
        )

        pend = by_mint["MINT_PEND"]
        self.assertEqual(pend["entry_ts"], 1_006_030)
        self.assertEqual(pend["exit_px"], 0.03)
        self.assertAlmostEqual(pend["return_pct"], 0.0, places=12)
        expected_pend_pnl = 0.2 * (
            (1.0 * (1 - 0.0125) / (1 + 0.0125)) - 1.0
        )
        self.assertAlmostEqual(
            pend["pnl_sol"], expected_pend_pnl, places=12
        )
        total_pnl = sum(trade["pnl_sol"] for trade in lane.trades)
        self.assertAlmostEqual(
            lane.balance_sol, 10.0 + total_pnl, places=12
        )

    def test_replay_is_deterministic_and_restart_equivalent(self) -> None:
        events = _fixture_events()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run1 = root / "run1"
            run2 = root / "run2"
            first_run = replay_lane(
                events, _signal_config(run1), work_dir=run1
            )
            second_run = replay_lane(
                events, _signal_config(run2), work_dir=run2
            )
            first_bytes = (run1 / "trades.jsonl").read_bytes()
            second_bytes = (run2 / "trades.jsonl").read_bytes()
            uninterrupted = replay_lane(events, _signal_config(root / "run3"))
        self.assertEqual(first_run, second_run)
        self.assertEqual(first_bytes, second_bytes)
        self.assertEqual(first_run, uninterrupted)

        # Stop with three positions open after all their in-window prints,
        # persist state, restart on the same run directory and feed the rest.
        split = next(
            index
            for index, event in enumerate(events)
            if event["timestamp"] == 1_030_051
        )
        prefix = events[:split]
        suffix = events[split:]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "restarted"
            config = _signal_config(run_dir)
            original = StreamMigrateLane(config, {})
            _feed_events(original, prefix)
            self.assertEqual(
                sorted(original.positions), ["MINT_ALPHA", "MINT_EDGE", "MINT_PEND"]
            )
            original.persist_state()
            restarted = StreamMigrateLane(config, {})
            restarted.load_state(now_ms=1_006_030)
            self.assertEqual(
                sorted(restarted.positions),
                ["MINT_ALPHA", "MINT_EDGE", "MINT_PEND"],
            )
            _feed_events(restarted, suffix)
            restarted.close_due(events[-1]["timestamp"])
            self.assertEqual(restarted.trades, uninterrupted.trades)
            self.assertEqual(
                {k: int(v) for k, v in restarted.skips.items() if v},
                uninterrupted.skips,
            )
            self.assertEqual(
                restarted.first_print_accepted,
                uninterrupted.first_print_accepted,
            )
            self.assertAlmostEqual(
                restarted.balance_sol(),
                uninterrupted.balance_sol,
                places=12,
            )

    def test_write_off_and_max_open_boundaries_match_reference(self) -> None:
        events = [
            {
                "action": "migrate",
                "mint": "MINT_A",
                "timestamp": 1_000,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-a",
            },
            {
                "action": "migrate",
                "mint": "MINT_B",
                "timestamp": 1_010,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-b",
            },
            {
                "action": "buy",
                "mint": "MINT_A",
                "timestamp": 1_050,
                "priceSol": 0.01,
                "quoteAmount": 0.5,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-a",
            },
            {
                "action": "buy",
                "mint": "MINT_B",
                "timestamp": 1_060,
                "priceSol": 0.02,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-b",
            },
            {
                "action": "sell",
                "mint": "MINT_A",
                "timestamp": 2_100,
                "priceSol": 0.02,
                "quoteAmount": 0.2,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-a",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = _signal_config(
                Path(tmp),
                max_open=1,
                horizon_ms=1_000,
                freshness_ms=100,
                notional_sol=0.25,
            )
            lane, reference = replay_pair(events, config)
        self.assertEqual(compare_replays(reference, lane), [])
        self.assertEqual(lane.skips.get("max_open"), 1)
        self.assertEqual(len(lane.trades), 1)
        trade = lane.trades[0]
        self.assertEqual(trade["mint"], "MINT_A")
        self.assertEqual(trade["exit_reason"], "write_off")
        self.assertIsNone(trade["exit_px"])
        self.assertEqual(trade["exit_ts"], 2_050)
        self.assertAlmostEqual(trade["return_pct"], -1.0, places=12)
        self.assertAlmostEqual(trade["pnl_sol"], -0.25, places=12)
        self.assertAlmostEqual(lane.balance_sol, 9.75, places=12)

    def test_archive_reader_and_cli_replay_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.jsonl"
            valid = json.dumps(_migrate())
            path.write_text(
                "\n".join(
                    [
                        valid,
                        "{torn json",
                        "[1, 2, 3]",
                        json.dumps({"action": "unknown", "timestamp": 1}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            stats: dict[str, Any] = {}
            events = list(iter_archive_events([path], stats=stats))
        self.assertEqual(len(events), 2)
        self.assertEqual(
            stats,
            {
                "lines": 4,
                "parse_errors": 1,
                "non_objects": 1,
                "events": 2,
                "scan_complete": True,
            },
        )

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([str(FIXTURE_PATH)])
        self.assertEqual(code, 0)
        output = out.getvalue()
        self.assertIn("strategy equivalence: EQUIVALENT", output)
        self.assertIn("archive integrity: CLEAN", output)
        self.assertIn("replay validation: PASS", output)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([str(FIXTURE_PATH), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["validation_passed"])
        self.assertTrue(payload["strategy_equivalent"])
        self.assertTrue(payload["archive_integrity"]["clean"])
        self.assertTrue(payload["archive_integrity"]["complete"])
        self.assertTrue(payload["archive_integrity"]["scan_complete"])
        self.assertFalse(payload["archive_integrity"]["partial"])
        self.assertTrue(payload["archive_integrity"]["acceptable"])
        self.assertFalse(payload["archive_integrity"]["allow_dirty"])
        self.assertEqual(payload["archive_integrity"]["parse_errors"], 0)
        self.assertEqual(payload["archive_integrity"]["non_objects"], 0)
        self.assertEqual(payload["archive_integrity"]["max_events"], 0)
        self.assertEqual(payload["replayed_events"], len(_fixture_events()))
        self.assertEqual(payload["mismatches"], [])

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([str(FIXTURE_PATH), "--json", "--max-events", "5"])
        self.assertEqual(code, 1)
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["validation_passed"])
        self.assertTrue(payload["strategy_equivalent"])
        self.assertTrue(payload["archive_integrity"]["clean"])
        self.assertFalse(payload["archive_integrity"]["complete"])
        self.assertFalse(payload["archive_integrity"]["scan_complete"])
        self.assertTrue(payload["archive_integrity"]["partial"])
        self.assertFalse(payload["archive_integrity"]["acceptable"])
        self.assertEqual(payload["archive_integrity"]["max_events"], 5)
        self.assertEqual(payload["archive_integrity"]["events"], 5)
        self.assertEqual(payload["input"]["lines"], 5)
        self.assertEqual(payload["lane"]["messages_seen"], 5)
        self.assertEqual(payload["reference"]["messages_seen"], 5)
        self.assertEqual(payload["replayed_events"], 5)
        self.assertEqual(payload["mismatches"], [])

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(
                [
                    str(FIXTURE_PATH),
                    "--json",
                    "--max-events",
                    "5",
                    "--allow-partial",
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["validation_passed"])
        self.assertTrue(payload["strategy_equivalent"])
        self.assertFalse(payload["archive_integrity"]["complete"])
        self.assertTrue(payload["archive_integrity"]["partial"])
        self.assertTrue(payload["archive_integrity"]["allow_partial"])
        self.assertTrue(payload["archive_integrity"]["acceptable"])

    def test_cli_rejects_negative_and_non_integer_max_events(self) -> None:
        for bad_value in ("-1", "not-an-int"):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as raised:
                    main([str(FIXTURE_PATH), "--max-events", bad_value])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--max-events", err.getvalue())

    def test_cli_rejects_dirty_archive_unless_allow_dirty(self) -> None:
        fixture_lines = [
            line
            for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with tempfile.TemporaryDirectory() as tmp:
            malformed = Path(tmp) / "malformed.jsonl"
            malformed.write_text(
                "\n".join(fixture_lines + ["{torn json"]) + "\n",
                encoding="utf-8",
            )
            non_object = Path(tmp) / "non_object.jsonl"
            non_object.write_text(
                "\n".join(fixture_lines + ["[1, 2, 3]"]) + "\n",
                encoding="utf-8",
            )

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(malformed)])
            self.assertEqual(code, 1)
            output = out.getvalue()
            self.assertIn("strategy equivalence: EQUIVALENT", output)
            self.assertIn("archive integrity: DIRTY", output)
            self.assertIn("parse_errors=1", output)
            self.assertIn("replay validation: FAIL", output)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(malformed), "--json"])
            self.assertEqual(code, 1)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["strategy_equivalent"])
            self.assertFalse(payload["validation_passed"])
            self.assertFalse(payload["archive_integrity"]["clean"])
            self.assertTrue(payload["archive_integrity"]["complete"])
            self.assertFalse(payload["archive_integrity"]["partial"])
            self.assertFalse(payload["archive_integrity"]["acceptable"])
            self.assertEqual(payload["archive_integrity"]["parse_errors"], 1)
            self.assertEqual(payload["archive_integrity"]["non_objects"], 0)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(malformed), "--json", "--allow-dirty"])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["strategy_equivalent"])
            self.assertTrue(payload["validation_passed"])
            self.assertFalse(payload["archive_integrity"]["clean"])
            self.assertTrue(payload["archive_integrity"]["dirty"])
            self.assertTrue(payload["archive_integrity"]["allow_dirty"])
            self.assertTrue(payload["archive_integrity"]["acceptable"])
            self.assertFalse(payload["archive_integrity"]["partial"])

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(non_object), "--json"])
            self.assertEqual(code, 1)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["strategy_equivalent"])
            self.assertFalse(payload["validation_passed"])
            self.assertFalse(payload["archive_integrity"]["clean"])
            self.assertEqual(payload["archive_integrity"]["parse_errors"], 0)
            self.assertEqual(payload["archive_integrity"]["non_objects"], 1)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(non_object), "--allow-dirty"])
            self.assertEqual(code, 0)
            output = out.getvalue()
            self.assertIn("archive integrity: DIRTY", output)
            self.assertIn("dirty archive accepted", output)
            self.assertIn("replay validation: PASS (dirty archive accepted)", output)

    def test_bounded_replay_does_not_validate_unread_dirty_lines(self) -> None:
        fixture_lines = [
            line
            for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dirty_after_limit.jsonl"
            path.write_text(
                "\n".join(fixture_lines[:5] + ["{torn json"])
                + "\n"
                + "\n".join(fixture_lines[5:])
                + "\n",
                encoding="utf-8",
            )

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(path), "--max-events", "5", "--json"])
            self.assertEqual(code, 1)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["strategy_equivalent"])
            self.assertFalse(payload["validation_passed"])
            self.assertFalse(payload["archive_integrity"]["complete"])
            self.assertFalse(payload["archive_integrity"]["scan_complete"])
            self.assertTrue(payload["archive_integrity"]["partial"])
            self.assertEqual(payload["archive_integrity"]["status"], "PARTIAL")
            self.assertEqual(payload["archive_integrity"]["parse_errors"], 0)
            self.assertEqual(payload["archive_integrity"]["lines"], 5)
            self.assertEqual(payload["archive_integrity"]["events"], 5)
            self.assertEqual(payload["replayed_events"], 5)
            self.assertEqual(payload["lane"]["messages_seen"], 5)
            self.assertEqual(payload["reference"]["messages_seen"], 5)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(path), "--json"])
            self.assertEqual(code, 1)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["strategy_equivalent"])
            self.assertFalse(payload["validation_passed"])
            self.assertTrue(payload["archive_integrity"]["complete"])
            self.assertFalse(payload["archive_integrity"]["clean"])
            self.assertEqual(payload["archive_integrity"]["parse_errors"], 1)

    def test_reference_frozen_edge_vectors(self) -> None:
        events = [
            {
                "action": "migrate",
                "mint": "MINT_BOUNDARY",
                "timestamp": 0,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-boundary",
            },
            {
                "action": "migrate",
                "mint": "MINT_EXTREME",
                "timestamp": 0,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-extreme",
            },
            {
                "action": "migrate",
                "mint": "MINT_BAD_FIELDS",
                "timestamp": 10,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-bad",
            },
            {
                "action": "migrate",
                "mint": "MINT_BAD_LIQ",
                "timestamp": 20,
                "quoteInPool": None,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-bad-liq",
            },
            {
                "action": "migrate",
                "mint": "MINT_DUP",
                "timestamp": 30,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-dup",
            },
            {
                "action": "migrate",
                "mint": "MINT_DUP",
                "timestamp": 40,
                "quoteInPool": 40.0,
                "quoteMint": WSOL_MINT,
                "pool": "pump-amm",
                "poolId": "pool-dup",
            },
            {
                "action": "buy",
                "mint": "MINT_EXTREME",
                "timestamp": 50,
                "priceSol": 0.01,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-extreme",
            },
            {
                "action": "buy",
                "mint": "MINT_DUP",
                "timestamp": 50,
                "priceSol": 0.01,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-dup",
            },
            {
                "action": "buy",
                "mint": "MINT_DUP",
                "timestamp": 60,
                "priceSol": 0.02,
                "quoteAmount": 2.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-dup",
            },
            {
                "action": "buy",
                "mint": "MINT_BAD_FIELDS",
                "timestamp": 70,
                "priceSol": 0.0,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-bad",
            },
            {
                "action": "buy",
                "mint": "MINT_BAD_FIELDS",
                "timestamp": 75,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-bad",
            },
            {
                "action": "buy",
                "mint": "MINT_BAD_FIELDS",
                "timestamp": 80,
                "priceSol": 0.01,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-bad",
            },
            {
                "action": "sell",
                "mint": "MINT_BAD_FIELDS",
                "timestamp": 90,
                "priceSol": -1.0,
                "quoteAmount": 0.2,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-bad",
            },
            {
                "action": "buy",
                "mint": "MINT_BOUNDARY",
                "timestamp": 100,
                "priceSol": 0.01,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-boundary",
            },
            {
                "action": "sell",
                "mint": "MINT_DUP",
                "timestamp": 1045,
                "priceSol": 0.03,
                "quoteAmount": 0.3,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-dup",
            },
            {
                "action": "sell",
                "mint": "MINT_EXTREME",
                "timestamp": 1050,
                "priceSol": 1_000_000_000.0,
                "quoteAmount": 1.0,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-extreme",
            },
            {
                "action": "sell",
                "mint": "MINT_BAD_FIELDS",
                "timestamp": 1081,
                "priceSol": 0.02,
                "quoteAmount": 0.2,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-bad",
            },
            {
                "action": "sell",
                "mint": "MINT_BOUNDARY",
                "timestamp": 1099,
                "priceSol": 0.03,
                "quoteAmount": 0.3,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-boundary",
            },
            {
                "action": "sell",
                "mint": "MINT_BOUNDARY",
                "timestamp": 1099,
                "priceSol": 0.04,
                "quoteAmount": 0.4,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-boundary",
            },
            {
                "action": "sell",
                "mint": "MINT_BOUNDARY",
                "timestamp": 1100,
                "priceSol": 0.045,
                "quoteAmount": 0.45,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-boundary",
            },
            {
                "action": "sell",
                "mint": "MINT_BOUNDARY",
                "timestamp": 1101,
                "priceSol": 0.05,
                "quoteAmount": 0.5,
                "quoteMint": WSOL_MINT,
                "poolId": "pool-boundary",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = _signal_config(
                Path(tmp),
                horizon_ms=1_000,
                freshness_ms=100,
                entry_deadline_ms=100,
                entry_window_ms=500,
                notional_sol=0.2,
                fee=0.0125,
            )
            lane, reference = replay_pair(events, config)
        self.assertEqual(compare_replays(reference, lane), [])
        self.assertEqual(lane.skips.get("already_open"), 1)
        self.assertEqual(lane.skips.get("liquidity_or_pool"), 1)
        by_mint = {trade["mint"]: trade for trade in lane.trades}
        self.assertEqual(
            set(by_mint),
            {"MINT_BOUNDARY", "MINT_EXTREME", "MINT_BAD_FIELDS", "MINT_DUP"},
        )
        boundary = by_mint["MINT_BOUNDARY"]
        self.assertEqual(boundary["entry_ts"], 100)
        self.assertEqual(boundary["exit_ts"], 1_100)
        self.assertEqual(boundary["exit_px"], 0.045)
        self.assertAlmostEqual(boundary["return_pct"], 3.5, places=12)
        boundary_pnl = 0.2 * (
            (4.5 * (1 - 0.0125) / (1 + 0.0125)) - 1.0
        )
        self.assertAlmostEqual(boundary["pnl_sol"], boundary_pnl, places=12)

        extreme = by_mint["MINT_EXTREME"]
        self.assertEqual(extreme["exit_px"], 1_000_000_000.0)
        self.assertAlmostEqual(extreme["return_pct"], 9.99, places=12)
        extreme_pnl = 0.2 * (
            (10.99 * (1 - 0.0125) / (1 + 0.0125)) - 1.0
        )
        self.assertAlmostEqual(extreme["pnl_sol"], extreme_pnl, places=12)

        bad_fields = by_mint["MINT_BAD_FIELDS"]
        self.assertEqual(bad_fields["entry_ts"], 80)
        self.assertEqual(bad_fields["exit_reason"], "write_off")
        self.assertIsNone(bad_fields["exit_px"])
        self.assertAlmostEqual(bad_fields["return_pct"], -1.0, places=12)
        self.assertAlmostEqual(bad_fields["pnl_sol"], -0.2, places=12)

        duplicate = by_mint["MINT_DUP"]
        self.assertEqual(duplicate["entry_ts"], 50)
        self.assertEqual(duplicate["exit_ts"], 1_050)
        self.assertEqual(duplicate["exit_px"], 0.03)
        self.assertAlmostEqual(duplicate["return_pct"], 2.0, places=12)
        duplicate_pnl = 0.2 * (
            (3.0 * (1 - 0.0125) / (1 + 0.0125)) - 1.0
        )
        self.assertAlmostEqual(duplicate["pnl_sol"], duplicate_pnl, places=12)

        # Equal-timestamp prints resolve to the later print; boundary prints
        # at exactly the deadline are eligible while post-deadline prints are not.
        self.assertEqual(
            _reference_pick_exit_price(
                [(1_099, 0.03), (1_099, 0.04)],
                1_100,
                freshness_ms=100,
            ),
            0.04,
        )
        self.assertEqual(
            _reference_pick_exit_price(
                [(1_099, 0.03), (1_100, 0.04), (1_100, 0.045), (1_101, 0.05)],
                1_100,
                freshness_ms=100,
            ),
            0.045,
        )

    def test_reference_reducer_detects_production_formula_regression(self) -> None:
        events = _fixture_events()
        with tempfile.TemporaryDirectory() as tmp:
            config = frozen_v8_printcap10_config(Path(tmp))
            with mock.patch(
                "stream_lane.engine.trade_return",
                return_value=(0.0, 0.0),
            ):
                lane, reference = replay_pair(events, config)
        mismatches = compare_replays(reference, lane)
        self.assertTrue(mismatches)
        self.assertTrue(
            any(
                item["scope"] == "trade"
                and item["field"] in {"return_pct", "pnl_sol"}
                for item in mismatches
            )
        )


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

    async def test_quoted_paper_replay_is_deterministic(self) -> None:
        async def run_once() -> tuple[list[dict], list[tuple[str, str]]]:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            run_dir = Path(tmp.name)
            config = LaneConfig(
                run_dir=run_dir,
                record_filters=False,
                notify=False,
                quote_checks=True,
                entry_quote_required=True,
                quote_timeout_s=0.2,
                horizon_ms=30_000,
                freshness_ms=60_000,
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
            lane.handle_raw(json.dumps(_buy(1_000_050, 0.01)))
            for _ in range(40):
                await asyncio.sleep(0)
                if "MINT" in lane.positions and not lane.quote_tasks:
                    break
            lane.handle_raw(json.dumps(_sell(1_010_000, 0.011)))
            lane.close_due(1_030_050)
            for _ in range(40):
                await asyncio.sleep(0)
                if not lane.quote_tasks:
                    break
            await lane.shutdown()
            return [dict(trade) for trade in lane.trades], list(fake.calls)

        first_trades, first_calls = await run_once()
        second_trades, second_calls = await run_once()
        self.assertEqual(first_trades, second_trades)
        self.assertEqual(first_calls, second_calls)
        self.assertEqual(len(first_trades), 1)
        trade = first_trades[0]
        self.assertEqual(trade["exit_reason"], "horizon")
        self.assertAlmostEqual(trade["return_pct"], 0.10, places=12)
        expected_pnl = 0.2 * ((1.10 * (1 - 0.0125) / (1 + 0.0125)) - 1.0)
        self.assertAlmostEqual(trade["pnl_sol"], expected_pnl, places=12)
        self.assertEqual(trade["entry_out_amount"], 20_000_000)


if __name__ == "__main__":
    unittest.main()
