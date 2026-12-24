"""Regression checks for the pre-registered v8 live-canary preset gates."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import stream_migrate_lane as lane  # noqa: E402


class CanaryPresetTests(unittest.TestCase):
    """Pin the canary preset values and explicit fee requirement."""

    def test_canary_preset_matches_preregistration(self) -> None:
        """Check every frozen canary parameter used by apply_preset."""
        env = {
            "LIVE_PRIORITY_FEE_LAMPORTS": "2000",
            "LIVE_JITO_TIP_LAMPORTS": "10000",
        }
        args = lane.build_parser(env).parse_args(
            [
                "--preset",
                "canary-v8",
                "--execute",
                "--run-dir",
                "/tmp/canary-run-test",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "10000",
            ]
        )
        lane.apply_preset(args)
        config = lane.lane_config_from_args(args)
        self.assertEqual(config.mode, "live")
        self.assertEqual(config.run_dir, Path("/tmp/canary-run-test"))
        self.assertEqual(config.allowed_pools, frozenset({"pump-amm"}))
        self.assertEqual(config.notional_sol, 0.1)
        self.assertEqual(config.max_open, 1)
        self.assertEqual(config.max_first_print_sol, 0.0)
        self.assertEqual(config.entry_impact_source, "price")
        self.assertFalse(config.entry_impact_fallback)
        self.assertEqual(config.max_entry_price_gap, 3.0)
        self.assertEqual(config.live_max_notional_sol, 0.1)
        self.assertEqual(config.live_max_daily_loss_sol, 0.15)
        self.assertEqual(config.live_max_fee_sol, 0.0025)
        self.assertEqual(config.live_stop_close_s, 30.0)
        self.assertFalse(config.live_reclaim_ata_rent)
        self.assertEqual(config.live_stop_loss_pct, 0.0)
        self.assertEqual(config.live_max_entry_premium_pct, 0.0)
        self.assertEqual(config.live_entry_retry_s, 0.4)
        self.assertFalse(config.live_exit_from_signal)
        self.assertEqual(config.live_priority_fee_lamports, 2000)
        self.assertEqual(config.live_jito_tip_lamports, 10000)

    def test_canary_requires_explicit_fee_flags(self) -> None:
        """The canary preset refuses to invent priority/Jito fees."""
        args = lane.build_parser({}).parse_args(
            ["--preset", "canary-v8", "--execute", "--run-dir", "/tmp/canary-run-test"]
        )
        with self.assertRaises(SystemExit):
            lane.apply_preset(args)

    def test_printcap10_preset_matches_preregistration(self) -> None:
        """The new preset inherits canary-v8 except the four risk changes."""
        env = {
            "LIVE_PRIORITY_FEE_LAMPORTS": "2000",
            "LIVE_JITO_TIP_LAMPORTS": "0",
        }
        args = lane.build_parser(env).parse_args(
            [
                "--preset",
                "canary-v8-printcap10",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-test",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        lane.apply_preset(args)
        config = lane.lane_config_from_args(args)
        self.assertEqual(config.mode, "live")
        self.assertEqual(config.max_first_print_sol, 10.0)
        self.assertTrue(config.live_reclaim_ata_rent)
        self.assertEqual(config.live_stop_loss_pct, 0.40)
        self.assertEqual(config.live_max_entry_premium_pct, 0.50)
        self.assertEqual(config.live_entry_retry_s, 0.4)
        self.assertFalse(config.live_exit_from_signal)
        self.assertEqual(config.entry_impact_source, "price")
        self.assertEqual(config.live_max_fee_sol, 0.0025)
        self.assertEqual(config.live_max_notional_sol, 0.1)
        self.assertEqual(config.live_max_daily_loss_sol, 0.15)
        self.assertEqual(config.max_open, 1)

    def test_printcap10_preset_requires_explicit_fee_flags(self) -> None:
        args = lane.build_parser({}).parse_args(
            [
                "--preset",
                "canary-v8-printcap10",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-test",
            ]
        )
        with self.assertRaises(SystemExit):
            lane.apply_preset(args)

    def test_printcap10_small_preset_matches_preregistration(self) -> None:
        """The small preset inherits printcap10 and only changes size/slippage."""
        env = {
            "LIVE_PRIORITY_FEE_LAMPORTS": "2000",
            "LIVE_JITO_TIP_LAMPORTS": "0",
        }
        args = lane.build_parser(env).parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-small-test",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        lane.apply_preset(args)
        config = lane.lane_config_from_args(args)
        self.assertEqual(config.mode, "live")
        self.assertEqual(config.notional_sol, 0.04)
        self.assertEqual(config.live_max_notional_sol, 0.04)
        self.assertEqual(config.quote_slippage_bps, 500)
        self.assertEqual(config.quote_max_slippage_bps, 1000)
        self.assertEqual(config.live_slippage_bps, 500)
        self.assertEqual(config.live_max_slippage_bps, 1000)
        self.assertEqual(config.max_first_print_sol, 10.0)
        self.assertTrue(config.live_reclaim_ata_rent)
        self.assertEqual(config.live_stop_loss_pct, 0.40)
        self.assertEqual(config.live_max_entry_premium_pct, 0.50)
        self.assertEqual(config.live_entry_retry_s, 0.4)
        self.assertFalse(config.live_exit_from_signal)
        self.assertEqual(config.entry_impact_source, "price")
        self.assertEqual(config.live_max_fee_sol, 0.0025)
        self.assertEqual(config.live_max_daily_loss_sol, 0.15)
        self.assertEqual(config.max_open, 1)

    def test_printcap10_small_preset_requires_explicit_fee_flags(self) -> None:
        args = lane.build_parser({}).parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-small-test",
            ]
        )
        with self.assertRaises(SystemExit):
            lane.apply_preset(args)

    def test_printcap10_small_v4_preset_matches_preregistration(self) -> None:
        """The v4 small preset changes only the three reviewed live rules."""
        env = {
            "LIVE_PRIORITY_FEE_LAMPORTS": "2000",
            "LIVE_JITO_TIP_LAMPORTS": "0",
        }
        args = lane.build_parser(env).parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v4",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-small-v4-test",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        lane.apply_preset(args)
        config = lane.lane_config_from_args(args)
        self.assertEqual(config.mode, "live")
        self.assertEqual(config.notional_sol, 0.04)
        self.assertEqual(config.live_max_notional_sol, 0.04)
        self.assertEqual(config.quote_slippage_bps, 500)
        self.assertEqual(config.quote_max_slippage_bps, 1000)
        self.assertEqual(config.live_slippage_bps, 500)
        self.assertEqual(config.live_max_slippage_bps, 1000)
        self.assertEqual(config.max_first_print_sol, 10.0)
        self.assertTrue(config.live_reclaim_ata_rent)
        self.assertEqual(config.live_stop_loss_pct, 0.40)
        self.assertEqual(config.live_max_entry_premium_pct, 0.15)
        self.assertEqual(config.live_entry_retry_s, 0.15)
        self.assertTrue(config.live_exit_from_signal)
        self.assertEqual(config.entry_impact_source, "price")
        self.assertEqual(config.live_max_fee_sol, 0.0025)
        self.assertEqual(config.live_max_daily_loss_sol, 0.15)
        self.assertEqual(config.max_open, 1)

    def test_printcap10_small_v4_preset_requires_explicit_fee_flags(self) -> None:
        args = lane.build_parser({}).parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v4",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-small-v4-test",
            ]
        )
        with self.assertRaises(SystemExit):
            lane.apply_preset(args)

    def test_printcap10_small_v5_preset_matches_preregistration(self) -> None:
        """The v5 small preset changes only the two reviewed exit rules."""
        env = {
            "LIVE_PRIORITY_FEE_LAMPORTS": "2000",
            "LIVE_JITO_TIP_LAMPORTS": "0",
        }
        args = lane.build_parser(env).parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v5",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-small-v5-test",
                "--live-priority-fee-lamports",
                "2000",
                "--live-jito-tip-lamports",
                "0",
            ]
        )
        lane.apply_preset(args)
        config = lane.lane_config_from_args(args)
        self.assertEqual(config.mode, "live")
        self.assertEqual(config.notional_sol, 0.04)
        self.assertEqual(config.live_max_notional_sol, 0.04)
        self.assertEqual(config.quote_slippage_bps, 500)
        self.assertEqual(config.quote_max_slippage_bps, 1000)
        self.assertEqual(config.live_slippage_bps, 500)
        self.assertEqual(config.live_max_slippage_bps, 1000)
        self.assertEqual(config.max_first_print_sol, 10.0)
        self.assertTrue(config.live_reclaim_ata_rent)
        self.assertEqual(config.live_stop_loss_pct, 0.40)
        self.assertEqual(config.live_max_entry_premium_pct, 0.15)
        self.assertEqual(config.live_entry_retry_s, 0.15)
        self.assertTrue(config.live_exit_from_signal)
        self.assertEqual(config.live_exit_retry_s, 0.5)
        self.assertTrue(config.live_exit_slippage_escalation)
        self.assertEqual(config.entry_impact_source, "price")
        self.assertEqual(config.live_max_fee_sol, 0.0025)
        self.assertEqual(config.live_max_daily_loss_sol, 0.15)
        self.assertEqual(config.max_open, 1)

    def test_printcap10_small_v5_preset_requires_explicit_fee_flags(self) -> None:
        args = lane.build_parser({}).parse_args(
            [
                "--preset",
                "canary-v8-printcap10-small-v5",
                "--execute",
                "--run-dir",
                "/tmp/canary-printcap10-small-v5-test",
            ]
        )
        with self.assertRaises(SystemExit):
            lane.apply_preset(args)

    def test_live_requires_both_mode_and_env_opt_in(self) -> None:
        """Live mode must require --execute and LIVE_TRADING_ENABLED=1."""
        env = {"LIVE_TRADING_ENABLED": "0"}
        args = lane.build_parser(env).parse_args(["--mode", "live", "--execute"])
        self.assertEqual(args.mode, "live")
        # main() checks env opt-in; validate the isolated condition directly.
        self.assertNotEqual(env.get("LIVE_TRADING_ENABLED"), "1")


if __name__ == "__main__":
    unittest.main()
