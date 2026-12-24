"""Frozen v8-printcap10 constants, strategy keys and canary preset."""

from __future__ import annotations

import logging
from typing import Any

WSOL_MINT = "So11111111111111111111111111111111111111112"
DEFAULT_URL = "wss://stream.pumpapi.io/"
DEFAULT_POOLS = frozenset({"meteora-damm-v2", "pump-amm"})
RETURN_CAP = 9.99
MAX_PRINT_HISTORY = 240

LOGGER = logging.getLogger("stream_migrate")

STRATEGY_KEYS: tuple[str, ...] = (
    "url",
    "min_liquidity_sol",
    "allowed_pools",
    "horizon_ms",
    "tick_ms",
    "freshness_ms",
    "entry_window_ms",
    "entry_deadline_ms",
    "min_notional_sol",
    "min_first_print_sol",
    "max_first_print_sol",
    "notional_sol",
    "starting_sol",
    "fee",
    "max_open",
    "quote_checks",
    "entry_quote_required",
    "quote_slippage_bps",
    "quote_max_slippage_bps",
    "quote_timeout_s",
    "max_entry_price_impact_pct",
    "max_entry_price_gap",
    "entry_impact_fallback",
    "entry_quote_not_ready_retries",
)

# Execution settings that only exist in live mode. They are part of the live
# fingerprint so a resumed canary cannot silently change its fee, tip or
# safety envelope. Paper runs do not record or compare them.
LIVE_STRATEGY_KEYS: tuple[str, ...] = (
    "live_max_notional_sol",
    "live_min_sol_reserve",
    "live_max_daily_loss_sol",
    "live_slippage_bps",
    "live_max_slippage_bps",
    "live_priority_fee_lamports",
    "live_jito_tip_lamports",
    "live_close_retry_s",
    "live_close_on_stop",
    "live_stop_close_s",
    "live_reclaim_ata_rent",
    "live_wallet_drift_sol",
    "live_reconcile_interval_s",
    "live_max_fee_sol",
    "entry_impact_source",
    # Live-only risk controls. 0 disables each, so the frozen canary keeps
    # its original semantics; a new preset can pin explicit values.
    "live_stop_loss_pct",
    "live_max_entry_premium_pct",
    # Live execution timing controls. Frozen here so a resumed live run cannot
    # silently change its entry retry cadence or its exit-horizon anchor.
    "live_entry_retry_s",
    "live_exit_from_signal",
    # Exit retry/slippage controls added for the v5 small preset. 0/False keep
    # the earlier frozen presets' fixed exit retry delay and tolerance.
    "live_exit_retry_s",
    "live_exit_slippage_escalation",
)


# Frozen v8 live-canary parameters. Source of truth:
# docs/V8_LIVE_CANARY_PREREGISTRATION.md. ``--preset canary-v8`` applies these,
# and ``test_canary_preset_matches_preregistration`` pins them, so the operator
# cannot drift the canary onto the CLI defaults by forgetting a flag.
#
# The priority fee and Jito tip are deliberately absent: the preregistration
# requires the fee to be chosen explicitly, and this code must not invent one.
# ``apply_preset`` refuses the preset until both are supplied on the CLI.
CANARY_V8: dict[str, Any] = {
    "mode": "live",
    "url": DEFAULT_URL,
    "min_liquidity_sol": 30.0,
    "allowed_pools": frozenset({"pump-amm"}),
    "horizon_s": 30.0,
    "tick_ms": 250,
    "freshness_ms": 60_000,
    "entry_window_ms": 5_000,
    "entry_deadline_ms": 150,
    "min_notional_sol": 0.01,
    "min_first_print_sol": 0.5,
    # No upper first-print cap in the canary: it inherits the frozen v8 gate
    # unchanged. The print-cap variant is paper-only until pre-registered.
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
    # Amendment 1 (2026-12-14, before any fill): the aggregator `priceImpact`
    # field is not an impact on fresh pump-amm mints -- it is missing on 188 of
    # 213 directentry closes, mostly negative when present, and a 25 % ceiling
    # blocked 0 of 213 while the direct AMM model priced the same orders at
    # 0.21 % median. The canary guards on the price gap only and drops the dead
    # field. `max_entry_price_impact_pct` stays pinned (inert under
    # source=price) so the fingerprint still states it. See
    # docs/V8_LIVE_CANARY_PREREGISTRATION.md section 2a.
    "entry_impact_source": "price",
    # The canary was registered with the v8 retry loop, so it pins the retry
    # budget it was measured with. The firstquote variant is paper-only.
    "entry_quote_not_ready_retries": 8,
    "live_max_notional_sol": 0.1,
    "live_min_sol_reserve": 0.05,
    "live_max_daily_loss_sol": 0.15,
    "live_slippage_bps": 50,
    "live_max_slippage_bps": 100,
    # Safety envelope. Pinned here so a forwarded CLI flag or a changed
    # default cannot weaken the canary's reconciliation or shutdown contract.
    "live_close_retry_s": 5.0,
    "live_close_on_stop": True,
    "live_stop_close_s": 30.0,
    # Pinned off: the frozen canary's rent handling must not change silently.
    "live_reclaim_ata_rent": False,
    "live_wallet_drift_sol": 0.05,
    "live_reconcile_interval_s": 300.0,
    "live_max_fee_sol": 0.0025,
    # Pinned off: the frozen canary keeps its original exit and entry-guard
    # semantics. A changed live rule requires a new preset and run directory.
    "live_stop_loss_pct": 0.0,
    "live_max_entry_premium_pct": 0.0,
    # Pinned to the original live execution timing: 400 ms quote retry and an
    # exit horizon measured from fill confirmation. New presets may change
    # these only in a new pre-registration and run directory.
    "live_entry_retry_s": 0.4,
    "live_exit_from_signal": False,
    # Exit retry/slippage escalation stays off in the original canary and its
    # printcap10 descendants; only the v5 small preset turns it on.
    "live_exit_retry_s": 0.0,
    "live_exit_slippage_escalation": False,
}


# v8-printcap10 live canary preset. New pre-registration, new run directory;
# this is not a retune of CANARY_V8 (which has closed live trades and stays
# frozen). It restores the strategy's 10 SOL first-print cap, enables ATA rent
# reclaim after a full exit, and adds live-only tail controls that were absent
# from the first canary:
#   - stop-loss at -40% on a fresh feed mark (latched; live only)
#   - asymmetric entry guard: reject a buy quote > 50% above the signal print
#     before the existing 3x price-gap / slippage ladder checks.
# Everything else inherits CANARY_V8 unchanged. See
# docs/V8_PRINTCAP10_LIVE_CANARY_PREREGISTRATION.md.
CANARY_V8_PRINTCAP10: dict[str, Any] = {
    **CANARY_V8,
    "max_first_print_sol": 10.0,
    "live_reclaim_ata_rent": True,
    "live_stop_loss_pct": 0.40,
    "live_max_entry_premium_pct": 0.50,
}


# Small-size v8-printcap10 live canary. Same rule set as
# CANARY_V8_PRINTCAP10 (10 SOL first-print cap, ATA rent reclaim, -40% latched
# stop-loss, +50% entry premium cap) but sized at 0.04 SOL instead of 0.1 SOL
# so the operator can validate the live execution path on the small dedicated
# wallet before the 0.1 SOL canary starts. A fresh run directory is required:
# the live fingerprint freezes the notional, so a resumed 0.1 SOL directory
# refuses to run at another size. Entry and exit slippage is widened to
# 500..1000 bps from the frozen 50..100 bps: the 0.1 SOL canary02 failed two
# entries on-chain with ``Slippage tolerance exceeded`` at 50 bps, and the
# first 0.04 SOL attempt at 100 bps landed a pump-amm BuyV2 that returned
# 1.45% fewer tokens than quoted before the router reverted it. A v2 attempt
# at 500..1000 bps was routed by Dflow through the completed Pump.fun bonding
# curve and reverted with BondingCurveComplete (6005), so live ordering now
# forces Metis, excludes Pump.fun and only signs a validated Pump.fun Amm
# route. The base tolerance embeds in the signed transaction; ``max`` is the
# wider fallback route ceiling. This is a small-size amendment only, and the
# 0.1 SOL preset keeps its pre-registered 50..100 bps ladder.
# See docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V3.md.
CANARY_V8_PRINTCAP10_SMALL: dict[str, Any] = {
    **CANARY_V8_PRINTCAP10,
    "notional_sol": 0.04,
    "live_max_notional_sol": 0.04,
    "quote_slippage_bps": 500,
    "quote_max_slippage_bps": 1000,
    "live_slippage_bps": 500,
    "live_max_slippage_bps": 1000,
}


# Small-size v8-printcap10 live canary v4. Supersedes
# CANARY_V8_PRINTCAP10_SMALL (v3, 11 closed live trades, stopped and kept on
# record; never pooled or resumed). Same 0.04 SOL size, 500..1000 bps
# slippage ladder and Metis / Pump.fun Amm route policy, with three live-rule
# changes from the v3 loss review:
#   - tighter +15% live entry-premium cap (was +50%) because prepared quotes
#     above +15% over the signal print accounted for the largest v3 losses;
#   - 150 ms live quote-retry sleep (was 400 ms) to reduce the entry lag that
#     inflated the premium;
#   - live exit horizon anchored to the signal print timestamp rather than
#     fill confirmation, aligning live holding time with the paper rule.
# See docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V4.md.
CANARY_V8_PRINTCAP10_SMALL_V4: dict[str, Any] = {
    **CANARY_V8_PRINTCAP10_SMALL,
    "live_max_entry_premium_pct": 0.15,
    "live_entry_retry_s": 0.15,
    "live_exit_from_signal": True,
}


# Small-size v8-printcap10 live canary v5. Supersedes
# CANARY_V8_PRINTCAP10_SMALL_V4 (2 closed live trades, 0W/2L, stopped by the
# operator after review; kept on record and never resumed or pooled). Same
# 0.04 SOL size, 500..1000 bps ladder, Metis / Pump.fun Amm route policy,
# +15% entry-premium cap, 150 ms entry retry and signal-anchored exit horizon,
# with two live exit-robustness changes from the v4 review:
#   - retry a definitive exit execution failure (for example an on-chain
#     ``live_swap_failed`` with ``Slippage tolerance exceeded``) after 500 ms
#     instead of waiting the full 5 s close interval;
#   - escalate the exit order tolerance from 500 bps to the next ladder rung
#     (1000 bps) after that definitive failure, persisted on the position.
# ATA close maintenance also gains bounded transient-RPC retries in the
# executor and failed/unconfirmed reclaims are retried on restart.
# See docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V5.md.
CANARY_V8_PRINTCAP10_SMALL_V5: dict[str, Any] = {
    **CANARY_V8_PRINTCAP10_SMALL_V4,
    "live_exit_retry_s": 0.5,
    "live_exit_slippage_escalation": True,
}
