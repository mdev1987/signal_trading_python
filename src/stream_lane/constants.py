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
}
