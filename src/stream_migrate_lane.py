"""Standalone v8-printcap10 Pump.fun migration paper/live trading lane.

Signal
    A PumpAPI ``migrate`` event whose ``quoteInPool`` is at least the
    configured minimum SOL liquidity, whose quote mint is WSOL and whose pool
    is in the configured allowlist.

Entry
    The first qualifying BUY print inside the market-time deadline. A dust
    first print below the floor is abandoned; a first print at or above the
    optional cap is abandoned. Paper entries require a Jupiter buy quote and
    run the impact/price-gap guards; live entries prepare an unsigned order,
    run the same guards, then sign locally and broadcast through Jupiter.

Exit
    The paper lane marks at the last print at or before the horizon deadline
    and writes off stale marks. The live lane sells the exact token amount
    through Jupiter, books actual executed amounts/fees/rent and reconciles
    ambiguous broadcasts from on-chain transaction deltas.

Filters
    RugCheck, Helius and (optionally sampled) CabalSpy snapshots are recorded
    off the critical path in ``filters.jsonl``; they never gate entries.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import signal
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import httpx
import websockets

from config import apply_env_defaults, read_env_file
from paper_bot.execution import (
    ATA_RENT_SOL,
    NETWORK_FEE_SOL,
    LiveExecutionConfig,
    LiveExecutionError,
    LiveFill,
    LiveSolanaExecutor,
    PreparedOrder,
    live_config_from_env,
)
from paper_bot.models import FillQuote
from paper_bot.notifier import TelegramReporter
from paper_bot.quotes import JupiterQuoteProvider
from execution_simulator import (
    direct_buy_quote,
    direct_sell_quote,
    snapshot_from_event,
)

from stream_lane.constants import (
    CANARY_V8,
    CANARY_V8_PRINTCAP10,
    CANARY_V8_PRINTCAP10_SMALL,
    CANARY_V8_PRINTCAP10_SMALL_V4,
    CANARY_V8_PRINTCAP10_SMALL_V5,
    DEFAULT_POOLS,
    DEFAULT_URL,
    LIVE_STRATEGY_KEYS,
    LOGGER,
    MAX_PRINT_HISTORY,
    RETURN_CAP,
    STRATEGY_KEYS,
    WSOL_MINT,
)
from stream_lane.filters import FilterRecorder
from stream_lane.formatting import (
    _DIVIDER,
    _REASON_LABELS,
    _balance_line,
    _duration,
    _mint_short,
    _pct,
    _price,
    _quote_status,
    _rate,
    _utc,
    format_close_message,
    format_open_message,
)
from stream_lane.helpers import (
    _dumps,
    _loads,
    _result,
    _sampled_out,
    _sha256,
    canonical_notional_sol,
    is_liquidity_candidate,
    pick_exit_price,
    quote_return,
    route_plan_summary,
    to_float,
    trade_return,
)
from stream_lane.models import LaneConfig, PendingEntry, Position



# ---------------------------------------------------------------------------
# Lane
# ---------------------------------------------------------------------------
from stream_lane.engine import StreamMigrateLane
from stream_lane.execution_aware import ENTRY_DELAY_SWEEP_MS



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_env(path: Path) -> dict[str, str]:
    """Load .env values with process environment taking precedence."""
    env = read_env_file(path)
    env.update(os.environ)
    return env


def parse_allowed_pools(value: str) -> frozenset[str]:
    """Parse ``--allowed-pools`` and refuse unknown venues.

    The lane can only price WSOL-quoted ``pump-amm`` and ``meteora-damm-v2``
    migrations, so a typo must fail at startup instead of silently trading
    nothing.
    """
    pools = frozenset(part.strip() for part in value.split(",") if part.strip())
    unknown = pools - DEFAULT_POOLS
    if not pools:
        raise argparse.ArgumentTypeError("at least one pool is required")
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown pool(s): {', '.join(sorted(unknown))}"
        )
    return pools


def build_parser(
    env: Mapping[str, str] | None = None,
) -> argparse.ArgumentParser:
    """Build the argparse CLI with LANE_* environment defaults applied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", default="paper", choices=("paper", "live")
    )
    parser.add_argument(
        "--preset",
        choices=(
            "canary-v8",
            "canary-v8-printcap10",
            "canary-v8-printcap10-small",
            "canary-v8-printcap10-small-v4",
            "canary-v8-printcap10-small-v5",
        ),
        default=None,
        help=(
            "apply a frozen launch configuration; canary-v8 is the original "
            "frozen live canary, canary-v8-printcap10 is the 0.1 SOL canary "
            "with the 10 SOL print cap, ATA reclaim and live-only risk "
            "controls, canary-v8-printcap10-small is the v3 0.04 SOL smoke "
            "preset, canary-v8-printcap10-small-v4 is the stopped 0.04 SOL "
            "preset with a +15%% entry-premium cap, 150 ms quote retry and a "
            "signal-anchored live exit horizon, and "
            "canary-v8-printcap10-small-v5 adds fast exit retry and slippage "
            "escalation after a definitive sale failure; all require "
            "--execute"
        ),
    )
    parser.add_argument(
        "--allow-legacy-state",
        action="store_true",
        help=(
            "resume a pre-fingerprint state.json that has history; only after "
            "auditing the stored config"
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="required for --mode live; without it live refuses to start",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("output/paper/stream_migrate_v1"),
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--min-liquidity-sol", type=float, default=30.0)
    parser.add_argument(
        "--allowed-pools",
        type=parse_allowed_pools,
        default=DEFAULT_POOLS,
        help="comma-separated venues to trade (default: both v4 pools)",
    )
    parser.add_argument("--horizon-s", type=float, default=60.0)
    parser.add_argument(
        "--tick-ms",
        type=int,
        default=250,
        help="exit-evaluation cadence; part of the strategy fingerprint",
    )
    parser.add_argument("--freshness-ms", type=int, default=60_000)
    parser.add_argument("--entry-window-ms", type=int, default=5_000)
    parser.add_argument(
        "--entry-deadline-ms",
        type=int,
        default=0,
        help="market-time deadline for the first BUY print (0 = entry window)",
    )
    parser.add_argument("--min-notional-sol", type=float, default=0.01)
    parser.add_argument(
        "--min-first-print-sol",
        type=float,
        default=0.0,
        help=(
            "abandon a mint when its first qualifying BUY print is below this "
            "many SOL (0 disables the gate)"
        ),
    )
    parser.add_argument(
        "--max-first-print-sol",
        type=float,
        default=0.0,
        help=(
            "abandon a mint when its first qualifying BUY print is at least "
            "this many SOL (0 disables the gate)"
        ),
    )
    parser.add_argument("--notional-sol", type=float, default=0.1)
    parser.add_argument(
        "--starting-sol",
        type=float,
        default=10.0,
        help="paper cash ledger opening balance",
    )
    parser.add_argument("--fee", type=float, default=0.0125)
    parser.add_argument("--max-open", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument(
        "--record-filters",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--record-min-liquidity-sol", type=float, default=0.0
    )
    parser.add_argument(
        "--mark-log",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "record each closed position's intrabar mark range in "
            "marks.jsonl; observation only, never affects entries or exits"
        ),
    )
    parser.add_argument(
        "--cabalspy-sample",
        type=float,
        default=1.0,
        help="fraction of migrations to snapshot on CabalSpy (10 credits each)",
    )
    parser.add_argument("--filter-concurrency", type=int, default=4)
    parser.add_argument("--filter-timeout-s", type=float, default=12.0)
    parser.add_argument(
        "--quote-checks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="quote every entry buy and exit sell through Jupiter",
    )
    parser.add_argument(
        "--entry-quote-required",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip an entry when Jupiter cannot quote the buy",
    )
    parser.add_argument("--quote-slippage-bps", type=int, default=50)
    parser.add_argument("--quote-max-slippage-bps", type=int, default=1000)
    parser.add_argument("--quote-timeout-s", type=float, default=8.0)
    parser.add_argument(
        "--execution-aware-paper",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "paper-only observation mode: for each closed trade record "
            "mark_pnl, quoted_pnl and execution_adjusted_pnl side by side in "
            "execution.jsonl using actual Jupiter quotes, sampled live entry "
            "latency, executable slippage thresholds and live-style fees; "
            "never changes primary paper entries/exits/balance"
        ),
    )
    parser.add_argument(
        "--execution-entry-delay-sweep",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "paper-only additive entry-delay sensitivity sweep: capture a "
            "distinct actual Jupiter buy quote at 100, 250, 500, 750 and 1000 "
            "ms after entry_ts, in addition to the main sampled-latency "
            "observation; requires --execution-aware-paper and a fresh run dir"
        ),
    )
    parser.add_argument(
        "--execution-latency-seed",
        type=int,
        default=0,
        help="deterministic seed for sampling the observed live entry delay",
    )
    parser.add_argument(
        "--execution-priority-fee-lamports",
        type=int,
        default=2_000,
        help="modeled priority fee per entry/exit transaction",
    )
    parser.add_argument(
        "--execution-jito-tip-lamports",
        type=int,
        default=10_000,
        help="modeled Jito tip per landed entry/exit transaction",
    )
    parser.add_argument(
        "--execution-failure-probability",
        type=float,
        default=0.0,
        help="per-attempt modeled on-chain execution failure probability",
    )
    parser.add_argument(
        "--execution-max-attempts",
        type=int,
        default=3,
        help="modeled execution/retry attempts per leg",
    )
    parser.add_argument(
        "--execution-retry-delay-ms",
        type=int,
        default=500,
        help="modeled delay before retrying a failed leg",
    )
    parser.add_argument(
        "--execution-slippage-bps",
        type=int,
        default=0,
        help=(
            "override the quote slippage tolerance in bps for execution-aware "
            "fills (0 uses each Jupiter quote's otherAmountThreshold/slippage)"
        ),
    )
    parser.add_argument(
        "--execution-max-concurrent-quotes",
        type=int,
        default=1,
        help="maximum concurrent observer-only Jupiter quote requests",
    )
    parser.add_argument(
        "--execution-quote-budget-per-trade",
        type=int,
        default=9,
        help="maximum observer-only Jupiter quote requests per trade",
    )
    parser.add_argument(
        "--execution-max-primary-defer-ms",
        type=int,
        default=2_000,
        help=(
            "maximum wait for primary entry/exit quote checks before an "
            "observer quote is deferred"
        ),
    )
    parser.add_argument(
        "--execution-observer-queue-timeout-s",
        type=float,
        default=0.0,
        help=(
            "maximum wait for an observer quote slot behind another observer "
            "request (0 = derive from quote_timeout_s + 2)"
        ),
    )
    parser.add_argument(
        "--max-entry-price-impact-pct",
        type=float,
        default=0.0,
        help="reject a buy route at or beyond this negative impact (0 = off)",
    )
    parser.add_argument(
        "--max-entry-price-gap",
        type=float,
        default=0.0,
        help="reject a buy quote this many times away from the feed price "
        "(0 = off)",
    )
    parser.add_argument(
        "--entry-impact-fallback",
        action="store_true",
        help="accept a buy route whose aggregator impact is unusable when the "
        "direct pump-amm pool quote is inside the ceiling (paper only)",
    )
    parser.add_argument(
        "--entry-quote-not-ready-retries",
        type=int,
        default=8,
        help="quote_not_ready failures the entry window may absorb before the "
        "candidate is dropped; 0 skips on the first one (firstquote variant)",
    )
    parser.add_argument(
        "--entry-impact-source",
        choices=("aggregator", "price"),
        default="aggregator",
        help="live impact guard: trust Jupiter's priceImpact (default) or, "
        "when that field is unreliable on fresh pump-amm mints, guard on the "
        "price gap against the feed print instead (live only)",
    )
    parser.add_argument(
        "--live-max-notional-sol",
        type=float,
        default=0.02,
        help="live per-trade cap enforced by the executor guard",
    )
    parser.add_argument(
        "--live-min-sol-reserve",
        type=float,
        default=0.05,
        help="keep at least this much SOL in the wallet for fees/rent",
    )
    parser.add_argument(
        "--live-max-daily-loss-sol",
        type=float,
        default=0.05,
        help="stop new live entries after this realised daily loss (0 = off)",
    )
    parser.add_argument("--live-slippage-bps", type=int, default=50)
    parser.add_argument("--live-max-slippage-bps", type=int, default=100)
    parser.add_argument(
        "--live-priority-fee-lamports", type=int, default=None
    )
    parser.add_argument("--live-jito-tip-lamports", type=int, default=None)
    parser.add_argument(
        "--live-close-retry-s",
        type=float,
        default=5.0,
        help="minimum delay between live exit attempts for one position",
    )
    parser.add_argument(
        "--live-exit-alert-attempts",
        type=int,
        default=12,
        help="failed live exit attempts before one operator alert (0 disables)",
    )
    parser.add_argument(
        "--live-close-on-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="close open live positions on a clean shutdown",
    )
    parser.add_argument(
        "--live-stop-close-s",
        type=float,
        default=30.0,
        help="deadline for the shutdown close; unsold positions resume later",
    )
    parser.add_argument(
        "--live-reclaim-ata-rent",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="close the empty token account after a full exit to reclaim rent",
    )
    parser.add_argument(
        "--live-wallet-drift-sol",
        type=float,
        default=0.05,
        help="block entries when chain balance differs from the ledger by more",
    )
    parser.add_argument(
        "--live-reconcile-interval-s",
        type=float,
        default=300.0,
        help="seconds between wallet-vs-ledger reconciliation (0 = off)",
    )
    parser.add_argument(
        "--live-max-fee-sol",
        type=float,
        default=0.01,
        help="ceiling on priority fee + Jito tip + network fee per trade",
    )
    parser.add_argument(
        "--live-stop-loss-pct",
        type=float,
        default=0.0,
        help=(
            "live-only: exit when a fresh feed mark is at least this fraction "
            "below the executed entry price (0 = off)"
        ),
    )
    parser.add_argument(
        "--live-max-entry-premium-pct",
        type=float,
        default=0.0,
        help=(
            "live-only: reject a buy quote priced more than this fraction "
            "above the signal print (0 = off)"
        ),
    )
    parser.add_argument(
        "--live-entry-retry-s",
        type=float,
        default=0.4,
        help=(
            "live-only: delay between entry quote attempts in the entry "
            "window (seconds)"
        ),
    )
    parser.add_argument(
        "--live-exit-from-signal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "live-only: measure the exit horizon from the signal print "
            "timestamp instead of fill confirmation"
        ),
    )
    parser.add_argument(
        "--live-exit-retry-s",
        type=float,
        default=0.0,
        help=(
            "live-only: retry delay after a definitive exit execution failure "
            "in seconds (0 keeps --live-close-retry-s)"
        ),
    )
    parser.add_argument(
        "--live-exit-slippage-escalation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "live-only: after a definitive exit failure, re-quote the retry "
            "at the next rung of the live slippage ladder"
        ),
    )
    parser.add_argument(
        "--notify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Telegram notifications on start/pause/open/close/stop",
    )
    parser.add_argument(
        "--status-every-s",
        type=float,
        default=300.0,
        help="print a console status block every N seconds (0 disables)",
    )
    parser.add_argument("--log-level", default="INFO")
    if env:
        apply_env_defaults(parser, env)
    return parser


PRESETS: dict[str, dict[str, Any]] = {
    "canary-v8": CANARY_V8,
    "canary-v8-printcap10": CANARY_V8_PRINTCAP10,
    "canary-v8-printcap10-small": CANARY_V8_PRINTCAP10_SMALL,
    "canary-v8-printcap10-small-v4": CANARY_V8_PRINTCAP10_SMALL_V4,
    "canary-v8-printcap10-small-v5": CANARY_V8_PRINTCAP10_SMALL_V5,
}


def apply_preset(args: argparse.Namespace) -> None:
    """Overwrite strategy flags with a frozen preset.

    Applied after parsing so a preset cannot be silently half-applied. A
    preset that changes the experiment still refuses the default run directory
    and a strategy-mismatched state file at load time.
    """
    preset = PRESETS.get(args.preset or "")
    if preset is None:
        return
    preset_name = args.preset
    for key, value in preset.items():
        setattr(args, key, value)
    if args.run_dir == Path("output/paper/stream_migrate_v1"):
        raise SystemExit(
            f"--preset {preset_name} requires an explicit --run-dir"
        )
    if args.live_priority_fee_lamports is None:
        raise SystemExit(
            f"--preset {preset_name} requires an explicit "
            "--live-priority-fee-lamports; no default is assumed"
        )
    if args.live_jito_tip_lamports is None:
        raise SystemExit(
            f"--preset {preset_name} requires an explicit "
            "--live-jito-tip-lamports (use 0 for no tip)"
        )


def lane_config_from_args(args: argparse.Namespace) -> LaneConfig:
    """Build the lane config from parsed flags.

    Kept separate from :func:`main` so the canary preset can be tested as a
    complete :class:`LaneConfig`, including the fields the shell flags set.
    """
    config = LaneConfig(
        run_dir=args.run_dir,
        url=args.url,
        min_liquidity_sol=args.min_liquidity_sol,
        allowed_pools=args.allowed_pools,
        horizon_ms=int(args.horizon_s * 1000),
        tick_ms=args.tick_ms,
        freshness_ms=args.freshness_ms,
        entry_window_ms=args.entry_window_ms,
        entry_deadline_ms=args.entry_deadline_ms,
        min_notional_sol=args.min_notional_sol,
        min_first_print_sol=args.min_first_print_sol,
        max_first_print_sol=args.max_first_print_sol,
        notional_sol=args.notional_sol,
        starting_sol=args.starting_sol,
        fee=args.fee,
        max_open=args.max_open,
        max_seconds=args.max_seconds,
        record_filters=args.record_filters,
        record_min_liquidity_sol=args.record_min_liquidity_sol,
        mark_log=args.mark_log,
        cabalspy_sample=args.cabalspy_sample,
        status_every_s=args.status_every_s,
        filter_concurrency=args.filter_concurrency,
        filter_timeout_s=args.filter_timeout_s,
        quote_checks=args.quote_checks,
        entry_quote_required=args.entry_quote_required,
        quote_slippage_bps=args.quote_slippage_bps,
        quote_max_slippage_bps=args.quote_max_slippage_bps,
        quote_timeout_s=args.quote_timeout_s,
        execution_aware_paper=args.execution_aware_paper,
        execution_entry_delay_sweep=args.execution_entry_delay_sweep,
        execution_latency_seed=args.execution_latency_seed,
        execution_priority_fee_lamports=(
            args.execution_priority_fee_lamports
        ),
        execution_jito_tip_lamports=args.execution_jito_tip_lamports,
        execution_failure_probability=args.execution_failure_probability,
        execution_max_attempts=args.execution_max_attempts,
        execution_retry_delay_ms=args.execution_retry_delay_ms,
        execution_slippage_bps=args.execution_slippage_bps,
        execution_max_concurrent_quotes=args.execution_max_concurrent_quotes,
        execution_quote_budget_per_trade=(
            args.execution_quote_budget_per_trade
        ),
        execution_max_primary_defer_ms=args.execution_max_primary_defer_ms,
        execution_observer_queue_timeout_s=(
            args.execution_observer_queue_timeout_s
        ),
        max_entry_price_impact_pct=args.max_entry_price_impact_pct,
        max_entry_price_gap=args.max_entry_price_gap,
        entry_impact_fallback=args.entry_impact_fallback,
        entry_impact_source=args.entry_impact_source,
        entry_quote_not_ready_retries=args.entry_quote_not_ready_retries,
        notify=args.notify,
        mode=args.mode,
        execute=args.execute,
        allow_legacy_state=args.allow_legacy_state,
        live_max_notional_sol=args.live_max_notional_sol,
        live_min_sol_reserve=args.live_min_sol_reserve,
        live_max_daily_loss_sol=args.live_max_daily_loss_sol,
        live_slippage_bps=args.live_slippage_bps,
        live_max_slippage_bps=args.live_max_slippage_bps,
        live_priority_fee_lamports=args.live_priority_fee_lamports,
        live_jito_tip_lamports=args.live_jito_tip_lamports,
        live_close_retry_s=args.live_close_retry_s,
        live_exit_alert_attempts=args.live_exit_alert_attempts,
        live_close_on_stop=args.live_close_on_stop,
        live_stop_close_s=args.live_stop_close_s,
        live_reclaim_ata_rent=args.live_reclaim_ata_rent,
        live_wallet_drift_sol=args.live_wallet_drift_sol,
        live_reconcile_interval_s=args.live_reconcile_interval_s,
        live_max_fee_sol=args.live_max_fee_sol,
        live_stop_loss_pct=args.live_stop_loss_pct,
        live_max_entry_premium_pct=args.live_max_entry_premium_pct,
        live_entry_retry_s=args.live_entry_retry_s,
        live_exit_from_signal=args.live_exit_from_signal,
        live_exit_retry_s=args.live_exit_retry_s,
        live_exit_slippage_escalation=args.live_exit_slippage_escalation,
    )
    return config


def _env_file_arg(argv: list[str]) -> Path:
    """The ``--env-file`` value, read before parsing so defaults can use it."""
    for index, token in enumerate(argv):
        if token == "--env-file" and index + 1 < len(argv):
            return Path(argv[index + 1])
        if token.startswith("--env-file="):
            return Path(token.split("=", 1)[1])
    return Path(".env")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for encrypting a key or printing the envelope public key."""
    argv = list(sys.argv[1:]) if argv is None else list(argv)
    env = load_env(_env_file_arg(argv))
    args = build_parser(env).parse_args(argv)
    apply_preset(args)
    if args.mode == "live":
        if not args.execute:
            raise SystemExit("--mode live requires --execute")
        if env.get("LIVE_TRADING_ENABLED") != "1":
            raise SystemExit("--mode live requires LIVE_TRADING_ENABLED=1")
    elif args.execute:
        raise SystemExit("--execute is only valid with --mode live")
    if args.entry_impact_fallback and args.mode == "live":
        raise SystemExit(
            "--entry-impact-fallback is paper-only: live must route the "
            "direct pump-amm pool, which is not implemented"
        )
    if args.entry_impact_source == "price":
        # A single .env is shared by paper and live, so an explicit live-only
        # value must not stop a paper run. The guard ignores it outside live
        # mode and the startup block says so.
        if args.mode == "live" and args.max_entry_price_gap <= 0:
            raise SystemExit(
                "--entry-impact-source price needs --max-entry-price-gap > 0: "
                "the price gap is the only impact guard left"
            )
    if args.entry_quote_not_ready_retries < 0:
        raise SystemExit("--entry-quote-not-ready-retries must be >= 0")
    if args.execution_entry_delay_sweep and not args.execution_aware_paper:
        raise SystemExit(
            "--execution-entry-delay-sweep requires --execution-aware-paper"
        )
    if args.execution_aware_paper:
        if args.mode == "live":
            raise SystemExit(
                "--execution-aware-paper is paper-only and refuses --mode live"
            )
        if not args.quote_checks:
            raise SystemExit(
                "--execution-aware-paper requires --quote-checks: actual "
                "Jupiter quotes are the basis of the observation"
            )
        if not 0.0 <= args.execution_failure_probability <= 1.0:
            raise SystemExit(
                "--execution-failure-probability must be between 0 and 1"
            )
        if args.execution_max_attempts < 1:
            raise SystemExit("--execution-max-attempts must be >= 1")
        if args.execution_retry_delay_ms < 0:
            raise SystemExit("--execution-retry-delay-ms must be >= 0")
        if args.execution_priority_fee_lamports < 0:
            raise SystemExit(
                "--execution-priority-fee-lamports must be >= 0"
            )
        if args.execution_jito_tip_lamports < 0:
            raise SystemExit("--execution-jito-tip-lamports must be >= 0")
        if not 0 <= args.execution_slippage_bps <= 10_000:
            raise SystemExit("--execution-slippage-bps must be 0..10000")
        if args.execution_max_concurrent_quotes < 1:
            raise SystemExit(
                "--execution-max-concurrent-quotes must be >= 1"
            )
        if args.execution_quote_budget_per_trade < 1:
            raise SystemExit(
                "--execution-quote-budget-per-trade must be >= 1"
            )
        if args.execution_max_primary_defer_ms < 0:
            raise SystemExit(
                "--execution-max-primary-defer-ms must be >= 0"
            )
        if args.execution_observer_queue_timeout_s < 0:
            raise SystemExit(
                "--execution-observer-queue-timeout-s must be >= 0"
            )
        if args.execution_entry_delay_sweep:
            minimum_budget = len(ENTRY_DELAY_SWEEP_MS) + 1
            if args.execution_quote_budget_per_trade < minimum_budget:
                raise SystemExit(
                    "--execution-entry-delay-sweep requires "
                    f"--execution-quote-budget-per-trade >= {minimum_budget} "
                    "(one main sampled quote plus one request per sweep "
                    "interval)"
                )
    if args.mode == "live" and args.notional_sol > args.live_max_notional_sol:
        raise SystemExit(
            f"--notional-sol {args.notional_sol:g} exceeds the live cap "
            f"--live-max-notional-sol {args.live_max_notional_sol:g}; live "
            "would reject every entry with live_notional_cap"
        )
    if not 0.0 <= args.cabalspy_sample <= 1.0:
        raise SystemExit("--cabalspy-sample must be between 0 and 1")
    if args.starting_sol <= 0:
        raise SystemExit("--starting-sol must be positive")
    if args.notional_sol <= 0:
        raise SystemExit("--notional-sol must be positive")
    if args.status_every_s < 0:
        raise SystemExit("--status-every-s must be >= 0")
    if args.min_notional_sol <= 0:
        raise SystemExit("--min-notional-sol must be positive")
    if args.min_first_print_sol < 0:
        raise SystemExit("--min-first-print-sol must be >= 0")
    if args.max_first_print_sol < 0:
        raise SystemExit("--max-first-print-sol must be >= 0")
    if args.min_liquidity_sol < 0:
        raise SystemExit("--min-liquidity-sol must be >= 0")
    if not 0.0 <= args.fee < 1.0:
        raise SystemExit("--fee must be in [0, 1)")
    if args.horizon_s <= 0:
        raise SystemExit("--horizon-s must be positive")
    if args.tick_ms <= 0:
        raise SystemExit("--tick-ms must be positive")
    if args.entry_window_ms <= 0:
        raise SystemExit("--entry-window-ms must be positive")
    if args.entry_deadline_ms < 0:
        raise SystemExit("--entry-deadline-ms must be >= 0")
    if args.max_open <= 0:
        raise SystemExit("--max-open must be positive")
    if args.mode == "live":
        if args.live_min_sol_reserve < 0:
            raise SystemExit("--live-min-sol-reserve must be >= 0")
        if args.live_exit_alert_attempts < 0:
            raise SystemExit("--live-exit-alert-attempts must be >= 0")
        if args.live_max_daily_loss_sol < 0:
            raise SystemExit("--live-max-daily-loss-sol must be >= 0")
        if not 0 <= args.live_slippage_bps <= args.live_max_slippage_bps <= 10_000:
            raise SystemExit(
                "--live-slippage-bps must be between 0 and "
                "--live-max-slippage-bps, and the maximum at most 10000"
            )
        if args.live_wallet_drift_sol < 0:
            raise SystemExit("--live-wallet-drift-sol must be >= 0")
        if args.live_reconcile_interval_s < 0:
            raise SystemExit("--live-reconcile-interval-s must be >= 0")
        if args.live_stop_close_s <= 0:
            raise SystemExit("--live-stop-close-s must be positive")
        if args.live_max_fee_sol <= 0:
            raise SystemExit("--live-max-fee-sol must be positive")
        if not 0.0 <= args.live_stop_loss_pct < 1.0:
            raise SystemExit("--live-stop-loss-pct must be in [0, 1)")
        if args.live_max_entry_premium_pct < 0.0:
            raise SystemExit("--live-max-entry-premium-pct must be >= 0")
        if args.live_entry_retry_s <= 0:
            raise SystemExit("--live-entry-retry-s must be positive")
        if args.live_exit_retry_s < 0:
            raise SystemExit("--live-exit-retry-s must be >= 0")
        # Resolve the same way the executor will: CLI flags win, otherwise
        # LIVE_PRIORITY_FEE_LAMPORTS / LIVE_JITO_TIP_LAMPORTS from .env apply.
        # Validating raw argparse values would let an environment fee exceed
        # the budget while the check still passed.
        try:
            resolved = live_config_from_env(
                env,
                enabled=False,
                slippage_bps=args.live_slippage_bps,
                max_notional_sol=args.live_max_notional_sol,
                priority_fee_lamports=args.live_priority_fee_lamports,
                jito_tip_lamports=args.live_jito_tip_lamports,
                max_slippage_bps=args.live_max_slippage_bps,
            )
        except (ValueError, LiveExecutionError) as exc:
            raise SystemExit(f"invalid live configuration: {exc}") from exc
        fee_total = (
            resolved.priority_fee_lamports + resolved.jito_tip_lamports
        ) / 1_000_000_000 + NETWORK_FEE_SOL
        if fee_total > args.live_max_fee_sol:
            raise SystemExit(
                "priority fee + Jito tip + network fee "
                f"({fee_total:.6f} SOL) exceeds --live-max-fee-sol "
                f"({args.live_max_fee_sol:g} SOL)"
            )
    if not 0.0 <= args.max_entry_price_impact_pct <= 100.0:
        raise SystemExit("--max-entry-price-impact-pct must be 0..100")
    if args.max_entry_price_gap < 0:
        raise SystemExit("--max-entry-price-gap must be >= 0")
    if not 0 <= args.quote_slippage_bps <= args.quote_max_slippage_bps <= 10_000:
        raise SystemExit(
            "--quote-slippage-bps must be between 0 and "
            "--quote-max-slippage-bps, and the maximum at most 10000"
        )
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # httpx logs full request URLs at INFO; the Helius key travels in the query
    # string, so keep that logger quiet regardless of --log-level.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        config = lane_config_from_args(args)
        lane = StreamMigrateLane(config, env)
    except LiveExecutionError as exc:
        detail = f": {exc.detail}" if exc.detail else ""
        raise SystemExit(
            f"live startup failed: {exc.reason}{detail}"
        ) from exc
    except ValueError as exc:
        raise SystemExit(f"invalid configuration: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - clean startup failure
        raise SystemExit(
            f"startup failed: {type(exc).__name__}: {exc}"
        ) from exc

    async def runner() -> None:
        """Install process signal handlers and run the async lane lifecycle."""
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, lane.request_stop)
        with contextlib.suppress(NotImplementedError, AttributeError):
            loop.add_signal_handler(signal.SIGUSR1, lane.toggle_pause)
        await lane.run()

    asyncio.run(runner())
    return 0


if __name__ == "__main__":
    sys.exit(main())
