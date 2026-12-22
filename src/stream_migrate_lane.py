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

try:  # the repo already depends on orjson; keep a stdlib fallback for tests
    import orjson

    def _loads(payload: bytes | str) -> Any:
        """Parse a JSON payload with orjson when available, falling back to stdlib json."""
        return orjson.loads(payload)

    def _dumps(value: Any) -> str:
        """Serialize a value to compact JSON text with deterministic string fallback."""
        return orjson.dumps(value).decode("utf-8")

except ImportError:  # pragma: no cover - exercised only without orjson

    def _loads(payload: bytes | str) -> Any:
        """Parse a JSON payload with orjson when available, falling back to stdlib json."""
        return json.loads(payload)

    def _dumps(value: Any) -> str:
        """Serialize a value to compact JSON text with deterministic string fallback."""
        return json.dumps(value, separators=(",", ":"), default=str)

WSOL_MINT = "So11111111111111111111111111111111111111112"
DEFAULT_URL = "wss://stream.pumpapi.io/"
DEFAULT_POOLS = frozenset({"meteora-damm-v2", "pump-amm"})
RETURN_CAP = 9.99
MAX_PRINT_HISTORY = 240

LOGGER = logging.getLogger("stream_migrate")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------
def to_float(value: Any) -> float | None:
    """Convert a feed value to a finite float, rejecting booleans and invalid values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result


def canonical_notional_sol(event: dict[str, Any]) -> float | None:
    """SOL notional of one trade, using the project's canonical rule.

    ``quoteAmount`` is in the event's quote mint. SOL-quoted events scale 1:1;
    a non-SOL quote is converted with ``quotePriceSol``. Falling back to
    ``tokenAmount * priceSol`` matches ``paper_bot.models``.
    """
    quote_amount = to_float(event.get("quoteAmount"))
    quote_mint = event.get("quoteMint")
    quote_price = to_float(event.get("quotePriceSol"))
    if quote_amount is not None and quote_amount > 0:
        if quote_mint == WSOL_MINT:
            return quote_amount
        if quote_price is not None and quote_price > 0:
            return quote_amount * quote_price
    token_amount = to_float(event.get("tokenAmount"))
    price_sol = to_float(event.get("priceSol"))
    if token_amount and price_sol:
        return token_amount * price_sol
    return None


def trade_return(
    entry_px: float,
    exit_px: float | None,
    *,
    fee: float,
    notional_sol: float,
) -> tuple[float, float]:
    """Return ``(return_fraction, pnl_sol)`` for one closed trade.

    ``exit_px is None`` is a write-off: the trade returns -1 and loses the
    whole notional. The return is capped at +999 %, like the exit study.
    """
    if entry_px <= 0:
        raise ValueError("entry_px must be positive")
    if exit_px is None or exit_px <= 0:
        return -1.0, -notional_sol
    ret = min(exit_px / entry_px - 1.0, RETURN_CAP)
    pnl = notional_sol * ((1.0 + ret) * (1.0 - fee) / (1.0 + fee) - 1.0)
    return ret, pnl


def quote_return(
    notional_sol: float | None,
    exit_out_amount: int | None,
) -> tuple[float | None, float | None]:
    """Return the round trip the two quotes imply, as ``(ret, pnl_sol)``.

    The entry quote was taken at ``notional_sol``, so the lamports the exit
    quote would return for exactly those tokens, divided by the notional, is
    the whole round trip: both AMM fees and both price impacts are already
    inside it. Nothing is subtracted again, which keeps it comparable with
    :func:`trade_return` -- that one models a flat fee and zero execution
    cost.

    This is a shadow measure of the paper lane: it is recorded next to the
    mark-based PnL and never moves it. See ``docs/QUOTE_PNL.md``.
    """
    if not notional_sol or exit_out_amount is None:
        return None, None
    in_lamports = int(round(notional_sol * 1_000_000_000))
    if in_lamports <= 0:
        return None, None
    ret = exit_out_amount / in_lamports - 1.0
    return ret, ret * notional_sol


def is_liquidity_candidate(
    liquidity_sol: float | None,
    pool: str | None,
    *,
    min_liquidity_sol: float,
    allowed_pools: Iterable[str] = DEFAULT_POOLS,
    quote_mint: str | None = None,
) -> bool:
    """Return whether a migration satisfies WSOL quote, pool allowlist and liquidity gates."""
    if quote_mint is not None and quote_mint != WSOL_MINT:
        return False
    return (
        liquidity_sol is not None
        and liquidity_sol >= min_liquidity_sol
        and (pool or "") in allowed_pools
    )


def pick_exit_price(
    prints: Iterable[tuple[int, float]],
    deadline_ms: int,
    *,
    freshness_ms: int,
) -> float | None:
    """Last print at/before the deadline, or ``None`` if it is too stale."""
    best: tuple[int, float] | None = None
    for ts, px in prints:
        if ts <= deadline_ms and (best is None or ts >= best[0]):
            best = (ts, px)
    if best is None or deadline_ms - best[0] > freshness_ms:
        return None
    return best[1]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class LaneConfig:
    """Configuration dataclass for the v8-printcap10 paper/live migration lane."""
    run_dir: Path
    url: str = DEFAULT_URL
    min_liquidity_sol: float = 30.0
    horizon_ms: int = 60_000
    freshness_ms: int = 60_000
    entry_window_ms: int = 5_000
    # Market-time deadline for the first qualifying BUY print, measured from
    # the migration trigger. 0 disables it (the window is the deadline). The
    # window itself still governs how long the pending entry lives while the
    # Jupiter quote resolves.
    entry_deadline_ms: int = 0
    min_notional_sol: float = 0.01
    # If the first qualifying BUY print is smaller than this, abandon the mint
    # instead of quoting it. 0 disables the gate. A dust first buy is usually a
    # seller exiting into the migrate, and those trades do not recover.
    min_first_print_sol: float = 0.0
    # If the first qualifying BUY print is at least this large, abandon the
    # mint instead of quoting it. 0 disables the gate. A large first print is
    # usually a sniper/bundle buying the whole launch; the lane would be
    # entering after the pump. Pre-registration:
    # docs/PRINTCAP_PREREGISTRATION.md.
    max_first_print_sol: float = 0.0
    notional_sol: float = 0.1
    starting_sol: float = 10.0
    fee: float = 0.0125
    max_open: int = 10
    max_seconds: float = 0.0
    record_filters: bool = True
    record_min_liquidity_sol: float = 0.0
    # Persist the intrabar mark range of every closed position to
    # ``marks.jsonl``. Off by default and deliberately absent from
    # STRATEGY_KEYS: it observes the sample, it does not change it. A stop or
    # trailing rule can only be evaluated honestly if the drawdown path was
    # recorded before the rule existed.
    mark_log: bool = False
    # CabalSpy bills 10 credits per token call. Sample it to stretch a limited
    # key; RugCheck and Helius are always recorded when the recorder runs.
    cabalspy_sample: float = 1.0
    filter_concurrency: int = 4
    filter_timeout_s: float = 12.0
    allowed_pools: frozenset[str] = DEFAULT_POOLS
    tick_ms: int = 250
    # Jupiter route checks. ``quote_checks`` exercises the exact buy/sell
    # endpoints live trading uses; ``entry_quote_required`` turns a missing
    # entry route into a skipped trade instead of a paper-only fill.
    quote_checks: bool = False
    entry_quote_required: bool = False
    quote_slippage_bps: int = 50
    quote_max_slippage_bps: int = 1000
    quote_timeout_s: float = 8.0
    # v3 live-parity guards. 0 disables each guard, which is the v2 behaviour.
    # Reject a buy route whose own impact estimate is economically void, or one
    # that prices a different market from the feed print we signalled.
    max_entry_price_impact_pct: float = 0.0
    max_entry_price_gap: float = 0.0
    # v8-directentry: when the aggregator buy route reports an unusable impact
    # (missing or <= -ceiling) but the direct pump-amm pool quote for the same
    # size is inside the ceiling, keep the candidate and route the pool instead
    # of dropping it. The aggregator impact field is unreliable on a freshly
    # migrated pump-amm pool. Paper only (live has no direct-pool router yet).
    entry_impact_fallback: bool = False
    # v8-firstquote: how many `quote_not_ready` failures the entry window may
    # absorb before the candidate is dropped. The default (8) is the v8 retry
    # loop: a freshly migrated mint often becomes routable ~650 ms after the
    # print. ``0`` makes the first `quote_not_ready` terminal, which is the
    # pre-registered firstquote variant (docs/FIRSTQUOTE_PREREGISTRATION.md).
    # Other quote errors keep their own behaviour either way.
    entry_quote_not_ready_retries: int = 8
    # Which field the *live* impact guard trusts. ``aggregator`` is the v3
    # behaviour: reject a buy whose Jupiter ``priceImpact`` is economically
    # void. That field is broken on fresh pump-amm mints (a 0.2 SOL order in a
    # 67 SOL pool reports -62 % median, -100 % on half of the routes, while the
    # route prices 0.3 % *better* than the pool spot), so live would reject
    # most candidates on a number that cannot be true. ``price`` drops the
    # ``priceImpact`` check for live and relies on the price gap against the
    # feed print (``max_entry_price_gap``), which is the real economic guard:
    # it measures the effective quote price against the price the sample
    # measured. Paper ignores it (and warns), so one shared .env cannot change
    # a paper sample.
    entry_impact_source: str = "aggregator"
    # Telegram lifecycle notifications (start/pause/open/close/stop).
    notify: bool = False
    # Execution mode. ``paper`` is the default and is unchanged; ``live``
    # requires ``--execute`` and ``LIVE_TRADING_ENABLED=1`` in ``main``.
    mode: str = "paper"
    execute: bool = False
    # Resume a pre-fingerprint state file only after auditing its stored
    # config. Without this flag, legacy state with history is refused.
    allow_legacy_state: bool = False
    live_max_notional_sol: float = 0.02
    live_min_sol_reserve: float = 0.05
    live_max_daily_loss_sol: float = 0.05
    live_slippage_bps: int = 50
    live_max_slippage_bps: int = 100
    live_priority_fee_lamports: int | None = None
    live_jito_tip_lamports: int | None = None
    live_close_retry_s: float = 5.0
    # Exit attempts before one operator alert fires. 12 × 5 s ≈ 1 min past the
    # horizon: long enough to ride out a quote outage, short enough to matter.
    live_exit_alert_attempts: int = 12
    # Close open positions on SIGTERM, bounded by ``live_stop_close_s``. This
    # is live-only; paper keeps its persisted, resumable positions.
    live_close_on_stop: bool = True
    live_stop_close_s: float = 30.0
    # Close the empty token account after a full live exit to reclaim its
    # 0.00203928 SOL rent. Off by default: it spends a network fee and is a
    # maintenance action, not part of the strategy. The position is already
    # sold, so a failed reclaim never blocks entries or changes trade PnL.
    live_reclaim_ata_rent: bool = False
    # Wallet-vs-ledger drift tolerated before entries are blocked. Token-account
    # rent and a Jito tip are not part of the executed swap amount, so a little
    # unexplained drift is normal; a real double-spend or missing sale is far
    # larger than this.
    live_wallet_drift_sol: float = 0.05
    live_reconcile_interval_s: float = 300.0
    # Hard ceiling on priority fee + Jito tip + network fee per transaction.
    # The canary pins it to 2.5 % of its 0.1 SOL notional.
    live_max_fee_sol: float = 0.01
    # Console status block cadence in seconds (0 disables). It only prints;
    # it never affects entries, exits or the sample.
    status_every_s: float = 300.0


# Strategy-affecting settings. A change to any of these changes what the sample
# measures, so a resumed run must refuse it rather than append trades produced
# by a different contract to the same directory. Operational knobs (Telegram,
# console cadence, filter sampling) are deliberately absent. ``tick_ms`` is
# present because it sets how late a due exit can be observed and measured.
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


def _sha256(value: str) -> str | None:
    """Stable digest of a secret-bearing string (RPC URL) for fingerprints."""
    text = (value or "").strip()
    if not text:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class PendingEntry:
    """Pending candidate state while waiting for the first BUY print and quote."""
    mint: str
    trigger_ts: int
    expires_ts: int
    liquidity_sol: float
    pool: str
    mcap_sol: float | None
    quote_mint: str = ""
    # Set once a print has been accepted for quoting. Later prints must not
    # expire or re-arm the entry while the Jupiter quote is in flight.
    accepted_ts: int | None = None
    # Canonical SOL notional of the accepted print. Recorded on the trade so the
    # `--min-first-print-sol` gate can be audited after the fact.
    accepted_notional_sol: float | None = None
    # Pool identity of the migration that re-armed this candidate, and of the
    # print that was finally accepted. Diagnostic only: the primary entry/exit
    # mark still uses every print for the mint (the frozen sample's behaviour).
    # These fields let a pool-locked shadow be computed without changing PnL.
    pool_id: str = ""
    pool_fee_rate: float | None = None
    accepted_pool_id: str = ""
    accepted_pool_locked: bool | None = None
    # True while the sign/broadcast/reconcile path is awaiting on this entry.
    # The entry window no longer applies once an order is in flight: expiring
    # it would drop a fill that already landed on chain.
    in_flight: bool = False


@dataclass(slots=True)
class Position:
    """Open position state, mark history, shadow diagnostics and live execution fields."""
    mint: str
    trigger_ts: int
    entry_ts: int
    entry_px: float
    notional_sol: float
    liquidity_sol: float
    pool: str
    mcap_sol: float | None
    delay_ms: int
    last_px: float
    last_ts: int
    quote_mint: str = ""
    entry_out_amount: int | None = None
    entry_notional_sol: float | None = None
    # Entry route provenance: the aggregator ``priceImpact`` as reported (a
    # diagnostic, not a cost) and whether the paper guard admitted the route
    # through the direct pump-amm fallback. The pre-registration compares the
    # fallback and guarded cohorts, so the split is recorded on the trade
    # instead of being reconstructed from quotes.jsonl after the fact.
    entry_impact_pct: float | None = None
    entry_impact_fallback: bool = False
    # How many entry quote attempts this trade needed (1 = the first quote was
    # ready). The firstquote pre-registration compares the retry cohort with
    # the first-attempt cohort, so it is recorded on the trade instead of being
    # re-derived from quotes.jsonl. Recording only, never a guard.
    entry_quote_attempts: int = 1
    # Pool provenance (shadow diagnostics). ``pool_id`` is the migration's pool;
    # ``entry_pool_locked`` is True when the accepted entry print came from that
    # pool. Foreign/unknown print counters describe every subsequent print for
    # this mint while the position was open. Primary PnL still uses the unfiltered
    # mark, so these fields never move the frozen sample.
    pool_id: str = ""
    pool_fee_rate: float | None = None
    entry_pool_id: str = ""
    entry_pool_locked: bool | None = None
    foreign_prints: int = 0
    unknown_pool_prints: int = 0
    # Pool-locked intrabar mark range (shadow only). Includes the entry when
    # it came from the selected migration pool. Never read by primary PnL.
    locked_mark_min_px: float | None = None
    locked_mark_max_px: float | None = None
    locked_mark_min_ts: int | None = None
    locked_mark_max_ts: int | None = None
    locked_marks_n: int = 0
    # True only when every mark counted in ``locked_marks_n`` was recorded by
    # code that enforced the holding-window timestamp boundary. Legacy state
    # counts are kept separately because their history cannot be reconstructed
    # reliably from min/max/last alone.
    locked_marks_timestamp_valid: bool = False
    locked_marks_unvalidated_n: int = 0
    # Last pool-locked mark, persisted so a resumed position can restore the
    # tail of ``locked_prints`` after a process restart. The full deque is not
    # serialized; ``pick_exit_price`` only needs the latest mark within the
    # freshness window, and min/max above preserve the intrabar range.
    locked_last_ts: int | None = None
    locked_last_px: float | None = None
    # Intrabar mark range while the position is open (mark_log only). The
    # entry print initialises it, so a position with no further prints still
    # reports a valid zero-width range.
    mark_min_px: float | None = None
    mark_max_px: float | None = None
    mark_min_ts: int | None = None
    mark_max_ts: int | None = None
    marks_n: int = 0
    # Live execution provenance. Paper positions leave these at their defaults.
    live: bool = False
    signal_ts: int | None = None
    signal_px: float | None = None
    entry_value_sol: float | None = None
    entry_signature: str | None = None
    entry_fee_sol: float = 0.0
    entry_fee_known: bool = False
    entry_rent_sol: float = 0.0
    entry_rent_known: bool = False
    entry_sign_ms: int | None = None
    entry_broadcast_ms: int | None = None
    entry_fill_ratio: float | None = None
    exit_attempts: int = 0
    exit_last_attempt_ms: int = 0
    # One operator alert when a live exit keeps failing; the position stays on
    # the book and is retried, so this is a nudge, not a state change.
    exit_alerted: bool = False


_DIVIDER = "━━━━━━━━━━━━━━━━━━━━"
_REASON_LABELS = {
    "horizon": ("⏰", "Horizon mark"),
    "write_off": ("⚠️", "Stale mark · write-off"),
    "resume_expired": ("♻️", "Resumed · window expired"),
    "shutdown": ("🔌", "Shutdown"),
}


def _pct(value: float | None, digits: int = 1) -> str:
    """Format a fractional return as a signed percentage string."""
    if value is None:
        return "n/a"
    return f"{value * 100:+.{digits}f}%"


def _rate(value: float | None, digits: int = 1) -> str:
    """Format a fractional rate as an unsigned percentage string."""
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def _price(value: float | None) -> str:
    """Format a token price in SOL for Telegram messages."""
    if value is None:
        return "n/a"
    if value != 0 and abs(value) < 1e-4:
        return f"{value:.4e}"
    return f"{value:.8f}".rstrip("0").rstrip(".")


def _mint_short(mint: str) -> str:
    """Return a shortened token mint label for display."""
    return f"{mint[:6]}…{mint[-4:]}" if len(mint) > 12 else mint


def _utc(ms: int) -> str:
    """Format a millisecond epoch timestamp as a UTC date-time string."""
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ms / 1000))


def _duration(seconds: float) -> str:
    """Format a duration in seconds as compact hours/minutes/seconds text."""
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _quote_status(row: dict[str, Any] | None) -> str:
    """Format a quote audit row as a compact Telegram status fragment."""
    if row is None:
        return "➖ not recorded"
    if row.get("ok"):
        parts = ["✅ routed"]
        if row.get("ms") is not None:
            parts.append(f"{row['ms']:.0f} ms")
        if row.get("router"):
            parts.append(str(row["router"]))
        if row.get("slippage_bps") is not None:
            parts.append(f"{row['slippage_bps']} bps")
        if row.get("price_impact_pct") is not None:
            parts.append(f"impact {row['price_impact_pct']:+.2f}%")
        return " · ".join(parts)
    return f"❌ failed · `{row.get('error')}`"


def _balance_line(before: float | None, after: float | None) -> str:
    """Format the optional before/after balance line for notifications."""
    if before is None or after is None:
        return ""
    return f"💳 **Balance** · `{before:.4f} → {after:.4f} SOL`"


def format_open_message(
    position: Position,
    quote_row: dict[str, Any] | None,
    *,
    open_count: int,
    max_open: int,
    balance_before: float | None = None,
    balance_after: float | None = None,
) -> str:
    """Build the Telegram Markdown message for a paper/live position open."""
    lines = [
        "🟢 **POSITION OPENED**",
        _DIVIDER,
        f"🪙 **Token** · `{_mint_short(position.mint)}`",
        f"🏊 **Pool** · `{position.pool}`",
        f"💧 **Liquidity** · `{position.liquidity_sol:.1f} SOL`",
        "",
        f"💵 **Entry** · `{_price(position.entry_px)} SOL`",
        f"⏱️ **Entry delay** · `{position.delay_ms} ms`",
        f"📦 **Size** · `{position.notional_sol:g} SOL`",
        f"💱 **Buy quote** · {_quote_status(quote_row)}",
        _balance_line(balance_before, balance_after),
        _DIVIDER,
        f"📊 **Open positions** · `{open_count}/{max_open}`",
        f"🕒 **Opened** · `{_utc(position.entry_ts)}`",
        f"🔗 [Solscan](https://solscan.io/token/{position.mint})",
    ]
    return "\n".join(line for line in lines if line)


def format_close_message(
    trade: dict[str, Any],
    *,
    stats: dict[str, Any],
    open_count: int,
    balance_before: float | None = None,
    balance_after: float | None = None,
) -> str:
    """Build the Telegram Markdown message for a paper/live position close."""
    pnl = float(trade["pnl_sol"])
    won = pnl > 0
    icon = "🟢" if won else "🔴"
    reason_icon, reason_label = _REASON_LABELS.get(
        str(trade["exit_reason"]), ("ℹ️", str(trade["exit_reason"]))
    )
    hold_s = (trade["exit_ts"] - trade["entry_ts"]) / 1000
    lines = [
        f"{icon} **POSITION CLOSED** · {reason_icon} {reason_label}",
        _DIVIDER,
        f"🪙 **Token** · `{_mint_short(trade['mint'])}`",
        f"🏊 **Pool** · `{trade.get('pool', 'n/a')}`",
        f"💧 **Liquidity** · `{trade['liquidity_sol']:.1f} SOL`",
        "",
        f"{'📈' if won else '📉'} **Return** · `{_pct(trade['return_pct'])}`",
        f"💰 **PnL** · `{pnl:+.4f} SOL`",
        _balance_line(balance_before, balance_after),
        f"⏱️ **Hold** · `{_duration(hold_s)}`",
        _DIVIDER,
        f"📊 **Session** · `{stats['closed']} trades · "
        f"{stats['pnl_sol']:+.4f} SOL`",
        f"🎯 **Win rate** · `{_rate(stats['win_rate'])}` · "
        f"**Median** `{_pct(stats.get('median_return'))}`",
        f"📂 **Open positions** · `{open_count}`",
        f"🔗 [Solscan](https://solscan.io/token/{trade['mint']})",
    ]
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------------------
# Filter recorder
# ---------------------------------------------------------------------------
class FilterRecorder:
    """PIT snapshot of RugCheck, Helius and CabalSpy for one migration.

    Runs off the critical path, never gates an entry, and records an error
    string per source instead of failing the lane.
    """

    def __init__(self, config: LaneConfig, env: dict[str, str]) -> None:
        """Initialize the HTTP client, concurrency semaphore and counters."""
        self.config = config
        self.env = env
        self.semaphore = asyncio.Semaphore(max(1, config.filter_concurrency))
        self.path = config.run_dir / "filters.jsonl"
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.filter_timeout_s)
        )
        self.tasks: set[asyncio.Task[None]] = set()
        self.credits_spent = 0.0
        self.cabalspy_calls = 0

    def schedule(
        self,
        mint: str,
        trigger_ts: int,
        liquidity_sol: float,
        pool: str,
        quote_mint: str | None = None,
    ) -> None:
        """Schedule an asynchronous filter snapshot if backlog capacity allows."""
        if len(self.tasks) >= 256:
            LOGGER.warning("filter recorder backlog full; dropping %s", mint)
            return
        task = asyncio.create_task(
            self._run(mint, trigger_ts, liquidity_sol, pool, quote_mint)
        )
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _run(
        self,
        mint: str,
        trigger_ts: int,
        liquidity_sol: float,
        pool: str,
        quote_mint: str | None = None,
    ) -> None:
        """Fetch all enabled filter sources and append one filters.jsonl row."""
        async with self.semaphore:
            started = time.monotonic()
            record_cabal = (
                self.config.cabalspy_sample >= 1.0
                or random.random() < self.config.cabalspy_sample
            )
            cab_coro = (
                self._cabalspy(mint) if record_cabal else _sampled_out()
            )
            rug, hel, cab = await asyncio.gather(
                self._rugcheck(mint),
                self._helius(mint),
                cab_coro,
                return_exceptions=True,
            )
            row = {
                "mint": mint,
                "trigger_ts": trigger_ts,
                "liquidity_sol": liquidity_sol,
                "pool": pool,
                "quote_mint": quote_mint,
                "recorded_at": int(time.time() * 1000),
                "total_ms": round((time.monotonic() - started) * 1000, 1),
                "rugcheck": _result(rug),
                "helius": _result(hel),
                "cabalspy": _result(cab),
            }
            self._append(row)

    def _append(self, row: dict[str, Any]) -> None:
        """Append one compact JSON row to filters.jsonl."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(row) + "\n")

    async def _rugcheck(self, mint: str) -> dict[str, Any]:
        """Fetch and normalize a RugCheck token report."""
        key = self.env.get("RUG_CHECK_API_KEY", "")
        started = time.monotonic()
        response = await self.client.get(
            f"https://api.rugcheck.xyz/v1/tokens/{mint}/report",
            headers={"X-API-KEY": key, "Accept": "application/json"},
        )
        response.raise_for_status()
        data = response.json()
        holders = data.get("topHolders") or []
        pcts = [to_float(h.get("pct")) for h in holders if isinstance(h, dict)]
        pcts = [p for p in pcts if p is not None]
        risks = data.get("risks") or []
        return {
            "ms": round((time.monotonic() - started) * 1000, 1),
            "score": data.get("score"),
            "score_normalised": data.get("score_normalised"),
            "lp_locked_pct": data.get("lpLockedPct"),
            "total_holders": data.get("totalHolders"),
            "top_holder_pct": pcts[0] if pcts else None,
            "top10_holder_pct": round(sum(pcts[:10]), 4) if pcts else None,
            "risk_levels": [r.get("level") for r in risks if isinstance(r, dict)],
            "risk_names": [r.get("name") for r in risks if isinstance(r, dict)],
        }

    async def _helius(self, mint: str) -> dict[str, Any]:
        """Fetch and normalize a Helius DAS getAsset response."""
        key = self.env.get("HELIUS_API_KEY", "")
        started = time.monotonic()
        response = await self.client.post(
            f"https://mainnet.helius-rpc.com/?api-key={key}",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getAsset",
                "params": {"id": mint},
            },
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        data = payload.get("result") or {}
        info = data.get("token_info") or {}
        metadata = (data.get("content") or {}).get("metadata") or {}
        return {
            "ms": round((time.monotonic() - started) * 1000, 1),
            "mutable": data.get("mutable"),
            "burnt": data.get("burnt"),
            "authorities": data.get("authorities"),
            "mint_authority": info.get("mint_authority"),
            "freeze_authority": info.get("freeze_authority"),
            "supply": info.get("supply"),
            "decimals": info.get("decimals"),
            "symbol": metadata.get("symbol"),
            "name": metadata.get("name"),
        }

    async def _cabalspy(self, mint: str) -> dict[str, Any]:
        """Fetch and normalize CabalSpy token stats and credit usage."""
        key = self.env.get("CABALSPY_API_KEY", "")
        started = time.monotonic()
        response = await self.client.get(
            "https://api.cabalspy.xyz/v1/tokens/stats",
            params={"blockchain": "solana", "mint": mint, "api_key": key},
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        credits = to_float(response.headers.get("x-credits-charged"))
        if credits is not None:
            self.credits_spent += credits
            self.cabalspy_calls += 1
        payload = response.json()
        data = payload.get("data") or {}
        holders = data.get("total_holders") or {}
        holdings = data.get("total_holdings") or {}
        stats = data.get("total_statistics") or {}
        traders = data.get("traders") or []
        types: dict[str, int] = defaultdict(int)
        for trader in traders:
            profile = trader.get("profile") or {}
            types[str(profile.get("type") or "unknown")] += 1
        return {
            "ms": round((time.monotonic() - started) * 1000, 1),
            "kol_count": holders.get("kol_count"),
            "smart_count": holders.get("smart_count"),
            "whale_count": holders.get("whale_count"),
            "still_holding_count": holders.get("still_holding_count"),
            "supply_pct": holdings.get("supply_pct"),
            "net_flow": stats.get("net_flow"),
            "buying_pressure": stats.get("buying_pressure"),
            "trader_count": len(traders),
            "trader_types": dict(types),
            "market_cap": (data.get("token") or {}).get("market_cap"),
            "credits": credits,
        }

    async def aclose(self) -> None:
        """Cancel pending snapshots and close the shared HTTP client."""
        if self.tasks:
            for task in list(self.tasks):
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.client.aclose()


def _result(value: Any) -> dict[str, Any]:
    """Convert an awaited filter result into a JSON object or error record."""
    if isinstance(value, BaseException):
        return {"error": f"{type(value).__name__}: {value}"}
    return value


async def _sampled_out() -> dict[str, Any]:
    """Placeholder for a CabalSpy call skipped by sampling."""
    return {"skipped": "sampled_out"}


def route_plan_summary(
    payload: dict[str, Any] | None,
) -> list[dict[str, Any]] | None:
    """Compact venue view of a Jupiter ``/order`` route plan.

    Records where a quote was routed (venue label, pool/AMM key and the in/out
    amount of each hop) so a later analysis can ask whether a cheap entry price
    came from the pump-amm pool or another venue — the open question in
    ``docs/ENTRY_ROUTE_GAP.md``. Read-only: it never changes a price, a guard or
    a decision.
    """
    if not isinstance(payload, dict):
        return None
    plan = payload.get("routePlan")
    if not isinstance(plan, list) or not plan:
        return None
    hops: list[dict[str, Any]] = []
    for hop in plan:
        if not isinstance(hop, dict):
            continue
        info = hop.get("swapInfo")
        if not isinstance(info, dict):
            info = {}
        hops.append(
            {
                "label": info.get("label"),
                "amm": info.get("ammKey"),
                "in_amount": info.get("inAmount"),
                "out_amount": info.get("outAmount"),
                "bps": hop.get("bps"),
            }
        )
    return hops or None


# ---------------------------------------------------------------------------
# Lane
# ---------------------------------------------------------------------------
class StreamMigrateLane:
    """Paper/live stream-migrate trading lane for the v8-printcap10 strategy."""
    def __init__(self, config: LaneConfig, env: dict[str, str]) -> None:
        """Initialize lane state, clients, recorder, live executor and notification settings."""
        self.config = config
        self.env = env
        self.pending: dict[str, PendingEntry] = {}
        self.positions: dict[str, Position] = {}
        self.prints: dict[str, deque[tuple[int, float]]] = defaultdict(
            lambda: deque(maxlen=MAX_PRINT_HISTORY)
        )
        # Shadow-only, pool-locked marks for open positions. Never read by the
        # primary PnL/exit path; populated only for prints whose poolId equals
        # the migration's poolId. Bounded like ``prints``.
        self.locked_prints: dict[str, deque[tuple[int, float]]] = defaultdict(
            lambda: deque(maxlen=MAX_PRINT_HISTORY)
        )
        # Paper-only route measurement: the latest direct pool snapshot for a
        # candidate mint. Kept out of state and bounded to candidates; it is
        # written into the quote row, never used to make a decision.
        self._direct_snapshots: dict[str, Any] = {}
        # Shadow-only: direct snapshot restricted to the migration pool. The
        # primary ``_direct_snapshots`` keyed by mint is unchanged.
        self._direct_locked_snapshots: dict[str, Any] = {}
        self.trades: list[dict[str, Any]] = []
        self.seen_trades: set[tuple[str, int]] = set()
        self.skips: dict[str, int] = defaultdict(int)
        # Accepted first prints, counted when the gate passes and before the
        # Jupiter route is checked. Kept separate from ``closed`` so the gate
        # rejection rate is not diluted by entries the execution filters drop.
        self.first_print_accepted = 0
        self.recorder = (
            FilterRecorder(config, env) if config.record_filters else None
        )
        self.notifier = (
            TelegramReporter.from_env(
                env, commands=False, daily_summary=False
            )
            if config.notify
            else None
        )
        self.quotes = (
            JupiterQuoteProvider(
                api_key=env.get("JUPITER_API_KEY") or None,
                timeout_s=config.quote_timeout_s,
                slippage_bps=config.quote_slippage_bps,
                max_slippage_bps=config.quote_max_slippage_bps,
            )
            if config.quote_checks and config.mode == "paper"
            else None
        )
        self.live: LiveSolanaExecutor | None = None
        self.live_config: LiveExecutionConfig | None = None
        self.live_blocked_reason: str | None = None
        self._live_balance: float | None = None
        self._live_starting_balance: float | None = None
        self._lock_handle: Any | None = None
        self._live_close_tasks: set[str] = set()
        self._live_close_handles: set[asyncio.Task[None]] = set()
        # ATA rent reclaim runs after a full exit, off unless enabled.
        self._reclaim_tasks: set[str] = set()
        self._reclaim_handles: set[asyncio.Task[None]] = set()
        # Background RPC refreshes (balance/wallet reconcile). Tracked so
        # shutdown can cancel them before the HTTP client is closed.
        self._rpc_tasks: set[asyncio.Task[None]] = set()
        self.wallet_drift_sol: float | None = None
        self.wallet_mismatch: bool = False
        self._last_live_reconcile = 0.0
        if config.mode == "live":
            self.live_config = live_config_from_env(
                env,
                enabled=True,
                slippage_bps=config.live_slippage_bps,
                max_notional_sol=config.live_max_notional_sol,
                priority_fee_lamports=config.live_priority_fee_lamports,
                jito_tip_lamports=config.live_jito_tip_lamports,
                max_slippage_bps=config.live_max_slippage_bps,
            )
            self.live = LiveSolanaExecutor(self.live_config)
        self.quote_tasks: set[asyncio.Task[None]] = set()
        self.quote_inflight: set[str] = set()
        self.quote_last_attempt: dict[str, int] = {}
        self.quote_errors: dict[str, int] = defaultdict(int)
        self.quote_ok: dict[str, int] = defaultdict(int)
        self.paused = False
        self._stop = asyncio.Event()
        self._stop_reason = "signal"
        self._notifier_ready = False
        self._started_mono = time.monotonic()
        self._tick_task: asyncio.Task[None] | None = None
        self._stats_dirty = True
        self._last_summary = 0.0
        self._last_live_balance_check = 0.0
        self._started_at = int(time.time() * 1000)
        # Console observability counters. These are not persisted: they answer
        # "is the feed alive and what is the gate doing right now".
        self.messages_seen = 0
        self.migrations_seen = 0
        self.candidates_seen = 0
        self._last_msg_mono = 0.0
        self._last_migrate_mono = 0.0
        self._last_status_mono = time.monotonic()

    # -- persistence ------------------------------------------------------
    @property
    def state_path(self) -> Path:
        """Return the path to state.json."""
        return self.config.run_dir / "state.json"

    @property
    def trades_path(self) -> Path:
        """Return the path to trades.jsonl."""
        return self.config.run_dir / "trades.jsonl"

    @property
    def summary_path(self) -> Path:
        """Return the path to summary.json."""
        return self.config.run_dir / "summary.json"

    @property
    def quotes_path(self) -> Path:
        """Return the path to quotes.jsonl."""
        return self.config.run_dir / "quotes.jsonl"

    @property
    def marks_path(self) -> Path:
        """Return the path to marks.jsonl."""
        return self.config.run_dir / "marks.jsonl"

    @property
    def intents_path(self) -> Path:
        """Return the path to the live intents.jsonl journal."""
        return self.config.run_dir / "intents.jsonl"

    def acquire_instance_lock(self) -> None:
        """Refuse a second lane process on the same run directory.

        Paper mode previously skipped this, so two paper processes could append
        to one ``trades.jsonl`` and overwrite each other's ``state.json``. Both
        modes now take the lock before any state is read or written.
        """
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.run_dir / "lane.lock"
        handle = path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise SystemExit(f"another lane holds {path}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self._lock_handle = handle

    def release_instance_lock(self) -> None:
        """Release the run-directory process lock if held."""
        handle = self._lock_handle
        if handle is None:
            return
        with contextlib.suppress(OSError):
            fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()
        self._lock_handle = None

    def _append_intent(self, row: dict[str, Any]) -> None:
        """Append one live intent transition; called before broadcast."""
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        with self.intents_path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(row) + "\n")

    def _intent_key(self, row: dict[str, Any]) -> str:
        """Return the stable deduplication key for a live intent row."""
        return str(
            row.get("intent_id")
            or row.get("request_id")
            or row.get("signature")
            or f"{row.get('mint')}:{row.get('prepared_at')}"
        )

    def recover_live_intents(self) -> None:
        """Reconcile the intent journal before any new entry.

        A ``broadcast`` or ``unknown`` intent with no terminal row cannot be
        retried safely: the transaction may already be on chain. A
        ``confirmed`` exit means the position was sold even if the process died
        before appending the trade, so it is recorded here. Entries stay blocked
        until an operator resolves any remaining unknown.
        """
        if not self.intents_path.exists():
            return
        latest: dict[str, str] = {}
        confirmed_exits: dict[str, dict[str, Any]] = {}
        confirmed_entries: dict[str, dict[str, Any]] = {}
        try:
            lines = self.intents_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            self.live_blocked_reason = "intents_unreadable"
            LOGGER.error("live intents unreadable: %s", exc)
            return
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            key = self._intent_key(row)
            latest[key] = str(row.get("event") or "")
            if (
                row.get("event") == "confirmed"
                and row.get("action") == "exit"
                and row.get("mint")
            ):
                confirmed_exits[str(row["mint"])] = row
            elif (
                row.get("event") == "confirmed"
                and row.get("action") == "entry"
                and row.get("mint")
            ):
                confirmed_entries[str(row["mint"])] = row
        for mint, row in confirmed_exits.items():
            position = self.positions.get(mint)
            if position is None:
                continue
            exit_at = int(row.get("at") or 0)
            if exit_at and exit_at < position.entry_ts:
                # An older exit for the same mint must not close a newer entry.
                continue
            value_sol = float(row.get("value_sol") or 0.0)
            if value_sol <= 0:
                continue
            self._record_live_trade(
                position,
                exit_px=float(row.get("price_sol") or 0.0) or position.last_px,
                exit_value_sol=value_sol,
                exit_signature=row.get("signature"),
                exit_ts=exit_at or int(time.time() * 1000),
                reason="resume_confirmed",
                exit_fee_sol=float(row.get("fee_sol") or 0.0),
                exit_fee_known=bool(row.get("fee_known")),
                exit_rent_sol=float(row.get("rent_sol") or 0.0),
                exit_rent_known=bool(row.get("rent_known")),
            )
        for mint, row in confirmed_entries.items():
            if mint in self.positions:
                continue
            exit_row = confirmed_exits.get(mint)
            if exit_row is not None and int(
                exit_row.get("at") or 0
            ) >= int(row.get("at") or 0):
                continue
            signature = row.get("signature")
            if any(
                trade.get("entry_signature") == signature
                for trade in self.trades
            ):
                continue
            value_sol = float(row.get("value_sol") or 0.0)
            price_sol = float(row.get("price_sol") or 0.0)
            if value_sol <= 0 or price_sol <= 0:
                continue
            at = int(row.get("at") or time.time() * 1000)
            trigger_ts = int(row.get("trigger_ts") or at)
            self.positions[mint] = Position(
                mint=mint,
                trigger_ts=trigger_ts,
                entry_ts=at,
                entry_px=price_sol,
                notional_sol=value_sol,
                liquidity_sol=float(row.get("liquidity_sol") or 0.0),
                pool=str(row.get("pool") or ""),
                mcap_sol=(
                    float(row["mcap_sol"])
                    if row.get("mcap_sol") is not None
                    else None
                ),
                delay_ms=at - trigger_ts,
                last_px=price_sol,
                last_ts=at,
                quote_mint=str(row.get("quote_mint") or ""),
                entry_out_amount=(
                    int(row["out_amount"]) if row.get("out_amount") else None
                ),
                live=True,
                signal_ts=trigger_ts,
                signal_px=price_sol,
                entry_value_sol=value_sol,
                entry_signature=signature,
                entry_fee_sol=float(row.get("fee_sol") or 0.0),
                entry_fee_known=bool(row.get("fee_known")),
                entry_rent_sol=float(row.get("rent_sol") or 0.0),
                entry_rent_known=bool(row.get("rent_known")),
                entry_sign_ms=row.get("sign_ms"),
                entry_broadcast_ms=row.get("broadcast_ms"),
                entry_fill_ratio=row.get("fill_ratio"),
            )
            self.prints[mint].append((at, price_sol))
            self.live_blocked_reason = (
                self.live_blocked_reason or "resumed_open_position"
            )
            LOGGER.warning(
                "recovered confirmed live entry for %s; it will be sold", mint
            )
        unresolved = sorted(
            key for key, event in latest.items() if event in ("broadcast", "unknown")
        )
        if unresolved:
            self.live_blocked_reason = "unresolved_broadcast"
            LOGGER.error(
                "live entries blocked: %d unresolved broadcast intent(s): %s",
                len(unresolved),
                ", ".join(unresolved[:3]),
            )

    def strategy_config(self) -> dict[str, Any]:
        """The subset of settings that defines the experiment.

        Built from :data:`STRATEGY_KEYS` (plus :data:`LIVE_STRATEGY_KEYS` in
        live mode) so the list of frozen fields and the payload cannot drift
        apart. ``allowed_pools`` is normalised because a frozenset is not
        JSON-serialisable.
        """
        keys = STRATEGY_KEYS
        if self.config.mode == "live":
            keys += LIVE_STRATEGY_KEYS
        config: dict[str, Any] = {}
        for key in keys:
            value = getattr(self.config, key)
            if key == "allowed_pools":
                value = sorted(value)
            config[key] = value
        if self.config.mode == "live":
            config.update(self._live_environment_fingerprint())
        return config

    def _live_environment_fingerprint(self) -> dict[str, Any]:
        """Execution-provider and wallet identity that is not a CLI field.

        These come from ``.env``. A resume with a different signer would let an
        old position and intent journal be claimed by another wallet, so they
        belong to the run identity. The private key is never included.
        """
        config = getattr(self, "live_config", None)
        if config is None:
            return {}
        signer: str | None = None
        if self.live is not None:
            try:
                signer = getattr(self.live, "public_key", None)
            except LiveExecutionError:
                # The executor validates the key at startup; an unusable key is
                # recorded as unknown and the startup check will fail.
                signer = None
        return {
            "live_base_url": config.base_url,
            "live_allowlist": sorted(config.allowlist),
            "live_timeout_s": config.timeout_s,
            "live_retries": config.retries,
            "live_signer": signer,
            # Resolved fees, not the raw CLI defaults. The executor may take
            # them from the environment when the flag is omitted, so a resume
            # with a different effective fee is a different configuration.
            "live_priority_fee_lamports": int(config.priority_fee_lamports or 0),
            "live_jito_tip_lamports": int(config.jito_tip_lamports or 0),
            # The RPC URL often carries an API key, so fingerprint a digest
            # instead of writing the secret into state.json. A changed endpoint
            # still fails the resume check.
            "live_rpc_url_sha256": _sha256(config.rpc_url),
        }

    def _check_strategy(self, payload: dict[str, Any]) -> None:
        """Refuse to resume a sample produced by a different strategy.

        ``state.json`` records the strategy used for the trades already in the
        directory. Without this check, restarting with a different threshold,
        horizon, fee, pool set or quote configuration silently mixes two
        experiments. A pre-fingerprint file is refused when the run has
        history; it may only be resumed with ``--allow-legacy-state`` after the
        stored config has been audited.
        """
        stored_payload = payload.get("strategy")
        legacy = not isinstance(stored_payload, dict) or not stored_payload
        stored = stored_payload if isinstance(stored_payload, dict) else {}
        if legacy:
            stored = payload.get("config") or {}
            has_history = bool(self.trades) or bool(payload.get("positions"))
            if has_history and not self.config.allow_legacy_state:
                raise SystemExit(
                    "state.json has no strategy fingerprint but the run has "
                    "history; audit the stored config and resume with "
                    "--allow-legacy-state, or start a new --run-dir"
                )
        current = self.strategy_config()
        differences = [
            f"{key}: stored {stored[key]!r} != started {current[key]!r}"
            for key, value in current.items()
            if key in stored and stored[key] != value
        ]
        if differences:
            raise SystemExit(
                "state.json was produced by a different strategy; use a new "
                "--run-dir for a changed experiment:\n  "
                + "\n  ".join(differences)
            )
        missing = [key for key in current if key not in stored]
        if missing and stored:
            if self.config.mode == "live" and not self.config.allow_legacy_state:
                # A live state must have a complete fingerprint: an unverified
                # fee, tip or reconciliation setting is not safe to resume.
                raise SystemExit(
                    "live state.json predates the strategy fingerprint; "
                    "audit the stored config and resume with "
                    "--allow-legacy-state, or start a new --run-dir:\n  "
                    + "\n  ".join(missing)
                )
            LOGGER.warning(
                "state.json predates the strategy fingerprint; not verified: %s",
                ", ".join(missing),
            )

    def _has_run_history(self, payload: dict[str, Any] | None = None) -> bool:
        """True when the run directory already contains sample artifacts.

        Used before a missing or unreadable ``state.json`` is allowed to start
        fresh. If any of these exist, a new fingerprint must not be written
        over the history: the operator restores the state or starts a new run
        directory.
        """
        if self.trades:
            return True
        if payload and payload.get("positions"):
            return True
        # ``quotes.jsonl`` is an operational audit of quote attempts, not a
        # sample artifact: its counters are restored from the file itself and
        # it cannot make trades belong to a different strategy. Trades, live
        # intents and recorded filter decisions can.
        for path in (
            self.trades_path,
            self.intents_path,
            self.config.run_dir / "filters.jsonl",
        ):
            try:
                if path.exists() and path.stat().st_size > 0:
                    return True
            except OSError:
                continue
        if self.summary_path.exists():
            try:
                summary = json.loads(
                    self.summary_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                return True
            stats = summary.get("stats") or {}
            try:
                if int(stats.get("closed") or 0) > 0:
                    return True
                if int(stats.get("open") or 0) > 0:
                    return True
                if int(stats.get("pending") or 0) > 0:
                    return True
                # A run that observed candidates but never closed a trade is
                # still research history: its gate counters and skip counts
                # belong to a specific strategy.
                if int(stats.get("first_print_accepted") or 0) > 0:
                    return True
                if int(stats.get("migrations_seen") or 0) > 0:
                    return True
                if any(
                    int(count or 0) > 0
                    for count in (stats.get("skips") or {}).values()
                ):
                    return True
                if float(stats.get("filter_credits_spent") or 0) > 0:
                    return True
                if int(stats.get("cabalspy_calls") or 0) > 0:
                    return True
                for key in ("quotes_ok", "quotes_failed"):
                    if any(
                        int(count or 0) > 0
                        for count in (stats.get(key) or {}).values()
                    ):
                        return True
            except (TypeError, ValueError):
                return True
        return False

    def _restore_counters_from_summary(self) -> None:
        """Recover cumulative gate counters from ``summary.json``.

        ``state.json`` is written on lifecycle events and every summary tick,
        so the two can disagree after a hard kill. Both counters only grow, so
        the larger value is the safe one.
        """
        if not self.summary_path.exists():
            return
        try:
            summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        stats = summary.get("stats") or {}
        accepted = stats.get("first_print_accepted")
        try:
            if accepted is not None:
                self.first_print_accepted = max(
                    self.first_print_accepted, int(accepted)
                )
        except (TypeError, ValueError):
            pass
        for reason, count in (stats.get("skips") or {}).items():
            try:
                value = int(count)
            except (TypeError, ValueError):
                continue
            key = str(reason)
            if value > self.skips.get(key, 0):
                self.skips[key] = value

    def load_state(self, now_ms: int | None = None) -> None:
        """Load trades, quote counters and persisted state, restoring live/paper positions."""
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        if self.trades_path.exists():
            with self.trades_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        trade = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.trades.append(trade)
                    self.seen_trades.add(
                        (trade.get("mint", ""), int(trade.get("entry_ts", 0)))
                    )
        if self.quotes_path.exists():
            with self.quotes_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kind = row.get("kind")
                    if kind not in ("entry", "roundtrip", "exit"):
                        continue
                    if row.get("ok"):
                        self.quote_ok[kind] += 1
                    else:
                        self.quote_errors[kind] += 1
        if not self.state_path.exists():
            if self._has_run_history():
                raise SystemExit(
                    "history exists in this run directory but state.json is "
                    "missing; restore the state file or start a new --run-dir"
                )
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            if self._has_run_history():
                raise SystemExit(
                    "history exists in this run directory but state.json is "
                    f"unreadable ({exc}); restore it or start a new --run-dir"
                ) from exc
            LOGGER.warning("state.json unreadable, starting fresh: %s", exc)
            return
        state_mode = str(payload.get("mode") or "paper")
        if state_mode != self.config.mode:
            raise SystemExit(
                f"state.json is {state_mode} mode; refusing to load it in "
                f"{self.config.mode} mode"
            )
        self._check_strategy(payload)
        self.first_print_accepted = int(
            payload.get("first_print_accepted") or 0
        )
        for reason, count in (payload.get("skips") or {}).items():
            try:
                self.skips[str(reason)] += int(count)
            except (TypeError, ValueError):
                continue
        self._restore_counters_from_summary()
        now = int(time.time() * 1000) if now_ms is None else now_ms
        for raw in payload.get("positions", []):
            try:
                position = Position(**raw)
            except TypeError:
                continue
            self.positions[position.mint] = position
            self.prints[position.mint].append(
                (position.last_ts, position.last_px)
            )
            # Sanitize every restored pool-locked timestamp, not only a
            # missing ``locked_last_*`` pair. Older code could persist marks
            # from before entry or after the holding deadline.
            deadline = position.entry_ts + self.config.horizon_ms

            def valid_locked_mark(ts: object, px: object) -> bool:
                """Validate one persisted pool-locked mark against the holding window."""
                if ts is None or px is None:
                    return False
                try:
                    ts_int = int(ts)
                    px_float = float(px)
                except (TypeError, ValueError, OverflowError):
                    return False
                return (
                    position.entry_ts <= ts_int <= deadline
                    and math.isfinite(px_float)
                    and px_float > 0.0
                )

            last_valid = valid_locked_mark(
                position.locked_last_ts, position.locked_last_px
            )
            min_valid = valid_locked_mark(
                position.locked_mark_min_ts, position.locked_mark_min_px
            )
            max_valid = valid_locked_mark(
                position.locked_mark_max_ts, position.locked_mark_max_px
            )
            if not min_valid:
                position.locked_mark_min_px = None
                position.locked_mark_min_ts = None
            if not max_valid:
                position.locked_mark_max_px = None
                position.locked_mark_max_ts = None
            if not last_valid:
                position.locked_last_px = None
                position.locked_last_ts = None

            candidates: list[tuple[int, float]] = []
            for is_valid, ts, px in (
                (last_valid, position.locked_last_ts, position.locked_last_px),
                (min_valid, position.locked_mark_min_ts, position.locked_mark_min_px),
                (max_valid, position.locked_mark_max_ts, position.locked_mark_max_px),
            ):
                if is_valid:
                    candidates.append((int(ts), float(px)))  # type: ignore[arg-type]
            if candidates:
                locked_ts, locked_px = max(candidates)
                self.locked_prints[position.mint].append(
                    (locked_ts, locked_px)
                )
                position.locked_last_ts = locked_ts
                position.locked_last_px = locked_px

            # A state written before the validation flag existed cannot prove
            # its historical count was timestamp-clean. Preserve the count as
            # legacy/unvalidated instead of presenting it as validated.
            if "locked_marks_timestamp_valid" not in raw:
                position.locked_marks_timestamp_valid = False
                position.locked_marks_unvalidated_n = max(
                    position.locked_marks_unvalidated_n,
                    position.locked_marks_n,
                )
            elif position.locked_marks_timestamp_valid:
                fully_valid = last_valid and min_valid and max_valid
                if not fully_valid and position.locked_marks_n > 0:
                    position.locked_marks_timestamp_valid = False
                    position.locked_marks_unvalidated_n = max(
                        position.locked_marks_unvalidated_n,
                        position.locked_marks_n,
                    )
                else:
                    position.locked_marks_unvalidated_n = 0
            else:
                position.locked_marks_unvalidated_n = max(
                    position.locked_marks_unvalidated_n,
                    position.locked_marks_n,
                )
            if position.entry_ts + self.config.horizon_ms <= now:
                if self.config.mode == "live":
                    # Never write off a live position: the tokens are on chain.
                    # ``run`` schedules the sell after intent recovery, and
                    # entries stay blocked until the wallet is flat.
                    self.live_blocked_reason = (
                        self.live_blocked_reason or "resumed_open_position"
                    )
                    continue
                # A restarted process cannot replay the missed window; close at
                # the last known print, or write off if it is stale.
                deadline = position.entry_ts + self.config.horizon_ms
                exit_px = pick_exit_price(
                    self.prints[position.mint],
                    deadline,
                    freshness_ms=self.config.freshness_ms,
                )
                self._close(position, exit_px, deadline, "resume_expired")
        LOGGER.info(
            "resumed   %d open positions, %d closed trades, balance %.4f SOL",
            len(self.positions),
            len(self.trades),
            self.balance_sol(),
        )

    def persist_state(self) -> None:
        """Atomically persist state.json including positions and counters."""
        payload = {
            "version": 1,
            "mode": self.config.mode,
            "updated_at": int(time.time() * 1000),
            "live_blocked_reason": self.live_blocked_reason,
            "strategy": self.strategy_config(),
            "first_print_accepted": self.first_print_accepted,
            "skips": dict(self.skips),
            "config": {
                "min_liquidity_sol": self.config.min_liquidity_sol,
                "allowed_pools": sorted(self.config.allowed_pools),
                "horizon_ms": self.config.horizon_ms,
                "tick_ms": self.config.tick_ms,
                "freshness_ms": self.config.freshness_ms,
                "entry_window_ms": self.config.entry_window_ms,
                "entry_deadline_ms": self.config.entry_deadline_ms,
                "min_notional_sol": self.config.min_notional_sol,
                "min_first_print_sol": self.config.min_first_print_sol,
                "max_first_print_sol": self.config.max_first_print_sol,
                "notional_sol": self.config.notional_sol,
                "fee": self.config.fee,
            },
            "positions": [asdict(p) for p in self.positions.values()],
            "stats": self.stats(),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(_dumps(payload), encoding="utf-8")
        tmp.replace(self.state_path)

    def _append_trade(self, trade: dict[str, Any]) -> None:
        """Append one closed trade once, deduplicated by (mint, entry_ts)."""
        key = (trade["mint"], int(trade["entry_ts"]))
        if key in self.seen_trades:
            return
        self.seen_trades.add(key)
        self.trades.append(trade)
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        with self.trades_path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(trade) + "\n")

    # -- event handling ---------------------------------------------------
    def handle_raw(self, raw: bytes | str) -> None:
        """Parse one raw feed frame and dispatch migration or trade events."""
        try:
            event = _loads(raw)
        except Exception:
            return
        if not isinstance(event, dict):
            return
        self.messages_seen += 1
        self._last_msg_mono = time.monotonic()
        action = event.get("action")
        if action == "migrate":
            self._on_migrate(event)
        elif action in ("buy", "sell"):
            self._on_trade(event)

    def _on_migrate(self, event: dict[str, Any]) -> None:
        """Process a migration trigger through recorder, gate checks and candidate creation."""
        mint = event.get("mint")
        trigger_ts = event.get("timestamp")
        if not mint or not isinstance(trigger_ts, int):
            return
        self.migrations_seen += 1
        self._last_migrate_mono = time.monotonic()
        liquidity = to_float(event.get("quoteInPool"))
        pool = str(event.get("pool") or "")
        quote_mint = event.get("quoteMint")
        mcap = to_float(event.get("marketCapSol"))

        if (
            self.recorder is not None
            and liquidity is not None
            and liquidity >= self.config.record_min_liquidity_sol
        ):
            self.recorder.schedule(
                mint, trigger_ts, liquidity, pool, quote_mint
            )

        if self.paused:
            self.skips["paused"] += 1
            return
        if self.live_blocked_reason:
            self.skips["live_blocked"] += 1
            return

        # The study only priced WSOL-quoted migrations; a non-WSOL
        # ``quoteInPool`` is not a SOL amount and must never pass the gate.
        if quote_mint != WSOL_MINT:
            self.skips["non_wsol_quote"] += 1
            return
        if not is_liquidity_candidate(
            liquidity,
            pool,
            min_liquidity_sol=self.config.min_liquidity_sol,
            allowed_pools=self.config.allowed_pools,
            quote_mint=quote_mint,
        ):
            self.skips["liquidity_or_pool"] += 1
            return
        if mint in self.positions or mint in self.pending:
            self.skips["already_open"] += 1
            return
        if len(self.positions) + len(self.pending) >= self.config.max_open:
            self.skips["max_open"] += 1
            return

        pending = PendingEntry(
            mint=mint,
            trigger_ts=trigger_ts,
            expires_ts=trigger_ts + self.config.entry_window_ms,
            liquidity_sol=liquidity,
            pool=pool,
            mcap_sol=mcap,
            quote_mint=str(quote_mint),
            pool_id=str(event.get("poolId") or ""),
            pool_fee_rate=to_float(event.get("poolFeeRate")),
        )
        self.pending[mint] = pending
        self.candidates_seen += 1
        self._capture_direct_snapshot(event)
        LOGGER.info(
            "candidate %s  %s  liq=%.1f SOL  mcap=%s",
            mint,
            pool,
            liquidity,
            f"{mcap:.1f} SOL" if mcap is not None else "n/a",
        )

    def _on_trade(self, event: dict[str, Any]) -> None:
        """Process a trade print for open-position marks or first-print entry acceptance."""
        mint = event.get("mint")
        ts = event.get("timestamp")
        px = to_float(event.get("priceSol"))
        if not mint or not isinstance(ts, int) or px is None or px <= 0:
            return
        self._capture_direct_snapshot(event)

        position = self.positions.get(mint)
        if position is not None:
            # Only open positions need a print history; keeping one deque per
            # mint in the whole firehose would leak memory.
            self.prints[mint].append((ts, px))
            self._track_pool_lock(position, event, ts, px)
            if ts >= position.last_ts:
                position.last_px = px
                position.last_ts = ts
                if self.config.mark_log:
                    self._observe_mark(position, ts, px)

        if event.get("action") != "buy":
            return
        notional = canonical_notional_sol(event)
        if notional is None:
            return
        pending = self.pending.get(mint)
        if pending is None:
            return
        if pending.accepted_ts is not None:
            # A print was already accepted and its quote is resolving; later
            # prints (including ones past the deadline) must not expire it.
            return
        deadline_ts = pending.trigger_ts + (
            self.config.entry_deadline_ms
            if self.config.entry_deadline_ms > 0
            else self.config.entry_window_ms
        )
        if ts > deadline_ts:
            self._expire(pending)
            return
        if ts > pending.expires_ts:
            self._expire(pending)
            return
        if notional >= self.config.min_notional_sol:
            if (
                self.config.min_first_print_sol > 0
                and notional < self.config.min_first_print_sol
            ):
                # The first qualifying buy is dust: the real flow is selling.
                # Abandon the mint rather than quote into the dump.
                self.skips["first_print_too_small"] += 1
                self.pending.pop(mint, None)
                self._direct_snapshots.pop(mint, None)
                self._direct_locked_snapshots.pop(mint, None)
                LOGGER.info(
                    "skip      %s  first buy %.3f SOL < %.2f SOL gate",
                    mint,
                    notional,
                    self.config.min_first_print_sol,
                )
                return
            if (
                self.config.max_first_print_sol > 0
                and notional >= self.config.max_first_print_sol
            ):
                # A large first buy is a sniper/bundle that already moved the
                # mint; entering now buys the top. Abandon it, like the dust
                # gate above.
                self.skips["first_print_too_large"] += 1
                self.pending.pop(mint, None)
                self._direct_snapshots.pop(mint, None)
                self._direct_locked_snapshots.pop(mint, None)
                LOGGER.info(
                    "skip      %s  first buy %.3f SOL >= %.2f SOL cap",
                    mint,
                    notional,
                    self.config.max_first_print_sol,
                )
                return
            self.first_print_accepted += 1
            pending.accepted_ts = ts
            pending.accepted_notional_sol = notional
            pending.accepted_pool_id = str(event.get("poolId") or "")
            pending.accepted_pool_locked = (
                bool(
                    pending.accepted_pool_id
                    and pending.accepted_pool_id == pending.pool_id
                )
                if pending.pool_id
                else None
            )
            if self.config.mode == "live" or (
                self.quotes is not None and self.config.entry_quote_required
            ):
                self._begin_quoted_open(pending, ts, px)
            else:
                self._open(pending, ts, px)

    def _track_pool_lock(
        self,
        position: Position,
        event: dict[str, Any],
        ts: int,
        px: float,
    ) -> None:
        """Shadow-only pool provenance for one print while a position is open.

        The primary mark keeps every print for the mint. This helper records
        only prints that match the migration's ``poolId`` in
        ``locked_prints``, and counts the rest. It never changes PnL.
        Events outside the holding window are ignored even when they arrive
        while the position is still open; in-window out-of-order events remain
        in the mark history for min/max, but cannot replace the latest mark.
        """
        deadline = position.entry_ts + self.config.horizon_ms
        if ts < position.entry_ts or ts > deadline:
            return
        if not position.pool_id:
            position.unknown_pool_prints += 1
            return
        pool_id = str(event.get("poolId") or "")
        if not pool_id:
            position.unknown_pool_prints += 1
        elif pool_id == position.pool_id:
            self.locked_prints[position.mint].append((ts, px))
            position.locked_marks_n += 1
            if (
                position.locked_last_ts is None
                or ts >= position.locked_last_ts
            ):
                position.locked_last_ts = ts
                position.locked_last_px = px
            # A new mark is validated by construction, but the cumulative
            # count may still include marks restored from a legacy state whose
            # timestamps could not be checked.
            position.locked_marks_timestamp_valid = (
                position.locked_marks_unvalidated_n == 0
            )
            if (
                position.locked_mark_min_px is None
                or px < position.locked_mark_min_px
            ):
                position.locked_mark_min_px = px
                position.locked_mark_min_ts = ts
            if (
                position.locked_mark_max_px is None
                or px > position.locked_mark_max_px
            ):
                position.locked_mark_max_px = px
                position.locked_mark_max_ts = ts
        else:
            position.foreign_prints += 1

    @staticmethod
    def _seed_locked_marks(position: Position, ts: int, px: float) -> None:
        """Seed pool-locked mark aggregates from a locked entry print."""
        if not position.entry_pool_locked:
            return
        position.locked_mark_min_px = px
        position.locked_mark_max_px = px
        position.locked_mark_min_ts = ts
        position.locked_mark_max_ts = ts
        position.locked_marks_n = 1
        position.locked_last_ts = ts
        position.locked_last_px = px
        position.locked_marks_timestamp_valid = True
        position.locked_marks_unvalidated_n = 0

    def _observe_mark(self, position: Position, ts: int, px: float) -> None:
        """Track the intrabar mark range while a position is open.

        Cheap in-memory bookkeeping, no I/O per print. It answers the question
        a stop study needs and a close-only sample cannot: how deep did the
        position trade before it exited, and how much unrealized gain would a
        rule have clipped? Disabled unless ``mark_log`` is on.
        """
        if not self.config.mark_log:
            return
        position.marks_n += 1
        if position.mark_min_px is None:
            if px <= position.entry_px:
                position.mark_min_px = px
                position.mark_min_ts = ts
            else:
                position.mark_min_px = position.entry_px
                position.mark_min_ts = position.entry_ts
        elif px < position.mark_min_px:
            position.mark_min_px = px
            position.mark_min_ts = ts
        if position.mark_max_px is None:
            if px >= position.entry_px:
                position.mark_max_px = px
                position.mark_max_ts = ts
            else:
                position.mark_max_px = position.entry_px
                position.mark_max_ts = position.entry_ts
        elif px > position.mark_max_px:
            position.mark_max_px = px
            position.mark_max_ts = ts

    def _begin_quoted_open(
        self,
        pending: PendingEntry,
        entry_ts: int,
        entry_px: float,
    ) -> None:
        """Quote the buy before counting the position.

        The entry timestamp and price stay the feed print's values, so the
        result remains PIT. If the route is missing the pending entry is kept
        (not re-armed at a new timestamp) and a later print inside the window
        retries; the next print after the window expires is dropped.
        """
        mint = pending.mint
        if mint in self.quote_inflight:
            return
        last = self.quote_last_attempt.get(mint)
        if last is not None and entry_ts - last < 250:
            return
        self.quote_inflight.add(mint)
        self.quote_last_attempt[mint] = entry_ts
        task = asyncio.create_task(
            self._quoted_open(pending, entry_ts, entry_px)
        )
        self.quote_tasks.add(task)

        def _done(_task: asyncio.Task[None]) -> None:
            # Always release the in-flight slot, even if the quote task raised;
            # otherwise the mint could never be quoted again.
            """Release quote-inflight state and log task failures."""
            self.quote_inflight.discard(mint)
            self.quote_tasks.discard(_task)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "entry quote task failed for %s: %s: %s",
                    mint,
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)

    async def _quoted_open(
        self,
        pending: PendingEntry,
        entry_ts: int,
        entry_px: float,
    ) -> None:
        """Retry the buy quote until the entry window closes.

        A freshly migrated mint is often not indexed by Jupiter for a second or
        two. The original print keeps the entry timestamp and price (PIT), while
        the route is retried every 400 ms so a live order would not be dropped
        on the first ``quote_not_ready``.
        """
        if self.config.mode == "live":
            await self._quoted_open_live(pending, entry_ts, entry_px)
            return
        opened = False
        rejection: str | None = None
        attempts = 0
        not_ready = 0
        for _ in range(8):
            attempts += 1
            row = await self._quote_entry(
                pending.mint,
                entry_ts,
                self.config.notional_sol,
                pool_id=pending.pool_id,
                pool_fee_rate=pending.pool_fee_rate,
            )
            if row.get("ok"):
                rejection = self._entry_quote_rejection(row, entry_px)
                if rejection is None:
                    if self.pending.get(pending.mint) is pending:
                        self._open(
                            pending,
                            entry_ts,
                            entry_px,
                            entry_quote=row,
                            entry_quote_attempts=attempts,
                        )
                        opened = True
                    break
                # A guard rejection is definitive: retrying the same route just
                # burns quotes. Drop the candidate so later prints cannot
                # re-enter it.
                if self.pending.pop(pending.mint, None) is pending:
                    self.skips[rejection] += 1
                    self._direct_snapshots.pop(pending.mint, None)
                    self._direct_locked_snapshots.pop(pending.mint, None)
                self.quote_inflight.discard(pending.mint)
                LOGGER.info(
                    "entry quote rejected for %s (%s); candidate dropped",
                    pending.mint,
                    rejection,
                )
                return
            else:
                rejection = "entry_quote_unavailable"
                if str(row.get("error") or "").startswith("quote_not_ready"):
                    not_ready += 1
                    if not_ready > self.config.entry_quote_not_ready_retries:
                        # v8-firstquote: a mint the router does not know at the
                        # print is not chased. Pop the pending so the next print
                        # cannot restart the loop, and count a distinct reason.
                        self.skips["entry_quote_not_ready"] += 1
                        self.pending.pop(pending.mint, None)
                        self._direct_snapshots.pop(pending.mint, None)
                        self._direct_locked_snapshots.pop(pending.mint, None)
                        self.quote_inflight.discard(pending.mint)
                        LOGGER.info(
                            "entry quote not ready for %s; candidate dropped",
                            pending.mint,
                        )
                        return
            if self.pending.get(pending.mint) is not pending:
                break
            if int(time.time() * 1000) >= pending.expires_ts:
                break
            await asyncio.sleep(0.4)
        self.quote_inflight.discard(pending.mint)
        if not opened and self.pending.get(pending.mint) is pending:
            reason = rejection or "entry_quote_unavailable"
            self.skips[reason] += 1
            LOGGER.info(
                "entry quote rejected for %s (%s); the entry window closed",
                pending.mint,
                reason,
            )

    def _entry_impact_fallback_ok(self, row: dict[str, Any]) -> bool:
        """True when the direct pool can stand in for an unusable aggregator route.

        The aggregator's ``priceImpact`` is unreliable on a freshly migrated
        pump-amm pool: it can report -25 %..-100 % for a 0.1 SOL order whose
        real impact is ~0.1 %. When the direct pump-amm quote for the same size
        is inside the ceiling, the candidate is worth keeping. Read-only: it
        changes which candidates are accepted, never a price. Paper only.
        """
        if not self.config.entry_impact_fallback:
            return False
        direct = row.get("direct")
        if not isinstance(direct, dict) or not direct.get("ok"):
            return False
        ceiling = self.config.max_entry_price_impact_pct
        impact = direct.get("price_impact_pct")
        if impact is None:
            return True
        try:
            return float(impact) > -ceiling
        except (TypeError, ValueError):
            return False

    def _entry_quote_rejection(
        self, row: dict[str, Any], entry_px: float
    ) -> str | None:
        """Return the v3 guard that rejects a buy route, if any.

        The guards are data-integrity checks, not return filters: a 0.1 SOL
        order in a >= 30 SOL pool should not show a double-digit impact, and a
        route should price the market the feed print belongs to.

        With ``entry_impact_fallback`` the impact check accepts a route when the
        direct pump-amm quote is usable, because the aggregator impact is the
        field that lies on these pools; the price-gap check still applies.
        """
        ceiling = self.config.max_entry_price_impact_pct
        impact = row.get("price_impact_pct")
        # Live may deliberately drop the aggregator impact check: on a fresh
        # pump-amm mint the field is not an impact estimate (it reports -62 %
        # median for a route that prices *better* than the pool spot), and
        # live cannot fall back to the direct model because it executes the
        # aggregator transaction. The price gap below is the guard that
        # survives: it compares the effective route price with the feed print
        # the sample measured. Refused outside live mode in ``main``.
        price_guard = (
            self.config.mode == "live"
            and self.config.entry_impact_source == "price"
        )
        if ceiling > 0 and not price_guard:
            impact_value: float | None = None
            if impact is not None:
                try:
                    impact_value = float(impact)
                except (TypeError, ValueError):
                    impact_value = None
            # Fail closed: a route whose impact the provider could not report
            # is not a route this guard has cleared.
            if impact_value is None or impact_value <= -ceiling:
                if self._entry_impact_fallback_ok(row):
                    row["entry_impact_fallback"] = True
                else:
                    return (
                        "entry_quote_impact"
                        if impact_value is not None
                        else "entry_quote_impact_missing"
                    )
        gap = self.config.max_entry_price_gap
        quote_px = row.get("price_sol")
        if gap > 0 and quote_px and entry_px > 0:
            ratio = quote_px / entry_px
            if ratio > gap or ratio * gap < 1.0:
                return "entry_quote_price_gap"
        return None

    # -- live execution ---------------------------------------------------
    def _live_daily_pnl(self) -> float:
        """Sum realized live PnL for the current UTC day."""
        today = time.strftime("%Y-%m-%d", time.gmtime())
        total = 0.0
        for trade in self.trades:
            if not trade.get("live"):
                continue
            try:
                exit_ts = int(trade.get("exit_ts") or 0)
            except (TypeError, ValueError):
                continue
            if time.strftime("%Y-%m-%d", time.gmtime(exit_ts / 1000)) != today:
                continue
            try:
                total += float(trade.get("pnl_sol") or 0.0)
            except (TypeError, ValueError):
                continue
        return total

    async def _live_balance_ok(self, notional_sol: float) -> bool:
        """Fetch wallet SOL balance and check entry affordability plus reserve."""
        if self.live is None:
            return False
        try:
            balance = await self.live.sol_balance()
        except LiveExecutionError as exc:
            LOGGER.warning("live balance check failed: %s", exc.reason)
            return False
        except Exception as exc:  # noqa: BLE001 - balance check is fail-closed
            LOGGER.warning(
                "live balance check failed unexpectedly: %s: %s",
                type(exc).__name__,
                exc,
            )
            return False
        self._live_balance = balance
        return balance >= self._live_entry_requirement(notional_sol)

    def _effective_priority_fee_lamports(self) -> int:
        """Priority fee the executor will actually use.

        CLI values win, but when a flag is omitted the executor resolves
        ``LIVE_PRIORITY_FEE_LAMPORTS`` from the environment. Safety maths must
        use that resolved value, not the ``None`` CLI default.
        """
        config = self.live_config
        if config is not None:
            return int(config.priority_fee_lamports or 0)
        return int(self.config.live_priority_fee_lamports or 0)

    def _effective_jito_tip_lamports(self) -> int:
        """Resolve the effective Jito tip from live config or lane config."""
        config = self.live_config
        if config is not None:
            return int(config.jito_tip_lamports or 0)
        return int(self.config.live_jito_tip_lamports or 0)

    def _live_entry_requirement(self, notional_sol: float) -> float:
        """SOL needed to enter and still honour the reserve.

        The old check covered only notional + reserve, so a large priority fee,
        tip or the rent for a new token account could eat into the reserve that
        is supposed to survive a bad day. Fees come from the resolved executor
        config so an environment-supplied fee is never ignored.
        """
        priority = self._effective_priority_fee_lamports() / 1e9
        tip = self._effective_jito_tip_lamports() / 1e9
        return (
            notional_sol
            + self.config.live_min_sol_reserve
            + priority
            + tip
            + NETWORK_FEE_SOL
            + ATA_RENT_SOL
        )

    async def _refresh_live_balance(self) -> None:
        """Refresh the cached wallet SOL balance in the background."""
        if self.live is None:
            return
        try:
            self._live_balance = await self.live.sol_balance()
        except LiveExecutionError as exc:
            LOGGER.warning("live balance refresh failed: %s", exc.reason)
        except Exception as exc:  # noqa: BLE001 - background task must survive
            LOGGER.warning(
                "live balance refresh failed unexpectedly: %s: %s",
                type(exc).__name__,
                exc,
            )

    def _ledger_balance(self) -> float:
        """Expected wallet balance from this process's live ledger.

        Trades and positions that predate ``_started_at`` are excluded from the
        cost side: their SOL was already spent when the startup balance was
        read. A position resumed from disk therefore contributes only its exit
        proceeds, not a full entry cost it never paid in this process.
        """
        start = (
            self._live_starting_balance
            if self._live_starting_balance is not None
            else self.config.starting_sol
        )
        realised = 0.0
        rent_flow = 0.0
        for trade in self.trades:
            if not trade.get("live"):
                continue
            if int(trade.get("exit_ts") or 0) < self._started_at:
                continue
            exit_net = float(trade.get("exit_value_sol") or 0.0) - float(
                trade.get("exit_fee_sol") or 0.0
            )
            entry_cost = float(trade.get("entry_value_sol") or 0.0) + float(
                trade.get("entry_fee_sol") or 0.0
            )
            entry_rent = float(trade.get("entry_rent_sol") or 0.0)
            exit_rent = float(trade.get("exit_rent_sol") or 0.0)
            if int(trade.get("entry_ts") or 0) >= self._started_at:
                realised += exit_net - entry_cost
                rent_flow += entry_rent + exit_rent
            else:
                realised += exit_net
                rent_flow += exit_rent
        deployed = 0.0
        for position in self.positions.values():
            if position.entry_ts < self._started_at:
                continue
            deployed += float(position.entry_value_sol or position.notional_sol)
            deployed += float(position.entry_fee_sol or 0.0)
            # Rent locked in a still-open token account is spendable-wallet
            # capital, not trading PnL. Keep it out of realised PnL but inside
            # the wallet reconciliation.
            rent_flow += float(position.entry_rent_sol or 0.0)
        return start + realised - deployed - rent_flow

    async def _reconcile_wallet(self) -> None:
        """Compare the on-chain wallet with the live ledger and block on drift."""
        if self.live is None:
            return
        try:
            chain = await self.live.sol_balance()
        except LiveExecutionError as exc:
            LOGGER.warning("live wallet reconcile failed: %s", exc.reason)
            return
        except Exception as exc:  # noqa: BLE001 - background task must survive
            LOGGER.warning(
                "live wallet reconcile failed unexpectedly: %s: %s",
                type(exc).__name__,
                exc,
            )
            return
        self._live_balance = chain
        self.wallet_drift_sol = chain - self._ledger_balance()
        if abs(self.wallet_drift_sol) > self.config.live_wallet_drift_sol:
            if not self.wallet_mismatch:
                self.wallet_mismatch = True
                self.live_blocked_reason = (
                    self.live_blocked_reason or "wallet_mismatch"
                )
                LOGGER.error(
                    "live wallet mismatch: chain=%.6f ledger=%.6f drift=%+.6f",
                    chain,
                    self._ledger_balance(),
                    self.wallet_drift_sol,
                )
                self._notify(
                    "\n".join(
                        [
                            "⚠️ **LIVE WALLET MISMATCH**",
                            _DIVIDER,
                            f"💳 **Chain** · `{chain:.6f} SOL`",
                            f"📒 **Ledger** · `{self._ledger_balance():.6f} SOL`",
                            f"📐 **Drift** · `{self.wallet_drift_sol:+.6f} SOL`",
                            "🛑 Entries are blocked; reconcile the wallet.",
                        ]
                    )
                )
        elif self.wallet_mismatch:
            self.wallet_mismatch = False
            if self.live_blocked_reason == "wallet_mismatch":
                self.live_blocked_reason = None
            LOGGER.info(
                "live wallet reconciled: drift=%+.6f SOL", self.wallet_drift_sol
            )

    def _intent_id(self, prepared: PreparedOrder) -> str:
        """Return the stable intent id for a prepared order."""
        return (
            f"{prepared.mint}:{prepared.quoted_at_ms}:{prepared.action}"
        )

    async def _quoted_open_live(
        self,
        pending: PendingEntry,
        entry_ts: int,
        entry_px: float,
    ) -> None:
        """Prepare, guard and execute one live entry.

        The order is built unsigned first, so the impact and price-gap guards
        see the route before anything is signed. Any ambiguous broadcast blocks
        new entries instead of retrying: a retry could buy the same token twice.
        """
        if self.live is None:
            self.live_blocked_reason = "live_executor_missing"
            return
        opened = False
        rejection: str | None = None
        attempts = 0
        not_ready = 0
        for _ in range(8):
            attempts += 1
            if self.live_blocked_reason:
                rejection = "live_blocked"
                break
            if (
                self.config.live_max_daily_loss_sol > 0
                and self._live_daily_pnl()
                <= -self.config.live_max_daily_loss_sol
            ):
                rejection = "live_daily_loss_cap"
                break
            prepared: PreparedOrder | None = None
            try:
                prepared = await asyncio.wait_for(
                    self.live.prepare_buy(
                        pending.mint, self.config.notional_sol
                    ),
                    timeout=self.config.quote_timeout_s + 2.0,
                )
            except asyncio.TimeoutError:
                rejection = "entry_quote_unavailable"
                break
            except LiveExecutionError as exc:
                rejection = exc.reason
                # Only an unindexed pool is worth retrying inside the entry
                # window. A guard rejection or a terminal order error is
                # definitive: retrying just burns quotes or stays broken.
                if exc.reason != "quote_not_ready":
                    break
                not_ready += 1
                if not_ready > self.config.entry_quote_not_ready_retries:
                    # v8-firstquote: do not chase a mint the router cannot
                    # quote at the print. The pending is dropped so the next
                    # print cannot restart the loop.
                    self.skips["entry_quote_not_ready"] += 1
                    self.pending.pop(pending.mint, None)
                    self.quote_inflight.discard(pending.mint)
                    LOGGER.info(
                        "live entry quote not ready for %s; candidate dropped",
                        pending.mint,
                    )
                    return
            except Exception as exc:  # noqa: BLE001 - a failed quote is a record
                LOGGER.warning("live prepare failed for %s: %s", pending.mint, exc)
                rejection = "entry_quote_unavailable"
                break
            else:
                try:
                    rejection = self._entry_quote_rejection(
                        prepared.to_row(), entry_px
                    )
                except Exception as exc:  # noqa: BLE001 - malformed route
                    LOGGER.warning(
                        "live entry guard failed for %s: %s: %s",
                        pending.mint,
                        type(exc).__name__,
                        exc,
                    )
                    rejection = "entry_quote_invalid"
                if rejection is None and not await self._live_balance_ok(
                    self.config.notional_sol
                ):
                    rejection = "live_insufficient_balance"
                if rejection is None:
                    if self.pending.get(pending.mint) is not pending:
                        break
                    # Mark the entry in flight before the first await that
                    # signs or broadcasts. The 250 ms tick loop must not expire
                    # a pending whose buy may already have landed.
                    pending.in_flight = True
                    try:
                        fill = await self._execute_live_prepared(
                            prepared,
                            action="entry",
                            mint=pending.mint,
                            pending=pending,
                        )
                    except Exception as exc:  # noqa: BLE001 - task must survive
                        LOGGER.error(
                            "live entry execution failed unexpectedly for %s: "
                            "%s: %s",
                            pending.mint,
                            type(exc).__name__,
                            exc,
                        )
                        self.live_blocked_reason = (
                            self.live_blocked_reason
                            or "unresolved_live_execute_error"
                        )
                        rejection = "live_execute_error"
                        fill = None
                    finally:
                        pending.in_flight = False
                    if fill is not None:
                        try:
                            self._open_live(
                                pending,
                                entry_ts,
                                entry_px,
                                fill,
                                entry_quote_attempts=attempts,
                            )
                            opened = True
                        except Exception as exc:  # noqa: BLE001 - task must survive
                            # The buy may have landed. Never drop the pending
                            # and never retry: block new entries instead.
                            self.pending.pop(pending.mint, None)
                            self.live_blocked_reason = (
                                self.live_blocked_reason
                                or "live_entry_record_failed"
                            )
                            self.skips["live_entry_record_failed"] += 1
                            LOGGER.error(
                                "live entry filled for %s but could not be "
                                "booked: %s: %s; entries blocked",
                                pending.mint,
                                type(exc).__name__,
                                exc,
                            )
                            self._notify(
                                "\n".join(
                                    [
                                        "⚠️ **LIVE ENTRY RECORD FAILED**",
                                        _DIVIDER,
                                        f"🪙 **Token** · "
                                        f"`{_mint_short(pending.mint)}`",
                                        "🧾 The buy broadcast succeeded but "
                                        "the position could not be recorded.",
                                        "🛑 Entries are blocked; reconcile "
                                        "the wallet.",
                                    ]
                                )
                            )
                            rejection = "live_entry_record_failed"
                    break
                if rejection in {
                    "entry_quote_impact",
                    "entry_quote_price_gap",
                    "entry_quote_invalid",
                    "live_insufficient_balance",
                    "live_daily_loss_cap",
                }:
                    break
            if self.pending.get(pending.mint) is not pending:
                break
            if int(time.time() * 1000) >= pending.expires_ts:
                break
            await asyncio.sleep(0.4)
        self.quote_inflight.discard(pending.mint)
        if not opened and self.pending.get(pending.mint) is pending:
            reason = rejection or (
                "live_blocked"
                if self.live_blocked_reason
                else "entry_quote_unavailable"
            )
            self.skips[reason] += 1
            LOGGER.info("live entry skipped for %s (%s)", pending.mint, reason)
            # The live loop has consumed the entry window; a pending candidate
            # must not survive to be quoted again on a later print.
            self.pending.pop(pending.mint, None)

    async def _journal_broadcast(
        self,
        prepared: PreparedOrder,
        signed: str,
        signature: str | None,
    ) -> None:
        """Persist the signature before the HTTP broadcast."""
        self._append_intent(
            {
                "event": "broadcast",
                "intent_id": self._intent_id(prepared),
                "action": prepared.action,
                "side": prepared.side,
                "mint": prepared.mint,
                "request_id": prepared.request_id,
                "signature": signature,
                "at": int(time.time() * 1000),
            }
        )

    def _fill_from_chain(
        self,
        prepared: PreparedOrder,
        signature: str | None,
        deltas: dict[str, float | int],
    ) -> LiveFill | None:
        """Rebuild a fill from the confirmed transaction's balance deltas.

        A confirmed signature proves the swap landed, but the prepared quote is
        not the executed amount. The token change gives the size; the taker's
        SOL change gives the value after removing the non-swap movements:
        cluster fee, Jito tip and net token-account rent. The fee ledger books
        fee + tip separately, so removing them here prevents counting the tip
        twice. ``None`` means the deltas do not describe this side of the swap,
        so the caller keeps the outcome unresolved instead of reporting a full
        quote-sized fill.
        """
        token_delta = int(deltas.get("token_delta") or 0)
        if prepared.side == "buy" and token_delta <= 0:
            return None
        if prepared.side == "sell" and token_delta >= 0:
            return None
        size = abs(token_delta) / (10**prepared.token_decimals)
        sol_delta = float(deltas.get("sol_delta") or 0.0)
        fee_sol = float(deltas.get("fee_sol") or 0.0)
        tip_sol = float(deltas.get("tip_sol") or 0.0)
        rent_sol = float(deltas.get("rent_sol") or 0.0)
        extra_out = fee_sol + tip_sol + rent_sol
        if prepared.side == "buy":
            value_sol = max(0.0, -sol_delta - extra_out)
            expected_size = prepared.out_amount / (10**prepared.token_decimals)
            in_amount = int(round(value_sol * 1_000_000_000))
            out_amount = abs(token_delta)
        else:
            value_sol = max(0.0, sol_delta + extra_out)
            expected_size = prepared.in_amount / (10**prepared.token_decimals)
            in_amount = abs(token_delta)
            out_amount = int(round(value_sol * 1_000_000_000))
        if size <= 0 or value_sol <= 0:
            return None
        fill_ratio = (size / expected_size) if expected_size > 0 else None
        quote = FillQuote(
            price_sol=value_sol / size,
            source="solana_confirmed_deltas",
            in_amount=in_amount,
            out_amount=out_amount,
            price_impact_pct=prepared.price_impact_pct,
            router=prepared.router or "jupiter",
            request_id=prepared.request_id,
            latency_ms=prepared.latency_ms,
            quoted_at_ms=prepared.quoted_at_ms,
            slippage_bps=prepared.slippage_bps,
            raw={
                "prepared": prepared.raw,
                "confirmed_deltas": dict(deltas),
            },
        )
        tip = self._effective_jito_tip_lamports() / 1_000_000_000
        return LiveFill(
            price_sol=quote.price_sol,
            size=size,
            value_sol=value_sol,
            signature=str(signature or ""),
            quote=quote,
            latency_ms=prepared.latency_ms,
            fee_sol=float(deltas.get("fee_sol") or 0.0) + tip,
            fee_known=True,
            rent_sol=float(deltas.get("rent_sol") or 0.0),
            rent_known=bool(deltas.get("rent_known", False)),
            confirmed_at_ms=int(time.time() * 1000),
            fill_ratio=fill_ratio,
        )

    async def _attach_fee(self, fill: LiveFill, mint: str) -> LiveFill:
        """Attach the executed fee and token-account rent.

        One ``getTransaction`` call yields both. A configured Jito tip is a
        transfer instruction, so ``meta.fee`` does not include it; add it once.
        Rent is signed: positive when an ATA was created (SOL locked), negative
        when one was closed (refunded). If the transaction cannot be read, the
        fee falls back to a best-effort lookup and rent stays unknown rather
        than being guessed.
        """
        if self.live is None or not fill.signature:
            return fill
        if fill.fee_known and fill.rent_known:
            return fill
        tip = self._effective_jito_tip_lamports() / 1_000_000_000
        try:
            deltas = await self.live.transaction_deltas(fill.signature, mint)
            if deltas is not None and "fee_sol" in deltas:
                fill.fee_sol = float(deltas["fee_sol"]) + tip
                fill.fee_known = True
                fill.rent_sol = float(deltas.get("rent_sol") or 0.0)
                fill.rent_known = bool(deltas.get("rent_known", False))
                return fill
            fee = await self.live.transaction_fee(fill.signature)
            if fee is not None:
                fill.fee_sol = fee + tip
                fill.fee_known = True
            elif tip > 0:
                fill.fee_sol = tip
                fill.fee_known = False
        except Exception as exc:  # noqa: BLE001 - fee lookup is best effort
            LOGGER.warning(
                "live fee lookup failed for %s (%s): %s: %s",
                mint,
                fill.signature,
                type(exc).__name__,
                exc,
            )
        return fill

    async def _reconcile_broadcast(
        self, prepared: PreparedOrder, signature: str | None
    ) -> tuple[str, LiveFill | None]:
        """Classify an ambiguous broadcast and rebuild a fill if it landed.

        The signature is passed in per execution: a shared instance slot could
        be overwritten by an overlapping order and reconcile the wrong swap.
        A confirmed signature is not enough to book a trade: the prepared
        amounts may differ from the executed amounts. The fill is rebuilt from
        the transaction's own balance deltas. If those are unavailable the
        state stays ``confirmed_unverified`` and no fill is returned, so the
        caller blocks entries rather than recording a quote as a full fill.
        """
        if self.live is None:
            return "unknown", None
        try:
            state = await self.live.reconcile(signature)
        except Exception as exc:  # noqa: BLE001 - unknown blocks safely
            LOGGER.warning(
                "live reconcile failed for %s: %s: %s",
                prepared.mint,
                type(exc).__name__,
                exc,
            )
            return "unknown", None
        if state != "confirmed":
            return state, None
        try:
            deltas = await self.live.transaction_deltas(
                signature, prepared.mint
            )
        except Exception as exc:  # noqa: BLE001 - unresolved, not a crash
            LOGGER.warning(
                "live transaction_deltas failed for %s: %s: %s",
                prepared.mint,
                type(exc).__name__,
                exc,
            )
            return "confirmed_unverified", None
        if deltas is None:
            return "confirmed_unverified", None
        try:
            fill = self._fill_from_chain(prepared, signature, deltas)
        except Exception as exc:  # noqa: BLE001 - unresolved, not a crash
            LOGGER.warning(
                "live fill rebuild failed for %s: %s: %s",
                prepared.mint,
                type(exc).__name__,
                exc,
            )
            return "confirmed_unverified", None
        if fill is None:
            return "confirmed_unverified", None
        return state, fill

    async def _execute_live_prepared(
        self,
        prepared: PreparedOrder,
        *,
        action: str,
        mint: str,
        pending: PendingEntry | None = None,
    ) -> LiveFill | None:
        """Execute a prepared order with intent journaling, reconciliation and accounting."""
        if self.live is None:
            return None
        intent_id = self._intent_id(prepared)
        # The signature is per execution. Concurrent entry/exit orders must
        # never share it, or a timeout could reconcile the other order.
        broadcast: dict[str, str | None] = {"signature": None}
        broadcast_started = False

        async def journal(
            order: PreparedOrder, signed: str, signature: str | None
        ) -> None:
            """Persist the broadcast signature before HTTP submission."""
            nonlocal broadcast_started
            broadcast["signature"] = signature
            try:
                await self._journal_broadcast(order, signed, signature)
            except Exception as exc:  # noqa: BLE001 - do not broadcast blind
                raise LiveExecutionError(
                    "live_journal_failed",
                    f"{type(exc).__name__}: {exc}",
                ) from exc
            broadcast_started = True

        prepared_row: dict[str, Any] = {
            "event": "prepared",
            "intent_id": intent_id,
            "action": action,
            "side": prepared.side,
            "mint": mint,
            "request_id": prepared.request_id,
            "price_sol": prepared.price_sol,
            "in_amount": prepared.in_amount,
            "out_amount": prepared.out_amount,
            "prepared_at": prepared.quoted_at_ms,
            "at": int(time.time() * 1000),
        }
        if pending is not None:
            prepared_row.update(
                {
                    "trigger_ts": pending.trigger_ts,
                    "liquidity_sol": pending.liquidity_sol,
                    "pool": pending.pool,
                    "mcap_sol": pending.mcap_sol,
                    "quote_mint": pending.quote_mint,
                }
            )
        try:
            self._append_intent(prepared_row)
        except Exception as exc:  # noqa: BLE001 - no journal, no broadcast
            LOGGER.error(
                "live intent journal write failed before %s for %s: %s: %s",
                action,
                mint,
                type(exc).__name__,
                exc,
            )
            self.live_blocked_reason = (
                self.live_blocked_reason or "live_journal_failed"
            )
            return None

        failure: LiveExecutionError | None = None
        fill: LiveFill | None = None
        try:
            fill = await self.live.execute_prepared(
                prepared, before_broadcast=journal
            )
        except LiveExecutionError as exc:
            failure = exc
        except Exception as exc:  # noqa: BLE001 - normalize unexpected errors
            LOGGER.error(
                "live %s for %s raised unexpectedly: %s: %s",
                action,
                mint,
                type(exc).__name__,
                exc,
            )
            failure = LiveExecutionError(
                "live_execute_unexpected",
                f"{type(exc).__name__}: {exc}",
            )

        if failure is not None:
            exc = failure
            ambiguous = exc.reason in {
                "live_execute_timeout",
                "live_execute_network",
                "live_execute_json",
                "live_missing_signature",
                "live_missing_executed_amounts",
                "live_execute_result_failed",
            } or (
                exc.reason == "live_execute_unexpected" and broadcast_started
            )
            recovered: LiveFill | None = None
            state = "failed"
            if ambiguous:
                state, recovered = await self._reconcile_broadcast(
                    prepared, broadcast["signature"]
                )
                if recovered is not None:
                    try:
                        recovered = await self._attach_fee(
                            recovered, prepared.mint
                        )
                    except Exception as fee_exc:  # noqa: BLE001 - best effort
                        LOGGER.warning(
                            "live recovered fee lookup failed for %s: %s",
                            prepared.mint,
                            fee_exc,
                        )
            unresolved = {
                "unknown",
                "pending",
                "not_found",
                "confirmed_unverified",
            }
            if recovered is not None:
                LOGGER.warning(
                    "live %s for %s timed out but signature confirmed; "
                    "accounted from on-chain deltas",
                    action,
                    mint,
                )
                # Persist the recovered fill with its real amounts. Resume and
                # crash accounting read this row, so it must carry value, fee
                # and rent exactly like a normal confirmation.
                try:
                    self._journal_confirmed(
                        intent_id=intent_id,
                        action=action,
                        prepared=prepared,
                        mint=mint,
                        fill=recovered,
                        extra={
                            "reconcile": state,
                            "reason": exc.reason,
                            "recovered": True,
                        },
                    )
                except Exception as journal_exc:  # noqa: BLE001
                    LOGGER.error(
                        "live recovered %s for %s could not be journaled: %s",
                        action,
                        mint,
                        journal_exc,
                    )
                    self.live_blocked_reason = (
                        self.live_blocked_reason or "live_journal_failed"
                    )
                return recovered
            event = "unknown" if state in unresolved else "failed"
            if exc.reason == "live_journal_failed":
                self.live_blocked_reason = (
                    self.live_blocked_reason or "live_journal_failed"
                )
            try:
                self._append_intent(
                    {
                        "event": event,
                        "intent_id": intent_id,
                        "action": action,
                        "side": prepared.side,
                        "mint": mint,
                        "request_id": prepared.request_id,
                        "signature": broadcast["signature"],
                        "reason": exc.reason,
                        "reconcile": state,
                        "detail": str(exc)[:240],
                        "at": int(time.time() * 1000),
                    }
                )
            except Exception as journal_exc:  # noqa: BLE001
                LOGGER.error(
                    "live %s outcome for %s could not be journaled: %s",
                    event,
                    mint,
                    journal_exc,
                )
            if event == "failed":
                LOGGER.warning(
                    "live %s failed for %s (%s)", action, mint, exc.reason
                )
                return None
            self.live_blocked_reason = f"unresolved_{exc.reason}"
            LOGGER.error(
                "live %s outcome unknown for %s (%s, %s); entries blocked",
                action,
                mint,
                exc.reason,
                state,
            )
            self._notify(
                "\n".join(
                    [
                        "⚠️ **LIVE OUTCOME UNKNOWN**",
                        _DIVIDER,
                        f"🪙 **Token** · `{_mint_short(mint)}`",
                        f"🧾 **Action** · `{action}`",
                        f"📝 **Reason** · `{exc.reason}`",
                        f"🔎 **Reconcile** · `{state}`",
                        "🛑 Entries are blocked; reconcile the wallet.",
                    ]
                )
            )
            return None
        assert fill is not None
        # The broadcast succeeded. A fee/rent lookup failure must never turn
        # a confirmed fill into a failed or ambiguous one.
        try:
            fill = await self._attach_fee(fill, prepared.mint)
        except Exception as fee_exc:  # noqa: BLE001 - best effort
            LOGGER.warning(
                "live fee lookup failed after confirmed %s for %s: %s",
                action,
                mint,
                fee_exc,
            )
        try:
            self._journal_confirmed(
                intent_id=intent_id,
                action=action,
                prepared=prepared,
                mint=mint,
                fill=fill,
            )
        except Exception as journal_exc:  # noqa: BLE001
            LOGGER.error(
                "live confirmed %s for %s could not be journaled: %s; "
                "entries blocked",
                action,
                mint,
                journal_exc,
            )
            self.live_blocked_reason = (
                self.live_blocked_reason or "live_journal_failed"
            )
        return fill

    def _journal_confirmed(
        self,
        *,
        intent_id: str,
        action: str,
        prepared: PreparedOrder,
        mint: str,
        fill: LiveFill,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Append one confirmed live intent row with realized fill details."""
        row: dict[str, Any] = {
            "event": "confirmed",
            "intent_id": intent_id,
            "action": action,
            "side": prepared.side,
            "mint": mint,
            "request_id": prepared.request_id,
            "signature": fill.signature,
            "price_sol": fill.price_sol,
            "in_amount": fill.quote.in_amount,
            "out_amount": fill.quote.out_amount,
            "value_sol": fill.value_sol,
            "fee_sol": fill.fee_sol,
            "fee_known": fill.fee_known,
            "rent_sol": fill.rent_sol,
            "rent_known": fill.rent_known,
            "sign_ms": fill.sign_ms,
            "broadcast_ms": fill.broadcast_ms,
            "fill_ratio": fill.fill_ratio,
            "at": fill.confirmed_at_ms or int(time.time() * 1000),
        }
        if extra:
            row.update(extra)
        self._append_intent(row)

    def _open_live(
        self,
        pending: PendingEntry,
        entry_ts: int,
        entry_px: float,
        fill: LiveFill,
        *,
        entry_quote_attempts: int = 1,
    ) -> None:
        """Book one confirmed live entry into positions, prints and notifications."""
        current = self.pending.get(pending.mint)
        if current is not None and current is not pending:
            # A newer accepted entry owns this mint; do not book over it.
            return
        # Even if the pending was removed (for example by an expiry that raced
        # the broadcast), a confirmed fill must still be booked. De-duplicate
        # on the signature so a retry cannot open the same buy twice.
        self.pending.pop(pending.mint, None)
        if fill.signature and (
            any(
                position.entry_signature == fill.signature
                for position in self.positions.values()
            )
            or any(
                trade.get("entry_signature") == fill.signature
                for trade in self.trades
            )
        ):
            return
        fill_ts = fill.confirmed_at_ms or int(time.time() * 1000)
        position = Position(
            mint=pending.mint,
            trigger_ts=pending.trigger_ts,
            entry_ts=fill_ts,
            entry_px=fill.price_sol,
            notional_sol=fill.value_sol,
            liquidity_sol=pending.liquidity_sol,
            pool=pending.pool,
            mcap_sol=pending.mcap_sol,
            delay_ms=fill_ts - pending.trigger_ts,
            last_px=fill.price_sol,
            last_ts=fill_ts,
            quote_mint=pending.quote_mint,
            entry_out_amount=fill.quote.out_amount,
            entry_notional_sol=pending.accepted_notional_sol,
            entry_impact_pct=fill.quote.price_impact_pct,
            entry_quote_attempts=entry_quote_attempts,
            live=True,
            signal_ts=entry_ts,
            signal_px=entry_px,
            entry_value_sol=fill.value_sol,
            entry_signature=fill.signature,
            entry_fee_sol=fill.fee_sol,
            entry_fee_known=fill.fee_known,
            entry_rent_sol=fill.rent_sol,
            entry_rent_known=fill.rent_known,
            entry_sign_ms=fill.sign_ms,
            entry_broadcast_ms=fill.broadcast_ms,
            entry_fill_ratio=fill.fill_ratio,
            pool_id=pending.pool_id,
            pool_fee_rate=pending.pool_fee_rate,
            entry_pool_id=pending.accepted_pool_id,
            entry_pool_locked=pending.accepted_pool_locked,
        )
        if self.live_blocked_reason == "resumed_open_position":
            self.live_blocked_reason = None
        self.positions[position.mint] = position
        self.prints[position.mint].append((fill_ts, fill.price_sol))
        if position.entry_pool_locked:
            self.locked_prints[position.mint].append((fill_ts, fill.price_sol))
            self._seed_locked_marks(position, fill_ts, fill.price_sol)
        if self._live_balance is not None:
            self._live_balance -= (
                fill.value_sol + fill.fee_sol + fill.rent_sol
            )
        self.persist_state()
        LOGGER.info(
            "live entry %s pool=%s liq=%.1f delay=%dms px=%.9g sig=%s",
            position.mint,
            position.pool,
            position.liquidity_sol,
            position.delay_ms,
            position.entry_px,
            fill.signature,
        )
        self._notify(
            format_open_message(
                position,
                fill.quote.to_dict(),
                open_count=len(self.positions),
                max_open=self.config.max_open,
                balance_before=(
                    self._live_balance
                    + fill.value_sol
                    + fill.fee_sol
                    + fill.rent_sol
                    if self._live_balance is not None
                    else None
                ),
                balance_after=self._live_balance,
            )
        )

    def _schedule_live_close(self, position: Position) -> None:
        """Schedule a bounded live exit attempt when due and not already in flight."""
        if position.mint in self._live_close_tasks:
            return
        if (self.live_blocked_reason or "").startswith("unresolved_"):
            # A previous exit broadcast may have landed. Let the operator
            # reconcile the wallet rather than risk selling twice.
            return
        now_ms = int(time.time() * 1000)
        if (
            now_ms - position.exit_last_attempt_ms
            < self.config.live_close_retry_s * 1000
        ):
            return
        self._live_close_tasks.add(position.mint)
        task = asyncio.create_task(self._close_live(position))
        self._live_close_handles.add(task)

        def _done(_task: asyncio.Task[None], mint: str = position.mint) -> None:
            """Release live-close tracking state and log task failures."""
            self._live_close_tasks.discard(mint)
            self._live_close_handles.discard(_task)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "live close task failed for %s: %s: %s",
                    mint,
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)

    async def _close_live(self, position: Position, reason: str = "horizon") -> None:
        """Prepare, execute and book one live position exit with retry/alert handling."""
        if self.live is None:
            return
        position.exit_attempts += 1
        position.exit_last_attempt_ms = int(time.time() * 1000)
        if position.exit_attempts == self.config.live_exit_alert_attempts:
            position.exit_alerted = True
            LOGGER.error(
                "live exit still failing for %s after %d attempts; position "
                "kept and retried",
                position.mint,
                position.exit_attempts,
            )
            self._notify(
                "⚠️ **Live exit is not landing**\n"
                f"`{position.mint}`\n"
                f"{position.exit_attempts} attempts · position kept · "
                "entries keep running"
            )
        try:
            self.persist_state()
        except Exception as exc:  # noqa: BLE001 - exit attempt must continue
            LOGGER.warning(
                "live exit state persist failed for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
        raw_amount = position.entry_out_amount
        if not raw_amount:
            try:
                raw_amount = await self.live.token_balance_raw(position.mint)
            except LiveExecutionError as exc:
                LOGGER.warning(
                    "live exit balance check failed for %s (%s)",
                    position.mint,
                    exc.reason,
                )
                return
            except Exception as exc:  # noqa: BLE001 - position stays on book
                LOGGER.warning(
                    "live exit balance check failed for %s unexpectedly: "
                    "%s: %s",
                    position.mint,
                    type(exc).__name__,
                    exc,
                )
                return
        if not raw_amount:
            self.skips["live_exit_no_amount"] += 1
            LOGGER.error(
                "live exit has no token amount for %s; position kept",
                position.mint,
            )
            return
        try:
            raw_units = int(raw_amount)
        except (TypeError, ValueError, OverflowError):
            self.skips["live_exit_bad_amount"] += 1
            LOGGER.error(
                "live exit has an invalid token amount for %s (%r); "
                "position kept",
                position.mint,
                raw_amount,
            )
            return
        try:
            prepared = await self.live.prepare_sell_raw(
                position.mint, raw_units
            )
        except LiveExecutionError as exc:
            self.skips["live_exit_prepare_failed"] += 1
            LOGGER.warning(
                "live exit prepare failed for %s (%s)",
                position.mint,
                exc.reason,
            )
            return
        except Exception as exc:  # noqa: BLE001 - keep position, retry later
            self.skips["live_exit_prepare_failed"] += 1
            LOGGER.warning(
                "live exit prepare failed unexpectedly for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
            return
        try:
            fill = await self._execute_live_prepared(
                prepared, action="exit", mint=position.mint
            )
        except Exception as exc:  # noqa: BLE001 - exit task must not crash
            self.skips["live_exit_execute_failed"] += 1
            LOGGER.error(
                "live exit execution failed unexpectedly for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
            return
        if fill is None:
            return
        if position.mint in self.positions:
            try:
                self._close_live_position(position, fill, reason)
            except Exception as exc:  # noqa: BLE001 - never double-sell
                self.live_blocked_reason = (
                    self.live_blocked_reason
                    or "unresolved_live_exit_record"
                )
                LOGGER.error(
                    "live exit sold for %s but could not be recorded: %s: %s; "
                    "entries and retries blocked",
                    position.mint,
                    type(exc).__name__,
                    exc,
                )
                self._notify(
                    "\n".join(
                        [
                            "⚠️ **LIVE EXIT RECORD FAILED**",
                            _DIVIDER,
                            f"🪙 **Token** · `{_mint_short(position.mint)}`",
                            "🧾 The sell broadcast succeeded but the position "
                            "could not be recorded.",
                            "🛑 Entries and exit retries are blocked; reconcile "
                            "the wallet.",
                        ]
                    )
                )

    def _close_live_position(
        self, position: Position, fill: LiveFill, reason: str = "horizon"
    ) -> None:
        """Record a confirmed live exit and schedule optional ATA rent reclaim."""
        self._record_live_trade(
            position,
            exit_px=fill.price_sol,
            exit_value_sol=fill.value_sol,
            exit_signature=fill.signature,
            exit_ts=fill.confirmed_at_ms or int(time.time() * 1000),
            reason=reason,
            exit_fee_sol=fill.fee_sol,
            exit_fee_known=fill.fee_known,
            exit_rent_sol=fill.rent_sol,
            exit_rent_known=fill.rent_known,
            exit_sign_ms=fill.sign_ms,
            exit_broadcast_ms=fill.broadcast_ms,
            exit_fill_ratio=fill.fill_ratio,
        )
        self._schedule_live_reclaim(position.mint, fill.fill_ratio)

    def _schedule_live_reclaim(
        self, mint: str, fill_ratio: float | None
    ) -> None:
        """Queue an ATA rent reclaim after a full exit.

        Off by default. A partial fill can leave tokens in the account, so a
        close is only scheduled when the sell consumed the whole balance. The
        task is fire-and-forget: the trade is already booked and a reclaim
        failure must never affect it.
        """
        if not self.config.live_reclaim_ata_rent or self.live is None:
            return
        if (fill_ratio or 1.0) < 0.99:
            return
        if mint in self._reclaim_tasks:
            return
        self._reclaim_tasks.add(mint)
        task = asyncio.create_task(self._reclaim_live(mint))
        self._reclaim_handles.add(task)

        def _done(_task: asyncio.Task[None], mint: str = mint) -> None:
            """Release ATA reclaim tracking state and log task failures."""
            self._reclaim_tasks.discard(mint)
            self._reclaim_handles.discard(_task)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "ata reclaim task failed for %s: %s: %s",
                    mint,
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)

    def _pending_reclaim_mints(self) -> list[str]:
        """Mints from completed trades that have no terminal reclaim row.

        A crash between the sell and the reclaim leaves the ATA open. On the
        next start the flag re-queues those mints, skipping any mint whose
        journal already records a close, a skip or a failure, and any mint that
        is still an open position. The close itself re-checks the balance.
        """
        if not self.config.live_reclaim_ata_rent:
            return []
        done: set[str] = set()
        if self.intents_path.exists():
            try:
                lines = self.intents_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            except OSError:
                lines = []
            for line in lines:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("event") in (
                    "ata_closed",
                    "ata_close_skipped",
                    "ata_close_failed",
                ):
                    done.add(str(row.get("mint") or ""))
        pending: list[str] = []
        for trade in self.trades:
            mint = str(trade.get("mint") or "")
            if not mint or mint in done or mint in self.positions:
                continue
            if mint not in pending:
                pending.append(mint)
        return pending

    async def _reclaim_live(self, mint: str) -> None:
        """Close an empty token account, journal the result and update the live balance."""
        if self.live is None:
            return
        now = int(time.time() * 1000)
        try:
            result = await self.live.close_account_and_confirm(
                mint, timeout_s=max(1.0, self.config.live_stop_close_s)
            )
        except Exception as exc:  # noqa: BLE001 - maintenance must not crash
            LOGGER.warning("ata reclaim failed for %s: %s", mint, exc)
            try:
                self._append_intent(
                    {
                        "event": "ata_close_failed",
                        "mint": mint,
                        "reason": str(
                            getattr(exc, "reason", "") or type(exc).__name__
                        ),
                        "at": now,
                    }
                )
            except Exception as journal_exc:  # noqa: BLE001
                LOGGER.warning(
                    "ata reclaim failure journal write failed for %s: %s",
                    mint,
                    journal_exc,
                )
            return
        row = {
            "event": (
                "ata_closed" if result.state == "closed" else "ata_close_skipped"
            ),
            "mint": mint,
            "state": result.state,
            "signature": result.signature,
            "slot": result.slot,
            "fee_sol": result.fee_sol,
            "refund_sol": result.refund_sol,
            "net_sol": result.net_sol,
            "refund_known": result.refund_sol is not None,
            "detail": result.detail,
            "at": int(time.time() * 1000),
        }
        try:
            self._append_intent(row)
            if (
                result.state == "closed"
                and result.net_sol is not None
                and self._live_balance is not None
            ):
                # The refund (minus fee) landed in the wallet; keep the ledger
                # aligned so the drift check does not flag it as unexplained.
                self._live_balance += result.net_sol
                self.persist_state()
        except Exception as exc:  # noqa: BLE001 - maintenance must not crash
            LOGGER.warning(
                "ata reclaim bookkeeping failed for %s: %s: %s",
                mint,
                type(exc).__name__,
                exc,
            )
        LOGGER.info(
            "ata reclaim %s state=%s net=%s fee=%s refund=%s",
            mint,
            result.state,
            result.net_sol,
            result.fee_sol,
            result.refund_sol,
        )

    async def _close_on_stop(self) -> None:
        """Best-effort close of open live positions on a clean shutdown.

        Bounded by ``live_stop_close_s``. A failed or ambiguous sell leaves the
        position persisted for the next start; this never forces a sale after
        the deadline and never retries an unresolved broadcast.
        """
        if self.live is None or not self.positions:
            return
        if (self.live_blocked_reason or "").startswith("unresolved_"):
            LOGGER.warning(
                "live stop: unresolved broadcast; positions kept for "
                "operator reconciliation"
            )
            return
        deadline = time.monotonic() + max(1.0, self.config.live_stop_close_s)
        LOGGER.info("live stop: closing %d position(s)", len(self.positions))
        for position in list(self.positions.values()):
            if position.mint not in self.positions:
                continue
            if position.mint in self._live_close_tasks:
                # A close scheduled just before the stop is still in flight.
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                LOGGER.warning("live stop close deadline reached")
                break
            try:
                await asyncio.wait_for(
                    self._close_live(position, reason="stop"), timeout=remaining
                )
            except asyncio.TimeoutError:
                LOGGER.warning(
                    "live stop close timed out for %s", position.mint
                )
                break
            except Exception as exc:  # noqa: BLE001 - a failed stop is logged
                LOGGER.warning(
                    "live stop close failed for %s: %s", position.mint, exc
                )
        try:
            self.persist_state()
        except Exception as exc:  # noqa: BLE001 - stop must finish
            LOGGER.warning(
                "live stop state persist failed: %s: %s",
                type(exc).__name__,
                exc,
            )

    def _record_live_trade(
        self,
        position: Position,
        *,
        exit_px: float,
        exit_value_sol: float,
        exit_signature: str | None,
        exit_ts: int,
        reason: str,
        exit_fee_sol: float = 0.0,
        exit_fee_known: bool = False,
        exit_rent_sol: float = 0.0,
        exit_rent_known: bool = False,
        exit_sign_ms: int | None = None,
        exit_broadcast_ms: int | None = None,
        exit_fill_ratio: float | None = None,
    ) -> None:
        """Book one closed live trade with fees, rent, signatures and Telegram notification."""
        entry_value = float(position.entry_value_sol or position.notional_sol)
        if entry_value <= 0:
            entry_value = position.notional_sol
        entry_fee = float(position.entry_fee_sol or 0.0)
        entry_cost = entry_value + entry_fee
        exit_net = exit_value_sol - float(exit_fee_sol or 0.0)
        ret = (
            min(exit_net / entry_cost - 1.0, RETURN_CAP)
            if entry_cost > 0
            else -1.0
        )
        pnl = exit_net - entry_cost
        fees_sol = entry_fee + float(exit_fee_sol or 0.0)
        balance_before = self._live_balance
        trade = {
            "mint": position.mint,
            "trigger_ts": position.trigger_ts,
            "signal_ts": position.signal_ts or position.trigger_ts,
            "signal_px": position.signal_px or position.entry_px,
            "entry_ts": position.entry_ts,
            "entry_px": position.entry_px,
            "exit_ts": exit_ts,
            "exit_px": exit_px,
            "return_pct": ret,
            "pnl_sol": pnl,
            "liquidity_sol": position.liquidity_sol,
            "pool": position.pool,
            "quote_mint": position.quote_mint,
            "mcap_sol": position.mcap_sol,
            "delay_ms": position.delay_ms,
            "exit_reason": reason,
            "entry_impact_pct": position.entry_impact_pct,
            "entry_impact_fallback": position.entry_impact_fallback,
            "entry_quote_attempts": position.entry_quote_attempts,
            "entry_out_amount": position.entry_out_amount,
            "entry_notional_sol": position.entry_notional_sol,
            "entry_value_sol": entry_value,
            "exit_value_sol": exit_value_sol,
            "entry_signature": position.entry_signature,
            "exit_signature": exit_signature,
            "entry_fee_sol": entry_fee,
            "exit_fee_sol": float(exit_fee_sol or 0.0),
            "entry_rent_sol": float(position.entry_rent_sol or 0.0),
            "exit_rent_sol": float(exit_rent_sol or 0.0),
            "fees_sol": fees_sol,
            "fees_known": position.entry_fee_known and exit_fee_known,
            "rent_known": (
                position.entry_rent_known and exit_rent_known
            ),
            "entry_sign_ms": position.entry_sign_ms,
            "entry_broadcast_ms": position.entry_broadcast_ms,
            "entry_fill_ratio": position.entry_fill_ratio,
            "exit_sign_ms": exit_sign_ms,
            "exit_broadcast_ms": exit_broadcast_ms,
            "exit_fill_ratio": exit_fill_ratio,
            "partial": (
                (position.entry_fill_ratio or 1.0) < 0.99
                or (exit_fill_ratio or 1.0) < 0.99
            ),
            "live": True,
            "migration_pool_id": position.pool_id or None,
            "migration_pool_fee_rate": position.pool_fee_rate,
            "entry_pool_id": position.entry_pool_id or None,
            "entry_pool_locked": position.entry_pool_locked,
            "foreign_prints": position.foreign_prints,
            "unknown_pool_prints": position.unknown_pool_prints,
            "shadow_locked_min_px": position.locked_mark_min_px,
            "shadow_locked_max_px": position.locked_mark_max_px,
            "shadow_locked_marks_n": position.locked_marks_n,
            "shadow_locked_marks_validated": (
                position.locked_marks_timestamp_valid
            ),
            "shadow_locked_marks_unvalidated_n": (
                position.locked_marks_unvalidated_n
            ),
        }
        self._append_trade(trade)
        self.positions.pop(position.mint, None)
        self.prints.pop(position.mint, None)
        self.locked_prints.pop(position.mint, None)
        self._direct_locked_snapshots.pop(position.mint, None)
        if (
            self.live_blocked_reason == "resumed_open_position"
            and not self.positions
        ):
            self.live_blocked_reason = None
        if self._live_balance is not None:
            # Rent is signed: a negative exit_rent is a refund, so subtracting
            # it credits the wallet.
            self._live_balance += exit_net - float(exit_rent_sol or 0.0)
        self.persist_state()
        LOGGER.info(
            "live exit %s reason=%s ret=%.1f%% pnl=%.4f SOL sig=%s",
            position.mint,
            reason,
            ret * 100.0,
            pnl,
            exit_signature,
        )
        self._notify(
            format_close_message(
                trade,
                stats=self.stats(),
                open_count=len(self.positions),
                balance_before=balance_before,
                balance_after=self._live_balance,
            )
        )

    def _open(
        self,
        pending: PendingEntry,
        entry_ts: int,
        entry_px: float,
        *,
        entry_quote: dict[str, Any] | None = None,
        entry_quote_attempts: int = 1,
    ) -> None:
        """Open a paper position after entry quote approval and emit notifications."""
        if self.pending.get(pending.mint) is not pending:
            return
        del self.pending[pending.mint]
        balance_before = self.balance_sol()
        position = Position(
            mint=pending.mint,
            trigger_ts=pending.trigger_ts,
            entry_ts=entry_ts,
            entry_px=entry_px,
            notional_sol=self.config.notional_sol,
            liquidity_sol=pending.liquidity_sol,
            pool=pending.pool,
            mcap_sol=pending.mcap_sol,
            delay_ms=entry_ts - pending.trigger_ts,
            last_px=entry_px,
            last_ts=entry_ts,
            quote_mint=pending.quote_mint,
            entry_out_amount=(
                int(entry_quote["out_amount"])
                if entry_quote and entry_quote.get("out_amount")
                else None
            ),
            entry_notional_sol=pending.accepted_notional_sol,
            entry_impact_pct=(
                entry_quote.get("price_impact_pct") if entry_quote else None
            ),
            entry_impact_fallback=bool(
                entry_quote and entry_quote.get("entry_impact_fallback")
            ),
            entry_quote_attempts=entry_quote_attempts,
            pool_id=pending.pool_id,
            pool_fee_rate=pending.pool_fee_rate,
            entry_pool_id=pending.accepted_pool_id,
            entry_pool_locked=pending.accepted_pool_locked,
        )
        self.positions[position.mint] = position
        self.prints[position.mint].append((entry_ts, entry_px))
        if position.entry_pool_locked:
            self.locked_prints[position.mint].append((entry_ts, entry_px))
            self._seed_locked_marks(position, entry_ts, entry_px)
        balance_after = self.balance_sol()
        self.persist_state()
        LOGGER.info(
            "entry     %s  %s  liq=%.1f  first=%.3f SOL  delay=%d ms  px=%.6g  bal=%.4f",
            position.mint,
            position.pool,
            position.liquidity_sol,
            position.entry_notional_sol or 0.0,
            position.delay_ms,
            position.entry_px,
            balance_after,
        )
        if self.quotes is not None:
            if entry_quote is None:
                self._schedule_quote(self._observe_entry_quote(position))
            else:
                self._schedule_quote(
                    self._quote_roundtrip(position, entry_quote)
                )
        self._notify(
            format_open_message(
                position,
                entry_quote,
                open_count=len(self.positions),
                max_open=self.config.max_open,
                balance_before=balance_before,
                balance_after=balance_after,
            )
        )

    def _expire(self, pending: PendingEntry) -> None:
        """Expire one pending candidate unless a live order is in flight."""
        if pending.in_flight:
            # Never drop a pending entry while its order is being signed or
            # reconciled; the fill must be booked or marked unresolved.
            return
        if self.pending.pop(pending.mint, None) is not None:
            self.skips["entry_window_expired"] += 1
            self._direct_snapshots.pop(pending.mint, None)
            self._direct_locked_snapshots.pop(pending.mint, None)
            LOGGER.info("skip      %s  entry window expired", pending.mint)

    def _close(
        self,
        position: Position,
        exit_px: float | None,
        exit_ts: int,
        reason: str,
    ) -> None:
        """Close a paper position at the horizon mark/write-off and append audit rows."""
        balance_before = self.balance_sol()
        ret, pnl = trade_return(
            position.entry_px,
            exit_px,
            fee=self.config.fee,
            notional_sol=position.notional_sol,
        )
        shadow_exit_px: float | None = None
        shadow_ret: float | None = None
        shadow_pnl: float | None = None
        shadow_status = "missing_migration_pool_id"
        if position.pool_id and not position.entry_pool_id:
            shadow_status = "unknown_entry_print"
        elif position.pool_id and position.entry_pool_id != position.pool_id:
            shadow_status = "foreign_entry_print"
        elif position.pool_id and position.entry_pool_locked:
            shadow_exit_px = pick_exit_price(
                self.locked_prints.get(position.mint, ()),
                exit_ts,
                freshness_ms=self.config.freshness_ms,
            )
            shadow_ret, shadow_pnl = trade_return(
                position.entry_px,
                shadow_exit_px,
                fee=self.config.fee,
                notional_sol=position.notional_sol,
            )
            shadow_status = "ok" if shadow_exit_px is not None else "write_off"

        trade = {
            "mint": position.mint,
            "trigger_ts": position.trigger_ts,
            "entry_ts": position.entry_ts,
            "entry_px": position.entry_px,
            "exit_ts": exit_ts,
            "exit_px": exit_px,
            "return_pct": ret,
            "pnl_sol": pnl,
            "liquidity_sol": position.liquidity_sol,
            "pool": position.pool,
            "quote_mint": position.quote_mint,
            "mcap_sol": position.mcap_sol,
            "delay_ms": position.delay_ms,
            "exit_reason": reason,
            "entry_impact_pct": position.entry_impact_pct,
            "entry_impact_fallback": position.entry_impact_fallback,
            "entry_quote_attempts": position.entry_quote_attempts,
            "entry_out_amount": position.entry_out_amount,
            "entry_notional_sol": position.entry_notional_sol,
            # Shadow pool-provenance diagnostics. Primary PnL above is unchanged.
            "migration_pool_id": position.pool_id or None,
            "migration_pool_fee_rate": position.pool_fee_rate,
            "entry_pool_id": position.entry_pool_id or None,
            "entry_pool_locked": position.entry_pool_locked,
            "foreign_prints": position.foreign_prints,
            "unknown_pool_prints": position.unknown_pool_prints,
            "shadow_locked_status": shadow_status,
            "shadow_locked_exit_px": shadow_exit_px,
            "shadow_locked_return_pct": shadow_ret,
            "shadow_locked_pnl_sol": shadow_pnl,
            "shadow_locked_min_px": position.locked_mark_min_px,
            "shadow_locked_max_px": position.locked_mark_max_px,
            "shadow_locked_min_ts": position.locked_mark_min_ts,
            "shadow_locked_max_ts": position.locked_mark_max_ts,
            "shadow_locked_marks_n": position.locked_marks_n,
            "shadow_locked_marks_validated": (
                position.locked_marks_timestamp_valid
            ),
            "shadow_locked_marks_unvalidated_n": (
                position.locked_marks_unvalidated_n
            ),
        }
        self._append_mark(position, exit_ts, exit_px, reason)
        self._append_trade(trade)
        self.positions.pop(position.mint, None)
        self.prints.pop(position.mint, None)
        self.locked_prints.pop(position.mint, None)
        if self.quotes is None:
            self._direct_snapshots.pop(position.mint, None)
            self._direct_locked_snapshots.pop(position.mint, None)
        balance_after = self.balance_sol()
        self.persist_state()
        stats = self.stats()
        wins = round((stats["win_rate"] or 0.0) * stats["closed"])
        pf = stats["profit_factor"]
        LOGGER.info(
            "exit      %s  %s  ret=%+.1f%%  pnl=%+.4f SOL  bal=%.4f  |  "
            "%d closed  %dW/%dL  %+.4f SOL  PF %s",
            position.mint,
            reason,
            ret * 100.0,
            pnl,
            balance_after,
            stats["closed"],
            wins,
            stats["closed"] - wins,
            stats["pnl_sol"],
            f"{pf:.2f}" if pf is not None else "inf",
        )
        if self.quotes is not None:
            self._schedule_quote(self._quote_exit(position, trade))
        self._notify(
            format_close_message(
                trade,
                stats=self.stats(),
                open_count=len(self.positions),
                balance_before=balance_before,
                balance_after=balance_after,
            )
        )

    # -- Jupiter route checks ---------------------------------------------
    def _schedule_quote(self, coro: Any) -> None:
        """Spawn and track a background Jupiter quote task."""
        task = asyncio.create_task(coro)
        self.quote_tasks.add(task)
        task.add_done_callback(self.quote_tasks.discard)

    def _append_quote(self, row: dict[str, Any]) -> None:
        """Append one compact quote audit row to quotes.jsonl."""
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        with self.quotes_path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(row) + "\n")

    def _append_mark(
        self,
        position: Position,
        exit_ts: int,
        exit_px: float | None,
        reason: str,
    ) -> None:
        """Write one closed position's intrabar mark range.

        ``min_ret`` is the deepest drawdown the mark reached, ``max_ret`` the
        best unrealized gain. Both are relative to the entry print, matching
        the exit study's return convention.
        """
        if not self.config.mark_log:
            return
        entry = position.entry_px
        min_px = position.mark_min_px
        max_px = position.mark_max_px
        if min_px is None:
            min_px = entry
        if max_px is None:
            max_px = entry
        row = {
            "mint": position.mint,
            "trigger_ts": position.trigger_ts,
            "entry_ts": position.entry_ts,
            "exit_ts": exit_ts,
            "entry_px": entry,
            "exit_px": exit_px,
            "exit_reason": reason,
            "min_px": min_px,
            "max_px": max_px,
            "min_ts": (
                position.mark_min_ts
                if position.mark_min_ts is not None
                else position.entry_ts
            ),
            "max_ts": (
                position.mark_max_ts
                if position.mark_max_ts is not None
                else position.entry_ts
            ),
            "min_ret": (min_px / entry - 1.0) if entry > 0 else None,
            "max_ret": (max_px / entry - 1.0) if entry > 0 else None,
            "marks_n": position.marks_n,
            "shadow_locked_min_px": position.locked_mark_min_px,
            "shadow_locked_max_px": position.locked_mark_max_px,
            "shadow_locked_marks_n": position.locked_marks_n,
            "shadow_locked_marks_validated": (
                position.locked_marks_timestamp_valid
            ),
            "shadow_locked_marks_unvalidated_n": (
                position.locked_marks_unvalidated_n
            ),
        }
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        with self.marks_path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(row) + "\n")

    def _capture_direct_snapshot(self, event: dict[str, Any]) -> None:
        """Keep the latest direct pool state for a candidate mint.

        Paper-only and measurement-only. The event is the same PumpAPI payload
        the lane already parses, so this adds no request and no state. A
        non-WSOL or unsupported pool is dropped rather than approximated.
        """
        if self.config.mode != "paper":
            return
        mint = str(event.get("mint") or "").strip()
        if not mint:
            return
        if (
            mint not in self._direct_snapshots
            and mint not in self.pending
            and mint not in self.positions
        ):
            return
        snapshot = snapshot_from_event(event)
        if (
            snapshot is None
            or snapshot.unsupported_reason is not None
            or snapshot.quote_mint != WSOL_MINT
        ):
            return
        if (
            len(self._direct_snapshots) >= 4096
            and mint not in self._direct_snapshots
        ):
            # Bound memory on a long run: evict the oldest candidate, which is
            # the least likely to still be inside its entry window.
            self._direct_snapshots.pop(next(iter(self._direct_snapshots)))
        if (
            len(self._direct_locked_snapshots) >= 4096
            and mint not in self._direct_locked_snapshots
        ):
            self._direct_locked_snapshots.pop(
                next(iter(self._direct_locked_snapshots))
            )
        self._direct_snapshots[mint] = snapshot
        pending = self.pending.get(mint)
        position = self.positions.get(mint)
        locked_pool = (
            pending.pool_id
            if pending is not None and pending.pool_id
            else (
                position.pool_id
                if position is not None and position.pool_id
                else ""
            )
        )
        # Entry-time snapshots stay available for the entry quote, but any
        # snapshot destined for an already-accepted entry or an open position's
        # exit comparison must lie inside its holding window. An accepted entry
        # whose quote is still resolving has not created a Position yet, so the
        # window is anchored on pending.accepted_ts.
        window: tuple[int, int] | None = None
        if position is not None:
            window = (
                position.entry_ts,
                position.entry_ts + self.config.horizon_ms,
            )
        elif pending is not None and pending.accepted_ts is not None:
            window = (
                pending.accepted_ts,
                pending.accepted_ts + self.config.horizon_ms,
            )
        if locked_pool and snapshot.pool_id == locked_pool:
            current = self._direct_locked_snapshots.get(mint)
            # Never let an older snapshot replace a newer selected-pool view,
            # even if it arrives late.
            accept = current is None or (
                snapshot.timestamp_ms >= current.timestamp_ms
            )
            if accept and window is not None:
                accept = window[0] <= snapshot.timestamp_ms <= window[1]
            if accept:
                self._direct_locked_snapshots[mint] = snapshot

    def _direct_row(
        self,
        mint: str,
        *,
        notional_sol: float | None,
        token_in: float | None,
        locked: bool = False,
        window: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Direct pump-amm quote for the same size as the aggregator quote.

        ``locked=True`` uses only the snapshot for the migration's selected
        pool id. The primary (unlocked) snapshot is unchanged, so existing
        records remain comparable; the locked row is an additive shadow.
        ``window=(start, end)`` enforces holding-window provenance for
        post-entry measurements; entry quotes leave it unset so the entry-time
        snapshot remains usable.
        """
        snapshots = (
            self._direct_locked_snapshots
            if locked
            else self._direct_snapshots
        )
        snapshot = snapshots.get(mint)
        if snapshot is None:
            error = (
                "no_direct_locked_snapshot"
                if locked
                else "no_direct_snapshot"
            )
            return {"ok": False, "error": error}
        if window is not None and not (
            window[0] <= snapshot.timestamp_ms <= window[1]
        ):
            error = (
                "direct_locked_snapshot_outside_holding_window"
                if locked
                else "direct_snapshot_outside_holding_window"
            )
            return {"ok": False, "error": error}
        common = {
            "source": f"{snapshot.pool}-reserves",
            "pool": snapshot.pool,
            "pool_id": snapshot.pool_id,
            "reserve_model": snapshot.reserve_model,
            "token_reserve": snapshot.token_reserve,
            "quote_reserve": snapshot.quote_reserve,
            "fee_rate": snapshot.fee_rate,
            "pool_fee_rate": snapshot.pool_fee_rate,
            "snapshot_ts": snapshot.timestamp_ms,
        }
        try:
            if notional_sol is not None:
                quote = direct_buy_quote(
                    snapshot.token_reserve,
                    snapshot.quote_reserve,
                    snapshot.fee_rate,
                    notional_sol,
                    snapshot.quote_price_sol or 1.0,
                )
                common.update(
                    {
                        "ok": True,
                        "side": "buy",
                        "price_sol": quote["average_price_sol"],
                        "spot_price_sol": quote["spot_price_sol"],
                        "price_impact_pct": quote["price_impact_bps"] / 100.0,
                        "out_amount": quote["token_out"],
                    }
                )
            else:
                assert token_in is not None
                quote = direct_sell_quote(
                    snapshot.token_reserve,
                    snapshot.quote_reserve,
                    snapshot.fee_rate,
                    token_in,
                    snapshot.quote_price_sol or 1.0,
                )
                common.update(
                    {
                        "ok": True,
                        "side": "sell",
                        "price_sol": quote["average_price_sol"],
                        "spot_price_sol": quote["spot_price_sol"],
                        "price_impact_pct": quote["price_impact_bps"] / 100.0,
                        "out_sol": quote["quote_net_sol"],
                    }
                )
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"direct_quote_invalid: {exc}"}
        return common

    def _route_row(
        self,
        side: str,
        aggregator: dict[str, Any],
        direct: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Compare an aggregator quote with the direct pool quote.

        ``aggregator_edge_pct`` is positive when the aggregator route is better
        than the direct pool: cheaper on a buy, richer on a sell.
        """
        if not aggregator.get("ok") or not direct.get("ok"):
            return None
        agg_price = aggregator.get("price_sol")
        direct_price = direct.get("price_sol")
        if not agg_price or not direct_price or agg_price <= 0:
            return None
        if side == "buy":
            edge = (direct_price - agg_price) / direct_price * 100.0
        else:
            edge = (agg_price - direct_price) / direct_price * 100.0
        return {
            "side": side,
            "aggregator_router": aggregator.get("router"),
            "aggregator_price_sol": agg_price,
            "direct_price_sol": direct_price,
            "aggregator_edge_pct": edge,
            "aggregator_impact_pct": aggregator.get("price_impact_pct"),
            "direct_impact_pct": direct.get("price_impact_pct"),
        }

    async def _quote_entry(
        self,
        mint: str,
        entry_ts: int,
        notional_sol: float,
        pool_id: str = "",
        pool_fee_rate: float | None = None,
    ) -> dict[str, Any]:
        """Request and record the entry quote plus direct/locked comparison rows."""
        quoted_at = int(time.time() * 1000)
        row: dict[str, Any] = {
            "kind": "entry",
            "mint": mint,
            "entry_ts": entry_ts,
            "notional_sol": notional_sol,
            "quoted_at": quoted_at,
            "migration_pool_id": pool_id or None,
            "migration_pool_fee_rate": pool_fee_rate,
        }
        direct = self._direct_row(
            mint, notional_sol=notional_sol, token_in=None
        )
        direct_locked = self._direct_row(
            mint, notional_sol=notional_sol, token_in=None, locked=True
        )
        for block in (direct, direct_locked):
            if block.get("ok"):
                block["age_ms"] = max(
                    0, quoted_at - int(block["snapshot_ts"])
                )
        row["direct"] = direct
        row["direct_locked"] = direct_locked
        started = time.monotonic()
        try:
            assert self.quotes is not None
            quote = await asyncio.wait_for(
                self.quotes.entry_quote(mint, notional_sol, None),
                timeout=self.config.quote_timeout_s + 2.0,
            )
        except Exception as exc:  # noqa: BLE001 - a failed quote is a record
            reason = getattr(exc, "reason", type(exc).__name__)
            row.update(
                {
                    "ok": False,
                    "error": f"{reason}: {exc}" if str(exc) else reason,
                    "ms": round((time.monotonic() - started) * 1000, 1),
                }
            )
            self.quote_errors["entry"] += 1
        else:
            row.update(
                {
                    "ok": True,
                    "ms": round((time.monotonic() - started) * 1000, 1),
                    "price_sol": quote.price_sol,
                    "in_amount": quote.in_amount,
                    "out_amount": quote.out_amount,
                    "price_impact_pct": quote.price_impact_pct,
                    "slippage_bps": quote.slippage_bps,
                    "latency_ms": quote.latency_ms,
                    "router": quote.router,
                    "request_id": quote.request_id,
                    "route_plan": route_plan_summary(quote.raw),
                }
            )
            self.quote_ok["entry"] += 1
        route = self._route_row("buy", row, direct)
        if route is not None:
            row["route"] = route
        route_locked = self._route_row("buy", row, direct_locked)
        if route_locked is not None:
            row["route_locked"] = route_locked
        self._append_quote(row)
        return row

    async def _observe_entry_quote(self, position: Position) -> None:
        """Record the buy quote when the gate is in record-only mode."""
        row = await self._quote_entry(
            position.mint,
            position.entry_ts,
            self.config.notional_sol,
            pool_id=position.pool_id,
            pool_fee_rate=position.pool_fee_rate,
        )
        if row.get("ok") and row.get("out_amount"):
            position.entry_out_amount = int(row["out_amount"])
            self.persist_state()
        await self._quote_roundtrip(position, row)

    async def _quote_roundtrip(
        self, position: Position, entry_row: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Sell-quote the exact tokens the buy quote returned.

        This is the live-parity check that a freshly bought position can be
        sold at all. It is recorded, never used to move the paper PnL.
        """
        row: dict[str, Any] = {
            "kind": "roundtrip",
            "mint": position.mint,
            "entry_ts": position.entry_ts,
            "notional_sol": position.notional_sol,
            "quoted_at": int(time.time() * 1000),
            "migration_pool_id": position.pool_id or None,
            "migration_pool_fee_rate": position.pool_fee_rate,
        }
        amount_raw = entry_row.get("out_amount") if entry_row else None
        if not amount_raw:
            row.update({"ok": False, "error": "entry quote has no out_amount"})
            self.quote_errors["roundtrip"] += 1
            self._append_quote(row)
            return row
        entry_price = entry_row.get("price_sol") if entry_row else None
        token_in = (
            position.notional_sol / float(entry_price)
            if entry_price
            else None
        )
        holding_window = (
            position.entry_ts,
            position.entry_ts + self.config.horizon_ms,
        )
        direct = (
            self._direct_row(
                position.mint,
                notional_sol=None,
                token_in=token_in,
                window=holding_window,
            )
            if token_in
            else {"ok": False, "error": "no_entry_token_amount"}
        )
        direct_locked = (
            self._direct_row(
                position.mint,
                notional_sol=None,
                token_in=token_in,
                locked=True,
                window=holding_window,
            )
            if token_in
            else {"ok": False, "error": "no_entry_token_amount"}
        )
        for block in (direct, direct_locked):
            if block.get("ok"):
                block["age_ms"] = max(
                    0, int(row["quoted_at"]) - int(block["snapshot_ts"])
                )
        row["direct"] = direct
        row["direct_locked"] = direct_locked
        started = time.monotonic()
        try:
            assert self.quotes is not None
            quote = await asyncio.wait_for(
                self.quotes.sell_quote_raw(
                    position.mint, int(amount_raw), action="roundtrip"
                ),
                timeout=self.config.quote_timeout_s + 2.0,
            )
        except Exception as exc:  # noqa: BLE001 - a failed quote is a record
            reason = getattr(exc, "reason", type(exc).__name__)
            row.update(
                {
                    "ok": False,
                    "error": f"{reason}: {exc}" if str(exc) else reason,
                    "ms": round((time.monotonic() - started) * 1000, 1),
                }
            )
            self.quote_errors["roundtrip"] += 1
        else:
            out_sol = (
                quote.out_amount / 1_000_000_000
                if quote.out_amount is not None
                else None
            )
            row.update(
                {
                    "ok": True,
                    "ms": round((time.monotonic() - started) * 1000, 1),
                    "amount_raw": int(amount_raw),
                    "out_sol": out_sol,
                    "recovery_ratio": (
                        out_sol / position.notional_sol
                        if out_sol is not None and position.notional_sol
                        else None
                    ),
                    "price_sol": quote.price_sol,
                    "price_impact_pct": quote.price_impact_pct,
                    "slippage_bps": quote.slippage_bps,
                    "latency_ms": quote.latency_ms,
                    "router": quote.router,
                    "request_id": quote.request_id,
                    "route_plan": route_plan_summary(quote.raw),
                }
            )
            self.quote_ok["roundtrip"] += 1
        route = self._route_row("sell", row, direct)
        if route is not None:
            row["route"] = route
        route_locked = self._route_row("sell", row, direct_locked)
        if route_locked is not None:
            row["route_locked"] = route_locked
        self._append_quote(row)
        return row

    async def _quote_exit(
        self, position: Position, trade: dict[str, Any]
    ) -> dict[str, Any]:
        """Retry and record the post-close exit quote plus shadow PnL."""
        row: dict[str, Any] = {
            "kind": "exit",
            "mint": position.mint,
            "entry_ts": position.entry_ts,
            "exit_reason": trade.get("exit_reason"),
            "quoted_at": int(time.time() * 1000),
            "migration_pool_id": position.pool_id or None,
            "migration_pool_fee_rate": position.pool_fee_rate,
            # The mark-based close this quote is compared with, so one row is
            # self-describing: what the paper lane booked and what the route
            # would have paid (docs/QUOTE_PNL.md). `notional_sol` is the stake
            # here; the trade row's `entry_notional_sol` is the accepted feed
            # print size and means something else.
            "notional_sol": position.notional_sol,
            "entry_out_amount": position.entry_out_amount,
            "mark_return": trade.get("return_pct"),
            "mark_pnl_sol": trade.get("pnl_sol"),
        }
        size_tokens = position.notional_sol / position.entry_px
        amount_raw = position.entry_out_amount
        holding_window = (
            position.entry_ts,
            position.entry_ts + self.config.horizon_ms,
        )
        direct = self._direct_row(
            position.mint,
            notional_sol=None,
            token_in=size_tokens,
            window=holding_window,
        )
        direct_locked = self._direct_row(
            position.mint,
            notional_sol=None,
            token_in=size_tokens,
            locked=True,
            window=holding_window,
        )
        for block in (direct, direct_locked):
            if block.get("ok"):
                block["age_ms"] = max(
                    0, int(row["quoted_at"]) - int(block["snapshot_ts"])
                )
        row["direct"] = direct
        row["direct_locked"] = direct_locked
        started = time.monotonic()
        quote = None
        last_exc: Exception | None = None
        attempts = 0
        for attempt in range(3):
            attempts = attempt + 1
            try:
                assert self.quotes is not None
                if amount_raw:
                    quote = await asyncio.wait_for(
                        self.quotes.sell_quote_raw(
                            position.mint, int(amount_raw), action="exit"
                        ),
                        timeout=self.config.quote_timeout_s + 2.0,
                    )
                else:
                    quote = await asyncio.wait_for(
                        self.quotes.exit_quote(
                            position.mint, size_tokens, position.entry_px
                        ),
                        timeout=self.config.quote_timeout_s + 2.0,
                    )
            except Exception as exc:  # noqa: BLE001 - retry then record
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(0.5)
            else:
                break
        if quote is None:
            assert last_exc is not None
            reason = getattr(last_exc, "reason", type(last_exc).__name__)
            row.update(
                {
                    "ok": False,
                    "error": f"{reason}: {last_exc}"
                    if str(last_exc)
                    else reason,
                    "ms": round((time.monotonic() - started) * 1000, 1),
                    "attempts": attempts,
                    "amount_raw": int(amount_raw) if amount_raw else None,
                }
            )
            self.quote_errors["exit"] += 1
        else:
            quote_ret, quote_pnl_sol = quote_return(
                position.notional_sol, quote.out_amount
            )
            row.update(
                {
                    "ok": True,
                    "ms": round((time.monotonic() - started) * 1000, 1),
                    "attempts": attempts,
                    "amount_raw": int(amount_raw) if amount_raw else None,
                    "price_sol": quote.price_sol,
                    "in_amount": quote.in_amount,
                    "out_amount": quote.out_amount,
                    "price_impact_pct": quote.price_impact_pct,
                    "slippage_bps": quote.slippage_bps,
                    "latency_ms": quote.latency_ms,
                    "router": quote.router,
                    "request_id": quote.request_id,
                    "route_plan": route_plan_summary(quote.raw),
                    # Shadow execution PnL: what this round trip would have
                    # returned, fees and impact included. Never booked.
                    "quote_return": quote_ret,
                    "quote_pnl_sol": quote_pnl_sol,
                }
            )
            self.quote_ok["exit"] += 1
        route = self._route_row("sell", row, direct)
        if route is not None:
            row["route"] = route
        route_locked = self._route_row("sell", row, direct_locked)
        if route_locked is not None:
            row["route_locked"] = route_locked
        self._append_quote(row)
        self._direct_snapshots.pop(position.mint, None)
        self._direct_locked_snapshots.pop(position.mint, None)
        return row

    # -- notifications ----------------------------------------------------
    def _notify(self, text: str, *, silent: bool = False) -> None:
        """Schedule a Telegram notification when reporting is ready and enabled."""
        if (
            self.notifier is not None
            and self._notifier_ready
            and self.notifier.enabled
        ):
            self.notifier.schedule(
                self.notifier.send_markdown(text, silent=silent)
            )

    def toggle_pause(self, reason: str = "operator") -> None:
        """Toggle entry pause state, persist summary and notify the operator."""
        self.paused = not self.paused
        state = "paused" if self.paused else "resumed"
        LOGGER.info("%s (%s)", state, reason)
        self.write_summary(force=True)
        stats = self.stats()
        icon = "⏸️" if self.paused else "▶️"
        title = "ENTRIES PAUSED" if self.paused else "ENTRIES RESUMED"
        self._notify(
            "\n".join(
                [
                    f"{icon} **{title}**",
                    _DIVIDER,
                    f"📝 **Reason** · `{reason}`",
                    "🧠 **Rule** · `scanner_pumpfun_amm_migrate_liquidity_v1`",
                    f"📊 **Open positions** · `{len(self.positions)}`",
                    f"📈 **Session** · `{stats['closed']} trades · "
                    f"{stats['pnl_sol']:+.4f} SOL`",
                    _DIVIDER,
                    "🧪 Paper only · `SIGUSR1` toggles entries",
                ]
            )
        )

    async def start_notifier(self) -> None:
        """Start the optional Telegram reporter and send the startup message."""
        if self.notifier is None:
            return
        if not self.notifier.enabled:
            LOGGER.warning(
                "notifications requested but TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID "
                "are not configured; continuing without Telegram"
            )
            return
        if await self.notifier.start():
            self._notifier_ready = True
            LOGGER.info("Telegram reporter started")
            await self.notifier.send_markdown(self._startup_message())
        else:
            LOGGER.warning("Telegram reporter failed to start")

    async def stop_notifier(self, reason: str) -> None:
        """Send the shutdown message, flush queued sends and stop Telegram."""
        if self.notifier is None or not self._notifier_ready:
            return
        try:
            await self.notifier.send_markdown(
                self._shutdown_message(reason), silent=True
            )
            await self.notifier.flush()
        finally:
            self._notifier_ready = False
            await self.notifier.stop()

    def _startup_message(self) -> str:
        """Build the detailed lane-startup Telegram message."""
        live = self.config.mode == "live"
        quote_mode = (
            "required"
            if self.config.entry_quote_required
            else ("recorded" if self.quotes is not None else "off")
        )
        if live:
            quote_mode = "prepare → guard → execute"
        deadline_ms = self.config.entry_deadline_ms or self.config.entry_window_ms
        size_line = (
            f"📦 **Size** · `{self.config.notional_sol:g} SOL` · "
            f"cap `{self.config.live_max_notional_sol:g}` · "
            f"reserve `{self.config.live_min_sol_reserve:g}`"
            if live
            else f"📦 **Size** · `{self.config.notional_sol:g} SOL` · "
            f"fee `{self.config.fee * 100:g}%/side`"
        )
        exit_line = (
            f"⏳ **Exit** · `{self.config.horizon_ms / 1000:g} s` live sell"
            if live
            else f"⏳ **Exit** · `{self.config.horizon_ms / 1000:g} s` mark · "
            f"`{self.config.freshness_ms / 1000:g} s` freshness"
        )
        title = "🔴 **LIVE LANE ONLINE**" if live else "🚀 **PAPER LANE ONLINE**"
        footer = (
            f"🛡️ **Daily loss cap** · "
            f"`{self.config.live_max_daily_loss_sol:g} SOL` · "
            "`SIGUSR1` pauses/resumes entries"
            if live
            else "🧪 Paper only · `SIGUSR1` pauses/resumes entries"
        )
        return "\n".join(
            [
                title,
                _DIVIDER,
                "🧠 **Rule** · `scanner_pumpfun_amm_migrate_liquidity_v1`",
                f"📁 **Sample** · `{self.config.run_dir.name}`",
                "📡 **Source** · PumpAPI websocket",
                f"🎯 **Trigger** · Migration · WSOL · "
                f"≥`{self.config.min_liquidity_sol:g} SOL`",
                f"🏊 **Pools** · `{', '.join(sorted(self.config.allowed_pools))}`",
                f"⚡ **Entry** · First BUY ≤`{deadline_ms} ms` · "
                f"≥`{self.config.min_notional_sol:g} SOL`"
                + (
                    f" · first ≥`{self.config.min_first_print_sol:g} SOL`"
                    if self.config.min_first_print_sol > 0
                    else ""
                ),
                f"⏱️ **Quote window** · `{self.config.entry_window_ms} ms`",
                exit_line,
                size_line,
                f"💳 **Cash** · `{self.balance_sol():.4f} SOL` · "
                f"start `{self.config.starting_sol:g} SOL`",
                f"💱 **Jupiter quotes** · `{quote_mode}`",
                f"♻️ **Resumed** · `{len(self.positions)} open · "
                f"{len(self.trades)} closed`",
                _DIVIDER,
                f"🕒 **Started** · `{_utc(self._started_at)}`",
                footer,
            ]
        )

    def _shutdown_message(self, reason: str) -> str:
        """Build the lane-shutdown Telegram message with runtime stats."""
        stats = self.stats()
        runtime = _duration(time.monotonic() - self._started_mono)
        live = self.config.mode == "live"
        title = "🛑 **LIVE LANE STOPPED**" if live else "🛑 **PAPER LANE STOPPED**"
        tail = (
            "♻️ Open live positions were persisted; tokens stay on chain"
            if live
            else "♻️ Open positions were persisted and will resume"
        )
        return "\n".join(
            [
                title,
                _DIVIDER,
                f"📝 **Reason** · `{reason}`",
                f"⏱️ **Runtime** · `{runtime}`",
                f"📊 **Closed** · `{stats['closed']}` · "
                f"**Open** `{stats['open']}` · "
                f"**Pending** `{stats['pending']}`",
                "",
                f"💰 **PnL** · `{stats['pnl_sol']:+.4f} SOL`",
                f"🎯 **Win rate** · `{_rate(stats['win_rate'])}` · "
                f"**Median** `{_pct(stats['median_return'])}`",
                f"💱 **Quotes** · entry `{self.quote_ok['entry']}/"
                f"{self.quote_errors['entry']}` · roundtrip "
                f"`{self.quote_ok['roundtrip']}/"
                f"{self.quote_errors['roundtrip']}` · exit "
                f"`{self.quote_ok['exit']}/{self.quote_errors['exit']}` "
                "_(ok/err)_",
                f"💳 **Cash** · `{self.balance_sol():.4f} SOL` · "
                f"start `{self.config.starting_sol:g} SOL`",
                _DIVIDER,
                tail,
            ]
        )

    def close_due(self, now_ms: int) -> None:
        """Close due paper positions or schedule due live exits at horizon."""
        for position in list(self.positions.values()):
            deadline = position.entry_ts + self.config.horizon_ms
            if now_ms < deadline:
                continue
            if self.config.mode == "live":
                self._schedule_live_close(position)
                continue
            exit_px = pick_exit_price(
                self.prints.get(position.mint, ()),
                deadline,
                freshness_ms=self.config.freshness_ms,
            )
            self._close(
                position,
                exit_px,
                deadline,
                "horizon" if exit_px is not None else "write_off",
            )

    def expire_pending(self, now_ms: int) -> None:
        """Expire all pending candidates past their entry window."""
        for pending in list(self.pending.values()):
            if now_ms > pending.expires_ts:
                self._expire(pending)

    # -- stats ------------------------------------------------------------
    def balance_sol(self) -> float:
        """Cash balance: the live wallet in live mode, the paper ledger in paper."""
        if self.config.mode == "live":
            return self._live_balance if self._live_balance is not None else 0.0
        realised = sum(float(t["pnl_sol"]) for t in self.trades)
        deployed = sum(p.notional_sol for p in self.positions.values())
        return self.config.starting_sol + realised - deployed

    def stats(self) -> dict[str, Any]:
        """Compute the summary statistics dictionary for the lane."""
        pnls = [float(t["pnl_sol"]) for t in self.trades]
        rets = [float(t["return_pct"]) for t in self.trades]
        wins = sum(1 for value in pnls if value > 0)
        gains = sum(value for value in pnls if value > 0)
        losses = -sum(value for value in pnls if value < 0)
        ordered = sorted(rets)

        def percentile(q: float) -> float | None:
            """Return the nearest-rank percentile value from sorted returns."""
            if not ordered:
                return None
            index = min(len(ordered) - 1, int(q * len(ordered)))
            return ordered[index]

        return {
            "closed": len(pnls),
            "open": len(self.positions),
            "pending": len(self.pending),
            "win_rate": (wins / len(pnls)) if pnls else None,
            "pnl_sol": sum(pnls) if pnls else 0.0,
            "profit_factor": (gains / losses) if losses else None,
            "mean_return": (sum(rets) / len(rets)) if rets else None,
            "median_return": percentile(0.5),
            "p10_return": percentile(0.10),
            "p90_return": percentile(0.90),
            "catastrophic": (
                sum(1 for value in rets if value <= -0.99) / len(rets)
                if rets
                else None
            ),
            "skips": dict(self.skips),
            "first_print_accepted": self.first_print_accepted,
            "migrations_seen": self.migrations_seen,
            "filter_credits_spent": (
                self.recorder.credits_spent if self.recorder else 0.0
            ),
            "cabalspy_calls": (
                self.recorder.cabalspy_calls if self.recorder else 0
            ),
            "paused": self.paused,
            "mode": self.config.mode,
            "live_blocked_reason": self.live_blocked_reason,
            "starting_sol": (
                self._live_starting_balance
                if self.config.mode == "live"
                and self._live_starting_balance is not None
                else self.config.starting_sol
            ),
            "balance_sol": self.balance_sol(),
            "quotes_ok": dict(self.quote_ok),
            "quotes_failed": dict(self.quote_errors),
            "started_at": self._started_at,
        }

    # -- console observability --------------------------------------------
    @staticmethod
    def _fmt_duration(seconds: float) -> str:
        """Format a duration as days/hours/minutes/seconds text."""
        total = int(max(0.0, seconds))
        if total >= 86_400:
            return f"{total // 86_400}d{(total % 86_400) // 3_600}h"
        if total >= 3_600:
            return f"{total // 3_600}h{(total % 3_600) // 60:02d}m"
        if total >= 60:
            return f"{total // 60}m{total % 60:02d}s"
        return f"{total}s"

    def log_banner(self) -> None:
        """One readable block so the console shows what this process is."""
        c = self.config
        pools = ",".join(sorted(c.allowed_pools)) or "any"
        if c.entry_quote_required:
            quote_state = "required"
        elif c.quote_checks:
            quote_state = "on"
        else:
            quote_state = "off"
        LOGGER.info("stream-migrate | %s mode", c.mode)
        LOGGER.info("  run       %s", c.run_dir)
        LOGGER.info(
            "  size      %.3f SOL/trade | fee %.2f%%/side | max_open %d | start %.2f SOL",
            c.notional_sol,
            c.fee * 100.0,
            c.max_open,
            c.starting_sol,
        )
        LOGGER.info(
            "  entry     %s | liq >= %.1f SOL | first buy >= %.2f SOL | "
            "first buy < %.2f SOL | deadline %d ms",
            pools,
            c.min_liquidity_sol,
            c.min_first_print_sol,
            c.max_first_print_sol if c.max_first_print_sol > 0 else float("inf"),
            c.entry_deadline_ms,
        )
        LOGGER.info(
            "  exit      mark at %.0f s | stale print > %.0f s = -100%%",
            c.horizon_ms / 1000.0,
            c.freshness_ms / 1000.0,
        )
        LOGGER.info(
            "  guards    quote %s | impact <= %s | gap <= %s | slippage %d..%d bps",
            quote_state,
            (
                f"off (source=price, gap-only)"
                if c.mode == "live" and c.entry_impact_source == "price"
                else (
                    f"{c.max_entry_price_impact_pct:.0f}%"
                    if c.max_entry_price_impact_pct
                    else "off"
                )
            ),
            f"{c.max_entry_price_gap:.2f}%"
            if c.max_entry_price_gap
            else "off",
            c.quote_slippage_bps,
            c.quote_max_slippage_bps,
        )
        LOGGER.info("  telegram  %s", "on" if self._notifier_ready else "off")
        LOGGER.info(
            "  entry     quote_not_ready retries %s",
            (
                "off (first quote only)"
                if c.entry_quote_not_ready_retries == 0
                else str(c.entry_quote_not_ready_retries)
            ),
        )
        if c.mode != "live" and c.entry_impact_source == "price":
            LOGGER.warning(
                "entry_impact_source=price is live-only; this paper run uses "
                "the aggregator impact field (see docs/LIVE_READINESS.md)"
            )

    def log_status(self) -> None:
        """One status block: uptime, feed liveness, gate and sample totals."""
        stats = self.stats()
        mono = time.monotonic()
        if self._last_msg_mono:
            age = mono - self._last_msg_mono
            feed = (
                f"ok ({age:.1f}s)"
                if age <= 60.0
                else f"silent ({self._fmt_duration(age)})"
            )
        else:
            feed = "waiting"
        last_mig = (
            self._fmt_duration(mono - self._last_migrate_mono)
            if self._last_migrate_mono
            else "none"
        )
        win = stats["win_rate"]
        pf = stats["profit_factor"]
        LOGGER.info(
            "status    up %s | feed %s | msgs %d | migrations %d (last %s)",
            self._fmt_duration(mono - self._started_mono),
            feed,
            self.messages_seen,
            self.migrations_seen,
            last_mig,
        )
        LOGGER.info(
            "          entries %d | open %d | pending %d | closed %d | "
            "pnl %+.4f SOL | win %s | PF %s | bal %.4f",
            stats["closed"] + stats["open"],
            stats["open"],
            stats["pending"],
            stats["closed"],
            stats["pnl_sol"],
            f"{win * 100.0:.1f}%" if win is not None else "n/a",
            f"{pf:.2f}" if pf is not None else "inf",
            self.balance_sol(),
        )
        skips = ", ".join(
            f"{name} {count}"
            for name, count in sorted(self.skips.items())
            if count
        )
        LOGGER.info("          skips  %s", skips or "none")

    def write_summary(self, *, force: bool = False) -> None:
        """Persist state and atomically replace summary.json with current config/stats."""
        now = time.monotonic()
        if not force and now - self._last_summary < 15.0:
            return
        self._last_summary = now
        # Persist on every summary tick, not only while a position is open.
        # The gate counters live in state.json, and a flat run that only updated
        # summary.json would lose them on the next restart.
        self.persist_state()
        payload = {
            "rule": "scanner_pumpfun_amm_migrate_liquidity_v1",
            "mode": self.config.mode,
            "config": {
                "min_liquidity_sol": self.config.min_liquidity_sol,
                "allowed_pools": sorted(self.config.allowed_pools),
                "horizon_ms": self.config.horizon_ms,
                "freshness_ms": self.config.freshness_ms,
                "entry_window_ms": self.config.entry_window_ms,
                "entry_deadline_ms": self.config.entry_deadline_ms,
                "min_notional_sol": self.config.min_notional_sol,
                "min_first_print_sol": self.config.min_first_print_sol,
                "max_first_print_sol": self.config.max_first_print_sol,
                "notional_sol": self.config.notional_sol,
                "starting_sol": self.config.starting_sol,
                "fee": self.config.fee,
                "record_filters": self.config.record_filters,
                "cabalspy_sample": self.config.cabalspy_sample,
                "quote_checks": self.config.quote_checks,
                "entry_quote_required": self.config.entry_quote_required,
                "max_entry_price_impact_pct": (
                    self.config.max_entry_price_impact_pct
                ),
                "max_entry_price_gap": self.config.max_entry_price_gap,
                "quote_slippage_bps": self.config.quote_slippage_bps,
                "quote_max_slippage_bps": self.config.quote_max_slippage_bps,
                "quote_timeout_s": self.config.quote_timeout_s,
                "live_max_notional_sol": self.config.live_max_notional_sol,
                "live_min_sol_reserve": self.config.live_min_sol_reserve,
                "live_max_daily_loss_sol": self.config.live_max_daily_loss_sol,
                "live_slippage_bps": self.config.live_slippage_bps,
                "live_max_slippage_bps": self.config.live_max_slippage_bps,
                "live_max_fee_sol": self.config.live_max_fee_sol,
            },
            "stats": self.stats(),
            "updated_at": int(time.time() * 1000),
        }
        # Atomic replace: the monitor may read summary.json at any moment and
        # must never see a truncated half-written file.
        tmp = self.summary_path.with_suffix(".json.tmp")
        tmp.write_text(_dumps(payload), encoding="utf-8")
        os.replace(tmp, self.summary_path)

    # -- lifecycle --------------------------------------------------------
    def request_stop(self) -> None:
        """Signal the lane event loop to stop gracefully."""
        self._stop.set()

    def _spawn_rpc(self, coro: Any) -> asyncio.Task[None]:
        """Start a tracked background RPC task."""
        task = asyncio.create_task(coro)
        self._rpc_tasks.add(task)

        def _done(_task: asyncio.Task[None]) -> None:
            """Discard a finished RPC task and log any unhandled failure."""
            self._rpc_tasks.discard(_task)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "live background task failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)
        return task

    async def tick_loop(self) -> None:
        """Run the periodic expiry, horizon-close, live refresh and summary loop."""
        interval = max(0.05, self.config.tick_ms / 1000.0)
        while not self._stop.is_set():
            now = int(time.time() * 1000)
            self.expire_pending(now)
            self.close_due(now)
            mono = time.monotonic()
            if (
                self.config.status_every_s > 0
                and mono - self._last_status_mono >= self.config.status_every_s
            ):
                self._last_status_mono = mono
                self.log_status()
            if (
                self.config.mode == "live"
                and now - self._last_live_balance_check >= 30_000
            ):
                self._last_live_balance_check = now
                self._spawn_rpc(self._refresh_live_balance())
            if (
                self.config.mode == "live"
                and self.config.live_reconcile_interval_s > 0
                and now - self._last_live_reconcile
                >= self.config.live_reconcile_interval_s * 1000
            ):
                self._last_live_reconcile = now
                self._spawn_rpc(self._reconcile_wallet())
            try:
                self.write_summary()
            except Exception as exc:  # noqa: BLE001 - tick loop must survive
                LOGGER.warning(
                    "state summary write failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def run(self) -> None:
        """Acquire the run lock, restore state, start feeds and run until shutdown."""
        self._started_mono = time.monotonic()
        # Both modes take the run-directory lock. A second paper process would
        # otherwise append to the same sample and race on state.json. The lock
        # is released if startup fails, before any state is rewritten.
        self.acquire_instance_lock()
        try:
            if self.config.mode == "live":
                if self.live is None:
                    raise SystemExit("live mode requires a live executor")
                try:
                    self._live_balance = await self.live.sol_balance()
                    self._live_starting_balance = self._live_balance
                except LiveExecutionError as exc:
                    raise SystemExit(
                        f"live startup balance check failed: {exc.reason}"
                    ) from exc
                except Exception as exc:  # noqa: BLE001 - clean startup fail
                    raise SystemExit(
                        "live startup balance check failed: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
            self._started_at = int(time.time() * 1000)
            self.load_state()
            if self.config.mode == "live":
                try:
                    self.recover_live_intents()
                except Exception as exc:  # noqa: BLE001 - fail closed cleanly
                    raise SystemExit(
                        "live intent recovery failed: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                now = int(time.time() * 1000)
                for position in list(self.positions.values()):
                    if position.entry_ts + self.config.horizon_ms <= now:
                        self._schedule_live_close(position)
                # A crash can leave a sold mint's ATA open; requeue it.
                for mint in self._pending_reclaim_mints():
                    self._schedule_live_reclaim(mint, 1.0)
            self.persist_state()
            await self.start_notifier()
        except SystemExit:
            self.release_instance_lock()
            raise
        except Exception as exc:  # noqa: BLE001 - clean startup failure
            self.release_instance_lock()
            raise SystemExit(
                f"startup failed: {type(exc).__name__}: {exc}"
            ) from exc
        except BaseException:
            self.release_instance_lock()
            raise
        self.log_banner()
        self._tick_task = asyncio.create_task(self.tick_loop())
        started = time.monotonic()
        backoff = 1.0
        try:
            while not self._stop.is_set():
                if self.config.max_seconds and (
                    time.monotonic() - started >= self.config.max_seconds
                ):
                    self._stop_reason = "max_seconds"
                    break
                try:
                    async with websockets.connect(
                        self.config.url,
                        ping_interval=20,
                        ping_timeout=20,
                        max_size=2**24,
                    ) as websocket:
                        LOGGER.info(
                            "connected to %s | listening for migrations",
                            self.config.url,
                        )
                        backoff = 1.0
                        async for raw in websocket:
                            self.handle_raw(raw)
                            if self._stop.is_set():
                                break
                            if self.config.max_seconds and (
                                time.monotonic() - started
                                >= self.config.max_seconds
                            ):
                                self._stop_reason = "max_seconds"
                                self._stop.set()
                                break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # network/protocol errors are expected
                    LOGGER.warning(
                        "feed disconnected (%s); reconnecting in %.0f s",
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        """Stop background work, close live positions if configured, persist and notify."""
        self._stop.set()
        # Stop the tick loop first so it cannot schedule a second close for the
        # same position while the stop close is running.
        if self._tick_task is not None:
            self._tick_task.cancel()
            await asyncio.gather(self._tick_task, return_exceptions=True)
            self._tick_task = None
        if (
            self.config.mode == "live"
            and self.config.live_close_on_stop
            and self.positions
        ):
            await self._close_on_stop()
        # Drain close tasks that were already in flight when the tick loop
        # stopped, before the executor and its HTTP client go away.
        if self._live_close_handles:
            pending = list(self._live_close_handles)
            _done, still_running = await asyncio.wait(
                pending,
                timeout=max(1.0, self.config.live_stop_close_s),
            )
            for task in still_running:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        # Let in-flight rent reclaims finish (or cancel them) before the HTTP
        # client closes. They are maintenance only; a cancelled one can be
        # retried with the sweep CLI.
        if self._reclaim_handles:
            pending = list(self._reclaim_handles)
            _done, still_running = await asyncio.wait(
                pending,
                timeout=max(1.0, self.config.live_stop_close_s),
            )
            for task in still_running:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        # A shutdown is not a market event. Any position the stop close could
        # not sell is persisted and resumed on the next start; in live mode the
        # tokens stay on chain and the intent journal marks an in-flight
        # broadcast.
        try:
            self.persist_state()
        except Exception as exc:  # noqa: BLE001 - shutdown must finish
            LOGGER.warning(
                "shutdown state persist failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        try:
            self.write_summary(force=True)
        except Exception as exc:  # noqa: BLE001 - shutdown must finish
            LOGGER.warning(
                "shutdown summary write failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        if self.quote_tasks:
            for task in list(self.quote_tasks):
                task.cancel()
            await asyncio.gather(*self.quote_tasks, return_exceptions=True)
        if self._rpc_tasks:
            for task in list(self._rpc_tasks):
                task.cancel()
            await asyncio.gather(*self._rpc_tasks, return_exceptions=True)
        if self.recorder is not None:
            try:
                await self.recorder.aclose()
            except Exception as exc:  # noqa: BLE001 - shutdown must finish
                LOGGER.warning(
                    "recorder close failed: %s: %s", type(exc).__name__, exc
                )
        if self.quotes is not None:
            try:
                await self.quotes.close()
            except Exception as exc:  # noqa: BLE001 - shutdown must finish
                LOGGER.warning(
                    "quote client close failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        if self.live is not None:
            try:
                await self.live.close()
            except Exception as exc:  # noqa: BLE001 - shutdown must finish
                LOGGER.warning(
                    "live client close failed: %s: %s", type(exc).__name__, exc
                )
        self.release_instance_lock()
        stats = self.stats()
        LOGGER.info(
            "stopped   up %s | closed %d | pnl %+.4f SOL | balance %.4f SOL",
            self._fmt_duration(time.monotonic() - self._started_mono),
            stats["closed"],
            stats["pnl_sol"],
            self.balance_sol(),
        )
        await self.stop_notifier(self._stop_reason)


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
        choices=("canary-v8",),
        default=None,
        help=(
            "apply a frozen launch configuration; canary-v8 sets the "
            "preregistered live-canary limits and still requires --execute"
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


def apply_preset(args: argparse.Namespace) -> None:
    """Overwrite strategy flags with a frozen preset.

    Applied after parsing so a preset cannot be silently half-applied. A
    preset that changes the experiment still refuses the default run directory
    and a strategy-mismatched state file at load time.
    """
    if args.preset != "canary-v8":
        return
    for key, value in CANARY_V8.items():
        setattr(args, key, value)
    if args.run_dir == Path("output/paper/stream_migrate_v1"):
        raise SystemExit("--preset canary-v8 requires an explicit --run-dir")
    if args.live_priority_fee_lamports is None:
        raise SystemExit(
            "--preset canary-v8 requires an explicit "
            "--live-priority-fee-lamports; no default is assumed"
        )
    if args.live_jito_tip_lamports is None:
        raise SystemExit(
            "--preset canary-v8 requires an explicit "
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
