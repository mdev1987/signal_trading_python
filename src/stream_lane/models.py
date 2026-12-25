"""Lane configuration and persisted position/candidate models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import (
    CANARY_V8,
    DEFAULT_POOLS,
    DEFAULT_URL,
    LIVE_STRATEGY_KEYS,
    STRATEGY_KEYS,
)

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
    # Additive paper-only execution-aware observation. Off by default and not
    # part of the strategy fingerprint: it never changes primary paper entries,
    # exits, marks, skips or balance. When enabled (paper only, quote_checks
    # required) each closed trade gets mark/quoted/execution-adjusted PnL in
    # execution.jsonl.
    execution_aware_paper: bool = False
    # Optional additive entry-delay sensitivity sweep: at each interval in
    # ENTRY_DELAY_SWEEP_MS capture a distinct actual Jupiter buy quote, without
    # changing the main sampled-latency observation or any primary path.
    execution_entry_delay_sweep: bool = False
    execution_latency_seed: int = 0
    execution_priority_fee_lamports: int = 2_000
    execution_jito_tip_lamports: int = 10_000
    execution_failure_probability: float = 0.0
    execution_max_attempts: int = 3
    execution_retry_delay_ms: int = 500
    # 0 uses each Jupiter quote's own otherAmountThreshold / slippageBps.
    execution_slippage_bps: int = 0
    # Observer-only Jupiter traffic isolation: at most this many concurrent
    # observer quote requests, capped total observer quote requests per trade,
    # and a bounded wait while primary entry/exit quote checks are active.
    execution_max_concurrent_quotes: int = 1
    execution_quote_budget_per_trade: int = 9
    execution_max_primary_defer_ms: int = 2_000
    # Separate observer queue policy: how long an observer may wait behind
    # another observer request before timing out. 0 derives it from
    # ``quote_timeout_s + 2`` (the worst case a slot-holder can run), so the
    # primary-defer interval never caps observer-queue waiting.
    execution_observer_queue_timeout_s: float = 0.0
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
    # Live-only tail risk controls, off by default so paper/replay and the
    # frozen canary are unchanged. ``live_stop_loss_pct`` exits a live position
    # early when a fresh feed mark is at least this fraction below the executed
    # entry price; the trigger is latched and retried like a horizon exit.
    # ``live_max_entry_premium_pct`` rejects a live buy quote priced more than
    # this fraction above the signal print (0 disables the asymmetric guard).
    live_stop_loss_pct: float = 0.0
    live_max_entry_premium_pct: float = 0.0
    # Delay between live entry quote attempts. Paper keeps its own 400 ms
    # retry loop; only the live path reads this.
    live_entry_retry_s: float = 0.4
    # Retry delay after a definitive live exit execution failure (for example
    # an on-chain ``live_swap_failed``). 0 keeps ``live_close_retry_s`` for
    # every exit failure, preserving the older presets' behaviour.
    live_exit_retry_s: float = 0.0
    # When true, a definitive live exit failure advances the next exit quote
    # to the next rung of the configured slippage ladder. Off by default so
    # older presets keep their fixed exit tolerance.
    live_exit_slippage_escalation: bool = False
    # When true, the live exit horizon is measured from the signal print
    # timestamp instead of fill confirmation, matching the paper holding
    # window. Off by default so frozen presets keep their original timing.
    live_exit_from_signal: bool = False
    # Console status block cadence in seconds (0 disables). It only prints;
    # it never affects entries, exits or the sample.
    status_every_s: float = 300.0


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
    # Escalated exit slippage rung chosen after a definitive live sale
    # failure; None means the configured base tolerance. Persisted so a
    # restart after a failed stop-loss keeps the wider tolerance.
    exit_slippage_bps: int | None = None
    # Reason of the immediately preceding definitive exit failure. Only used
    # to pick the faster retry delay while the position stays open.
    exit_last_failure_reason: str | None = None
    # Once a live exit trigger fires (for example the stop-loss), latch it so
    # a rebound print cannot cancel exit retries after a failed sale.
    exit_trigger_ts: int | None = None
    exit_trigger_reason: str | None = None
    # One operator alert when a live exit keeps failing; the position stays on
    # the book and is retried, so this is a nudge, not a state change.
    exit_alerted: bool = False
