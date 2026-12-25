"""Execution-aware paper observation model.

This module is an additive, paper-only observer. It never changes the primary
paper entry, exit, mark, skip, balance or strategy fingerprint. When enabled it
prices the same frozen paper trades as if they had been executed through
Jupiter with live-style latency and Solana transaction costs:

* ``mark_pnl`` - the existing paper mark ``pnl_sol``;
* ``quoted_pnl`` - the actual Jupiter entry quote output sold through the
  actual Jupiter sell quote at the paper exit time, with no extra cost;
* ``execution_adjusted_pnl`` - the conservative token output from an actual
  buy quote taken after a sampled live signal-to-fill delay, executed at the
  quote's slippage threshold (``otherAmountThreshold``), sold through an actual
  sell quote taken after a sampled live exit delay at the quote's slippage
  threshold, minus network, priority and Jito tip fees, with quote failures,
  retries and optional modeled on-chain failures.
* ``execution_expected_pnl`` - the same path using the quotes' expected output
  (``outAmount``) instead of the conservative slippage threshold, reported
  separately so the expected and conservative scenarios are never conflated.

Every closed-trade observation is appended durably to ``execution.jsonl`` with
the three PnL metrics side by side (plus the expected-output variant) and the
full quote/fee/retry audit. Pending observations whose target time passed while
the process was down are recorded as unavailable after restart instead of being
priced with a current quote.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

from paper_bot.execution import ATA_RENT_SOL, NETWORK_FEE_SOL

from .constants import LOGGER, RETURN_CAP
from .helpers import quote_return, route_plan_summary
from .storage import append_jsonl

LAMPORTS_PER_SOL = 1_000_000_000
BASIS_POINTS = 10_000.0

# Observed live entry fill delays (signal print -> confirmed fill), in ms,
# from 17 live entries on the small canary wallets. Sampling is bootstrap from
# this empirical distribution, deterministically seeded per trade.
OBSERVED_LIVE_ENTRY_LATENCY_MS: tuple[int, ...] = (
    722,
    739,
    801,
    944,
    1109,
    1125,
    1127,
    1135,
    1140,
    1142,
    1143,
    1148,
    1159,
    1161,
    1166,
    1318,
    1632,
)

# Observed live exit delays (close trigger/deadline -> confirmed sell fill), in
# ms, from the 16 successful horizon exits in the canary01 (4), small v3 (11)
# and small v4 (1, signal-anchored) live runs. This spans the live close path:
# prepare/quote, sign, broadcast and confirmed execution. The v4 stop-loss
# failure-and-retry path is deliberately excluded because it is a failure case,
# not a successful first-attempt horizon exit.
OBSERVED_LIVE_EXIT_LATENCY_MS: tuple[int, ...] = (
    433,
    578,
    588,
    631,
    638,
    644,
    704,
    711,
    718,
    734,
    758,
    805,
    811,
    815,
    883,
    1021,
)

# Restart-safe observation statuses. A missing historical quote must never be
# replaced by a quote fetched after a process restart.
ENTRY_OBSERVATION_UNAVAILABLE_AFTER_RESTART = (
    "entry_observation_unavailable_after_restart"
)
# Optional entry-delay sensitivity sweep. Each interval is a distinct actual
# Jupiter buy quote scheduled from the original paper entry event timestamp,
# never a reused quote from another delay or a schedule started only after
# the primary quote/open. Off unless
# LANE_EXECUTION_ENTRY_DELAY_SWEEP=1.
ENTRY_DELAY_SWEEP_MS: tuple[int, ...] = (100, 250, 500, 750, 1_000)
ENTRY_DELAY_SWEEP_UNAVAILABLE_AFTER_RESTART = (
    "entry_delay_unavailable_after_restart"
)
# A sweep interval is only a valid observation at its requested delay when its
# actual outbound HTTP request starts close to target_ts. If the request cannot
# start within this tolerance it is not sent; the interval is recorded as
# late/unavailable and excluded from ratio and latency estimates.
ENTRY_DELAY_SWEEP_MAX_START_LATE_MS = 50
ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE = (
    "entry_delay_unavailable_start_late"
)
ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME = "on_time"
ENTRY_DELAY_SWEEP_ALIGNMENT_LATE = "late"
ENTRY_DELAY_SWEEP_ALIGNMENT_EARLY = "early"
ENTRY_DELAY_SWEEP_ALIGNMENT_NOT_STARTED = "not_started"
ENTRY_DELAY_SWEEP_ALIGNMENT_MISSED_RESTART = "missed_after_restart"
ENTRY_DELAY_SWEEP_ESTIMATE_BASIS = (
    "exit_quote_price_scaled_by_entry_quote_output"
)
EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART = (
    "exit_observation_unavailable_after_restart"
)

# Live v3/v4/v5 canary priority fee and Jito tip per transaction.
DEFAULT_EXECUTION_PRIORITY_FEE_LAMPORTS = 2_000
DEFAULT_EXECUTION_JITO_TIP_LAMPORTS = 10_000
DEFAULT_EXECUTION_MAX_ATTEMPTS = 3
DEFAULT_EXECUTION_RETRY_DELAY_MS = 500

# Reasons an observer-only quote request was not sent. These are recorded
# explicitly so missing coverage is never confused with a zero fill.
EXECUTION_QUOTE_BUDGET_EXHAUSTED = "quote_budget_exhausted"
EXECUTION_QUOTE_DEFERRED = "deferred_for_primary_quote"
EXECUTION_QUOTE_CONCURRENCY_TIMEOUT = "observer_quote_concurrency_timeout"
EXECUTION_QUOTE_DEFERRED_REASONS = frozenset(
    {
        EXECUTION_QUOTE_BUDGET_EXHAUSTED,
        EXECUTION_QUOTE_DEFERRED,
        EXECUTION_QUOTE_CONCURRENCY_TIMEOUT,
    }
)


class ExecutionQuoteDeferred(RuntimeError):
    """Raised when an observer quote is skipped for priority or budget."""

    def __init__(self, reason: str) -> None:
        """Store the stable deferred reason."""
        super().__init__(reason)
        self.reason = reason


class ExecutionQuoteStartLate(RuntimeError):
    """Raised when a time-aligned sweep request cannot start on time."""

    def __init__(self, deadline_ts: int) -> None:
        super().__init__("entry_delay_request_start_late")
        self.deadline_ts = int(deadline_ts)


def _digest_u64(
    *parts: Any,
) -> int:
    """Return a stable 64-bit digest for deterministic sampling."""
    text = ":".join(str(part) for part in parts)
    return int.from_bytes(
        hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"
    )


def sample_entry_latency_ms(
    mint: str,
    entry_ts: int,
    *,
    seed: int = 0,
    distribution: tuple[int, ...] = OBSERVED_LIVE_ENTRY_LATENCY_MS,
) -> int:
    """Deterministically sample one live-style entry delay for a trade."""
    if not distribution:
        return 0
    index = _digest_u64(seed, mint, int(entry_ts), "entry_latency") % len(
        distribution
    )
    return int(distribution[index])


def sample_exit_latency_ms(
    mint: str,
    entry_ts: int,
    *,
    seed: int = 0,
    distribution: tuple[int, ...] = OBSERVED_LIVE_EXIT_LATENCY_MS,
) -> int:
    """Deterministically sample one live-style exit delay for a trade."""
    if not distribution:
        return 0
    index = _digest_u64(seed, mint, int(entry_ts), "exit_latency") % len(
        distribution
    )
    return int(distribution[index])


def deterministic_fraction(
    mint: str,
    entry_ts: int,
    phase: str,
    attempt: int,
    *,
    seed: int = 0,
) -> float:
    """Return a deterministic uniform [0, 1) draw for a modeled failure."""
    value = _digest_u64(seed, mint, int(entry_ts), phase, int(attempt))
    return value / float(1 << 64)


def is_actual_jupiter_quote(quote: Any) -> bool:
    """True only for a quote produced by the live Jupiter provider."""
    return getattr(quote, "source", None) == "jupiter"


def quote_out_amount(quote: Any) -> int | None:
    """Read the raw output amount from a FillQuote-like object."""
    raw = getattr(quote, "raw", None)
    if isinstance(raw, dict):
        candidate = raw.get("outAmount")
        if candidate is not None:
            try:
                value = int(candidate)
            except (TypeError, ValueError, OverflowError):
                value = 0
            if value > 0:
                return value
    out_amount = getattr(quote, "out_amount", None)
    if out_amount is None:
        return None
    try:
        value = int(out_amount)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if value > 0 else None


def quote_threshold_out_amount(
    quote: Any,
    *,
    override_slippage_bps: int | None = None,
) -> tuple[int | None, float]:
    """Return the slippage-threshold output and effective tolerance.

    Jupiter's ``otherAmountThreshold`` is the minimum output a transaction
    guarantees at the configured tolerance. When present it is used directly
    (the conservative executable fill). Otherwise the tolerance is taken from
    the quote's ``slippage_bps`` / raw ``slippageBps``, or an explicit override.
    """
    out_amount = quote_out_amount(quote)
    if out_amount is None:
        return None, 0.0
    raw = getattr(quote, "raw", None)
    raw = raw if isinstance(raw, dict) else {}
    override = int(override_slippage_bps or 0)

    threshold: int | None = None
    if override > 0:
        bps = override
        threshold = (out_amount * (BASIS_POINTS - bps)) // BASIS_POINTS
    else:
        raw_threshold = raw.get("otherAmountThreshold")
        if raw_threshold is not None:
            try:
                parsed = int(raw_threshold)
            except (TypeError, ValueError, OverflowError):
                parsed = 0
            if parsed > 0:
                threshold = parsed
        if threshold is None:
            raw_bps = quote.get("slippage_bps") if hasattr(quote, "get") else None
            if raw_bps is None:
                raw_bps = getattr(quote, "slippage_bps", None)
            if raw_bps is None:
                raw_bps = raw.get("slippageBps")
            try:
                bps = max(0, min(10_000, int(raw_bps or 0)))
            except (TypeError, ValueError, OverflowError):
                bps = 0
            threshold = (out_amount * (BASIS_POINTS - bps)) // BASIS_POINTS

    threshold = max(0, min(out_amount, int(threshold or 0)))
    if out_amount <= 0:
        return threshold, 0.0
    effective_bps = max(0.0, (1.0 - threshold / out_amount) * BASIS_POINTS)
    return threshold, effective_bps


def tx_fee_components(
    priority_fee_lamports: int,
    jito_tip_lamports: int,
    *,
    landed: bool = True,
) -> dict[str, float | int]:
    """Break down one Solana transaction's modeled fees in SOL.

    A failed transaction still pays the network and priority fee; the Jito tip
    is only paid when the bundle lands. ATA rent is reported separately because
    it is recoverable capital, not a swap cost.
    """
    priority = max(0, int(priority_fee_lamports or 0))
    tip_lamports = max(0, int(jito_tip_lamports or 0)) if landed else 0
    network_sol = float(NETWORK_FEE_SOL)
    priority_sol = priority / LAMPORTS_PER_SOL
    tip_sol = tip_lamports / LAMPORTS_PER_SOL
    return {
        "network_fee_sol": network_sol,
        "priority_fee_lamports": priority,
        "priority_fee_sol": priority_sol,
        "jito_tip_lamports": tip_lamports,
        "jito_tip_sol": tip_sol,
        "total_fee_sol": network_sol + priority_sol + tip_sol,
        "ata_rent_sol": float(ATA_RENT_SOL),
        "landed": bool(landed),
    }


def execution_adjusted_return_pnl(
    *,
    notional_sol: float,
    entry_fee_sol: float,
    exit_value_sol: float,
    exit_fee_sol: float,
) -> tuple[float, float]:
    """Return ``(return_fraction, pnl_sol)`` using live-style accounting.

    Entry cost is the notional plus entry fees; exit proceeds are the sold SOL
    value minus exit fees. This matches ``_record_live_trade`` in ``live.py``.
    """
    entry_cost = float(notional_sol) + float(entry_fee_sol or 0.0)
    exit_net = float(exit_value_sol or 0.0) - float(exit_fee_sol or 0.0)
    if entry_cost <= 0:
        return -1.0, exit_net - entry_cost
    ret = min(exit_net / entry_cost - 1.0, RETURN_CAP)
    return ret, exit_net - entry_cost


def quote_audit(quote: Any) -> dict[str, Any]:
    """Return a compact JSON-serializable audit block for one quote."""
    raw = getattr(quote, "raw", None)
    raw = raw if isinstance(raw, dict) else {}
    out_amount = quote_out_amount(quote)
    threshold, effective_bps = quote_threshold_out_amount(quote)
    return {
        "source": getattr(quote, "source", None),
        "price_sol": getattr(quote, "price_sol", None),
        "in_amount": getattr(quote, "in_amount", None),
        "out_amount": out_amount,
        "other_amount_threshold": threshold,
        "effective_slippage_bps": effective_bps,
        "price_impact_pct": getattr(quote, "price_impact_pct", None),
        "slippage_bps": getattr(quote, "slippage_bps", None),
        "latency_ms": getattr(quote, "latency_ms", None),
        "quoted_at_ms": getattr(quote, "quoted_at_ms", None),
        "router": getattr(quote, "router", None),
        "request_id": getattr(quote, "request_id", None),
        "route_plan": route_plan_summary(raw),
    }


class ExecutionAwareMixin:
    """Paper-only observer for the three execution PnL metrics."""

    def _init_execution_aware(self) -> None:
        """Initialize execution-aware observation containers."""
        self.execution_trades: list[dict[str, Any]] = []
        self._seen_execution_trades: set[tuple[str, int]] = set()
        self._execution_entries: dict[str, dict[str, Any]] = {}
        self._execution_pending: dict[str, dict[str, Any]] = {}
        self._execution_entry_tasks: dict[str, asyncio.Task[None]] = {}
        self._execution_delay_sweep_tasks: dict[str, asyncio.Task[None]] = {}
        # Full sweep records live here from accepted-print scheduling until
        # the primary entry actually opens. They never touch primary state or
        # trade rows unless that entry opens and is promoted at _open.
        self._execution_delay_sweep_staging: dict[str, dict[str, Any]] = {}
        self._execution_close_tasks: dict[str, asyncio.Task[None]] = {}
        # Observer-only quote traffic isolation. The primary paper/live quote
        # paths are never routed through this semaphore or budget.
        self._execution_primary_quote_tasks: dict[str, asyncio.Task[Any]] = {}
        self._execution_quote_requests: dict[str, int] = {}
        self._execution_quote_semaphore: asyncio.Semaphore | None = None
        self._execution_quote_semaphore_loop: Any | None = None

    def _execution_aware_enabled(self) -> bool:
        """True only for the additive paper-only execution-aware observer."""
        return bool(
            self.config.execution_aware_paper
            and self.config.mode == "paper"
            and self.quotes is not None
        )

    @staticmethod
    def _execution_key(mint: str, entry_ts: int) -> str:
        """Stable key for one closed/open paper trade."""
        return f"{mint}:{int(entry_ts)}"

    def _register_execution_primary_quote_task(
        self, key: str | None, task: asyncio.Task[Any] | None
    ) -> None:
        """Attach the primary paper exit quote task for observer reuse.

        The observer consumes the already-issued primary ``_quote_exit`` row
        for ``quoted_pnl`` instead of issuing a duplicate sell request.
        """
        if not key or task is None:
            return
        self._execution_primary_quote_tasks[str(key)] = task

    def _execution_quote_semaphore_for_loop(self) -> asyncio.Semaphore:
        """Return a concurrency limiter bound to the current event loop."""
        loop = asyncio.get_running_loop()
        semaphore = self._execution_quote_semaphore
        if semaphore is None or self._execution_quote_semaphore_loop is not loop:
            semaphore = asyncio.Semaphore(
                max(1, int(self.config.execution_max_concurrent_quotes))
            )
            self._execution_quote_semaphore = semaphore
            self._execution_quote_semaphore_loop = loop
        return semaphore

    def _execution_quote_budget_used(self, key: str) -> int:
        """Return observer-only quote requests already sent for one trade."""
        return int(self._execution_quote_requests.get(str(key), 0))

    def _execution_quote_budget_available(self, key: str) -> bool:
        """True while the trade still has observer quote budget remaining."""
        limit = max(1, int(self.config.execution_quote_budget_per_trade))
        return self._execution_quote_budget_used(key) < limit

    def _consume_execution_quote_budget(self, key: str) -> bool:
        """Consume one observer-only request from the per-trade budget."""
        key = str(key)
        limit = max(1, int(self.config.execution_quote_budget_per_trade))
        used = self._execution_quote_budget_used(key)
        if used >= limit:
            return False
        self._execution_quote_requests[key] = used + 1
        return True

    def _refund_execution_quote_budget(self, key: str) -> None:
        """Return one budget unit when a late request is never sent."""
        key = str(key)
        used = self._execution_quote_budget_used(key)
        if used > 0:
            self._execution_quote_requests[key] = used - 1

    def _execution_primary_quote_busy(self) -> bool:
        """True while the primary entry/round-trip/exit quote path is active."""
        busy = getattr(self, "_primary_quote_busy", None)
        return bool(busy()) if callable(busy) else False

    async def _acquire_execution_quote_slot(
        self,
        key: str,
        phase: str,
        *,
        start_deadline_ts: int | None = None,
        start_earliest_ts: int | None = None,
    ) -> None:
        """Acquire observer concurrency/budget, yielding to primary quotes.

        Primary-quote priority and observer-queue waiting are two separate
        policies. ``execution_max_primary_defer_ms`` bounds how long the
        observer waits while a primary quote operation is active; the observer
        semaphore wait has its own queue timeout (``quote_timeout_s + 2`` by
        default) so a queued request is not cut off merely because the
        primary-defer interval elapsed.

        When ``start_deadline_ts`` is supplied (time-aligned sweep intervals),
        waiting past the alignment deadline raises
        :class:`ExecutionQuoteStartLate` without consuming quote budget or
        starting an HTTP request. When ``start_earliest_ts`` is supplied, the
        observer waits until that earliest permitted start instead of issuing
        an early request.

        Raises :class:`ExecutionQuoteDeferred` without consuming budget when
        the observer must yield or its request budget is exhausted.
        """
        if not self._execution_quote_budget_available(key):
            raise ExecutionQuoteDeferred(EXECUTION_QUOTE_BUDGET_EXHAUSTED)
        if (
            start_deadline_ts is not None
            and start_earliest_ts is not None
            and int(start_earliest_ts) > int(start_deadline_ts)
        ):
            raise ExecutionQuoteStartLate(int(start_deadline_ts))

        def _past_deadline() -> bool:
            return (
                start_deadline_ts is not None
                and int(time.time() * 1000) > int(start_deadline_ts)
            )

        def _before_earliest() -> bool:
            return (
                start_earliest_ts is not None
                and int(time.time() * 1000) < int(start_earliest_ts)
            )

        defer_s = max(
            0, int(self.config.execution_max_primary_defer_ms)
        ) / 1000.0
        queue_timeout_s = self._execution_observer_queue_timeout_s()
        semaphore = self._execution_quote_semaphore_for_loop()
        # The primary-defer timer measures only time spent yielding to an
        # active primary quote, never time spent waiting behind another
        # observer in the semaphore queue. It is (re)started each time an
        # active primary quote is actually detected, including after the
        # semaphore is acquired.
        primary_defer_started: float | None = None
        while True:
            if _past_deadline():
                raise ExecutionQuoteStartLate(int(start_deadline_ts))
            if _before_earliest():
                wait_s = max(
                    0.001,
                    (
                        int(start_earliest_ts)
                        - int(time.time() * 1000)
                    )
                    / 1000.0,
                )
                if start_deadline_ts is not None:
                    wait_s = min(
                        wait_s,
                        max(
                            0.0,
                            (
                                int(start_deadline_ts)
                                - int(time.time() * 1000)
                            )
                            / 1000.0,
                        ),
                    )
                await asyncio.sleep(wait_s)
                continue
            while self._execution_primary_quote_busy():
                if _past_deadline():
                    raise ExecutionQuoteStartLate(int(start_deadline_ts))
                if primary_defer_started is None:
                    primary_defer_started = time.monotonic()
                if time.monotonic() - primary_defer_started >= defer_s:
                    raise ExecutionQuoteDeferred(EXECUTION_QUOTE_DEFERRED)
                await asyncio.sleep(0.005)
            primary_defer_started = None
            if _past_deadline():
                raise ExecutionQuoteStartLate(int(start_deadline_ts))
            if _before_earliest():
                continue
            wait_timeout = queue_timeout_s
            if start_deadline_ts is not None:
                remaining_s = max(
                    0.0,
                    (int(start_deadline_ts) - int(time.time() * 1000))
                    / 1000.0,
                )
                if remaining_s <= 0:
                    raise ExecutionQuoteStartLate(int(start_deadline_ts))
                wait_timeout = min(queue_timeout_s, remaining_s)
            try:
                await asyncio.wait_for(
                    semaphore.acquire(), timeout=wait_timeout
                )
            except asyncio.TimeoutError as exc:
                if _past_deadline():
                    raise ExecutionQuoteStartLate(
                        int(start_deadline_ts)
                    ) from exc
                raise ExecutionQuoteDeferred(
                    EXECUTION_QUOTE_CONCURRENCY_TIMEOUT
                ) from exc
            if _past_deadline():
                semaphore.release()
                raise ExecutionQuoteStartLate(int(start_deadline_ts))
            if _before_earliest():
                semaphore.release()
                continue
            if self._execution_primary_quote_busy():
                semaphore.release()
                continue
            if not self._consume_execution_quote_budget(key):
                semaphore.release()
                raise ExecutionQuoteDeferred(
                    EXECUTION_QUOTE_BUDGET_EXHAUSTED
                )
            return

    def _release_execution_quote_slot(self) -> None:
        """Release one observer concurrency slot after a quote request."""
        semaphore = self._execution_quote_semaphore
        if semaphore is not None:
            semaphore.release()

    def _execution_observer_queue_timeout_s(self) -> float:
        """Observer-queue wait bound, separate from the primary-defer policy.

        The default derives from ``quote_timeout_s + 2`` because that is the
        longest a slot-holding observer request can run; an explicitly
        configured value overrides it.
        """
        configured = float(self.config.execution_observer_queue_timeout_s or 0.0)
        if configured > 0:
            return configured
        return max(1.0, float(self.config.quote_timeout_s or 0.0) + 2.0)

    def _execution_observer_slippage_bps(self) -> int:
        """Pin observer requests to one tolerance to avoid ladder fan-out."""
        override = int(self.config.execution_slippage_bps or 0)
        if override > 0:
            return max(0, min(10_000, override))
        return max(0, min(10_000, int(self.config.quote_slippage_bps or 0)))

    def _execution_observer_quote_kwargs(self) -> dict[str, Any]:
        """Provider controls making one observer attempt one HTTP request."""
        return {
            "single_slippage_bps": self._execution_observer_slippage_bps(),
            "max_attempts": 1,
        }

    async def _execution_quote_request(
        self,
        *,
        key: str,
        phase: str,
        factory: Any,
        timeout_s: float,
        start_deadline_ts: int | None = None,
        start_earliest_ts: int | None = None,
        on_request_start: Any | None = None,
    ) -> tuple[Any, float]:
        """Run one actual observer quote request inside the isolated budget.

        Returns ``(result, queue_wait_ms)`` so observer-queue waiting is
        measured separately from the Jupiter request latency. When
        ``start_deadline_ts``/``start_earliest_ts`` are given, the outbound
        request must begin inside that inclusive alignment window: an early
        wake waits until the earliest permitted time, while missing the
        deadline raises :class:`ExecutionQuoteStartLate` without sending the
        request, refunding its budget unit. ``on_request_start`` receives the
        epoch-ms wall timestamp immediately before the provider request is
        invoked.
        """
        started_wait = time.monotonic()
        await self._acquire_execution_quote_slot(
            key,
            phase,
            start_deadline_ts=start_deadline_ts,
            start_earliest_ts=start_earliest_ts,
        )
        queue_wait_ms = round((time.monotonic() - started_wait) * 1000, 1)
        while (
            start_earliest_ts is not None
            and int(time.time() * 1000) < int(start_earliest_ts)
        ):
            remaining_s = max(
                0.001,
                (int(start_earliest_ts) - int(time.time() * 1000))
                / 1000.0,
            )
            if (
                start_deadline_ts is not None
                and int(time.time() * 1000) > int(start_deadline_ts)
            ):
                break
            await asyncio.sleep(remaining_s)
        request_started_at_ms = int(time.time() * 1000)
        if (
            start_deadline_ts is not None
            and request_started_at_ms > int(start_deadline_ts)
        ) or (
            start_earliest_ts is not None
            and request_started_at_ms < int(start_earliest_ts)
        ):
            # The slot is held but no HTTP request is issued: refund the
            # budget unit so an out-of-window interval is non-contributing
            # and does not consume another interval's quote budget.
            self._refund_execution_quote_budget(key)
            self._release_execution_quote_slot()
            raise ExecutionQuoteStartLate(
                int(start_deadline_ts)
                if start_deadline_ts is not None
                else int(start_earliest_ts or 0)
            )
        if callable(on_request_start):
            on_request_start(request_started_at_ms)
        try:
            result = await asyncio.wait_for(factory(), timeout=timeout_s)
        finally:
            self._release_execution_quote_slot()
        return result, queue_wait_ms

    async def _execution_primary_quote_result(
        self, key: str
    ) -> tuple[dict[str, Any] | None, int | None, str | None]:
        """Await the registered primary exit quote task and return its row."""
        task = self._execution_primary_quote_tasks.get(str(key))
        if task is None:
            return None, None, "primary_exit_quote_missing"
        try:
            row = await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                return None, None, "primary_exit_quote_cancelled"
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as missing quote
            return None, None, f"primary_exit_quote_failed: {type(exc).__name__}"
        completed_at_ms = int(time.time() * 1000)
        if not isinstance(row, dict):
            return None, completed_at_ms, "primary_exit_quote_invalid"
        return row, completed_at_ms, None

    def _ensure_execution_exit_timing(self, job: dict[str, Any]) -> None:
        """Fill in the sampled exit delay and target time for one close job."""
        if job.get("exit_latency_ms") is None:
            job["exit_latency_ms"] = sample_exit_latency_ms(
                str(job["mint"]),
                int(job["entry_ts"]),
                seed=self.config.execution_latency_seed,
            )
        if job.get("exit_target_ts") is None:
            job["exit_target_ts"] = int(job["exit_ts"]) + int(
                job["exit_latency_ms"]
            )

    @staticmethod
    def _mark_execution_entry_unavailable_after_restart(
        record: dict[str, Any], now_ms: int
    ) -> None:
        """Mark a pending entry observation whose target passed while down."""
        target_ts = int(record.get("target_ts") or now_ms)
        record.update(
            {
                "status": ENTRY_OBSERVATION_UNAVAILABLE_AFTER_RESTART,
                "observed_at_ms": None,
                "unavailable_at_ms": int(now_ms),
                "observation_delay_ms": max(0, int(now_ms) - target_ts),
                "entry_quote": None,
                "entry_quote_out_amount": None,
                "exec_out_amount": None,
                "entry_fee_components": None,
                "entry_failed_fees_sol": 0.0,
                "entry_fee_sol": 0.0,
                "attempts": record.get("attempts") or [],
                "error": "target_ts_passed_before_restart",
                "updated_at": int(now_ms),
            }
        )

    def _execution_entry_delay_sweep_enabled(self) -> bool:
        """True only when the paper-only entry-delay sweep is enabled."""
        return bool(
            getattr(self.config, "execution_entry_delay_sweep", False)
            and self._execution_aware_enabled()
        )

    @staticmethod
    def _new_entry_delay_sweep_item(
        entry_ts: int, delay_ms: int
    ) -> dict[str, Any]:
        """Build one fresh pending interval row with alignment fields."""
        target_ts = int(entry_ts) + int(delay_ms)
        return {
            "delay_ms": int(delay_ms),
            "target_ts": target_ts,
            "request_earliest_ts": target_ts
            - ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
            "request_deadline_ts": target_ts
            + ENTRY_DELAY_SWEEP_MAX_START_LATE_MS,
            "status": "pending",
            "started_at_ms": None,
            "request_started_at_ms": None,
            "request_start_delay_ms": None,
            "request_alignment": None,
            "quote_completed_at_ms": None,
            "quote_provider_latency_ms": None,
            "observed_at_ms": None,
            "observation_delay_ms": None,
            "entry_quote": None,
            "entry_quote_out_amount": None,
            "exec_out_amount": None,
            "effective_slippage_bps": None,
            "entry_fee_components": None,
            "entry_fee_sol": 0.0,
            "attempts": [],
            "error": None,
            "updated_at": int(time.time() * 1000),
        }

    @classmethod
    def _entry_delay_sweep_records(
        cls, entry_ts: int
    ) -> list[dict[str, Any]]:
        """Build fresh pending per-interval records for one entry sweep."""
        return [
            cls._new_entry_delay_sweep_item(entry_ts, delay_ms)
            for delay_ms in ENTRY_DELAY_SWEEP_MS
        ]

    def _ensure_entry_delay_sweep(
        self, record: dict[str, Any], *, now_ms: int | None = None
    ) -> bool:
        """Initialize/complete the configured delay records on one entry."""
        if not self._execution_entry_delay_sweep_enabled():
            return False
        changed = False
        items = record.get("delay_sweep")
        if not isinstance(items, list):
            items = []
            record["delay_sweep"] = items
            changed = True
        existing: dict[int, dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                delay = int(item.get("delay_ms"))
            except (TypeError, ValueError, OverflowError):
                continue
            existing[delay] = item
        entry_ts = int(record.get("entry_ts") or 0)
        for delay_ms in ENTRY_DELAY_SWEEP_MS:
            if int(delay_ms) in existing:
                item = existing[int(delay_ms)]
            else:
                item = self._new_entry_delay_sweep_item(
                    entry_ts, delay_ms
                )
                items.append(item)
                changed = True
            if item.get("target_ts") is None:
                item["target_ts"] = entry_ts + int(delay_ms)
                changed = True
            target_ts = int(item.get("target_ts"))
            if item.get("request_earliest_ts") is None:
                item["request_earliest_ts"] = (
                    target_ts - ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                )
                changed = True
            if item.get("request_deadline_ts") is None:
                item["request_deadline_ts"] = (
                    target_ts + ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                )
                changed = True
        items.sort(key=lambda item: int(item.get("delay_ms") or 0))
        return changed

    @staticmethod
    def _entry_delay_sweep_has_pending(record: dict[str, Any] | None) -> bool:
        """True when an entry still has an uncaptured sweep interval."""
        if not isinstance(record, dict):
            return False
        items = record.get("delay_sweep")
        if not isinstance(items, list):
            return False
        return any(
            isinstance(item, dict) and item.get("status") == "pending"
            for item in items
        )

    def _mark_missed_entry_delay_sweep_after_restart(
        self, record: dict[str, Any], now_ms: int
    ) -> bool:
        """Mark sweep intervals whose target passed during downtime."""
        if not self._execution_entry_delay_sweep_enabled():
            return False
        changed = self._ensure_entry_delay_sweep(record)
        now_ms = int(now_ms)
        for item in record.get("delay_sweep") or []:
            if not isinstance(item, dict):
                continue
            if item.get("status") != "pending":
                continue
            target_ts = int(
                item.get("target_ts")
                or int(record.get("entry_ts") or 0)
                + int(item.get("delay_ms") or 0)
            )
            if now_ms >= target_ts:
                item.update(
                    {
                        "status": ENTRY_DELAY_SWEEP_UNAVAILABLE_AFTER_RESTART,
                        "request_alignment": (
                            ENTRY_DELAY_SWEEP_ALIGNMENT_MISSED_RESTART
                        ),
                        "request_started_at_ms": None,
                        "request_start_delay_ms": None,
                        "quote_completed_at_ms": None,
                        "quote_provider_latency_ms": None,
                        "observed_at_ms": None,
                        "observation_delay_ms": None,
                        "error": "target_ts_passed_before_restart",
                        "updated_at": now_ms,
                    }
                )
                changed = True
        return changed

    def _start_execution_entry_delay_sweep(
        self,
        pending: Any,
        entry_ts: int,
        entry_px: float,
    ) -> bool:
        """Start time-aligned sweep intervals at the original accepted print.

        Called from the primary entry acceptance hook before any primary quote
        or position open. Sweep rows remain staged in memory and are promoted
        into ``_execution_entries`` only if the primary entry actually opens.
        This keeps the sweep isolated from primary entries, skips, balance and
        state while removing the old post-open scheduling delay.
        """
        if not self._execution_entry_delay_sweep_enabled():
            return False
        key = self._execution_key(pending.mint, entry_ts)
        if key in self._execution_entries:
            return False
        existing_task = self._execution_delay_sweep_tasks.get(key)
        if existing_task is not None and not existing_task.done():
            return False
        if key in self._execution_delay_sweep_staging:
            return False
        now_ms = int(time.time() * 1000)
        latency_ms = sample_entry_latency_ms(
            pending.mint,
            int(entry_ts),
            seed=self.config.execution_latency_seed,
        )
        record = {
            "status": "pending",
            "key": key,
            "mint": pending.mint,
            "entry_ts": int(entry_ts),
            "trigger_ts": int(pending.trigger_ts),
            "notional_sol": float(self.config.notional_sol),
            "latency_ms": latency_ms,
            "target_ts": int(entry_ts) + latency_ms,
            "attempts": [],
            "entry_fee_sol": 0.0,
            "created_at": now_ms,
        }
        self._ensure_entry_delay_sweep(record, now_ms=now_ms)
        snapshot = {
            "mint": pending.mint,
            "entry_ts": int(entry_ts),
            "trigger_ts": int(pending.trigger_ts),
            "notional_sol": float(self.config.notional_sol),
            "entry_px": float(entry_px),
            "pool": pending.pool,
            "pool_id": pending.pool_id,
            "liquidity_sol": pending.liquidity_sol,
        }
        self._execution_delay_sweep_staging[key] = record
        self._spawn_execution_delay_sweep_observer(key, record, snapshot)
        return True

    def _abandon_execution_entry_delay_sweep(
        self, mint: str, entry_ts: int | None
    ) -> None:
        """Drop staged sweep work for an entry that never opened."""
        if entry_ts is None or not self._execution_entry_delay_sweep_enabled():
            return
        key = self._execution_key(str(mint), int(entry_ts))
        if key in self._execution_entries:
            return
        self._execution_delay_sweep_staging.pop(key, None)
        task = self._execution_delay_sweep_tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()
        self._execution_quote_requests.pop(key, None)

    def _spawn_execution_delay_sweep_observer(
        self, key: str, record: dict[str, Any], snapshot: dict[str, Any]
    ) -> None:
        """Start one tracked sweep observer task for a trade key."""
        if not self._execution_entry_delay_sweep_enabled():
            return
        existing = self._execution_delay_sweep_tasks.get(key)
        if existing is not None and not existing.done():
            return
        task = asyncio.create_task(
            self._execution_delay_sweep_observer(key, record, snapshot)
        )
        self._execution_delay_sweep_tasks[key] = task
        self.quote_tasks.add(task)

        def _done(_task: asyncio.Task[None]) -> None:
            """Release task tracking and log unexpected sweep failures."""
            self.quote_tasks.discard(_task)
            if self._execution_delay_sweep_tasks.get(key) is _task:
                self._execution_delay_sweep_tasks.pop(key, None)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "execution-aware entry delay sweep observer failed "
                    "for %s: %s: %s",
                    key,
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)

    async def _execution_delay_sweep_observer(
        self, key: str, record: dict[str, Any], snapshot: dict[str, Any]
    ) -> None:
        """Run the per-interval sweep observer and swallow failures."""
        try:
            await self._observe_entry_delay_sweep(key, record, snapshot)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - observer never kills lane
            LOGGER.error(
                "execution-aware entry delay sweep failed for %s: %s: %s",
                key,
                type(exc).__name__,
                exc,
            )

    def _prepare_execution_entry(self, position: Any) -> bool:
        """Register the planned entry-latency observation before persistence."""
        if not self._execution_aware_enabled():
            return False
        key = self._execution_key(position.mint, position.entry_ts)
        if key in self._execution_entries:
            return False
        staged = self._execution_delay_sweep_staging.pop(key, None)
        if staged is not None:
            latency_ms = int(
                staged.get("latency_ms")
                if staged.get("latency_ms") is not None
                else sample_entry_latency_ms(
                    position.mint,
                    int(position.entry_ts),
                    seed=self.config.execution_latency_seed,
                )
            )
            staged.update(
                {
                    "status": "pending",
                    "key": key,
                    "mint": position.mint,
                    "entry_ts": int(position.entry_ts),
                    "trigger_ts": int(position.trigger_ts),
                    "notional_sol": float(position.notional_sol),
                    "latency_ms": latency_ms,
                    "target_ts": int(position.entry_ts) + latency_ms,
                }
            )
            self._ensure_entry_delay_sweep(staged)
            self._execution_entries[key] = staged
            return True
        latency_ms = sample_entry_latency_ms(
            position.mint,
            int(position.entry_ts),
            seed=self.config.execution_latency_seed,
        )
        record = {
            "status": "pending",
            "key": key,
            "mint": position.mint,
            "entry_ts": int(position.entry_ts),
            "trigger_ts": int(position.trigger_ts),
            "notional_sol": float(position.notional_sol),
            "latency_ms": latency_ms,
            "target_ts": int(position.entry_ts) + latency_ms,
            "attempts": [],
            "entry_fee_sol": 0.0,
            "created_at": int(time.time() * 1000),
        }
        self._ensure_entry_delay_sweep(record)
        self._execution_entries[key] = record
        return True

    def _spawn_execution_entry(
        self, key: str, snapshot: dict[str, Any]
    ) -> None:
        """Start one background entry observation task if not already running."""
        if not self._execution_aware_enabled():
            return
        if key in self._execution_entry_tasks:
            return
        task = asyncio.create_task(self._execution_entry_observer(snapshot))
        self._execution_entry_tasks[key] = task
        self.quote_tasks.add(task)

        def _done(_task: asyncio.Task[None]) -> None:
            """Release task tracking and log unexpected observer failures."""
            self.quote_tasks.discard(_task)
            if self._execution_entry_tasks.get(key) is _task:
                self._execution_entry_tasks.pop(key, None)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "execution-aware entry observer failed for %s: %s: %s",
                    key,
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)

    def _schedule_execution_entry(self, position: Any) -> None:
        """Spawn the background entry observation task if still pending."""
        if not self._execution_aware_enabled():
            return
        key = self._execution_key(position.mint, position.entry_ts)
        record = self._execution_entries.get(key)
        if not record or (
            record.get("status") != "pending"
            and not self._entry_delay_sweep_has_pending(record)
        ):
            return
        snapshot = {
            "mint": position.mint,
            "entry_ts": int(position.entry_ts),
            "trigger_ts": int(position.trigger_ts),
            "notional_sol": float(position.notional_sol),
            "entry_px": float(position.entry_px),
            "pool": position.pool,
            "pool_id": position.pool_id,
            "liquidity_sol": position.liquidity_sol,
        }
        self._spawn_execution_entry(key, snapshot)

    def _ensure_execution_entry_for_job(self, job: dict[str, Any]) -> None:
        """Schedule an entry observation from a pending close job if missing."""
        key = str(job["key"])
        record = self._execution_entries.get(key)
        if (
            record is not None
            and record.get("status") != "pending"
            and not self._entry_delay_sweep_has_pending(record)
        ):
            return
        if record is None:
            latency_ms = sample_entry_latency_ms(
                str(job["mint"]),
                int(job["entry_ts"]),
                seed=self.config.execution_latency_seed,
            )
            now_ms = int(time.time() * 1000)
            record = {
                "status": "pending",
                "key": key,
                "mint": str(job["mint"]),
                "entry_ts": int(job["entry_ts"]),
                "trigger_ts": int(job.get("trigger_ts", job["entry_ts"])),
                "notional_sol": float(job["notional_sol"]),
                "latency_ms": latency_ms,
                "target_ts": int(job["entry_ts"]) + latency_ms,
                "attempts": [],
                "entry_fee_sol": 0.0,
                "created_at": now_ms,
            }
            self._ensure_entry_delay_sweep(record)
            self._mark_missed_entry_delay_sweep_after_restart(record, now_ms)
            if now_ms >= int(record["target_ts"]):
                # The historical entry window passed before any observation
                # was captured. Never substitute a current quote for it.
                self._mark_execution_entry_unavailable_after_restart(
                    record, now_ms
                )
            self._execution_entries[key] = record
        if (
            (
                record.get("status") != "pending"
                and not self._entry_delay_sweep_has_pending(record)
            )
            or key in self._execution_entry_tasks
        ):
            return
        snapshot = {
            "mint": str(job["mint"]),
            "entry_ts": int(job["entry_ts"]),
            "trigger_ts": int(job.get("trigger_ts", job["entry_ts"])),
            "notional_sol": float(job["notional_sol"]),
            "entry_px": float(job.get("entry_px") or 0.0),
            "pool": job.get("pool") or "",
            "pool_id": job.get("pool_id") or "",
            "liquidity_sol": float(job.get("liquidity_sol") or 0.0),
        }
        self._spawn_execution_entry(key, snapshot)

    @staticmethod
    def _quote_error_text(exc: BaseException) -> str:
        """Format a quote failure with its stable reason."""
        reason = getattr(exc, "reason", type(exc).__name__)
        return f"{reason}: {exc}" if str(exc) else str(reason)

    async def _execution_entry_observer(self, snapshot: dict[str, Any]) -> None:
        """Run the main sampled entry observation and optional delay sweep."""
        key = self._execution_key(snapshot["mint"], snapshot["entry_ts"])
        record = self._execution_entries.get(key)
        if record is None:
            record = {
                "status": "pending",
                "key": key,
                "mint": snapshot["mint"],
                "entry_ts": int(snapshot["entry_ts"]),
                "trigger_ts": int(snapshot.get("trigger_ts", snapshot["entry_ts"])),
                "notional_sol": float(snapshot["notional_sol"]),
                "latency_ms": sample_entry_latency_ms(
                    snapshot["mint"],
                    int(snapshot["entry_ts"]),
                    seed=self.config.execution_latency_seed,
                ),
                "attempts": [],
                "entry_fee_sol": 0.0,
            }
            record["target_ts"] = int(record["entry_ts"]) + int(
                record["latency_ms"]
            )
            self._ensure_entry_delay_sweep(record)
            self._execution_entries[key] = record
        elif self._ensure_entry_delay_sweep(record):
            self.persist_state()
        try:
            tasks: list[asyncio.Task[None]] = []
            if record.get("status") == "pending":
                tasks.append(
                    asyncio.create_task(
                        self._observe_entry_main(key, record, snapshot)
                    )
                )
            if (
                self._execution_entry_delay_sweep_enabled()
                and self._entry_delay_sweep_has_pending(record)
            ):
                # A sweep task normally starts at the original accepted print;
                # only start one here if no live sweep task exists (for
                # example a restored pending record or a direct observer).
                self._spawn_execution_delay_sweep_observer(
                    key, record, snapshot
                )
            if tasks:
                await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - observer must never kill lane
            LOGGER.error(
                "execution-aware entry observer failed for %s: %s: %s",
                key,
                type(exc).__name__,
                exc,
            )

    async def _observe_entry_delay_sweep(
        self, key: str, record: dict[str, Any], snapshot: dict[str, Any]
    ) -> None:
        """Capture one distinct actual Jupiter buy quote at each sweep delay.

        Each interval is scheduled from the paper entry timestamp using its
        own observer quote request, so a quote captured for one interval is
        never reused for another. Each pending interval waits for its own
        target time concurrently and competes for the observer quote
        semaphore/budget independently, so higher observer concurrency can
        capture overlapping intervals without serializing one behind another.
        A missed interval after a restart is marked unavailable by
        ``_resume_execution_paper`` instead of being fetched later with a
        current quote.
        """
        if not self._execution_entry_delay_sweep_enabled():
            return
        try:
            self._ensure_entry_delay_sweep(record)
            pending_items = [
                item
                for item in (record.get("delay_sweep") or [])
                if isinstance(item, dict) and item.get("status") == "pending"
            ]
            if not pending_items:
                return
            tasks = [
                asyncio.create_task(
                    self._observe_entry_delay_interval(
                        key, record, snapshot, item
                    )
                )
                for item in pending_items
            ]
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - observer must never kill lane
            LOGGER.error(
                "execution-aware entry delay sweep failed for %s: %s: %s",
                key,
                type(exc).__name__,
                exc,
            )

    async def _observe_entry_delay_interval(
        self,
        key: str,
        record: dict[str, Any],
        snapshot: dict[str, Any],
        item: dict[str, Any],
    ) -> None:
        """Wait until one interval target and capture one actual buy quote."""
        try:
            mint = str(record.get("mint") or snapshot["mint"])
            notional = float(
                record.get("notional_sol") or snapshot["notional_sol"]
            )
            entry_ts = int(record.get("entry_ts") or snapshot["entry_ts"])
            delay_ms = int(item.get("delay_ms") or 0)
            target_ts = int(item.get("target_ts") or entry_ts + delay_ms)
            request_earliest_ts = int(
                item.get("request_earliest_ts")
                or target_ts - ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
            )
            request_deadline_ts = int(
                item.get("request_deadline_ts")
                or target_ts + ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
            )
            quote_kwargs = self._execution_observer_quote_kwargs()
            priority = int(self.config.execution_priority_fee_lamports)
            tip = int(self.config.execution_jito_tip_lamports)
            remaining_ms = target_ts - int(time.time() * 1000)
            # Preserve target-time alignment for modest clock skew in event
            # timestamps, while bounding a pathological future timestamp so a
            # sweep task can never hold an entry observer open indefinitely.
            remaining_ms = min(remaining_ms, max(0, delay_ms) + 1_000)
            if remaining_ms > 0:
                await asyncio.sleep(remaining_ms / 1000.0)
            started_at_ms = int(time.time() * 1000)
            started = time.monotonic()
            queue_wait_ms: float | None = None
            attempts: list[dict[str, Any]] = []
            status = "quote_error"
            error: str | None = None
            quote: Any | None = None
            out_amount: int | None = None
            threshold: int | None = None
            effective_bps: float | None = None
            fee: dict[str, Any] | None = None
            request_started_at_ms: int | None = None
            quote_completed_at_ms: int | None = None
            quote_provider_latency_ms: float | None = None
            request_start_delay_ms: int | None = None
            request_alignment = ENTRY_DELAY_SWEEP_ALIGNMENT_NOT_STARTED

            def _on_request_start(stamp: int) -> None:
                """Capture the actual outbound request start wall time."""
                nonlocal request_started_at_ms
                request_started_at_ms = int(stamp)

            try:
                quote, queue_wait_ms = await self._execution_quote_request(
                    key=key,
                    phase=f"entry_delay_{delay_ms}",
                    factory=lambda: self.quotes.entry_quote(
                        mint, notional, None, **quote_kwargs
                    ),
                    timeout_s=self.config.quote_timeout_s + 2.0,
                    start_deadline_ts=request_deadline_ts,
                    start_earliest_ts=request_earliest_ts,
                    on_request_start=_on_request_start,
                )
                quote_completed_at_ms = int(time.time() * 1000)
            except ExecutionQuoteStartLate as exc:
                # The interval missed its alignment window. It never sent an
                # HTTP request, contributes no quote/ratio/PnL and is marked
                # explicitly unavailable rather than as a late "ok" sample.
                status = ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE
                error = str(exc)
                request_alignment = ENTRY_DELAY_SWEEP_ALIGNMENT_LATE
                attempts.append(
                    {
                        "attempt": 1,
                        "status": status,
                        "error": error,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                        "queue_wait_ms": queue_wait_ms,
                        "request_alignment": request_alignment,
                        "request_earliest_ts": request_earliest_ts,
                        "request_deadline_ts": request_deadline_ts,
                    }
                )
            except ExecutionQuoteDeferred as exc:
                status = exc.reason
                error = exc.reason
                request_alignment = (
                    ENTRY_DELAY_SWEEP_ALIGNMENT_NOT_STARTED
                )
                attempts.append(
                    {
                        "attempt": 1,
                        "status": status,
                        "error": error,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                        "queue_wait_ms": queue_wait_ms,
                        "request_alignment": request_alignment,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - recorded failure
                status = "quote_error"
                error = self._quote_error_text(exc)
                if request_started_at_ms is not None:
                    quote_completed_at_ms = int(time.time() * 1000)
                attempts.append(
                    {
                        "attempt": 1,
                        "status": status,
                        "error": error,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                        "queue_wait_ms": queue_wait_ms,
                        "request_alignment": request_alignment,
                    }
                )
            else:
                ms = round((time.monotonic() - started) * 1000, 1)
                if request_started_at_ms is not None:
                    request_start_delay_ms = int(
                        request_started_at_ms - target_ts
                    )
                    if (
                        request_start_delay_ms
                        > ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                    ):
                        request_alignment = (
                            ENTRY_DELAY_SWEEP_ALIGNMENT_LATE
                        )
                    elif (
                        request_start_delay_ms
                        < -ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                    ):
                        request_alignment = (
                            ENTRY_DELAY_SWEEP_ALIGNMENT_EARLY
                        )
                    else:
                        request_alignment = (
                            ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME
                        )
                raw_provider_latency = getattr(quote, "latency_ms", None)
                try:
                    if raw_provider_latency is not None and not isinstance(
                        raw_provider_latency, bool
                    ):
                        quote_provider_latency_ms = float(raw_provider_latency)
                except (TypeError, ValueError, OverflowError):
                    quote_provider_latency_ms = None
                if not is_actual_jupiter_quote(quote):
                    status = "quote_error"
                    error = "quote_not_jupiter"
                elif request_started_at_ms is None:
                    status = ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE
                    error = "entry_delay_request_not_started"
                    request_alignment = (
                        ENTRY_DELAY_SWEEP_ALIGNMENT_NOT_STARTED
                    )
                elif request_alignment != (
                    ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME
                ):
                    status = ENTRY_DELAY_SWEEP_UNAVAILABLE_START_LATE
                    error = "entry_delay_request_start_misaligned"
                else:
                    out_amount = quote_out_amount(quote)
                    if out_amount is None:
                        status = "quote_error"
                        error = "quote_missing_out_amount"
                    else:
                        threshold, effective_bps = quote_threshold_out_amount(
                            quote,
                            override_slippage_bps=(
                                self.config.execution_slippage_bps or None
                            ),
                        )
                        if threshold is None or threshold <= 0:
                            status = "quote_error"
                            error = "quote_threshold_zero"
                        else:
                            status = "ok"
                            fee = tx_fee_components(
                                priority, tip, landed=True
                            )
                attempts.append(
                    {
                        "attempt": 1,
                        "status": "ok" if status == "ok" else status,
                        "error": error,
                        "ms": ms,
                        "queue_wait_ms": queue_wait_ms,
                        "request_started_at_ms": request_started_at_ms,
                        "request_start_delay_ms": request_start_delay_ms,
                        "request_alignment": request_alignment,
                        "quote_completed_at_ms": quote_completed_at_ms,
                        "quote_provider_latency_ms": (
                            quote_provider_latency_ms
                        ),
                    }
                )
            if (
                request_started_at_ms is not None
                and request_start_delay_ms is None
            ):
                request_start_delay_ms = int(
                    request_started_at_ms - target_ts
                )
            if request_started_at_ms is not None and request_alignment in {
                ENTRY_DELAY_SWEEP_ALIGNMENT_NOT_STARTED,
                ENTRY_DELAY_SWEEP_ALIGNMENT_LATE,
            }:
                # Failure after the request did start: classify actual start
                # alignment from the recorded outbound request timestamp.
                if request_start_delay_ms > ENTRY_DELAY_SWEEP_MAX_START_LATE_MS:
                    request_alignment = ENTRY_DELAY_SWEEP_ALIGNMENT_LATE
                elif (
                    request_start_delay_ms
                    < -ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                ):
                    request_alignment = ENTRY_DELAY_SWEEP_ALIGNMENT_EARLY
                else:
                    request_alignment = ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME
            if attempts and isinstance(attempts[0], dict):
                attempts[0].update(
                    {
                        "request_started_at_ms": request_started_at_ms,
                        "request_start_delay_ms": request_start_delay_ms,
                        "request_alignment": request_alignment,
                        "quote_completed_at_ms": quote_completed_at_ms,
                        "quote_provider_latency_ms": (
                            quote_provider_latency_ms
                        ),
                    }
                )
            observed_at_ms = int(time.time() * 1000)
            item.update(
                {
                    "status": status,
                    "started_at_ms": started_at_ms,
                    "request_started_at_ms": request_started_at_ms,
                    "request_start_delay_ms": request_start_delay_ms,
                    "request_alignment": request_alignment,
                    "request_earliest_ts": request_earliest_ts,
                    "request_deadline_ts": request_deadline_ts,
                    "quote_completed_at_ms": quote_completed_at_ms,
                    "quote_provider_latency_ms": (
                        quote_provider_latency_ms
                    ),
                    "observed_at_ms": (
                        observed_at_ms
                        if request_started_at_ms is not None
                        else None
                    ),
                    "observation_delay_ms": (
                        max(0, observed_at_ms - target_ts)
                        if request_started_at_ms is not None
                        else None
                    ),
                    "entry_quote": (
                        quote_audit(quote)
                        if quote is not None and is_actual_jupiter_quote(quote)
                        else None
                    ),
                    "entry_quote_out_amount": (
                        int(out_amount) if out_amount is not None else None
                    ),
                    "exec_out_amount": (
                        int(threshold) if threshold is not None else None
                    ),
                    "effective_slippage_bps": effective_bps,
                    "entry_fee_components": fee,
                    "entry_fee_sol": (
                        float(fee["total_fee_sol"]) if fee is not None else 0.0
                    ),
                    "attempts": attempts,
                    "error": error,
                    "updated_at": observed_at_ms,
                }
            )
            if self._execution_entries.get(key) is record:
                self.persist_state()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - one interval must not kill lane
            LOGGER.error(
                "execution-aware entry delay interval %s failed for %s: %s: %s",
                item.get("delay_ms"),
                key,
                type(exc).__name__,
                exc,
            )

    async def _observe_entry_main(
        self, key: str, record: dict[str, Any], snapshot: dict[str, Any]
    ) -> None:
        """Wait the sampled live delay then fetch an actual Jupiter entry quote."""
        try:
            latency_ms = int(record.get("latency_ms") or 0)
            target_ts = int(
                record.get("target_ts")
                or int(snapshot["entry_ts"]) + latency_ms
            )
            remaining_ms = target_ts - int(time.time() * 1000)
            remaining_ms = min(remaining_ms, max(0, latency_ms))
            if remaining_ms > 0:
                await asyncio.sleep(remaining_ms / 1000.0)
            observed_at_ms = int(time.time() * 1000)
            observation_delay_ms = max(0, observed_at_ms - target_ts)

            max_attempts = max(1, int(self.config.execution_max_attempts))
            retry_s = max(0.0, self.config.execution_retry_delay_ms / 1000.0)
            failure_probability = float(
                self.config.execution_failure_probability
            )
            priority = int(self.config.execution_priority_fee_lamports)
            tip = int(self.config.execution_jito_tip_lamports)
            attempts: list[dict[str, Any]] = []
            failed_fees_sol = 0.0
            last_quote: Any | None = None
            success_quote: Any | None = None
            success_fee = None
            any_quote = False
            last_error: str | None = None
            quote_kwargs = self._execution_observer_quote_kwargs()

            for attempt in range(1, max_attempts + 1):
                started = time.monotonic()
                queue_wait_ms: float | None = None
                try:
                    quote, queue_wait_ms = await self._execution_quote_request(
                        key=key,
                        phase="entry",
                        factory=lambda: self.quotes.entry_quote(
                            snapshot["mint"],
                            float(snapshot["notional_sol"]),
                            None,
                            **quote_kwargs,
                        ),
                        timeout_s=self.config.quote_timeout_s + 2.0,
                    )
                except ExecutionQuoteDeferred as exc:
                    last_error = exc.reason
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": exc.reason,
                            "error": exc.reason,
                            "ms": round((time.monotonic() - started) * 1000, 1),
                            "queue_wait_ms": queue_wait_ms,
                        }
                    )
                    break
                except Exception as exc:  # noqa: BLE001 - recorded failure
                    last_error = self._quote_error_text(exc)
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": "quote_error",
                            "error": last_error,
                            "ms": round((time.monotonic() - started) * 1000, 1),
                            "queue_wait_ms": queue_wait_ms,
                        }
                    )
                    if attempt < max_attempts and retry_s > 0:
                        await asyncio.sleep(retry_s)
                    continue
                if not is_actual_jupiter_quote(quote):
                    last_error = "quote_not_jupiter"
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": "quote_error",
                            "error": last_error,
                            "ms": round((time.monotonic() - started) * 1000, 1),
                        }
                    )
                    if attempt < max_attempts and retry_s > 0:
                        await asyncio.sleep(retry_s)
                    continue
                any_quote = True
                last_quote = quote
                out_amount = quote_out_amount(quote)
                if out_amount is None:
                    last_error = "quote_missing_out_amount"
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": "quote_error",
                            "error": last_error,
                            "ms": round((time.monotonic() - started) * 1000, 1),
                        }
                    )
                    if attempt < max_attempts and retry_s > 0:
                        await asyncio.sleep(retry_s)
                    continue

                modeled_failure = (
                    failure_probability > 0
                    and deterministic_fraction(
                        snapshot["mint"],
                        int(snapshot["entry_ts"]),
                        "entry",
                        attempt,
                        seed=self.config.execution_latency_seed,
                    )
                    < failure_probability
                )
                summary = quote_audit(quote)
                summary["attempt"] = attempt
                summary["ms"] = round((time.monotonic() - started) * 1000, 1)
                summary["queue_wait_ms"] = queue_wait_ms
                if modeled_failure:
                    fee = tx_fee_components(priority, tip, landed=False)
                    failed_fees_sol += float(fee["total_fee_sol"])
                    summary.update(
                        {
                            "status": "modeled_execution_failure",
                            "fee": fee,
                        }
                    )
                    attempts.append(summary)
                    last_error = "modeled_execution_failure"
                    if attempt < max_attempts and retry_s > 0:
                        await asyncio.sleep(retry_s)
                    continue

                fee = tx_fee_components(priority, tip, landed=True)
                threshold, effective_bps = quote_threshold_out_amount(
                    quote,
                    override_slippage_bps=(
                        self.config.execution_slippage_bps or None
                    ),
                )
                if threshold is None or threshold <= 0:
                    last_error = "quote_threshold_zero"
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": "quote_error",
                            "error": last_error,
                            "quote": summary,
                            "queue_wait_ms": queue_wait_ms,
                        }
                    )
                    if attempt < max_attempts and retry_s > 0:
                        await asyncio.sleep(retry_s)
                    continue
                summary.update(
                    {
                        "status": "ok",
                        "fee": fee,
                        "exec_out_amount": threshold,
                        "effective_slippage_bps": effective_bps,
                    }
                )
                attempts.append(summary)
                success_quote = quote
                success_fee = fee
                break

            if success_quote is not None and success_fee is not None:
                threshold, effective_bps = quote_threshold_out_amount(
                    success_quote,
                    override_slippage_bps=(
                        self.config.execution_slippage_bps or None
                    ),
                )
                record.update(
                    {
                        "status": "ok",
                        "latency_ms": latency_ms,
                        "target_ts": target_ts,
                        "observed_at_ms": observed_at_ms,
                        "observation_delay_ms": observation_delay_ms,
                        "entry_quote": quote_audit(success_quote),
                        "entry_quote_out_amount": quote_out_amount(
                            success_quote
                        ),
                        "exec_out_amount": threshold,
                        "effective_slippage_bps": effective_bps,
                        "entry_fee_components": success_fee,
                        "entry_failed_fees_sol": failed_fees_sol,
                        "entry_fee_sol": failed_fees_sol
                        + float(success_fee["total_fee_sol"]),
                        "attempts": attempts,
                        "error": None,
                        "updated_at": int(time.time() * 1000),
                    }
                )
            elif any_quote:
                record.update(
                    {
                        "status": "execution_failure_exhausted",
                        "latency_ms": latency_ms,
                        "target_ts": target_ts,
                        "observed_at_ms": observed_at_ms,
                        "observation_delay_ms": observation_delay_ms,
                        "entry_quote": (
                            quote_audit(last_quote)
                            if last_quote is not None
                            else None
                        ),
                        "entry_quote_out_amount": (
                            quote_out_amount(last_quote)
                            if last_quote is not None
                            else None
                        ),
                        "exec_out_amount": None,
                        "entry_fee_components": None,
                        "entry_failed_fees_sol": failed_fees_sol,
                        "entry_fee_sol": failed_fees_sol,
                        "attempts": attempts,
                        "error": last_error,
                        "updated_at": int(time.time() * 1000),
                    }
                )
            else:
                record.update(
                    {
                        "status": (
                            last_error
                            if last_error in EXECUTION_QUOTE_DEFERRED_REASONS
                            else "entry_quote_unavailable"
                        ),
                        "latency_ms": latency_ms,
                        "target_ts": target_ts,
                        "observed_at_ms": observed_at_ms,
                        "observation_delay_ms": observation_delay_ms,
                        "entry_quote": None,
                        "entry_quote_out_amount": None,
                        "exec_out_amount": None,
                        "entry_fee_components": None,
                        "entry_failed_fees_sol": 0.0,
                        "entry_fee_sol": 0.0,
                        "attempts": attempts,
                        "error": last_error,
                        "updated_at": int(time.time() * 1000),
                    }
                )
            self._execution_entries[key] = record
            self.persist_state()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - observer must never kill lane
            LOGGER.error(
                "execution-aware entry observer failed for %s: %s: %s",
                key,
                type(exc).__name__,
                exc,
            )


    def _register_execution_close(
        self, position: Any, trade: dict[str, Any]
    ) -> str | None:
        """Persist a pending close observation before the state snapshot."""
        if not self._execution_aware_enabled():
            return None
        key = self._execution_key(position.mint, int(trade["entry_ts"]))
        exit_latency_ms = sample_exit_latency_ms(
            position.mint,
            int(trade["entry_ts"]),
            seed=self.config.execution_latency_seed,
        )
        self._execution_pending[key] = {
            "key": key,
            "mint": position.mint,
            "entry_ts": int(trade["entry_ts"]),
            "exit_ts": int(trade["exit_ts"]),
            "exit_latency_ms": exit_latency_ms,
            "exit_target_ts": int(trade["exit_ts"]) + exit_latency_ms,
            "exit_reason": trade.get("exit_reason"),
            "trigger_ts": int(position.trigger_ts),
            "notional_sol": float(position.notional_sol),
            "entry_px": float(position.entry_px),
            "entry_out_amount": (
                int(position.entry_out_amount)
                if position.entry_out_amount
                else None
            ),
            "entry_quote_attempts": int(
                getattr(position, "entry_quote_attempts", 1) or 1
            ),
            "liquidity_sol": float(getattr(position, "liquidity_sol", 0.0)),
            "pool": getattr(position, "pool", ""),
            "quote_mint": getattr(position, "quote_mint", ""),
            "mcap_sol": getattr(position, "mcap_sol", None),
            "pool_id": getattr(position, "pool_id", ""),
            "pool_fee_rate": getattr(position, "pool_fee_rate", None),
            "entry_pool_id": getattr(position, "entry_pool_id", ""),
            "entry_pool_locked": getattr(position, "entry_pool_locked", None),
            "mark_pnl_sol": float(trade.get("pnl_sol") or 0.0),
            "mark_return": trade.get("return_pct"),
            "created_at": int(time.time() * 1000),
        }
        return key

    def _schedule_execution_close(self, key: str | None) -> None:
        """Spawn the background close observation task once per pending key."""
        if not key or not self._execution_aware_enabled():
            return
        if key not in self._execution_pending:
            return
        if key in self._execution_close_tasks:
            return
        task = asyncio.create_task(self._execution_close_observer(key))
        self._execution_close_tasks[key] = task
        self.quote_tasks.add(task)

        def _done(_task: asyncio.Task[None]) -> None:
            """Release close task tracking and log unexpected failures."""
            self.quote_tasks.discard(_task)
            if self._execution_close_tasks.get(key) is _task:
                self._execution_close_tasks.pop(key, None)
            if _task.cancelled():
                return
            exc = _task.exception()
            if exc is not None:
                LOGGER.error(
                    "execution-aware close observer failed for %s: %s: %s",
                    key,
                    type(exc).__name__,
                    exc,
                )

        task.add_done_callback(_done)

    async def _execution_sell_quote(
        self,
        *,
        mint: str,
        amount_raw: int,
        key: str,
        entry_ts: int,
        phase: str,
        model_failures: bool,
    ) -> dict[str, Any]:
        """Fetch an actual sell quote with retries and optional modeled failures."""
        started_at_ms = int(time.time() * 1000)
        max_attempts = max(1, int(self.config.execution_max_attempts))
        retry_s = max(0.0, self.config.execution_retry_delay_ms / 1000.0)
        failure_probability = float(self.config.execution_failure_probability)
        priority = int(self.config.execution_priority_fee_lamports)
        tip = int(self.config.execution_jito_tip_lamports)
        attempts: list[dict[str, Any]] = []
        total_fee_sol = 0.0
        any_quote = False
        last_error: str | None = None
        last_quote: Any | None = None
        quote_kwargs = self._execution_observer_quote_kwargs()

        for attempt in range(1, max_attempts + 1):
            started = time.monotonic()
            queue_wait_ms: float | None = None
            try:
                quote, queue_wait_ms = await self._execution_quote_request(
                    key=key,
                    phase=phase,
                    factory=lambda: self.quotes.sell_quote_raw(
                        mint,
                        int(amount_raw),
                        action="exit",
                        **quote_kwargs,
                    ),
                    timeout_s=self.config.quote_timeout_s + 2.0,
                )
            except ExecutionQuoteDeferred as exc:
                last_error = exc.reason
                attempts.append(
                    {
                        "attempt": attempt,
                        "status": exc.reason,
                        "error": exc.reason,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                        "queue_wait_ms": queue_wait_ms,
                    }
                )
                break
            except Exception as exc:  # noqa: BLE001 - recorded failure
                last_error = self._quote_error_text(exc)
                attempts.append(
                    {
                        "attempt": attempt,
                        "status": "quote_error",
                        "error": last_error,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                        "queue_wait_ms": queue_wait_ms,
                    }
                )
                if attempt < max_attempts and retry_s > 0:
                    await asyncio.sleep(retry_s)
                continue
            if not is_actual_jupiter_quote(quote):
                last_error = "quote_not_jupiter"
                attempts.append(
                    {
                        "attempt": attempt,
                        "status": "quote_error",
                        "error": last_error,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                    }
                )
                if attempt < max_attempts and retry_s > 0:
                    await asyncio.sleep(retry_s)
                continue
            out_amount = quote_out_amount(quote)
            if out_amount is None:
                last_error = "quote_missing_out_amount"
                attempts.append(
                    {
                        "attempt": attempt,
                        "status": "quote_error",
                        "error": last_error,
                        "ms": round((time.monotonic() - started) * 1000, 1),
                    }
                )
                if attempt < max_attempts and retry_s > 0:
                    await asyncio.sleep(retry_s)
                continue
            any_quote = True
            last_quote = quote
            summary = quote_audit(quote)
            summary["attempt"] = attempt
            summary["ms"] = round((time.monotonic() - started) * 1000, 1)
            summary["queue_wait_ms"] = queue_wait_ms

            modeled_failure = (
                model_failures
                and failure_probability > 0
                and deterministic_fraction(
                    mint,
                    int(entry_ts),
                    phase,
                    attempt,
                    seed=self.config.execution_latency_seed,
                )
                < failure_probability
            )
            if modeled_failure:
                fee = tx_fee_components(priority, tip, landed=False)
                total_fee_sol += float(fee["total_fee_sol"])
                summary.update(
                    {
                        "status": "modeled_execution_failure",
                        "fee": fee,
                    }
                )
                attempts.append(summary)
                last_error = "modeled_execution_failure"
                if attempt < max_attempts and retry_s > 0:
                    await asyncio.sleep(retry_s)
                continue

            fee = tx_fee_components(priority, tip, landed=True)
            total_fee_sol += float(fee["total_fee_sol"])
            threshold, effective_bps = quote_threshold_out_amount(
                quote,
                override_slippage_bps=(
                    self.config.execution_slippage_bps or None
                ),
            )
            summary.update(
                {
                    "status": "ok",
                    "fee": fee,
                    "exec_out_amount": threshold,
                    "effective_slippage_bps": effective_bps,
                }
            )
            attempts.append(summary)
            return {
                "ok": True,
                "status": "ok",
                "mint": mint,
                "amount_raw": int(amount_raw),
                "quote": quote_audit(quote),
                "out_amount": out_amount,
                "threshold_out_amount": threshold,
                "effective_slippage_bps": effective_bps,
                "total_fee_sol": total_fee_sol,
                "attempts": attempts,
                "started_at_ms": started_at_ms,
                "observed_at_ms": int(time.time() * 1000),
                "error": None,
            }

        if any_quote:
            status = "execution_failure_exhausted"
        elif last_error in EXECUTION_QUOTE_DEFERRED_REASONS:
            status = str(last_error)
        else:
            status = "quote_unavailable"
        return {
            "ok": False,
            "status": status,
            "mint": mint,
            "amount_raw": int(amount_raw),
            "quote": (
                quote_audit(last_quote) if last_quote is not None else None
            ),
            "out_amount": None,
            "threshold_out_amount": None,
            "effective_slippage_bps": None,
            "total_fee_sol": total_fee_sol,
            "attempts": attempts,
            "started_at_ms": started_at_ms,
            "observed_at_ms": int(time.time() * 1000),
            "error": last_error,
        }

    async def _execution_delayed_sell_quote(
        self,
        *,
        mint: str,
        amount_raw: int,
        key: str,
        entry_ts: int,
        phase: str,
        model_failures: bool,
        target_ts: int,
        exit_latency_ms: int,
    ) -> dict[str, Any]:
        """Wait the sampled live exit delay, then fetch an actual sell quote."""
        remaining_ms = int(target_ts) - int(time.time() * 1000)
        # As with the entry wait, never sleep beyond the sampled delay even if
        # an event timestamp is ahead of wall-clock time.
        remaining_ms = min(remaining_ms, max(0, int(exit_latency_ms)))
        if remaining_ms > 0:
            await asyncio.sleep(remaining_ms / 1000.0)
        result = await self._execution_sell_quote(
            mint=mint,
            amount_raw=amount_raw,
            key=key,
            entry_ts=entry_ts,
            phase=phase,
            model_failures=model_failures,
        )
        result["target_ts"] = int(target_ts)
        result["exit_latency_ms"] = int(exit_latency_ms)
        result["observation_delay_ms"] = max(
            0, int(result.get("observed_at_ms") or 0) - int(target_ts)
        )
        return result

    def _quoted_from_primary_exit_row(
        self,
        *,
        row: dict[str, Any] | None,
        completed_at_ms: int | None,
        primary_error: str | None,
        notional: float,
        primary_amount: Any,
        exit_ts: int,
    ) -> dict[str, Any]:
        """Build quoted-exit observation from the primary ``_quote_exit`` row."""
        rc = None if row is None else dict(row)
        if rc is not None:
            rc["reused_primary_quote"] = True
        if row is None:
            return {
                "status": primary_error or "primary_exit_quote_missing",
                "pnl_sol": None,
                "return": None,
                "exit_out_amount": None,
                "threshold_out_amount": None,
                "amount_raw": (
                    int(primary_amount) if primary_amount else None
                ),
                "target_ts": exit_ts,
                "observed_at_ms": None,
                "error": primary_error or "primary_exit_quote_missing",
                "reused_primary_quote": True,
                "result": rc,
            }
        if not row.get("ok"):
            return {
                "status": "quote_unavailable",
                "pnl_sol": None,
                "return": None,
                "exit_out_amount": None,
                "threshold_out_amount": None,
                "amount_raw": (
                    int(primary_amount) if primary_amount else None
                ),
                "target_ts": exit_ts,
                "observed_at_ms": completed_at_ms,
                "observation_delay_ms": (
                    max(0, int(completed_at_ms) - int(exit_ts))
                    if completed_at_ms is not None
                    else None
                ),
                "error": row.get("error") or "primary_exit_quote_failed",
                "reused_primary_quote": True,
                "result": rc,
            }
        if row.get("source") != "jupiter":
            return {
                "status": "quote_unavailable",
                "pnl_sol": None,
                "return": None,
                "exit_out_amount": None,
                "threshold_out_amount": None,
                "amount_raw": (
                    int(primary_amount) if primary_amount else None
                ),
                "target_ts": exit_ts,
                "observed_at_ms": completed_at_ms,
                "observation_delay_ms": (
                    max(0, int(completed_at_ms) - int(exit_ts))
                    if completed_at_ms is not None
                    else None
                ),
                "error": "quote_not_jupiter",
                "reused_primary_quote": True,
                "result": rc,
            }
        try:
            out_amount = int(row.get("out_amount") or 0)
        except (TypeError, ValueError, OverflowError):
            out_amount = 0
        if out_amount <= 0:
            return {
                "status": "quote_unavailable",
                "pnl_sol": None,
                "return": None,
                "exit_out_amount": None,
                "threshold_out_amount": None,
                "amount_raw": (
                    int(primary_amount) if primary_amount else None
                ),
                "target_ts": exit_ts,
                "observed_at_ms": completed_at_ms,
                "observation_delay_ms": (
                    max(0, int(completed_at_ms) - int(exit_ts))
                    if completed_at_ms is not None
                    else None
                ),
                "error": "primary_exit_quote_missing_out_amount",
                "reused_primary_quote": True,
                "result": rc,
            }
        qret, qpnl = quote_return(notional, out_amount)
        threshold: int | None = None
        raw_threshold = row.get("other_amount_threshold")
        try:
            parsed_threshold = int(raw_threshold or 0)
        except (TypeError, ValueError, OverflowError):
            parsed_threshold = 0
        if parsed_threshold > 0:
            threshold = min(out_amount, parsed_threshold)
        else:
            try:
                bps = max(
                    0,
                    min(10_000, int(row.get("slippage_bps") or 0)),
                )
            except (TypeError, ValueError, OverflowError):
                bps = 0
            threshold = (out_amount * (10_000 - bps)) // 10_000
        observed = completed_at_ms
        return {
            "status": "ok",
            "pnl_sol": qpnl,
            "return": qret,
            "exit_out_amount": out_amount,
            "threshold_out_amount": threshold,
            "amount_raw": (
                int(primary_amount) if primary_amount else None
            ),
            "target_ts": exit_ts,
            "observed_at_ms": observed,
            "observation_delay_ms": (
                max(0, int(observed) - int(exit_ts))
                if observed is not None
                else None
            ),
            "reused_primary_quote": True,
            "result": rc,
        }

    async def _execution_close_observer(self, key: str) -> None:
        """Price quoted and execution-adjusted exits at their target times."""
        job = self._execution_pending.get(key)
        if not job:
            return
        job = dict(job)
        self._ensure_execution_exit_timing(job)
        mint = str(job["mint"])
        entry_ts = int(job["entry_ts"])
        notional = float(job["notional_sol"])
        exit_ts = int(job["exit_ts"])
        exit_latency_ms = int(job["exit_latency_ms"])
        exit_target_ts = int(job["exit_target_ts"])
        quoted_restart_unavailable = bool(
            job.get("quoted_unavailable_after_restart")
        )
        exec_restart_unavailable = bool(
            job.get("execution_unavailable_after_restart")
        )
        try:
            if not exec_restart_unavailable:
                self._ensure_execution_entry_for_job(job)
                entry_task = self._execution_entry_tasks.get(key)
                if entry_task is not None and not entry_task.done():
                    try:
                        await asyncio.shield(entry_task)
                    except Exception:  # noqa: BLE001 - recorded via entry state
                        pass
            entry = dict(self._execution_entries.get(key) or {})
            entry_status = entry.get("status")
            if entry_status == "pending":
                now_ms = int(time.time() * 1000)
                if now_ms >= int(entry.get("target_ts") or now_ms):
                    self._mark_execution_entry_unavailable_after_restart(
                        entry, now_ms
                    )
                    self._execution_entries[key] = entry
                    entry_status = entry.get("status")

            primary_amount = job.get("entry_out_amount")
            exec_amount = (
                int(entry["exec_out_amount"])
                if entry_status == "ok" and entry.get("exec_out_amount")
                else None
            )
            expected_entry_amount = (
                entry.get("entry_quote_out_amount")
                if entry_status == "ok"
                else None
            )
            expected_amount = (
                int(expected_entry_amount)
                if expected_entry_amount and int(expected_entry_amount) > 0
                else None
            )
            sell_task = None
            expected_sell_task = None
            if exec_amount and not exec_restart_unavailable:
                sell_task = self._execution_delayed_sell_quote(
                    mint=mint,
                    amount_raw=exec_amount,
                    key=key,
                    entry_ts=entry_ts,
                    phase="exit_exec",
                    model_failures=True,
                    target_ts=exit_target_ts,
                    exit_latency_ms=exit_latency_ms,
                )
            if (
                expected_amount
                and not exec_restart_unavailable
                and expected_amount != exec_amount
            ):
                expected_sell_task = self._execution_delayed_sell_quote(
                    mint=mint,
                    amount_raw=expected_amount,
                    key=key,
                    entry_ts=entry_ts,
                    phase="exit_exec",
                    model_failures=True,
                    target_ts=exit_target_ts,
                    exit_latency_ms=exit_latency_ms,
                )
            named_tasks = []
            if (
                primary_amount
                and int(primary_amount) > 0
                and not quoted_restart_unavailable
            ):
                named_tasks.append(
                    ("primary", self._execution_primary_quote_result(key))
                )
            if sell_task is not None:
                named_tasks.append(("exec", sell_task))
            if expected_sell_task is not None:
                named_tasks.append(("expected", expected_sell_task))
            gathered = await asyncio.gather(
                *[task for _, task in named_tasks]
            )
            result_map = {
                name: result
                for (name, _), result in zip(named_tasks, gathered)
            }
            primary_lookup = result_map.get("primary")
            eres = result_map.get("exec")
            xres = result_map.get("expected")
            if (
                xres is None
                and expected_amount
                and expected_amount == exec_amount
            ):
                xres = eres

            if quoted_restart_unavailable:
                quoted = {
                    "status": EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART,
                    "pnl_sol": None,
                    "return": None,
                    "exit_out_amount": None,
                    "threshold_out_amount": None,
                    "amount_raw": (
                        int(primary_amount) if primary_amount else None
                    ),
                    "target_ts": exit_ts,
                    "observed_at_ms": None,
                    "unavailable_at_ms": job.get(
                        "quoted_unavailable_observed_at_ms"
                    ),
                    "error": "exit_ts_passed_before_restart",
                    "result": None,
                }
            elif primary_lookup is not None:
                primary_row, primary_completed_at, primary_error = (
                    primary_lookup
                )
                quoted = self._quoted_from_primary_exit_row(
                    row=primary_row,
                    completed_at_ms=primary_completed_at,
                    primary_error=primary_error,
                    notional=notional,
                    primary_amount=primary_amount,
                    exit_ts=exit_ts,
                )
            else:
                quoted = {
                    "status": "entry_quote_missing",
                    "pnl_sol": None,
                    "return": None,
                    "exit_out_amount": None,
                    "threshold_out_amount": None,
                    "amount_raw": None,
                    "target_ts": exit_ts,
                    "observed_at_ms": None,
                    "error": "paper entry quote has no out_amount",
                    "result": None,
                }

            executed: dict[str, Any]
            if entry_status == "ok" and entry.get("exec_out_amount"):
                entry_fee = float(entry.get("entry_fee_sol") or 0.0)
                if exec_restart_unavailable:
                    executed = {
                        "status": EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART,
                        "pnl_sol": None,
                        "return": None,
                        "expected_pnl_sol": None,
                        "expected_return": None,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": None,
                        "exit_fee_sol": 0.0,
                        "expected_entry_out_amount": expected_entry_amount,
                        "expected_exit_out_amount": None,
                        "amount_raw": int(entry["exec_out_amount"]),
                        "target_ts": exit_target_ts,
                        "observed_at_ms": None,
                        "unavailable_at_ms": job.get(
                            "execution_unavailable_observed_at_ms"
                        ),
                        "error": "exit_target_ts_passed_before_restart",
                        "result": None,
                    }
                elif eres is not None and eres["ok"]:
                    exit_value_sol = (
                        float(eres["threshold_out_amount"] or 0)
                        / LAMPORTS_PER_SOL
                    )
                    expected_exit_value_sol = (
                        float(eres["out_amount"] or 0) / LAMPORTS_PER_SOL
                    )
                    exit_fee = float(eres["total_fee_sol"])
                    eret, epnl = execution_adjusted_return_pnl(
                        notional_sol=notional,
                        entry_fee_sol=entry_fee,
                        exit_value_sol=exit_value_sol,
                        exit_fee_sol=exit_fee,
                    )
                    xret, xpnl = execution_adjusted_return_pnl(
                        notional_sol=notional,
                        entry_fee_sol=entry_fee,
                        exit_value_sol=expected_exit_value_sol,
                        exit_fee_sol=exit_fee,
                    )
                    executed = {
                        "status": "ok",
                        "pnl_sol": epnl,
                        "return": eret,
                        "expected_pnl_sol": xpnl,
                        "expected_return": xret,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": exit_value_sol,
                        "expected_exit_value_sol": expected_exit_value_sol,
                        "exit_fee_sol": exit_fee,
                        "expected_entry_out_amount": expected_entry_amount,
                        "expected_exit_out_amount": eres["out_amount"],
                        "exit_fill_out_amount": eres["out_amount"],
                        "exit_fill_is_simulated": True,
                        "confirmed_fill_out_amount": None,
                        "exit_threshold_out_amount": eres[
                            "threshold_out_amount"
                        ],
                        "amount_raw": int(entry["exec_out_amount"]),
                        "target_ts": exit_target_ts,
                        "observed_at_ms": eres.get("observed_at_ms"),
                        "observation_delay_ms": eres.get(
                            "observation_delay_ms"
                        ),
                        "result": eres,
                    }
                elif (
                    eres is not None
                    and eres["status"] == "execution_failure_exhausted"
                ):
                    # The sale never landed within the modeled retry budget.
                    # Book the conservative liquidation failure: tokens stuck,
                    # all incurred fees paid.
                    exit_fee = float(eres["total_fee_sol"])
                    eret, epnl = execution_adjusted_return_pnl(
                        notional_sol=notional,
                        entry_fee_sol=entry_fee,
                        exit_value_sol=0.0,
                        exit_fee_sol=exit_fee,
                    )
                    executed = {
                        "status": eres["status"],
                        "pnl_sol": epnl,
                        "return": eret,
                        "expected_pnl_sol": epnl,
                        "expected_return": eret,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": 0.0,
                        "exit_fee_sol": exit_fee,
                        "expected_entry_out_amount": expected_entry_amount,
                        "expected_exit_out_amount": None,
                        "exit_fill_out_amount": None,
                        "exit_threshold_out_amount": None,
                        "amount_raw": int(entry["exec_out_amount"]),
                        "target_ts": exit_target_ts,
                        "observed_at_ms": eres.get("observed_at_ms"),
                        "observation_delay_ms": eres.get(
                            "observation_delay_ms"
                        ),
                        "error": eres["error"],
                        "result": eres,
                    }
                else:
                    executed = {
                        "status": (
                            eres["status"]
                            if eres is not None
                            else "quote_unavailable"
                        ),
                        "pnl_sol": None,
                        "return": None,
                        "expected_pnl_sol": None,
                        "expected_return": None,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": None,
                        "exit_fee_sol": (
                            eres["total_fee_sol"]
                            if eres is not None
                            else 0.0
                        ),
                        "expected_entry_out_amount": expected_entry_amount,
                        "expected_exit_out_amount": None,
                        "exit_fill_out_amount": None,
                        "exit_threshold_out_amount": None,
                        "amount_raw": int(entry["exec_out_amount"]),
                        "target_ts": exit_target_ts,
                        "observed_at_ms": (
                            eres.get("observed_at_ms")
                            if eres is not None
                            else None
                        ),
                        "observation_delay_ms": (
                            eres.get("observation_delay_ms")
                            if eres is not None
                            else None
                        ),
                        "error": (
                            eres["error"]
                            if eres is not None
                            else "execution_exit_quote_missing"
                        ),
                        "result": eres,
                    }
            elif entry_status == "execution_failure_exhausted":
                entry_fee = float(entry.get("entry_fee_sol") or 0.0)
                eret = (
                    -entry_fee / notional if notional > 0 else -1.0
                )
                executed = {
                    "status": entry_status,
                    "pnl_sol": -entry_fee,
                    "return": eret,
                    "expected_pnl_sol": -entry_fee,
                    "expected_return": eret,
                    "entry_value_sol": notional,
                    "entry_fee_sol": entry_fee,
                    "exit_value_sol": 0.0,
                    "exit_fee_sol": 0.0,
                    "error": entry.get("error"),
                    "result": None,
                }
            elif entry_status in (
                "entry_quote_unavailable",
                ENTRY_OBSERVATION_UNAVAILABLE_AFTER_RESTART,
            ):
                status = (
                    EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART
                    if exec_restart_unavailable
                    else entry_status
                )
                executed = {
                    "status": status,
                    "pnl_sol": None,
                    "return": None,
                    "expected_pnl_sol": None,
                    "expected_return": None,
                    "error": (
                        "exit_target_ts_passed_before_restart"
                        if exec_restart_unavailable
                        else entry.get("error")
                    ),
                    "entry_status": entry_status,
                    "result": None,
                }
            else:
                status = (
                    EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART
                    if exec_restart_unavailable
                    else (
                        "entry_observation_missing"
                        if entry_status is None
                        else str(entry_status)
                    )
                )
                executed = {
                    "status": status,
                    "pnl_sol": None,
                    "return": None,
                    "expected_pnl_sol": None,
                    "expected_return": None,
                    "error": (
                        "exit_target_ts_passed_before_restart"
                        if exec_restart_unavailable
                        else entry.get("error")
                    ),
                    "entry_status": entry_status,
                    "result": None,
                }

            expected_executed: dict[str, Any]
            if entry_status == "ok" and exec_amount:
                entry_fee = float(entry.get("entry_fee_sol") or 0.0)
                if exec_restart_unavailable:
                    expected_executed = {
                        "status": EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART,
                        "pnl_sol": None,
                        "return": None,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": None,
                        "exit_fee_sol": 0.0,
                        "entry_out_amount": expected_amount,
                        "exit_out_amount": None,
                        "target_ts": exit_target_ts,
                        "observed_at_ms": None,
                        "unavailable_at_ms": job.get(
                            "execution_unavailable_observed_at_ms"
                        ),
                        "error": "exit_target_ts_passed_before_restart",
                        "result": None,
                    }
                elif xres is not None and xres["ok"]:
                    expected_exit_value_sol = (
                        float(xres["out_amount"] or 0) / LAMPORTS_PER_SOL
                    )
                    expected_exit_fee = float(xres["total_fee_sol"])
                    xret, xpnl = execution_adjusted_return_pnl(
                        notional_sol=notional,
                        entry_fee_sol=entry_fee,
                        exit_value_sol=expected_exit_value_sol,
                        exit_fee_sol=expected_exit_fee,
                    )
                    expected_executed = {
                        "status": "ok",
                        "pnl_sol": xpnl,
                        "return": xret,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": expected_exit_value_sol,
                        "exit_fee_sol": expected_exit_fee,
                        "entry_out_amount": expected_amount,
                        "exit_out_amount": xres["out_amount"],
                        "exit_threshold_out_amount": xres[
                            "threshold_out_amount"
                        ],
                        "target_ts": exit_target_ts,
                        "observed_at_ms": xres.get("observed_at_ms"),
                        "observation_delay_ms": xres.get(
                            "observation_delay_ms"
                        ),
                        "result": xres,
                    }
                elif xres is not None and xres["status"] == "execution_failure_exhausted":
                    expected_exit_fee = float(xres["total_fee_sol"])
                    xret, xpnl = execution_adjusted_return_pnl(
                        notional_sol=notional,
                        entry_fee_sol=entry_fee,
                        exit_value_sol=0.0,
                        exit_fee_sol=expected_exit_fee,
                    )
                    expected_executed = {
                        "status": xres["status"],
                        "pnl_sol": xpnl,
                        "return": xret,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": 0.0,
                        "exit_fee_sol": expected_exit_fee,
                        "entry_out_amount": expected_amount,
                        "exit_out_amount": None,
                        "target_ts": exit_target_ts,
                        "observed_at_ms": xres.get("observed_at_ms"),
                        "observation_delay_ms": xres.get(
                            "observation_delay_ms"
                        ),
                        "error": xres.get("error"),
                        "result": xres,
                    }
                else:
                    expected_executed = {
                        "status": (
                            xres["status"]
                            if xres is not None
                            else "quote_unavailable"
                        ),
                        "pnl_sol": None,
                        "return": None,
                        "entry_value_sol": notional,
                        "entry_fee_sol": entry_fee,
                        "exit_value_sol": None,
                        "exit_fee_sol": (
                            float(xres["total_fee_sol"])
                            if xres is not None
                            else 0.0
                        ),
                        "entry_out_amount": expected_amount,
                        "exit_out_amount": None,
                        "target_ts": exit_target_ts,
                        "observed_at_ms": (
                            xres.get("observed_at_ms")
                            if xres is not None
                            else None
                        ),
                        "error": (
                            xres.get("error")
                            if xres is not None
                            else "expected_exit_quote_missing"
                        ),
                        "result": xres,
                    }
            elif entry_status == "execution_failure_exhausted":
                entry_fee = float(entry.get("entry_fee_sol") or 0.0)
                eret = -entry_fee / notional if notional > 0 else -1.0
                expected_executed = {
                    "status": entry_status,
                    "pnl_sol": -entry_fee,
                    "return": eret,
                    "entry_value_sol": notional,
                    "entry_fee_sol": entry_fee,
                    "exit_value_sol": 0.0,
                    "exit_fee_sol": 0.0,
                    "entry_out_amount": expected_amount,
                    "exit_out_amount": None,
                    "error": entry.get("error"),
                    "result": None,
                }
            else:
                expected_status = (
                    EXIT_OBSERVATION_UNAVAILABLE_AFTER_RESTART
                    if exec_restart_unavailable
                    else (
                        ENTRY_OBSERVATION_UNAVAILABLE_AFTER_RESTART
                        if entry_status == ENTRY_OBSERVATION_UNAVAILABLE_AFTER_RESTART
                        else (
                            "entry_observation_missing"
                            if entry_status is None
                            else str(entry_status)
                        )
                    )
                )
                expected_executed = {
                    "status": expected_status,
                    "pnl_sol": None,
                    "return": None,
                    "entry_out_amount": expected_amount,
                    "exit_out_amount": None,
                    "error": (
                        "exit_target_ts_passed_before_restart"
                        if exec_restart_unavailable
                        else entry.get("error")
                    ),
                    "entry_status": entry_status,
                    "target_ts": exit_target_ts,
                    "observed_at_ms": None,
                    "unavailable_at_ms": job.get(
                        "execution_unavailable_observed_at_ms"
                    ),
                    "result": None,
                }
            executed["expected_pnl_sol"] = expected_executed.get("pnl_sol")
            executed["expected_return"] = expected_executed.get("return")

            sweep_enabled = self._execution_entry_delay_sweep_enabled()
            raw_sweep = entry.get("delay_sweep")
            delay_sweep_rows: list[dict[str, Any]] | None = None
            if sweep_enabled or isinstance(raw_sweep, list):
                self._ensure_entry_delay_sweep(entry)
                self._mark_missed_entry_delay_sweep_after_restart(
                    entry, int(time.time() * 1000)
                )
                exit_per_exec_token: float | None = None
                exit_fee_for_sweep: float | None = None
                if (
                    entry_status == "ok"
                    and exec_amount
                    and int(exec_amount) > 0
                    and eres is not None
                    and eres.get("ok")
                ):
                    exit_per_exec_token = (
                        float(eres.get("threshold_out_amount") or 0)
                        / LAMPORTS_PER_SOL
                        / float(exec_amount)
                    )
                    exit_fee_for_sweep = float(
                        eres.get("total_fee_sol") or 0.0
                    )
                expected_exit_per_token: float | None = None
                expected_exit_fee_for_sweep: float | None = None
                if (
                    entry_status == "ok"
                    and expected_amount
                    and int(expected_amount) > 0
                    and xres is not None
                    and xres.get("ok")
                ):
                    expected_exit_per_token = (
                        float(xres.get("out_amount") or 0)
                        / LAMPORTS_PER_SOL
                        / float(expected_amount)
                    )
                    expected_exit_fee_for_sweep = float(
                        xres.get("total_fee_sol") or 0.0
                    )
                main_obs_out = entry.get("entry_quote_out_amount")
                delay_sweep_rows = []
                for item in entry.get("delay_sweep") or []:
                    if not isinstance(item, dict):
                        continue
                    sweep_row = {
                        "delay_ms": item.get("delay_ms"),
                        "target_ts": item.get("target_ts"),
                        "request_earliest_ts": item.get(
                            "request_earliest_ts"
                        ),
                        "request_deadline_ts": item.get(
                            "request_deadline_ts"
                        ),
                        "status": item.get("status"),
                        "started_at_ms": item.get("started_at_ms"),
                        "request_started_at_ms": item.get(
                            "request_started_at_ms"
                        ),
                        "request_start_delay_ms": item.get(
                            "request_start_delay_ms"
                        ),
                        "request_alignment": item.get("request_alignment"),
                        "quote_completed_at_ms": item.get(
                            "quote_completed_at_ms"
                        ),
                        "quote_provider_latency_ms": item.get(
                            "quote_provider_latency_ms"
                        ),
                        "observed_at_ms": item.get("observed_at_ms"),
                        "observation_delay_ms": item.get(
                            "observation_delay_ms"
                        ),
                        "entry_quote_out_amount": item.get(
                            "entry_quote_out_amount"
                        ),
                        "exec_out_amount": item.get("exec_out_amount"),
                        "effective_slippage_bps": item.get(
                            "effective_slippage_bps"
                        ),
                        "entry_fee_sol": float(
                            item.get("entry_fee_sol") or 0.0
                        ),
                        "attempts": item.get("attempts") or [],
                        "error": item.get("error"),
                        "entry_quote": item.get("entry_quote"),
                    }
                    out_amount = item.get("entry_quote_out_amount")
                    threshold_out = item.get("exec_out_amount")
                    sweep_aligned = (
                        item.get("status") == "ok"
                        and item.get("request_alignment")
                        == ENTRY_DELAY_SWEEP_ALIGNMENT_ON_TIME
                    )
                    try:
                        sweep_row[
                            "entry_quote_output_ratio_vs_primary"
                        ] = (
                            float(out_amount) / float(primary_amount)
                            if sweep_aligned
                            and out_amount is not None
                            and primary_amount
                            and int(primary_amount) > 0
                            else None
                        )
                        sweep_row[
                            "entry_quote_output_ratio_vs_main_observation"
                        ] = (
                            float(out_amount) / float(main_obs_out)
                            if sweep_aligned
                            and out_amount is not None
                            and main_obs_out
                            and int(main_obs_out) > 0
                            else None
                        )
                    except (TypeError, ValueError, OverflowError):
                        sweep_row[
                            "entry_quote_output_ratio_vs_primary"
                        ] = None
                        sweep_row[
                            "entry_quote_output_ratio_vs_main_observation"
                        ] = None
                    sweep_ok = (
                        sweep_aligned
                        and threshold_out is not None
                        and int(threshold_out) > 0
                    )
                    if sweep_ok and exit_per_exec_token is not None:
                        sweep_exit_value = (
                            float(threshold_out) * exit_per_exec_token
                        )
                        _, estimate_pnl = execution_adjusted_return_pnl(
                            notional_sol=notional,
                            entry_fee_sol=sweep_row["entry_fee_sol"],
                            exit_value_sol=sweep_exit_value,
                            exit_fee_sol=float(exit_fee_for_sweep or 0.0),
                        )
                        sweep_row["exit_value_sol_estimate"] = (
                            sweep_exit_value
                        )
                        sweep_row["execution_adjusted_pnl_estimate"] = (
                            estimate_pnl
                        )
                    else:
                        sweep_row["exit_value_sol_estimate"] = None
                        sweep_row["execution_adjusted_pnl_estimate"] = None
                    if (
                        sweep_ok
                        and out_amount is not None
                        and int(out_amount) > 0
                        and expected_exit_per_token is not None
                    ):
                        expected_exit_value = (
                            float(out_amount) * expected_exit_per_token
                        )
                        _, expected_estimate_pnl = (
                            execution_adjusted_return_pnl(
                                notional_sol=notional,
                                entry_fee_sol=sweep_row["entry_fee_sol"],
                                exit_value_sol=expected_exit_value,
                                exit_fee_sol=float(
                                    expected_exit_fee_for_sweep or 0.0
                                ),
                            )
                        )
                        sweep_row["expected_exit_value_sol_estimate"] = (
                            expected_exit_value
                        )
                        sweep_row["execution_expected_pnl_estimate"] = (
                            expected_estimate_pnl
                        )
                    else:
                        sweep_row[
                            "expected_exit_value_sol_estimate"
                        ] = None
                        sweep_row[
                            "execution_expected_pnl_estimate"
                        ] = None
                    sweep_row["estimate_basis"] = (
                        "exit_quote_price_scaled_by_entry_quote_output"
                    )
                    delay_sweep_rows.append(sweep_row)

            row = {
                "kind": "execution_trade",
                "key": key,
                "mint": mint,
                "trigger_ts": job.get("trigger_ts"),
                "entry_ts": entry_ts,
                "exit_ts": exit_ts,
                "exit_reason": job.get("exit_reason"),
                "notional_sol": notional,
                "entry_px": job.get("entry_px"),
                "liquidity_sol": job.get("liquidity_sol"),
                "pool": job.get("pool"),
                "quote_mint": job.get("quote_mint"),
                "mcap_sol": job.get("mcap_sol"),
                "migration_pool_id": job.get("pool_id") or None,
                "migration_pool_fee_rate": job.get("pool_fee_rate"),
                "entry_pool_id": job.get("entry_pool_id") or None,
                "entry_pool_locked": job.get("entry_pool_locked"),
                "entry_quote_attempts": job.get("entry_quote_attempts"),
                # Three PnL conventions side by side, plus the expected-output
                # variant. Both the short requested names and the explicit
                # _sol/_return names are recorded.
                "mark_pnl": job.get("mark_pnl_sol"),
                "mark_pnl_sol": job.get("mark_pnl_sol"),
                "mark_return": job.get("mark_return"),
                "quoted_pnl": quoted.get("pnl_sol"),
                "quoted_pnl_sol": quoted.get("pnl_sol"),
                "quoted_return": quoted.get("return"),
                "quoted_status": quoted.get("status"),
                "quoted_exit_target_ts": exit_ts,
                "quoted_exit_observed_at_ms": quoted.get("observed_at_ms"),
                "quoted_exit_reused_primary_quote": bool(
                    quoted.get("reused_primary_quote")
                ),
                "execution_adjusted_pnl": executed.get("pnl_sol"),
                "execution_adjusted_pnl_sol": executed.get("pnl_sol"),
                "execution_adjusted_return": executed.get("return"),
                "execution_expected_pnl": expected_executed.get(
                    "pnl_sol"
                ),
                "execution_expected_pnl_sol": expected_executed.get(
                    "pnl_sol"
                ),
                "execution_expected_return": expected_executed.get(
                    "return"
                ),
                "execution_expected_status": expected_executed.get(
                    "status"
                ),
                "execution_status": executed.get("status"),
                "confirmed_entry_fill_out_amount": None,
                "confirmed_exit_fill_out_amount": None,
                "execution_exit_target_ts": exit_target_ts,
                "execution_exit_observed_at_ms": executed.get(
                    "observed_at_ms"
                ),
                "entry_execution": entry,
                "quoted_exit": quoted,
                "execution_exit": executed,
                "execution_expected_exit": expected_executed,
                "model": {
                    "entry_latency_ms": entry.get("latency_ms"),
                    "entry_latency_distribution": list(
                        OBSERVED_LIVE_ENTRY_LATENCY_MS
                    ),
                    "exit_latency_ms": exit_latency_ms,
                    "exit_latency_distribution": list(
                        OBSERVED_LIVE_EXIT_LATENCY_MS
                    ),
                    "exit_target_ts": exit_target_ts,
                    "execution_exit_observed_at_ms": executed.get(
                        "observed_at_ms"
                    ),
                    "execution_exit_observation_delay_ms": executed.get(
                        "observation_delay_ms"
                    ),
                    "latency_seed": int(
                        self.config.execution_latency_seed
                    ),
                    "priority_fee_lamports": int(
                        self.config.execution_priority_fee_lamports
                    ),
                    "jito_tip_lamports": int(
                        self.config.execution_jito_tip_lamports
                    ),
                    "failure_probability": float(
                        self.config.execution_failure_probability
                    ),
                    "failure_modeling_enabled": (
                        float(self.config.execution_failure_probability) > 0
                    ),
                    "result_scope": (
                        "execution_aware_with_modeled_onchain_failures"
                        if float(self.config.execution_failure_probability) > 0
                        else "execution_aware_without_modeled_onchain_failures"
                    ),
                    "max_attempts": int(self.config.execution_max_attempts),
                    "retry_delay_ms": int(
                        self.config.execution_retry_delay_ms
                    ),
                    "slippage_override_bps": int(
                        self.config.execution_slippage_bps
                    ),
                    "observer_slippage_bps": int(
                        self._execution_observer_slippage_bps()
                    ),
                    "max_concurrent_quotes": int(
                        self.config.execution_max_concurrent_quotes
                    ),
                    "quote_budget_per_trade": int(
                        self.config.execution_quote_budget_per_trade
                    ),
                    "observer_queue_timeout_s": float(
                        self._execution_observer_queue_timeout_s()
                    ),
                    "quote_requests_used": int(
                        self._execution_quote_budget_used(key)
                    ),
                    "quoted_pnl_source": "primary_quote_exit",
                    "execution_adjusted_basis": "slippage_threshold",
                    "execution_expected_basis": "quote_out_amount",
                    "ata_rent_sol_reported": float(ATA_RENT_SOL),
                },
                "recorded_at": int(time.time() * 1000),
            }
            if sweep_enabled:
                row["entry_delay_sweep"] = delay_sweep_rows or []
                row["model"]["entry_delay_sweep_enabled"] = True
                row["model"]["entry_delay_sweep_ms"] = list(
                    ENTRY_DELAY_SWEEP_MS
                )
                row["model"][
                    "entry_delay_sweep_missed_after_restart_policy"
                ] = "mark_unavailable_never_substitute"
                row["model"][
                    "entry_delay_sweep_start_alignment_tolerance_ms"
                ] = ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                row["model"][
                    "entry_delay_sweep_late_policy"
                ] = "mark_unavailable_exclude_from_ratios_and_estimates"
                row["model"][
                    "entry_delay_sweep_primary_measurement"
                ] = "entry_quote_output_ratio_vs_primary"
                row["model"][
                    "entry_delay_sweep_pnl_label"
                ] = "approximate_exit_price_scaled_estimate"
            if not self._is_execution_row_seen(row):
                append_jsonl(self.execution_trades_path, row, durable=True)
                self._remember_execution_row(row)
            self._execution_pending.pop(key, None)
            self._execution_entries.pop(key, None)
            self._execution_primary_quote_tasks.pop(key, None)
            self._execution_quote_requests.pop(key, None)
            self.persist_state()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep pending for resume
            LOGGER.error(
                "execution-aware close observer failed for %s: %s: %s",
                key,
                type(exc).__name__,
                exc,
            )

    def _is_execution_row_seen(self, row: dict[str, Any]) -> bool:
        """Return whether a closed execution row is already recorded."""
        try:
            key = (str(row["mint"]), int(row["entry_ts"]))
        except (KeyError, TypeError, ValueError):
            return False
        return key in self._seen_execution_trades

    def _remember_execution_row(self, row: dict[str, Any]) -> None:
        """Track a closed execution row in memory for deduplication."""
        try:
            key = (str(row["mint"]), int(row["entry_ts"]))
        except (KeyError, TypeError, ValueError):
            return
        if key in self._seen_execution_trades:
            return
        self._seen_execution_trades.add(key)
        self.execution_trades.append(row)

    def _resume_execution_paper(self, now_ms: int | None = None) -> None:
        """Resume pending execution observations after a state restore.

        A pending quote whose target time already passed while the process was
        down is marked unavailable after restart. A current quote is never
        substituted for a missed historical observation.
        """
        if not self._execution_aware_enabled():
            return
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        changed = False
        for key, record in list(self._execution_entries.items()):
            if self._mark_missed_entry_delay_sweep_after_restart(
                record, now
            ):
                changed = True
            if record.get("status") != "pending":
                continue
            latency_ms = record.get("latency_ms")
            if latency_ms is None:
                latency_ms = sample_entry_latency_ms(
                    str(record.get("mint") or ""),
                    int(record.get("entry_ts") or 0),
                    seed=self.config.execution_latency_seed,
                )
                record["latency_ms"] = int(latency_ms)
                changed = True
            target_ts = record.get("target_ts")
            if target_ts is None:
                target_ts = int(record.get("entry_ts") or 0) + int(
                    latency_ms
                )
                record["target_ts"] = int(target_ts)
                changed = True
            if now >= int(target_ts):
                self._mark_execution_entry_unavailable_after_restart(
                    record, now
                )
                changed = True
        for key in list(self._execution_pending):
            job = self._execution_pending[key]
            before_timing = (
                job.get("exit_latency_ms"),
                job.get("exit_target_ts"),
            )
            self._ensure_execution_exit_timing(job)
            if (
                job.get("exit_latency_ms"),
                job.get("exit_target_ts"),
            ) != before_timing:
                changed = True
            if key not in self._execution_entries:
                latency_ms = sample_entry_latency_ms(
                    str(job["mint"]),
                    int(job["entry_ts"]),
                    seed=self.config.execution_latency_seed,
                )
                now_entry = {
                    "status": "pending",
                    "key": key,
                    "mint": str(job["mint"]),
                    "entry_ts": int(job["entry_ts"]),
                    "trigger_ts": int(
                        job.get("trigger_ts", job["entry_ts"])
                    ),
                    "notional_sol": float(job["notional_sol"]),
                    "latency_ms": latency_ms,
                    "target_ts": int(job["entry_ts"]) + latency_ms,
                    "attempts": [],
                    "entry_fee_sol": 0.0,
                    "created_at": now,
                }
                self._ensure_entry_delay_sweep(now_entry)
                self._mark_missed_entry_delay_sweep_after_restart(
                    now_entry, now
                )
                if now >= int(now_entry["target_ts"]):
                    self._mark_execution_entry_unavailable_after_restart(
                        now_entry, now
                    )
                self._execution_entries[key] = now_entry
                changed = True
            exit_ts = int(job["exit_ts"])
            exit_target_ts = int(job["exit_target_ts"])
            if now >= exit_ts and not job.get(
                "quoted_unavailable_after_restart"
            ):
                job["quoted_unavailable_after_restart"] = True
                job["quoted_unavailable_observed_at_ms"] = now
                changed = True
            if now >= exit_target_ts and not job.get(
                "execution_unavailable_after_restart"
            ):
                job["execution_unavailable_after_restart"] = True
                job["execution_unavailable_observed_at_ms"] = now
                changed = True
            self._schedule_execution_close(key)
        for position in self.positions.values():
            key = self._execution_key(position.mint, position.entry_ts)
            record = self._execution_entries.get(key)
            if record is None:
                self._prepare_execution_entry(position)
                record = self._execution_entries.get(key)
                changed = True
            if record:
                if record.get("status") == "pending":
                    target_ts = int(
                        record.get("target_ts")
                        or int(record["entry_ts"])
                        + int(record.get("latency_ms") or 0)
                    )
                    if now >= target_ts:
                        self._mark_execution_entry_unavailable_after_restart(
                            record, now
                        )
                        changed = True
                if record.get("status") == "pending" or (
                    self._entry_delay_sweep_has_pending(record)
                ):
                    self._schedule_execution_entry(position)
        if changed:
            self.persist_state()

    def execution_summary(self) -> dict[str, Any]:
        """Aggregate the execution-aware PnL conventions and coverage.

        Coverage percentages always use all primary closed trades as their
        denominator, including trades whose observation row is still pending
        or missing. Completed observation rows are reported separately so
        pending work is never mistaken for full coverage.
        """
        rows = self.execution_trades
        primary_closed = len(self.trades)
        completed_observations = len(rows)
        pending_observations = len(self._execution_pending)
        mark = [float(r.get("mark_pnl_sol") or 0.0) for r in rows]
        quoted = [
            float(r["quoted_pnl_sol"])
            for r in rows
            if r.get("quoted_pnl_sol") is not None
        ]
        executed = [
            float(r["execution_adjusted_pnl_sol"])
            for r in rows
            if r.get("execution_adjusted_pnl_sol") is not None
        ]
        expected = [
            float(r["execution_expected_pnl_sol"])
            for r in rows
            if r.get("execution_expected_pnl_sol") is not None
        ]

        def coverage(count: int) -> float | None:
            return (
                round(100.0 * count / primary_closed, 2)
                if primary_closed
                else None
            )

        execution_statuses = sorted(
            {
                str(r.get("execution_status"))
                for r in rows
                if r.get("execution_status") is not None
            }
        )
        quoted_statuses = sorted(
            {
                str(r.get("quoted_status"))
                for r in rows
                if r.get("quoted_status") is not None
            }
        )
        expected_statuses = sorted(
            {
                str(r.get("execution_expected_status"))
                for r in rows
                if r.get("execution_expected_status") is not None
            }
        )
        sweep_enabled = bool(
            getattr(self.config, "execution_entry_delay_sweep", False)
        )
        has_sweep_rows = any(
            isinstance(r.get("entry_delay_sweep"), list) for r in rows
        )
        sweep_summary: dict[str, Any] | None = None
        if sweep_enabled or has_sweep_rows:
            by_delay: dict[str, Any] = {}
            for delay_ms in ENTRY_DELAY_SWEEP_MS:
                items = [
                    item
                    for r in rows
                    if isinstance(r.get("entry_delay_sweep"), list)
                    for item in r["entry_delay_sweep"]
                    if isinstance(item, dict)
                    and int(item.get("delay_ms") or 0) == int(delay_ms)
                ]
                statuses: dict[str, int] = {}
                alignments: dict[str, int] = {}
                start_delays: list[float] = []
                for item in items:
                    status = str(item.get("status"))
                    statuses[status] = statuses.get(status, 0) + 1
                    alignment = item.get("request_alignment")
                    if alignment is not None:
                        alignment_key = str(alignment)
                        alignments[alignment_key] = (
                            alignments.get(alignment_key, 0) + 1
                        )
                    delay = item.get("request_start_delay_ms")
                    if isinstance(delay, (int, float)) and not isinstance(
                        delay, bool
                    ):
                        start_delays.append(float(delay))
                ratios = [
                    float(item["entry_quote_output_ratio_vs_primary"])
                    for item in items
                    if item.get("entry_quote_output_ratio_vs_primary")
                    is not None
                ]
                estimates = [
                    float(item["execution_adjusted_pnl_estimate"])
                    for item in items
                    if item.get("execution_adjusted_pnl_estimate") is not None
                ]
                expected_estimates = [
                    float(item["execution_expected_pnl_estimate"])
                    for item in items
                    if item.get("execution_expected_pnl_estimate") is not None
                ]
                by_delay[str(int(delay_ms))] = {
                    "delay_ms": int(delay_ms),
                    "observations": len(items),
                    "statuses": statuses,
                    "request_alignment_counts": alignments,
                    "request_start_delay_max_abs_ms": (
                        max(abs(value) for value in start_delays)
                        if start_delays
                        else None
                    ),
                    "entry_quote_output_ratio_vs_primary_mean": (
                        sum(ratios) / len(ratios) if ratios else None
                    ),
                    "entry_quote_output_ratio_vs_primary_count": len(ratios),
                    "execution_adjusted_estimate_count": len(estimates),
                    "execution_adjusted_pnl_estimate_sol": (
                        sum(estimates) if estimates else 0.0
                    ),
                    "execution_adjusted_pnl_estimate_basis": (
                        ENTRY_DELAY_SWEEP_ESTIMATE_BASIS
                    ),
                    "execution_expected_estimate_count": len(
                        expected_estimates
                    ),
                    "execution_expected_pnl_estimate_sol": (
                        sum(expected_estimates)
                        if expected_estimates
                        else 0.0
                    ),
                }
            sweep_summary = {
                "enabled": sweep_enabled,
                "intervals_ms": list(ENTRY_DELAY_SWEEP_MS),
                "request_start_alignment_tolerance_ms": (
                    ENTRY_DELAY_SWEEP_MAX_START_LATE_MS
                ),
                "primary_measurement": (
                    "entry_quote_output_ratio_vs_primary"
                ),
                "pnl_estimates_are_approximate": True,
                "pnl_estimate_basis": ENTRY_DELAY_SWEEP_ESTIMATE_BASIS,
                "by_delay_ms": by_delay,
            }
        return {
            "primary_closed": primary_closed,
            # ``closed`` historically named observation rows. Keep it aligned
            # with primary_closed and expose the observed count explicitly.
            "closed": primary_closed,
            "completed_observations": completed_observations,
            "observed_closed": completed_observations,
            "pending_observations": pending_observations,
            "missing_observations": max(
                0,
                primary_closed
                - completed_observations
                - pending_observations,
            ),
            "observation_coverage_pct": coverage(completed_observations),
            "quoted_closed": len(quoted),
            "execution_closed": len(executed),
            "execution_expected_closed": len(expected),
            "quoted_coverage_pct": coverage(len(quoted)),
            "execution_coverage_pct": coverage(len(executed)),
            "execution_expected_coverage_pct": coverage(len(expected)),
            "incomplete_trades": sum(
                1
                for r in rows
                if r.get("quoted_pnl_sol") is None
                or r.get("execution_adjusted_pnl_sol") is None
            ),
            "incomplete_primary_closed": max(
                0, primary_closed - len(executed)
            ),
            "unresolved_pending_closes": pending_observations,
            "unresolved_pending_entries": sum(
                1
                for record in self._execution_entries.values()
                if record.get("status") == "pending"
            ),
            "mark_pnl_sol": sum(mark),
            "quoted_pnl_sol": sum(quoted) if quoted else 0.0,
            "execution_adjusted_pnl_sol": sum(executed)
            if executed
            else 0.0,
            "execution_expected_pnl_sol": sum(expected)
            if expected
            else 0.0,
            "failure_probability": float(
                self.config.execution_failure_probability
            ),
            "failure_modeling_enabled": (
                float(self.config.execution_failure_probability) > 0
            ),
            "result_scope": (
                "execution_aware_with_modeled_onchain_failures"
                if float(self.config.execution_failure_probability) > 0
                else "execution_aware_without_modeled_onchain_failures"
            ),
            "skipped_statuses": {
                status: sum(
                    1 for r in rows if r.get("execution_status") == status
                )
                for status in execution_statuses
            },
            "quoted_skipped_statuses": {
                status: sum(
                    1 for r in rows if r.get("quoted_status") == status
                )
                for status in quoted_statuses
            },
            "execution_expected_statuses": {
                status: sum(
                    1
                    for r in rows
                    if r.get("execution_expected_status") == status
                )
                for status in expected_statuses
            },
            **(
                {"entry_delay_sweep": sweep_summary}
                if sweep_summary is not None
                else {}
            ),
        }
