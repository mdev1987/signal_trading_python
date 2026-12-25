"""Core paper/live stream-migrate lane orchestration and event handling."""

from __future__ import annotations

from .shared import (
    FilterRecorder,
    JupiterQuoteProvider,
    LOGGER,
    LiveExecutionError,
    LiveSolanaExecutor,
    MAX_PRINT_HISTORY,
    PendingEntry,
    Position,
    TelegramReporter,
    WSOL_MINT,
    _loads,
    asyncio,
    canonical_notional_sol,
    defaultdict,
    deque,
    format_close_message,
    format_open_message,
    is_liquidity_candidate,
    live_config_from_env,
    pick_exit_price,
    time,
    to_float,
    trade_return,
    websockets,
)
from .persistence import PersistenceMixin
from .notifications import NotificationMixin
from .quote_handling import QuoteHandlingMixin
from .events import CriticalEventError, EventPipeline
from .execution_aware import ExecutionAwareMixin
from .feed_health import FeedHealth
from .live import LiveExecutionMixin
from .metrics import Metrics


class StreamMigrateLane(
    PersistenceMixin,
    NotificationMixin,
    QuoteHandlingMixin,
    ExecutionAwareMixin,
    LiveExecutionMixin,
):
    """Paper/live stream-migrate trading lane for the v8-printcap10 strategy."""

    def __init__(self, config: LaneConfig, env: dict[str, str]) -> None:
        """Initialize lane state, clients, recorder, live executor and notification settings."""
        if config.execution_aware_paper:
            if config.mode != "paper":
                raise ValueError(
                    "execution-aware paper mode is paper-only; "
                    "it refuses live mode"
                )
            if not config.quote_checks:
                raise ValueError(
                    "execution-aware paper mode requires quote_checks"
                )
        if config.execution_entry_delay_sweep:
            if not config.execution_aware_paper:
                raise ValueError(
                    "execution entry-delay sweep requires "
                    "execution_aware_paper"
                )
            from .execution_aware import ENTRY_DELAY_SWEEP_MS

            minimum_budget = len(ENTRY_DELAY_SWEEP_MS) + 1
            if config.execution_quote_budget_per_trade < minimum_budget:
                raise ValueError(
                    "execution entry-delay sweep requires "
                    f"execution_quote_budget_per_trade >= {minimum_budget}"
                )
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
        self._init_execution_aware()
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
        self._last_summary: float | None = 0.0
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
        self.metrics = Metrics()
        self.feed_health = FeedHealth()
        self.event_pipeline: EventPipeline | None = None
        self._feed_connected = False
        self._feed_interrupt: asyncio.Event | None = None
        self._feed_pipeline_rebuild_required = False
        self._feed_reconnect_initial_backoff_s = 1.0
        self._feed_reconnect_max_backoff_s = 30.0
    def _create_event_pipeline(self, *, max_queue: int = 4096) -> EventPipeline:
        """Build the ordered frame pipeline wired to the lane's health callback."""
        return EventPipeline(
            self.handle_raw,
            metrics=self.metrics,
            max_queue=max_queue,
            on_critical_error=self._on_event_handler_critical,
            on_consumer_stopped=self._on_event_consumer_stopped,
        )
    def _on_event_consumer_stopped(
        self, reason: str, pipeline: EventPipeline
    ) -> None:
        """Fail closed immediately when the ordered consumer dies.

        This runs from the consumer task's done callback, so it does not wait
        for another WebSocket frame. Intentional stops during shutdown and
        reconnect are already excluded by the pipeline; a callback for a
        pipeline that has been replaced is ignored as stale.
        """
        if self._stop.is_set():
            return
        if pipeline is not self.event_pipeline:
            return
        self._feed_connected = False
        self.metrics.gauge("feed_connected", 0.0)
        self._mark_feed_unhealthy(reason)
        LOGGER.error(
            "event consumer stopped unexpectedly (%s); entries blocked",
            reason,
        )
    def _on_event_handler_critical(self, exc: BaseException) -> None:
        """Fail closed when the ordered event consumer hits a critical error."""
        self.metrics.increment("event_handler_critical_errors")
        reason = (
            "malformed_frame"
            if isinstance(exc, CriticalEventError)
            else "event_handler_error"
        )
        self._mark_feed_unhealthy(reason)
        LOGGER.error(
            "critical event handler failure blocked entries (%s): %s: %s",
            reason,
            type(exc).__name__,
            exc,
        )
    def _clear_pending_for_feed_incident(self) -> int:
        """Drop non-in-flight pending candidates after a data-integrity incident.

        Open positions remain managed (future marks and the stale write-off
        reconcile them); in-flight live orders are kept because their
        transaction may already be signed/broadcast.
        """
        cleared = 0
        for mint, pending in list(self.pending.items()):
            if pending.in_flight:
                continue
            if self.pending.pop(mint, None) is pending:
                if pending.accepted_ts is not None:
                    self._abandon_execution_entry_delay_sweep(
                        mint, pending.accepted_ts
                    )
                cleared += 1
                self._direct_snapshots.pop(mint, None)
                self._direct_locked_snapshots.pop(mint, None)
        if cleared:
            self.metrics.increment("pending_cleared_feed_unhealthy", cleared)
        return cleared
    def _mark_feed_unhealthy(self, reason: str) -> None:
        """Block new entries and reconcile pending state on a feed incident."""
        changed = self.feed_health.mark_unhealthy(reason)
        self._feed_pipeline_rebuild_required = True
        cleared = self._clear_pending_for_feed_incident()
        self.metrics.gauge("feed_healthy", 0.0)
        if changed:
            self.metrics.increment("feed_incidents")
            LOGGER.error(
                "feed unhealthy (%s); entries blocked; cleared %d pending candidates",
                reason,
                cleared,
            )
        elif cleared:
            LOGGER.warning(
                "feed still unhealthy (%s); cleared %d pending candidates",
                reason,
                cleared,
            )
        self._interrupt_active_feed()
    def _interrupt_active_feed(self) -> None:
        """Wake an idle websocket receive loop so the lane can reconnect.

        Consumer termination and critical handler failures both call
        ``_mark_feed_unhealthy``. Without this signal the receiver could wait
        indefinitely for another frame while the existing websocket remains
        open. Signaling the interrupt makes the run loop cancel the receive
        task, close the connection and enter the normal fresh-pipeline recovery
        path.
        """
        interrupt = self._feed_interrupt
        if interrupt is not None:
            interrupt.set()
    def _on_feed_connected(self) -> bool:
        """Record a verified connection and finish recovery only when ready."""
        self._feed_connected = True
        self.metrics.gauge("feed_connected", 1.0)
        if self.feed_health.recovering:
            return self._complete_feed_recovery("reconnect")
        return True
    def _complete_feed_recovery(self, reason: str) -> bool:
        """Allow entries again only with a verified connection and fresh pipeline."""
        if not self.feed_health.recovering:
            LOGGER.warning("feed recovery completion ignored: not recovering")
            return False
        if not self._feed_connected:
            LOGGER.warning(
                "feed recovery completion blocked: no verified websocket connection"
            )
            return False
        pipeline = self.event_pipeline
        if (
            self._feed_pipeline_rebuild_required
            or pipeline is None
            or not pipeline.accepting
        ):
            LOGGER.warning(
                "feed recovery completion blocked: ordered pipeline not ready"
            )
            return False
        if not self.feed_health.complete_recovery():
            return False
        self._feed_pipeline_rebuild_required = False
        self.metrics.increment("feed_recoveries")
        self.metrics.gauge("feed_healthy", 1.0)
        LOGGER.info("feed healthy (%s); entries enabled", reason)
        return True
    async def _handle_feed_disconnect(
        self, reason: str = "websocket_disconnected"
    ) -> None:
        """Fail closed on transport loss and discard the old ordered pipeline."""
        if self.feed_health.healthy or self.feed_health.recovering:
            self._mark_feed_unhealthy(reason)
        else:
            # Preserve the original incident reason while still reconciling
            # pending state and discarding any queued stale frames.
            self._clear_pending_for_feed_incident()
        self._feed_connected = False
        self.metrics.gauge("feed_connected", 0.0)
        self.metrics.increment("feed_disconnects")
        self._feed_pipeline_rebuild_required = True
        pipeline = self.event_pipeline
        self.event_pipeline = None
        if pipeline is not None:
            await pipeline.abort()
    async def _prepare_feed_recovery(self) -> None:
        """Rebuild the ordered pipeline before reconnecting an unhealthy feed."""
        if self.feed_health.healthy:
            return
        self._feed_connected = False
        self.metrics.gauge("feed_connected", 0.0)
        self.feed_health.begin_recovery("reconnect")
        self.metrics.gauge("feed_healthy", 0.0)
        pipeline = self.event_pipeline
        if (
            self._feed_pipeline_rebuild_required
            or pipeline is None
            or not pipeline.accepting
        ):
            if pipeline is not None:
                await pipeline.abort()
            self.event_pipeline = self._create_event_pipeline()
            self.event_pipeline.start()
            self._feed_pipeline_rebuild_required = False
    async def _submit_event(self, raw: bytes | str) -> bool:
        """Submit one frame and fail closed when the pipeline rejects it."""
        pipeline = self.event_pipeline
        if pipeline is None:
            self._mark_feed_unhealthy("event_pipeline_unavailable")
            return False
        accepted = await pipeline.submit(raw)
        if accepted:
            return True
        if pipeline.overflowed:
            reason = "event_queue_overflow"
        elif pipeline.critical_error is not None:
            reason = "event_handler_error"
        elif not pipeline.consumer_alive:
            reason = "event_consumer_dead"
        elif pipeline.closed:
            reason = "event_pipeline_closed"
        else:
            reason = "event_submit_rejected"
        self._mark_feed_unhealthy(reason)
        return False
    async def _receive_websocket_frames(
        self,
        websocket: Any,
        interrupt: asyncio.Event,
        *,
        started: float,
        on_frame_accepted: Any | None = None,
    ) -> None:
        """Submit websocket frames in order until close or interruption."""
        async for raw in websocket:
            if interrupt.is_set():
                return
            if not await self._submit_event(raw):
                return
            if on_frame_accepted is not None:
                on_frame_accepted()
            if self._stop.is_set():
                return
            if self.config.max_seconds and (
                time.monotonic() - started >= self.config.max_seconds
            ):
                self._stop_reason = "max_seconds"
                self._stop.set()
                return
    def _entry_event_is_stale(
        self,
        event_ts: int,
        received_at_ms: int | None,
        processed_at_ms: int | None = None,
    ) -> bool:
        """Reject buffered/replayed or queue-delayed entry events.

        Event-time ordering inside the strategy is unchanged; this guard uses
        the local frame reception and processing wall-clock timestamps to
        prevent a stale migration or first print (delivered after reconnect or
        delayed behind a backlog) from opening a new position after the entry
        window has elapsed. Direct ``handle_raw`` callers that do not supply a
        reception time keep the original event-time-only behavior.
        """
        if received_at_ms is None:
            return False
        window = self.config.entry_window_ms
        if window <= 0:
            return False
        if received_at_ms - event_ts > window:
            return True
        if processed_at_ms is not None and processed_at_ms - event_ts > window:
            return True
        return False

    def handle_raw(
        self,
        raw: bytes | str,
        *,
        received_at_ms: int | None = None,
        processed_at_ms: int | None = None,
    ) -> None:
        """Parse one raw feed frame and dispatch migration or trade events."""
        if processed_at_ms is None:
            processed_at_ms = int(time.time() * 1000)
        try:
            event = _loads(raw)
        except Exception as exc:
            self.metrics.increment("malformed_frames")
            raise CriticalEventError(
                f"malformed frame: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(event, dict):
            self.metrics.increment("malformed_frames")
            raise CriticalEventError("event is not a JSON object")
        self.messages_seen += 1
        self._last_msg_mono = time.monotonic()
        action = event.get("action")
        if action == "migrate":
            self._on_migrate(
                event,
                received_at_ms=received_at_ms,
                processed_at_ms=processed_at_ms,
            )
        elif action in ("buy", "sell"):
            self._on_trade(
                event,
                received_at_ms=received_at_ms,
                processed_at_ms=processed_at_ms,
            )
        else:
            self.metrics.increment("unknown_event_types")
    def _on_migrate(
        self,
        event: dict[str, Any],
        *,
        received_at_ms: int | None = None,
        processed_at_ms: int | None = None,
    ) -> None:
        """Process a migration trigger through recorder, gate checks and candidate creation."""
        mint = event.get("mint")
        trigger_ts = event.get("timestamp")
        if not mint or not isinstance(trigger_ts, int):
            return
        self.migrations_seen += 1
        self._last_migrate_mono = time.monotonic()
        if self._entry_event_is_stale(
            trigger_ts, received_at_ms, processed_at_ms
        ):
            self.skips["stale_migration"] += 1
            return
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
        if not self.feed_health.healthy:
            self.skips["feed_unhealthy"] += 1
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
    def _on_trade(
        self,
        event: dict[str, Any],
        *,
        received_at_ms: int | None = None,
        processed_at_ms: int | None = None,
    ) -> None:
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
        if not self.feed_health.healthy:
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
        if self._entry_event_is_stale(ts, received_at_ms, processed_at_ms):
            self.skips["stale_first_print"] += 1
            return
        if received_at_ms is not None:
            reference_ms = (
                processed_at_ms
                if processed_at_ms is not None
                and processed_at_ms > received_at_ms
                else received_at_ms
            )
            if reference_ms > pending.expires_ts:
                self._expire(pending)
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
            # Optional paper-only sweep starts its clocks at this original
            # accepted print event, independently of the primary quote/open.
            self._start_execution_entry_delay_sweep(pending, ts, px)
            if self.config.mode == "live" or (
                self.quotes is not None and self.config.entry_quote_required
            ):
                self._begin_quoted_open(pending, ts, px)
            else:
                self._open(pending, ts, px)
    def _exit_deadline(self, position: Position) -> int:
        """Return the horizon deadline for one position.

        Paper and the frozen live presets measure the horizon from fill/entry
        confirmation (``entry_ts``). A live preset with
        ``live_exit_from_signal`` anchors the horizon to the signal print
        timestamp instead, matching the paper holding window. Paper ignores
        the live flag; a signal timestamp after the fill is ignored so a
        malformed record cannot extend the horizon.
        """
        anchor = position.entry_ts
        if self.config.mode == "live" and self.config.live_exit_from_signal:
            signal_ts = position.signal_ts
            try:
                signal_ts_int = (
                    int(signal_ts) if signal_ts is not None else None
                )
            except (TypeError, ValueError, OverflowError):
                signal_ts_int = None
            if (
                signal_ts_int is not None
                and 0 < signal_ts_int <= position.entry_ts
            ):
                anchor = signal_ts_int
        return anchor + self.config.horizon_ms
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
        deadline = self._exit_deadline(position)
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
                    if self.pending.get(pending.mint) is not pending:
                        self.skips["entry_quote_cancelled"] += 1
                        self._abandon_execution_entry_delay_sweep(
                            pending.mint, entry_ts
                        )
                        break
                    if not self.feed_health.healthy:
                        self.skips["entry_quote_feed_unhealthy"] += 1
                        break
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
                    self._abandon_execution_entry_delay_sweep(
                        pending.mint, entry_ts
                    )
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
                        self._abandon_execution_entry_delay_sweep(
                            pending.mint, entry_ts
                        )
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
        if not opened:
            self._abandon_execution_entry_delay_sweep(
                pending.mint, entry_ts
            )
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
        premium = self.config.live_max_entry_premium_pct
        premium_guard = self.config.mode == "live" and premium > 0
        if quote_px and entry_px > 0 and (gap > 0 or premium_guard):
            ratio = quote_px / entry_px
            # Live-only asymmetric entry cap. A live route may not pay more
            # than the configured premium over the signal print, even while
            # the wider symmetric 3x gap guard is still inside its band.
            if premium_guard and ratio > 1.0 + premium:
                return "entry_quote_premium_cap"
            if gap > 0 and (ratio > gap or ratio * gap < 1.0):
                return "entry_quote_price_gap"
        return None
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
        if not self.feed_health.healthy:
            self.skips["feed_unhealthy"] += 1
            self._abandon_execution_entry_delay_sweep(
                pending.mint, pending.accepted_ts
            )
            return
        if self.pending.get(pending.mint) is not pending:
            self._abandon_execution_entry_delay_sweep(
                pending.mint, pending.accepted_ts
            )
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
        execution_entry_started = self._prepare_execution_entry(position)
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
        if execution_entry_started:
            self._schedule_execution_entry(position)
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
            if pending.accepted_ts is not None:
                self._abandon_execution_entry_delay_sweep(
                    pending.mint, pending.accepted_ts
                )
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
        try:
            self._append_mark(position, exit_ts, exit_px, reason)
        except Exception as exc:  # noqa: BLE001 - mark log is audit only
            LOGGER.warning(
                "mark log append failed for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
        execution_close_key = self._register_execution_close(position, trade)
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
        primary_quote_task = None
        if self.quotes is not None:
            primary_quote_task = self._schedule_quote(
                self._quote_exit(position, trade)
            )
        if execution_close_key:
            self._register_execution_primary_quote_task(
                execution_close_key, primary_quote_task
            )
            self._schedule_execution_close(execution_close_key)
        self._notify(
            format_close_message(
                trade,
                stats=self.stats(),
                open_count=len(self.positions),
                balance_before=balance_before,
                balance_after=balance_after,
            )
        )
    def close_due(self, now_ms: int) -> None:
        """Close due paper positions or schedule due live exits at horizon."""
        for position in list(self.positions.values()):
            if self.config.mode == "live":
                deadline = self._exit_deadline(position)
                reason: str | None = None
                if position.exit_trigger_ts is not None:
                    reason = position.exit_trigger_reason or "horizon"
                elif self._live_stop_loss_due(position, now_ms):
                    reason = "stop_loss"
                    self._latch_live_exit(position, reason, now_ms)
                elif now_ms >= deadline:
                    reason = "horizon"
                if reason is not None:
                    self._schedule_live_close(position, reason=reason)
                continue
            deadline = position.entry_ts + self.config.horizon_ms
            if now_ms < deadline:
                continue
            exit_px = pick_exit_price(
                self.prints.get(position.mint, ()),
                deadline,
                freshness_ms=self.config.freshness_ms,
            )
            try:
                self._close(
                    position,
                    exit_px,
                    deadline,
                    "horizon" if exit_px is not None else "write_off",
                )
            except Exception as exc:  # noqa: BLE001 - retry on next tick
                LOGGER.error(
                    "paper close failed for %s: %s: %s; position kept for retry",
                    position.mint,
                    type(exc).__name__,
                    exc,
                )
    def expire_pending(self, now_ms: int) -> None:
        """Expire all pending candidates past their entry window."""
        for pending in list(self.pending.values()):
            if now_ms > pending.expires_ts:
                self._expire(pending)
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
            "feed_health": self.feed_health.state,
            "feed_block_reason": self.feed_health.reason,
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
        if c.mode == "live" and (
            c.live_stop_loss_pct > 0 or c.live_max_entry_premium_pct > 0
        ):
            LOGGER.info(
                "  risk      stop-loss %s | entry premium cap %s",
                (
                    f"-{c.live_stop_loss_pct * 100:.0f}%"
                    if c.live_stop_loss_pct > 0
                    else "off"
                ),
                (
                    f"+{c.live_max_entry_premium_pct * 100:.0f}%"
                    if c.live_max_entry_premium_pct > 0
                    else "off"
                ),
            )
        if c.mode == "live":
            LOGGER.info(
                "  live exec entry retry %d ms | exit horizon anchored to %s",
                round(c.live_entry_retry_s * 1000.0),
                "signal print" if c.live_exit_from_signal else "fill",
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
        if not self.feed_health.healthy:
            LOGGER.warning(
                "          feed    %s (%s) | entries blocked | incidents %d | recoveries %d",
                self.feed_health.state,
                self.feed_health.reason,
                self.feed_health.incidents,
                self.feed_health.recoveries,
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
        perf = self.metrics.snapshot()
        handler = (perf["timings"].get("handler_processing_ms") or {}).get("p95_ms")
        queue_lag = (perf["timings"].get("queue_lag_ms") or {}).get("p99_ms")
        persist = (perf["timings"].get("persistence_latency_ms") or {}).get("p95_ms")
        if handler is not None or queue_lag is not None:
            LOGGER.info(
                "          perf   handler_p95=%s ms | queue_p99=%s ms | persist_p95=%s ms",
                f"{handler:.3f}" if handler is not None else "n/a",
                f"{queue_lag:.3f}" if queue_lag is not None else "n/a",
                f"{persist:.3f}" if persist is not None else "n/a",
            )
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
            try:
                self.expire_pending(now)
            except Exception as exc:  # noqa: BLE001 - tick loop must survive
                LOGGER.error(
                    "pending expiry failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
            try:
                self.close_due(now)
            except Exception as exc:  # noqa: BLE001 - tick loop must survive
                LOGGER.error(
                    "close tick failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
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
                self._schedule_startup_live_exits(now)
                # A crash can leave a sold mint's ATA open; requeue it.
                for mint in self._pending_reclaim_mints():
                    self._schedule_live_reclaim(mint, 1.0)
            self.persist_state()
            if self._execution_aware_enabled():
                self._resume_execution_paper()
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
        self.event_pipeline = self._create_event_pipeline()
        self.event_pipeline.start()
        self._tick_task = asyncio.create_task(self.tick_loop())
        started = time.monotonic()
        backoff = self._feed_reconnect_initial_backoff_s

        def reset_backoff() -> None:
            nonlocal backoff
            backoff = self._feed_reconnect_initial_backoff_s

        try:
            while not self._stop.is_set():
                if self.config.max_seconds and (
                    time.monotonic() - started >= self.config.max_seconds
                ):
                    self._stop_reason = "max_seconds"
                    break
                try:
                    if not self.feed_health.healthy:
                        await self._prepare_feed_recovery()
                    async with websockets.connect(
                        self.config.url,
                        ping_interval=20,
                        ping_timeout=20,
                        max_size=2**24,
                    ) as websocket:
                        interrupt = asyncio.Event()
                        self._feed_interrupt = interrupt
                        receive_task = asyncio.create_task(
                            self._receive_websocket_frames(
                                websocket,
                                interrupt,
                                started=started,
                                on_frame_accepted=reset_backoff,
                            )
                        )
                        interrupt_waiter = asyncio.create_task(interrupt.wait())
                        try:
                            connected = self._on_feed_connected()
                            pipeline = self.event_pipeline
                            if (
                                not connected
                                or not self.feed_health.healthy
                                or pipeline is None
                                or not pipeline.accepting
                            ):
                                LOGGER.warning(
                                    "feed connection rejected: ordered pipeline not ready"
                                )
                                interrupt.set()
                            else:
                                LOGGER.info(
                                    "connected to %s | listening for migrations",
                                    self.config.url,
                                )
                            done, _pending = await asyncio.wait(
                                {receive_task, interrupt_waiter},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if receive_task in done:
                                # Propagate network/protocol errors to the
                                # reconnect handler below.
                                receive_task.result()
                            elif interrupt_waiter in done:
                                LOGGER.warning(
                                    "feed receive interrupted (%s); reconnecting",
                                    self.feed_health.reason or "feed_incident",
                                )
                        finally:
                            for task in (receive_task, interrupt_waiter):
                                if not task.done():
                                    task.cancel()
                            await asyncio.gather(
                                receive_task,
                                interrupt_waiter,
                                return_exceptions=True,
                            )
                            if self._feed_interrupt is interrupt:
                                self._feed_interrupt = None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # network/protocol errors are expected
                    if self._stop.is_set():
                        break
                    LOGGER.warning(
                        "feed disconnected (%s); reconnecting in %.0f s",
                        exc,
                        backoff,
                    )
                    await self._handle_feed_disconnect("websocket_disconnected")
                    self.metrics.gauge("feed_reconnect_backoff_s", backoff)
                    await asyncio.sleep(backoff)
                    backoff = min(
                        backoff * 2, self._feed_reconnect_max_backoff_s
                    )
                    continue
                finally:
                    self._feed_connected = False
                    self.metrics.gauge("feed_connected", 0.0)
                if self._stop.is_set():
                    break
                reason = (
                    "websocket_disconnected"
                    if self.feed_health.healthy
                    else (self.feed_health.reason or "websocket_disconnected")
                )
                LOGGER.warning(
                    "feed closed (%s); reconnecting in %.0f s",
                    reason,
                    backoff,
                )
                await self._handle_feed_disconnect(reason)
                self.metrics.gauge("feed_reconnect_backoff_s", backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self._feed_reconnect_max_backoff_s)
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
        if self.event_pipeline is not None:
            if self.feed_health.healthy:
                await self.event_pipeline.aclose()
            else:
                await self.event_pipeline.abort()
            self.event_pipeline = None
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
