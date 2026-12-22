"""Telegram lifecycle and pause notifications."""

from __future__ import annotations

from .shared import (
    LOGGER,
    _DIVIDER,
    _duration,
    _pct,
    _rate,
    _utc,
    time,
)


class NotificationMixin:
    """Telegram lifecycle and pause notifications."""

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
