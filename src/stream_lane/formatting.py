"""Telegram message formatting helpers for lane lifecycle events."""

from __future__ import annotations

import time
from typing import Any

from .models import Position

_DIVIDER = "━━━━━━━━━━━━━━━━━━━━"
_REASON_LABELS = {
    "horizon": ("⏰", "Horizon mark"),
    "write_off": ("⚠️", "Stale mark · write-off"),
    "stop_loss": ("🛑", "Stop loss"),
    "stop": ("🔌", "Shutdown"),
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
