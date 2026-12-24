"""Jupiter quote handling and direct-pool shadow measurements."""

from __future__ import annotations

from .shared import (
    WSOL_MINT,
    asyncio,
    direct_buy_quote,
    direct_sell_quote,
    quote_return,
    route_plan_summary,
    snapshot_from_event,
    time,
)
from .storage import append_jsonl


class QuoteHandlingMixin:
    """Jupiter quote handling and direct-pool shadow measurements."""

    def _schedule_quote(self, coro: Any) -> asyncio.Task:
        """Spawn and track a background Jupiter quote task."""
        task = asyncio.create_task(coro)
        self.quote_tasks.add(task)
        task.add_done_callback(self.quote_tasks.discard)
        return task

    def _primary_quote_enter(self) -> None:
        """Mark one primary paper/live quote operation as active."""
        self._primary_quote_depth = (
            int(getattr(self, "_primary_quote_depth", 0)) + 1
        )

    def _primary_quote_exit(self) -> None:
        """Release one active primary quote operation marker."""
        self._primary_quote_depth = max(
            0, int(getattr(self, "_primary_quote_depth", 0)) - 1
        )

    async def _run_primary_quote(self, awaitable: Any) -> Any:
        """Await a primary quote operation while advertising its priority."""
        self._primary_quote_enter()
        try:
            return await awaitable
        finally:
            self._primary_quote_exit()

    def _primary_quote_busy(self) -> bool:
        """True while a primary entry/round-trip/exit quote is active."""
        if int(getattr(self, "_primary_quote_depth", 0)) > 0:
            return True
        inflight = getattr(self, "quote_inflight", None)
        return bool(inflight)
    def _append_quote(self, row: dict[str, Any]) -> None:
        """Append one compact quote audit row to quotes.jsonl."""
        append_jsonl(self.quotes_path, row)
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
        append_jsonl(self.marks_path, row)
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
                self._exit_deadline(position),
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
    def _record_quote_metrics(self, elapsed_ms: float | None) -> None:
        """Record one quote latency sample for local performance reporting."""
        metrics = getattr(self, "metrics", None)
        if metrics is not None and elapsed_ms is not None:
            metrics.observe("quote_latency_ms", float(elapsed_ms))
            metrics.increment("quotes_total")

    async def _quote_entry_impl(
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
    async def _quote_entry(
        self,
        mint: str,
        entry_ts: int,
        notional_sol: float,
        pool_id: str = "",
        pool_fee_rate: float | None = None,
    ) -> dict[str, Any]:
        """Run the primary entry quote under the observation priority marker."""
        return await self._run_primary_quote(
            self._quote_entry_impl(
                mint,
                entry_ts,
                notional_sol,
                pool_id=pool_id,
                pool_fee_rate=pool_fee_rate,
            )
        )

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
    async def _quote_roundtrip_impl(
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
            self._exit_deadline(position),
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
    async def _quote_roundtrip(
        self, position: Position, entry_row: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Run the primary round-trip quote under the priority marker."""
        return await self._run_primary_quote(
            self._quote_roundtrip_impl(position, entry_row)
        )

    async def _quote_exit_impl(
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
            self._exit_deadline(position),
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
                    "source": getattr(quote, "source", None),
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
        self._record_quote_metrics(row.get("ms"))
        self._append_quote(row)
        self._direct_snapshots.pop(position.mint, None)
        self._direct_locked_snapshots.pop(position.mint, None)
        return row

    async def _quote_exit(
        self, position: Position, trade: dict[str, Any]
    ) -> dict[str, Any]:
        """Run the primary exit quote under the observation priority marker."""
        return await self._run_primary_quote(
            self._quote_exit_impl(position, trade)
        )
