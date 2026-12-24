"""Live Solana execution, reconciliation, close and ATA reclaim paths."""

from __future__ import annotations

from .shared import (
    ATA_RENT_SOL,
    Any,
    FillQuote,
    LOGGER,
    LiveExecutionError,
    LiveFill,
    NETWORK_FEE_SOL,
    Position,
    RETURN_CAP,
    _DIVIDER,
    _mint_short,
    asyncio,
    format_close_message,
    format_open_message,
    time,
    route_plan_summary,
    slippage_ladder,
)
from .storage import read_jsonl


class LiveExecutionMixin:
    """Live Solana execution, reconciliation, close and ATA reclaim paths."""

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
            if not self.feed_health.healthy:
                rejection = "feed_unhealthy"
                break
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
                # An unindexed pool or a route that still points at the
                # completed bonding curve can become quotable inside the entry
                # window. A guard rejection or a terminal order error is
                # definitive: retrying just burns quotes or stays broken.
                if exc.reason not in {
                    "quote_not_ready",
                    "quote_no_route",
                    "live_route_not_migrated",
                }:
                    break
                not_ready += 1
                if not_ready > self.config.entry_quote_not_ready_retries:
                    # v8-firstquote: do not chase a mint the router cannot
                    # quote at the print. The pending is dropped so the next
                    # print cannot restart the loop.
                    skip_reason = (
                        "entry_quote_not_ready"
                        if exc.reason == "quote_not_ready"
                        else exc.reason
                    )
                    self.skips[skip_reason] += 1
                    self.pending.pop(pending.mint, None)
                    self.quote_inflight.discard(pending.mint)
                    LOGGER.info(
                        "live entry quote not ready for %s (%s); candidate dropped",
                        pending.mint,
                        exc.reason,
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
                        self.skips["entry_quote_cancelled"] += 1
                        break
                    if not self.feed_health.healthy:
                        rejection = "feed_unhealthy"
                        break
                    # Mark the entry in flight before the first await that
                    # signs or broadcasts. The 250 ms tick loop must not expire
                    # a pending whose buy may already have landed.
                    pending.in_flight = True
                    failure: dict[str, str] = {}
                    try:
                        fill = await self._execute_live_prepared(
                            prepared,
                            action="entry",
                            mint=pending.mint,
                            pending=pending,
                            signal_ts=entry_ts,
                            signal_px=entry_px,
                            entry_quote_attempts=attempts,
                            failure_out=failure,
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
                    elif failure.get("reason"):
                        # A definitive failed broadcast is journaled and is not
                        # ambiguous, but the entry is consumed: report the real
                        # failure reason instead of a generic quote miss.
                        rejection = failure["reason"]
                    break
                if rejection in {
                    "entry_quote_impact",
                    "entry_quote_price_gap",
                    "entry_quote_premium_cap",
                    "entry_quote_invalid",
                    "live_insufficient_balance",
                    "live_daily_loss_cap",
                }:
                    break
            if self.pending.get(pending.mint) is not pending:
                break
            if int(time.time() * 1000) >= pending.expires_ts:
                break
            await asyncio.sleep(self.config.live_entry_retry_s)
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
    def _apply_chain_deltas(
        self,
        fill: LiveFill,
        prepared: PreparedOrder | None,
        deltas: dict[str, float | int],
    ) -> None:
        """Reconcile a confirmed fill's swap value and size from its receipt.

        ``/execute`` reports route input/output totals, which can omit a direct
        SOL transfer included in the same wallet transaction. The taker's
        confirmed lamport and token deltas are the wallet truth: strip cluster
        fee, Jito tip and net token-account rent to get the swap value.
        """
        if prepared is None or prepared.side not in ("buy", "sell"):
            return
        raw_tokens = deltas.get("token_delta")
        if raw_tokens is None:
            return
        token_delta = int(raw_tokens)
        if prepared.side == "buy":
            if token_delta <= 0:
                return
            size = token_delta / (10**prepared.token_decimals)
            expected_size = prepared.out_amount / (10**prepared.token_decimals)
            value_sol = max(
                0.0,
                -float(deltas.get("sol_delta") or 0.0)
                - float(deltas.get("fee_sol") or 0.0)
                - float(deltas.get("tip_sol") or 0.0)
                - float(deltas.get("rent_sol") or 0.0),
            )
            in_amount = int(round(value_sol * 1_000_000_000))
            out_amount = abs(token_delta)
        else:
            if token_delta >= 0:
                return
            size = abs(token_delta) / (10**prepared.token_decimals)
            expected_size = prepared.in_amount / (10**prepared.token_decimals)
            value_sol = max(
                0.0,
                float(deltas.get("sol_delta") or 0.0)
                + float(deltas.get("fee_sol") or 0.0)
                + float(deltas.get("tip_sol") or 0.0)
                + float(deltas.get("rent_sol") or 0.0),
            )
            in_amount = abs(token_delta)
            out_amount = int(round(value_sol * 1_000_000_000))
        if size <= 0 or value_sol <= 0:
            return
        fill.size = size
        fill.value_sol = value_sol
        fill.price_sol = value_sol / size
        fill.quote.price_sol = fill.price_sol
        fill.quote.in_amount = in_amount
        fill.quote.out_amount = out_amount
        fill.quote.raw["confirmed_deltas"] = dict(deltas)
        if expected_size > 0:
            fill.fill_ratio = size / expected_size

    async def _attach_fee(
        self,
        fill: LiveFill,
        mint: str,
        *,
        prepared: PreparedOrder | None = None,
    ) -> LiveFill:
        """Attach executed fee, token-account rent and chain swap value.

        One ``getTransaction`` call yields all three. A configured Jito tip is
        a transfer instruction, so ``meta.fee`` does not include it; add it
        once. Rent is signed: positive when a token account was created (SOL
        locked), negative when one was closed (refunded). With ``prepared``,
        the fill's value and size are also reconciled against the confirmed
        wallet deltas, catching any direct SOL transfer omitted by ``/execute``.
        If the transaction cannot be read, the fee falls back to a best-effort
        lookup and rent stays unknown rather than being guessed.
        """
        if self.live is None or not fill.signature:
            return fill
        if fill.fee_known and fill.rent_known:
            return fill
        tip = self._effective_jito_tip_lamports() / 1_000_000_000
        try:
            deltas = await self.live.transaction_deltas(fill.signature, mint)
            if deltas is not None and "fee_sol" in deltas:
                self._apply_chain_deltas(fill, prepared, deltas)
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
        signal_ts: int | None = None,
        signal_px: float | None = None,
        entry_quote_attempts: int | None = None,
        failure_out: dict[str, str] | None = None,
    ) -> LiveFill | None:
        """Execute a prepared order with intent journaling, reconciliation and accounting."""
        if self.live is None:
            return None
        # Entries are feed-gated twice: before signing (here) and again inside
        # the pre-broadcast journal hook. Exits are never gated: a feed incident
        # must not prevent selling an open live position.
        if action == "entry" and not self.feed_health.healthy:
            self.skips["live_entry_feed_unhealthy"] += 1
            LOGGER.warning(
                "live entry blocked for %s: feed unhealthy (%s)",
                mint,
                self.feed_health.reason,
            )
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
            if action == "entry" and not self.feed_health.healthy:
                self.skips["live_entry_feed_unhealthy"] += 1
                LOGGER.warning(
                    "live entry broadcast blocked for %s: feed unhealthy (%s)",
                    mint,
                    self.feed_health.reason,
                )
                raise LiveExecutionError(
                    "feed_unhealthy",
                    "feed became unhealthy before broadcast",
                )
            broadcast["signature"] = signature
            try:
                await self._journal_broadcast(order, signed, signature)
            except Exception as exc:  # noqa: BLE001 - do not broadcast blind
                raise LiveExecutionError(
                    "live_journal_failed",
                    f"{type(exc).__name__}: {exc}",
                ) from exc
            broadcast_started = True

        journal_metadata: dict[str, Any] = {}
        if pending is not None:
            journal_metadata.update(
                {
                    "trigger_ts": pending.trigger_ts,
                    "liquidity_sol": pending.liquidity_sol,
                    "pool": pending.pool,
                    "mcap_sol": pending.mcap_sol,
                    "quote_mint": pending.quote_mint,
                    "pool_id": pending.pool_id,
                    "pool_fee_rate": pending.pool_fee_rate,
                    "entry_notional_sol": pending.accepted_notional_sol,
                    "entry_pool_id": pending.accepted_pool_id,
                    "entry_pool_locked": pending.accepted_pool_locked,
                }
            )
        if signal_ts is not None:
            journal_metadata["signal_ts"] = signal_ts
        if signal_px is not None:
            journal_metadata["signal_px"] = signal_px
        if entry_quote_attempts is not None:
            journal_metadata["entry_quote_attempts"] = entry_quote_attempts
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
            "slippage_bps": prepared.slippage_bps,
            "router": prepared.router,
            "route_plan": route_plan_summary(prepared.raw),
            "prepared_at": prepared.quoted_at_ms,
            "at": int(time.time() * 1000),
        }
        prepared_row.update(journal_metadata)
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
        execute_started = time.perf_counter()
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

        execute_elapsed_ms = (time.perf_counter() - execute_started) * 1000.0
        metrics = getattr(self, "metrics", None)
        if metrics is not None:
            metrics.observe("execute_total_ms", execute_elapsed_ms)
            if fill is not None:
                if fill.sign_ms is not None:
                    metrics.observe("sign_latency_ms", float(fill.sign_ms))
                if fill.broadcast_ms is not None:
                    metrics.observe("broadcast_latency_ms", float(fill.broadcast_ms))
                accounted = float(fill.sign_ms or 0) + float(fill.broadcast_ms or 0)
                metrics.observe(
                    "confirmation_latency_ms", max(0.0, execute_elapsed_ms - accounted)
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
                            recovered, prepared.mint, prepared=prepared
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
                        metadata=journal_metadata,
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
                        "detail": str(exc)[:500],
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
                detail = str(exc)[:500]
                if failure_out is not None:
                    failure_out["reason"] = exc.reason
                    failure_out["detail"] = detail
                    failure_out["state"] = state
                LOGGER.warning(
                    "live %s failed for %s (%s): %s",
                    action,
                    mint,
                    exc.reason,
                    detail,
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
            fill = await self._attach_fee(
                fill, prepared.mint, prepared=prepared
            )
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
                metadata=journal_metadata,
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
        metadata: dict[str, Any] | None = None,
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
        if action == "entry":
            row["entry_impact_pct"] = fill.quote.price_impact_pct
        if metadata:
            row.update(metadata)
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
                {
                    "ok": True,
                    "ms": fill.quote.latency_ms,
                    "router": fill.quote.router or "jupiter",
                    "slippage_bps": fill.quote.slippage_bps,
                    "price_impact_pct": fill.quote.price_impact_pct,
                    "source": fill.quote.source,
                },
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
    def _live_exit_blocked(self) -> bool:
        """True when an unresolved broadcast or unreadable journal blocks exits."""
        reason = self.live_blocked_reason or ""
        return reason.startswith("unresolved_") or reason == "intents_unreadable"
    def _live_stop_loss_due(self, position: Position, now_ms: int) -> bool:
        """Return True when a fresh mark has breached the live stop-loss.

        Only feed marks received within ``freshness_ms`` can trigger: a stale
        mark is not evidence of the current price. The cutoff is the executed
        entry price, so entry slippage is part of the position's own baseline.
        """
        pct = self.config.live_stop_loss_pct
        if pct <= 0 or position.entry_px <= 0:
            return False
        if now_ms - position.last_ts > self.config.freshness_ms:
            return False
        return position.last_px <= position.entry_px * (1.0 - pct)
    def _latch_live_exit(
        self, position: Position, reason: str, now_ms: int
    ) -> None:
        """Record a latched live exit trigger so retries survive a rebound."""
        if position.exit_trigger_ts is not None:
            return
        position.exit_trigger_ts = now_ms
        position.exit_trigger_reason = reason
        try:
            self.persist_state()
        except Exception as exc:  # noqa: BLE001 - exit must still proceed
            LOGGER.warning(
                "live exit trigger persist failed for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
        LOGGER.warning(
            "live exit trigger %s for %s px=%.9g entry=%.9g stop_loss=%.2f%%",
            reason,
            position.mint,
            position.last_px,
            position.entry_px,
            self.config.live_stop_loss_pct * 100.0,
        )
    def _schedule_startup_live_exits(self, now_ms: int) -> None:
        """Schedule live exits due at startup.

        A latched exit trigger (for example a stop-loss persisted before a
        crash) must still run even if the horizon has not elapsed. Otherwise
        only positions whose horizon already passed are scheduled.
        """
        for position in list(self.positions.values()):
            if position.exit_trigger_ts is not None:
                self._schedule_live_close(
                    position,
                    reason=position.exit_trigger_reason or "horizon",
                )
            elif self._exit_deadline(position) <= now_ms:
                self._schedule_live_close(position)
    def _schedule_live_close(
        self, position: Position, reason: str = "horizon"
    ) -> None:
        """Schedule a bounded live exit attempt when due and not already in flight."""
        if position.mint in self._live_close_tasks:
            return
        if self._live_exit_blocked():
            # A previous exit broadcast may have landed, or the intent journal
            # cannot be verified. Let the operator reconcile the wallet rather
            # than risk selling twice.
            return
        now_ms = int(time.time() * 1000)
        retry_s = self.config.live_close_retry_s
        if (
            position.exit_last_failure_reason
            and self.config.live_exit_retry_s > 0
        ):
            retry_s = self.config.live_exit_retry_s
        if (
            now_ms - position.exit_last_attempt_ms
            < retry_s * 1000
        ):
            return
        self._live_close_tasks.add(position.mint)
        task = asyncio.create_task(self._close_live(position, reason=reason))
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
    def _next_live_exit_slippage(self, position: Position) -> int | None:
        """Return the next ladder rung for a failed exit, if escalation is on."""
        if not self.config.live_exit_slippage_escalation:
            return None
        ladder = slippage_ladder(
            self.config.live_slippage_bps,
            self.config.live_max_slippage_bps,
        )
        if not ladder:
            return None
        current = (
            int(position.exit_slippage_bps)
            if position.exit_slippage_bps is not None
            else int(self.config.live_slippage_bps)
        )
        if current not in ladder:
            # A persisted rung outside the frozen ladder (for example after a
            # manual config edit) moves to the widest allowed rung.
            return ladder[-1]
        index = ladder.index(current)
        if index >= len(ladder) - 1:
            return ladder[-1]
        return ladder[index + 1]
    def _note_live_exit_failure(
        self, position: Position, failure: dict[str, str]
    ) -> None:
        """Persist a definitive exit failure and widen the next exit quote."""
        reason = failure.get("reason")
        position.exit_last_failure_reason = reason
        escalated = self._next_live_exit_slippage(position)
        if escalated is not None:
            position.exit_slippage_bps = escalated
        try:
            self.persist_state()
        except Exception as exc:  # noqa: BLE001 - exit state best effort
            LOGGER.warning(
                "live exit failure persist failed for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
        LOGGER.warning(
            "live exit failure for %s (%s): %s; next slippage=%s bps retry=%s s",
            position.mint,
            reason,
            (failure.get("detail") or "")[:160],
            (
                position.exit_slippage_bps
                if position.exit_slippage_bps is not None
                else self.config.live_slippage_bps
            ),
            (
                self.config.live_exit_retry_s
                if self.config.live_exit_retry_s > 0
                else self.config.live_close_retry_s
            ),
        )
    def _clear_live_exit_failure(self, position: Position) -> None:
        """Drop fast-retry state after an attempt that was not definitive."""
        if position.exit_last_failure_reason is None:
            return
        position.exit_last_failure_reason = None
        try:
            self.persist_state()
        except Exception as exc:  # noqa: BLE001 - exit state best effort
            LOGGER.warning(
                "live exit failure clear persist failed for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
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
                self._clear_live_exit_failure(position)
                return
            except Exception as exc:  # noqa: BLE001 - position stays on book
                LOGGER.warning(
                    "live exit balance check failed for %s unexpectedly: "
                    "%s: %s",
                    position.mint,
                    type(exc).__name__,
                    exc,
                )
                self._clear_live_exit_failure(position)
                return
        if not raw_amount:
            self.skips["live_exit_no_amount"] += 1
            LOGGER.error(
                "live exit has no token amount for %s; position kept",
                position.mint,
            )
            self._clear_live_exit_failure(position)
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
            self._clear_live_exit_failure(position)
            return
        try:
            prepared = await self.live.prepare_sell_raw(
                position.mint,
                raw_units,
                slippage_bps=position.exit_slippage_bps,
            )
        except LiveExecutionError as exc:
            self.skips["live_exit_prepare_failed"] += 1
            LOGGER.warning(
                "live exit prepare failed for %s (%s)",
                position.mint,
                exc.reason,
            )
            self._clear_live_exit_failure(position)
            return
        except Exception as exc:  # noqa: BLE001 - keep position, retry later
            self.skips["live_exit_prepare_failed"] += 1
            LOGGER.warning(
                "live exit prepare failed unexpectedly for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
            self._clear_live_exit_failure(position)
            return
        failure: dict[str, str] = {}
        try:
            fill = await self._execute_live_prepared(
                prepared,
                action="exit",
                mint=position.mint,
                failure_out=failure,
            )
        except Exception as exc:  # noqa: BLE001 - exit task must not crash
            self.skips["live_exit_execute_failed"] += 1
            LOGGER.error(
                "live exit execution failed unexpectedly for %s: %s: %s",
                position.mint,
                type(exc).__name__,
                exc,
            )
            self._clear_live_exit_failure(position)
            return
        if fill is None:
            if failure.get("reason"):
                self._note_live_exit_failure(position, failure)
            else:
                self._clear_live_exit_failure(position)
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

        A crash between the sell and the reclaim leaves the ATA open, and a
        failed/unconfirmed reclaim leaves the rent locked. On the next start
        the flag re-queues those mints, skipping only a confirmed close, a
        terminal skip (``already_closed``/``not_empty``) or a mint that is
        still an open position. The close itself re-checks the balance.
        """
        if not self.config.live_reclaim_ata_rent:
            return []
        latest: dict[str, dict[str, Any]] = {}
        if self.intents_path.exists():
            try:
                rows = list(read_jsonl(self.intents_path))
            except OSError:
                rows = []
            for row in rows:
                event = row.get("event")
                mint = str(row.get("mint") or "")
                if not mint:
                    continue
                if event in (
                    "ata_closed",
                    "ata_close_skipped",
                    "ata_close_failed",
                ):
                    latest[mint] = row
        done: set[str] = set()
        for mint, row in latest.items():
            event = row.get("event")
            state = row.get("state")
            # Failed/unconfirmed rows stay pending so a restart retries the
            # reclaim; only a confirmed close or a deliberate skip is terminal.
            if event == "ata_closed":
                done.add(mint)
            elif event == "ata_close_skipped" and state in (
                None,
                "already_closed",
                "not_empty",
            ):
                done.add(mint)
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
            reason = str(getattr(exc, "reason", "") or type(exc).__name__)
            detail = str(exc) or reason
            LOGGER.warning(
                "ata reclaim failed for %s (%s): %s", mint, reason, detail
            )
            try:
                self._append_intent(
                    {
                        "event": "ata_close_failed",
                        "mint": mint,
                        "state": "failed",
                        "signature": None,
                        "slot": None,
                        "fee_sol": None,
                        "refund_sol": None,
                        "net_sol": None,
                        "refund_known": False,
                        "reason": reason,
                        "detail": detail[:500],
                        "attempts": 0,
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
        if result.state == "closed":
            event = "ata_closed"
        elif result.state in ("already_closed", "not_empty"):
            event = "ata_close_skipped"
        else:
            event = "ata_close_failed"
        row = {
            "event": event,
            "mint": mint,
            "state": result.state,
            "signature": result.signature,
            "slot": result.slot,
            "fee_sol": result.fee_sol,
            "refund_sol": result.refund_sol,
            "net_sol": result.net_sol,
            "refund_known": result.refund_sol is not None,
            "reason": result.reason,
            "detail": result.detail,
            "attempts": result.attempts,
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
        if self._live_exit_blocked():
            LOGGER.warning(
                "live stop: %s; positions kept for operator reconciliation",
                self.live_blocked_reason,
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
        update_balance: bool = True,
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
        if update_balance and self._live_balance is not None:
            # Rent is signed: a negative exit_rent is a refund, so subtracting
            # it credits the wallet. Startup recovery skips this: the balance
            # read before load_state already includes the recovered sale.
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
