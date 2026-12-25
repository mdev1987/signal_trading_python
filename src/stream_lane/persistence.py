"""Persistence, locking, resume recovery and summary writing."""

from __future__ import annotations

from .shared import (
    LIVE_STRATEGY_KEYS,
    LOGGER,
    LiveExecutionError,
    Position,
    STRATEGY_KEYS,
    _sha256,
    asdict,
    contextlib,
    fcntl,
    json,
    math,
    os,
    pick_exit_price,
    time,
)
from .storage import append_jsonl, atomic_write_json, read_jsonl


class PersistenceMixin:
    """Persistence, locking, resume recovery and summary writing."""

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

    @property
    def execution_trades_path(self) -> Path:
        """Return the path to execution.jsonl closed-trade observations."""
        return self.config.run_dir / "execution.jsonl"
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
        append_jsonl(self.intents_path, row, durable=True)
    def _intent_key(self, row: dict[str, Any]) -> str:
        """Return the stable deduplication key for a live intent row."""
        return str(
            row.get("intent_id")
            or row.get("request_id")
            or row.get("signature")
            or f"{row.get('mint')}:{row.get('prepared_at')}"
        )
    def _position_from_confirmed_entry(
        self, mint: str, row: dict[str, Any]
    ) -> Position | None:
        """Rebuild an open live position from one confirmed entry intent row."""
        signature = row.get("signature")
        if any(
            trade.get("entry_signature") == signature
            for trade in self.trades
        ):
            return None
        value_sol = float(row.get("value_sol") or 0.0)
        price_sol = float(row.get("price_sol") or 0.0)
        if value_sol <= 0 or price_sol <= 0:
            return None
        at = int(row.get("at") or time.time() * 1000)
        trigger_ts = int(row.get("trigger_ts") or at)
        entry_notional = row.get("entry_notional_sol")
        pool_fee = row.get("pool_fee_rate")
        mcap = row.get("mcap_sol")
        entry_impact = row.get("entry_impact_pct")
        signal_ts = row.get("signal_ts")
        signal_px = row.get("signal_px")
        entry_pool_locked = row.get("entry_pool_locked")
        position = Position(
            mint=mint,
            trigger_ts=trigger_ts,
            entry_ts=at,
            entry_px=price_sol,
            notional_sol=value_sol,
            liquidity_sol=float(row.get("liquidity_sol") or 0.0),
            pool=str(row.get("pool") or ""),
            mcap_sol=(float(mcap) if mcap is not None else None),
            delay_ms=at - trigger_ts,
            last_px=price_sol,
            last_ts=at,
            quote_mint=str(row.get("quote_mint") or ""),
            entry_out_amount=(
                int(row["out_amount"]) if row.get("out_amount") else None
            ),
            entry_notional_sol=(
                float(entry_notional) if entry_notional is not None else None
            ),
            entry_impact_pct=(
                float(entry_impact) if entry_impact is not None else None
            ),
            entry_quote_attempts=int(row.get("entry_quote_attempts") or 1),
            live=True,
            signal_ts=(
                int(signal_ts) if signal_ts is not None else trigger_ts
            ),
            signal_px=(
                float(signal_px) if signal_px is not None else price_sol
            ),
            entry_value_sol=value_sol,
            entry_signature=signature,
            entry_fee_sol=float(row.get("fee_sol") or 0.0),
            entry_fee_known=bool(row.get("fee_known")),
            entry_rent_sol=float(row.get("rent_sol") or 0.0),
            entry_rent_known=bool(row.get("rent_known")),
            entry_sign_ms=row.get("sign_ms"),
            entry_broadcast_ms=row.get("broadcast_ms"),
            entry_fill_ratio=row.get("fill_ratio"),
            pool_id=str(row.get("pool_id") or ""),
            pool_fee_rate=(float(pool_fee) if pool_fee is not None else None),
            entry_pool_id=str(row.get("entry_pool_id") or ""),
            entry_pool_locked=(
                bool(entry_pool_locked)
                if entry_pool_locked is not None
                else None
            ),
        )
        if position.entry_pool_locked:
            self._seed_locked_marks(position, position.entry_ts, position.entry_px)
        return position
    def _record_confirmed_exit_recovery(
        self, position: Position, row: dict[str, Any]
    ) -> bool:
        """Book a confirmed exit journal row, without touching the live balance."""
        exit_at = int(row.get("at") or 0)
        value_sol = float(row.get("value_sol") or 0.0)
        if value_sol <= 0:
            return False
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
            update_balance=False,
        )
        return True
    def recover_live_intents(self) -> None:
        """Reconcile the intent journal before any new entry.

        A ``broadcast`` or ``unknown`` intent with no terminal row cannot be
        retried safely: the transaction may already be on chain. A
        ``confirmed`` exit means the position was sold even if the process died
        before appending the trade, so it is recorded here. A confirmed entry
        followed by its confirmed exit can be booked as one closed trade even
        if state.json had not yet been updated. Entries stay blocked until an
        operator resolves any remaining unknown.
        """
        if not self.intents_path.exists():
            return
        latest: dict[str, str] = {}
        prepared_rows: dict[str, dict[str, Any]] = {}
        confirmed_exits: dict[str, dict[str, Any]] = {}
        confirmed_entries: dict[str, dict[str, Any]] = {}
        try:
            rows = list(read_jsonl(self.intents_path))
        except OSError as exc:
            self.live_blocked_reason = "intents_unreadable"
            LOGGER.error("live intents unreadable: %s", exc)
            return
        for row in rows:
            key = self._intent_key(row)
            event = str(row.get("event") or "")
            latest[key] = event
            if event == "prepared":
                prepared_rows[key] = row
                continue
            if (
                event == "confirmed"
                and row.get("action") == "exit"
                and row.get("mint")
            ):
                merged = dict(prepared_rows.get(key) or {})
                merged.update(row)
                confirmed_exits[str(row["mint"])] = merged
            elif (
                event == "confirmed"
                and row.get("action") == "entry"
                and row.get("mint")
            ):
                merged = dict(prepared_rows.get(key) or {})
                merged.update(row)
                confirmed_entries[str(row["mint"])] = merged
        malformed: set[str] = set()
        for mint, row in confirmed_exits.items():
            try:
                exit_at = int(row.get("at") or 0)
                exit_value = float(row.get("value_sol") or 0.0)
                float(row.get("price_sol") or 0.0)
                float(row.get("fee_sol") or 0.0)
                float(row.get("rent_sol") or 0.0)
            except (TypeError, ValueError, OverflowError) as exc:
                malformed.add(mint)
                LOGGER.error(
                    "malformed confirmed exit intent for %s: %s", mint, exc
                )
                continue
            position = self.positions.get(mint)
            if position is None:
                # The process may have died after the entry confirmed and even
                # after its exit confirmed, before state.json was updated.
                entry_row = confirmed_entries.get(mint)
                if entry_row is None:
                    continue
                try:
                    entry_at = int(entry_row.get("at") or 0)
                except (TypeError, ValueError, OverflowError) as exc:
                    malformed.add(mint)
                    LOGGER.error(
                        "malformed confirmed entry intent for %s: %s",
                        mint,
                        exc,
                    )
                    continue
                if exit_at and exit_at < entry_at:
                    continue
                if exit_value <= 0:
                    continue
                try:
                    recovered = self._position_from_confirmed_entry(
                        mint, entry_row
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    malformed.add(mint)
                    LOGGER.error(
                        "malformed confirmed entry intent for %s: %s",
                        mint,
                        exc,
                    )
                    continue
                if recovered is None:
                    continue
                if self._record_confirmed_exit_recovery(recovered, row):
                    LOGGER.warning(
                        "recovered confirmed live entry+exit for %s", mint
                    )
                continue
            if exit_at and exit_at < position.entry_ts:
                # An older exit for the same mint must not close a newer entry.
                continue
            self._record_confirmed_exit_recovery(position, row)
        for mint, row in confirmed_entries.items():
            if mint in self.positions:
                continue
            try:
                exit_row = confirmed_exits.get(mint)
                if exit_row is not None:
                    entry_at = int(row.get("at") or 0)
                    exit_at = int(exit_row.get("at") or 0)
                    if (
                        exit_at >= entry_at
                        and float(exit_row.get("value_sol") or 0.0) > 0
                    ):
                        continue
                position = self._position_from_confirmed_entry(mint, row)
                if position is None:
                    continue
            except (TypeError, ValueError, OverflowError) as exc:
                malformed.add(mint)
                LOGGER.error(
                    "malformed confirmed entry intent for %s: %s", mint, exc
                )
                continue
            self.positions[mint] = position
            self.prints[mint].append((position.entry_ts, position.entry_px))
            if position.entry_pool_locked:
                self.locked_prints[mint].append(
                    (position.entry_ts, position.entry_px)
                )
            self.live_blocked_reason = (
                self.live_blocked_reason or "resumed_open_position"
            )
            LOGGER.warning(
                "recovered confirmed live entry for %s; it will be sold", mint
            )
        if malformed:
            self.live_blocked_reason = "unresolved_intents_malformed"
            LOGGER.error(
                "live entries and exits blocked: %d malformed confirmed "
                "intent(s): %s",
                len(malformed),
                ", ".join(sorted(malformed)[:3]),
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
            "live_exclude_routers": list(config.exclude_routers),
            "live_exclude_dexes": list(config.exclude_dex_labels),
            "live_allowed_route_labels": list(config.allowed_route_labels),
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
            self.execution_trades_path,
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
            except (OSError, ValueError):
                return True
            if not isinstance(summary, dict):
                return True
            stats = summary.get("stats") or {}
            if not isinstance(stats, dict):
                return True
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
                skips = stats.get("skips") or {}
                if isinstance(skips, dict) and any(
                    int(count or 0) > 0 for count in skips.values()
                ):
                    return True
                if float(stats.get("filter_credits_spent") or 0) > 0:
                    return True
                if int(stats.get("cabalspy_calls") or 0) > 0:
                    return True
                for key in ("quotes_ok", "quotes_failed"):
                    counts = stats.get(key) or {}
                    if isinstance(counts, dict) and any(
                        int(count or 0) > 0 for count in counts.values()
                    ):
                        return True
            except (TypeError, ValueError):
                return True
        return False
    def _merge_persisted_counters(self, stats: Any) -> None:
        """Merge monotonic counters from a persisted stats snapshot."""
        if not isinstance(stats, dict):
            return
        accepted = stats.get("first_print_accepted")
        try:
            if accepted is not None:
                self.first_print_accepted = max(
                    self.first_print_accepted, int(accepted)
                )
        except (TypeError, ValueError):
            pass
        skips = stats.get("skips") or {}
        if isinstance(skips, dict):
            for reason, count in skips.items():
                try:
                    value = int(count)
                except (TypeError, ValueError):
                    continue
                key = str(reason)
                if value > self.skips.get(key, 0):
                    self.skips[key] = value
        for source_key, target in (
            ("quotes_ok", self.quote_ok),
            ("quotes_failed", self.quote_errors),
        ):
            counts = stats.get(source_key) or {}
            if not isinstance(counts, dict):
                continue
            for kind, count in counts.items():
                try:
                    value = int(count)
                except (TypeError, ValueError):
                    continue
                key = str(kind)
                if value > target.get(key, 0):
                    target[key] = value
    def _restore_counters_from_summary(self) -> None:
        """Recover cumulative counters from ``summary.json``.

        ``state.json`` is written on lifecycle events and every summary tick,
        so the two can disagree after a hard kill. Counters only grow, so the
        larger value is the safe one.
        """
        if not self.summary_path.exists():
            return
        try:
            summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(summary, dict):
            return
        self._merge_persisted_counters(summary.get("stats") or {})
    def load_state(self, now_ms: int | None = None) -> None:
        """Load trades, quote counters and persisted state, restoring live/paper positions."""
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            for trade in read_jsonl(self.trades_path):
                mint = trade.get("mint")
                try:
                    entry_ts = int(trade.get("entry_ts", 0))
                except (TypeError, ValueError, OverflowError):
                    LOGGER.warning(
                        "skipping trades.jsonl row with invalid entry_ts"
                    )
                    continue
                if not isinstance(mint, str) or not mint:
                    LOGGER.warning("skipping trades.jsonl row without a mint")
                    continue
                key = (mint, entry_ts)
                if key in self.seen_trades:
                    LOGGER.warning(
                        "skipping duplicate trade row for %s at %s",
                        mint,
                        entry_ts,
                    )
                    continue
                self.trades.append(trade)
                self.seen_trades.add(key)
        except OSError as exc:
            raise SystemExit(
                f"trades.jsonl is unreadable ({exc}); restore it or start a "
                "new --run-dir"
            ) from exc
        try:
            for row in read_jsonl(self.execution_trades_path):
                if isinstance(row, dict):
                    self._remember_execution_row(row)
        except OSError as exc:
            LOGGER.warning("execution.jsonl unreadable: %s", exc)
        try:
            for row in read_jsonl(self.quotes_path):
                kind = row.get("kind")
                if kind not in ("entry", "roundtrip", "exit"):
                    continue
                if row.get("ok"):
                    self.quote_ok[kind] += 1
                else:
                    self.quote_errors[kind] += 1
        except OSError as exc:
            LOGGER.warning("quotes.jsonl unreadable: %s", exc)
        if not self.state_path.exists():
            if self._has_run_history():
                raise SystemExit(
                    "history exists in this run directory but state.json is "
                    "missing; restore the state file or start a new --run-dir"
                )
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("state.json root is not a JSON object")
        except (OSError, ValueError) as exc:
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
        raw_positions = payload.get("positions")
        if raw_positions is None:
            raw_positions = []
        elif not isinstance(raw_positions, list):
            raise SystemExit(
                "state.json positions field is malformed; restore it or start "
                "a new --run-dir"
            )
        self._check_strategy(payload)
        if self.config.execution_aware_paper:
            if payload.get("execution_aware_paper") is not True:
                raise SystemExit(
                    "--execution-aware-paper requires a fresh --run-dir: "
                    "existing state was not produced by this observation "
                    "mode"
                )
            state_delay_sweep = (
                payload.get("execution_entry_delay_sweep") is True
            )
            if (
                bool(self.config.execution_entry_delay_sweep)
                != state_delay_sweep
            ):
                raise SystemExit(
                    "--execution-entry-delay-sweep setting changed for this "
                    "run directory; use a fresh --run-dir (state was "
                    + (
                        "produced with the delay sweep"
                        if state_delay_sweep
                        else "not produced with the delay sweep"
                    )
                    + ")"
                )
            raw_entries = payload.get("execution_entries")
            if isinstance(raw_entries, dict):
                for entry_key, entry in raw_entries.items():
                    if isinstance(entry, dict):
                        self._execution_entries[str(entry_key)] = entry
            raw_pending = payload.get("execution_pending")
            if isinstance(raw_pending, dict):
                for pending_key, job in raw_pending.items():
                    if isinstance(job, dict):
                        self._execution_pending[str(pending_key)] = job
            raw_requests = payload.get("execution_quote_requests")
            if isinstance(raw_requests, dict):
                for request_key, used in raw_requests.items():
                    try:
                        self._execution_quote_requests[str(request_key)] = max(
                            0, int(used)
                        )
                    except (TypeError, ValueError):
                        continue
        if (
            self.config.mode == "live"
            and payload.get("live_blocked_reason") == "wallet_mismatch"
        ):
            # Keep the safety block across a restart until reconciliation
            # confirms the wallet actually matches the ledger again.
            self.wallet_mismatch = True
            self.live_blocked_reason = "wallet_mismatch"
        try:
            self.first_print_accepted = int(
                payload.get("first_print_accepted") or 0
            )
        except (TypeError, ValueError):
            self.first_print_accepted = 0
        skips = payload.get("skips") or {}
        if isinstance(skips, dict):
            for reason, count in skips.items():
                try:
                    self.skips[str(reason)] += int(count)
                except (TypeError, ValueError):
                    continue
        self._merge_persisted_counters(payload.get("stats") or {})
        self._restore_counters_from_summary()
        now = int(time.time() * 1000) if now_ms is None else now_ms
        for raw in raw_positions:
            try:
                if not isinstance(raw, dict):
                    continue
                position = Position(**raw)
            except TypeError:
                continue
            try:
                entry_ts_key = int(position.entry_ts)
            except (TypeError, ValueError, OverflowError):
                LOGGER.warning(
                    "skipping persisted position %s with invalid entry_ts %r",
                    position.mint,
                    position.entry_ts,
                )
                continue
            if (position.mint, entry_ts_key) in self.seen_trades:
                # Crash between the durable trade append and the state.json
                # replace: the closed trade already exists, so restoring the
                # stale open position would resurrect a completed trade (or
                # sell a live position twice).
                LOGGER.warning(
                    "dropping stale position %s at %s already closed in "
                    "trades.jsonl",
                    position.mint,
                    position.entry_ts,
                )
                continue
            self.positions[position.mint] = position
            self.prints[position.mint].append(
                (position.last_ts, position.last_px)
            )
            # Sanitize every restored pool-locked timestamp, not only a
            # missing ``locked_last_*`` pair. Older code could persist marks
            # from before entry or after the holding deadline.
            deadline = self._exit_deadline(position)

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
            if self.config.mode == "live":
                # Never write off a live position: the tokens are on chain.
                # Entries stay blocked until the wallet is flat, whether or
                # not the horizon already elapsed while the process was down.
                self.live_blocked_reason = (
                    self.live_blocked_reason or "resumed_open_position"
                )
            if self._exit_deadline(position) <= now:
                if self.config.mode == "live":
                    # ``run`` schedules the sell after intent recovery.
                    continue
                # A restarted process cannot replay the missed window; close at
                # the last known print, or write off if it is stale.
                deadline = self._exit_deadline(position)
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
        started = time.perf_counter()
        payload = {
            "version": 1,
            "mode": self.config.mode,
            "updated_at": int(time.time() * 1000),
            "live_blocked_reason": self.live_blocked_reason,
            "feed_health": self.feed_health.state,
            "feed_block_reason": self.feed_health.reason,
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
        if self.config.execution_aware_paper:
            payload["execution_aware_paper"] = True
            if self.config.execution_entry_delay_sweep:
                payload["execution_entry_delay_sweep"] = True
            if self._execution_entries:
                payload["execution_entries"] = dict(self._execution_entries)
            if self._execution_pending:
                payload["execution_pending"] = dict(self._execution_pending)
            if self._execution_quote_requests:
                payload["execution_quote_requests"] = dict(
                    self._execution_quote_requests
                )
        atomic_write_json(self.state_path, payload)
        metrics = getattr(self, "metrics", None)
        if metrics is not None:
            metrics.observe(
                "persistence_latency_ms",
                (time.perf_counter() - started) * 1000.0,
            )
    def _append_trade(self, trade: dict[str, Any]) -> None:
        """Append one closed trade once, deduplicated by (mint, entry_ts)."""
        key = (trade["mint"], int(trade["entry_ts"]))
        if key in self.seen_trades:
            return
        # Durable append before mutating in-memory state: a failed write must
        # leave the position open for retry instead of marking the trade as
        # already recorded when it never reached disk.
        append_jsonl(self.trades_path, trade, durable=True)
        self.seen_trades.add(key)
        self.trades.append(trade)
    def write_summary(self, *, force: bool = False) -> None:
        """Persist state and atomically replace summary.json with current config/stats."""
        now = time.monotonic()
        if (
            not force
            and self._last_summary is not None
            and now - self._last_summary < 15.0
        ):
            return
        try:
            # Persist on every summary tick, not only while a position is open.
            # The gate counters live in state.json, and a flat run that only
            # updated summary.json would lose them on the next restart.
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
                    "live_stop_loss_pct": self.config.live_stop_loss_pct,
                    "live_max_entry_premium_pct": (
                        self.config.live_max_entry_premium_pct
                    ),
                    "live_entry_retry_s": self.config.live_entry_retry_s,
                    "live_exit_from_signal": self.config.live_exit_from_signal,
                    "live_exit_retry_s": self.config.live_exit_retry_s,
                    "live_exit_slippage_escalation": (
                        self.config.live_exit_slippage_escalation
                    ),
                },
                "stats": self.stats(),
                "updated_at": int(time.time() * 1000),
            }
            if self.config.execution_aware_paper:
                payload["execution_aware"] = self.execution_summary()
            # Atomic replace: the monitor may read summary.json at any moment
            # and must never see a truncated half-written file.
            atomic_write_json(self.summary_path, payload)
        except BaseException:
            # Invalidate any earlier success, including after a failed forced
            # write, so the next normal tick retries immediately.
            self._last_summary = None
            raise
        # Only advance the throttle after both writes succeed, so a transient
        # disk failure is retried on the next tick instead of waiting 15 s.
        self._last_summary = time.monotonic()
