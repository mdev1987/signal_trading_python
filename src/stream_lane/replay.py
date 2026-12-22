"""Deterministic v8-printcap10 replay-equivalence validation.

This module replays recorded PumpAPI-style events (``migrate``/``buy``/``sell``
JSON objects) through two independent implementations of the frozen
signal-only paper contract:

* the real :class:`~stream_lane.engine.StreamMigrateLane` with external I/O
  disabled (no WebSocket, Jupiter quotes, filters, Telegram or notifications),
* a compact reference reducer that encodes the same frozen entry, mark, exit
  and PnL rules directly.

It exists to catch accidental strategy drift without touching the production
lane. It is validation tooling only: it never runs in the live path and never
changes the strategy fingerprint.

The event loop order matches the archive research replay:

1. ``expire_pending(event_ts)``
2. ``handle_raw(event)``
3. ``close_due(event_ts)``

After the last event, ``close_due(last_ts)`` closes any position whose horizon
has elapsed at the final event timestamp. Pending candidates are not expired
past the final timestamp. Recorded events are expected to contain feed order;
no wall-clock receive-time staleness guard is applied, matching the frozen
research replay.

Run over plain or zstd-compressed JSONL archives (zstd requires the optional
``zstandard`` package)::

    PYTHONPATH=src python -m stream_lane.replay path/to/archive.jsonl
    PYTHONPATH=src python -m stream_lane.replay day/10.jsonl.zst --json

Archive integrity is part of validation: malformed JSON lines and non-object
JSON rows make the command exit non-zero even when strategy outputs match.
``--max-events`` performs a bounded prefix replay whose archive integrity is
always reported as partial (``scan_complete=false``) and which exits non-zero
by default. ``--allow-partial`` permits such a prefix to pass validation when
strategy-equivalent, while archive integrity remains reported partial and
incomplete. Use ``--allow-dirty`` and/or ``--allow-partial`` only for explicit
partial analysis; the output still reports the archive as dirty/incomplete.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import sys
import tempfile
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

from .helpers import _dumps, _loads
from .models import LaneConfig, PendingEntry, Position

# Explicit constants/formulas for the independent reference reducer. Keeping
# these local (not imported from the production helpers) lets equivalence
# checks detect a regression in the shared strategy implementation.
_REFERENCE_WSOL_MINT = "So11111111111111111111111111111111111111112"
_REFERENCE_RETURN_CAP = 9.99


def _reference_to_float(value: Any) -> float | None:
    """Reference numeric parser matching the frozen feed contract."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _reference_canonical_notional(event: dict[str, Any]) -> float | None:
    """Reference SOL notional of one trade print (WSOL quote or conversion)."""
    quote_amount = _reference_to_float(event.get("quoteAmount"))
    quote_mint = event.get("quoteMint")
    quote_price = _reference_to_float(event.get("quotePriceSol"))
    if quote_amount is not None and quote_amount > 0:
        if quote_mint == _REFERENCE_WSOL_MINT:
            return quote_amount
        if quote_price is not None and quote_price > 0:
            return quote_amount * quote_price
    token_amount = _reference_to_float(event.get("tokenAmount"))
    price_sol = _reference_to_float(event.get("priceSol"))
    if token_amount and price_sol:
        return token_amount * price_sol
    return None


def _reference_liquidity_eligible(
    liquidity_sol: float | None,
    pool: str | None,
    *,
    min_liquidity_sol: float,
    allowed_pools: frozenset[str],
) -> bool:
    """Reference migration liquidity and pool-allowlist gate."""
    return (
        liquidity_sol is not None
        and liquidity_sol >= min_liquidity_sol
        and (pool or "") in allowed_pools
    )


def _reference_pick_exit_price(
    prints: Iterable[tuple[int, float]],
    deadline_ms: int,
    *,
    freshness_ms: int,
) -> float | None:
    """Reference latest in-window print, or None when stale/missing."""
    best: tuple[int, float] | None = None
    for ts, px in prints:
        if ts <= deadline_ms and (best is None or ts >= best[0]):
            best = (ts, px)
    if best is None or deadline_ms - best[0] > freshness_ms:
        return None
    return best[1]


def _reference_trade_return(
    entry_px: float,
    exit_px: float | None,
    *,
    fee: float,
    notional_sol: float,
) -> tuple[float, float]:
    """Reference fee/slippage PnL formula for one closed paper trade."""
    if entry_px <= 0:
        raise ValueError("entry_px must be positive")
    if exit_px is None or exit_px <= 0:
        return -1.0, -notional_sol
    ret = min(exit_px / entry_px - 1.0, _REFERENCE_RETURN_CAP)
    pnl = notional_sol * (
        (1.0 + ret) * (1.0 - fee) / (1.0 + fee) - 1.0
    )
    return ret, pnl


# Fields compared between the lane trades and the reference reducer.
TRADE_COMPARE_FIELDS: tuple[str, ...] = (
    "trigger_ts",
    "entry_ts",
    "entry_px",
    "exit_ts",
    "exit_px",
    "return_pct",
    "pnl_sol",
    "liquidity_sol",
    "pool",
    "quote_mint",
    "mcap_sol",
    "delay_ms",
    "exit_reason",
    "entry_notional_sol",
)

OPEN_POSITION_COMPARE_FIELDS: tuple[str, ...] = (
    "trigger_ts",
    "entry_ts",
    "entry_px",
    "notional_sol",
    "liquidity_sol",
    "pool",
    "mcap_sol",
    "delay_ms",
    "quote_mint",
    "entry_notional_sol",
    "last_px",
    "last_ts",
)

PENDING_COMPARE_FIELDS: tuple[str, ...] = (
    "trigger_ts",
    "expires_ts",
    "liquidity_sol",
    "pool",
    "mcap_sol",
    "quote_mint",
)


@dataclass
class ReplaySummary:
    """Normalized replay result for one implementation."""

    messages_seen: int
    migrations_seen: int
    first_print_accepted: int
    skips: dict[str, int]
    trades: list[dict[str, Any]]
    open_positions: list[dict[str, Any]]
    pending: list[dict[str, Any]]
    balance_sol: float


@dataclass
class _RefPending:
    """Pending candidate in the reference reducer."""

    mint: str
    trigger_ts: int
    expires_ts: int
    liquidity_sol: float
    pool: str
    mcap_sol: float | None
    quote_mint: str


@dataclass
class _RefPosition:
    """Open position and mark history in the reference reducer."""

    mint: str
    trigger_ts: int
    entry_ts: int
    entry_px: float
    notional_sol: float
    liquidity_sol: float
    pool: str
    mcap_sol: float | None
    delay_ms: int
    entry_notional_sol: float | None
    quote_mint: str
    prints: list[tuple[int, float]]
    last_px: float
    last_ts: int


class _ReferenceReducer:
    """Independent signal-only reducer of the frozen paper contract."""

    def __init__(self, config: LaneConfig) -> None:
        self.config = config
        self.pending: dict[str, _RefPending] = {}
        self.positions: dict[str, _RefPosition] = {}
        self.trades: list[dict[str, Any]] = []
        self.skips: dict[str, int] = {}
        self.messages_seen = 0
        self.migrations_seen = 0
        self.first_print_accepted = 0

    def _skip(self, reason: str) -> None:
        self.skips[reason] = self.skips.get(reason, 0) + 1

    def handle_event(self, event: Any) -> None:
        """Apply one parsed event using the same event-time rules as the lane."""
        if not isinstance(event, dict):
            return
        self.messages_seen += 1
        action = event.get("action")
        if action == "migrate":
            self._on_migrate(event)
        elif action in ("buy", "sell"):
            self._on_trade(event)

    def _on_migrate(self, event: dict[str, Any]) -> None:
        mint = event.get("mint")
        trigger_ts = event.get("timestamp")
        if not mint or not isinstance(trigger_ts, int):
            return
        self.migrations_seen += 1
        liquidity = _reference_to_float(event.get("quoteInPool"))
        pool = str(event.get("pool") or "")
        quote_mint = event.get("quoteMint")
        mcap = _reference_to_float(event.get("marketCapSol"))
        if quote_mint != _REFERENCE_WSOL_MINT:
            self._skip("non_wsol_quote")
            return
        if not _reference_liquidity_eligible(
            liquidity,
            pool,
            min_liquidity_sol=self.config.min_liquidity_sol,
            allowed_pools=self.config.allowed_pools,
        ):
            self._skip("liquidity_or_pool")
            return
        if mint in self.positions or mint in self.pending:
            self._skip("already_open")
            return
        if len(self.positions) + len(self.pending) >= self.config.max_open:
            self._skip("max_open")
            return
        self.pending[mint] = _RefPending(
            mint=mint,
            trigger_ts=trigger_ts,
            expires_ts=trigger_ts + self.config.entry_window_ms,
            liquidity_sol=float(liquidity or 0.0),
            pool=pool,
            mcap_sol=mcap,
            quote_mint=str(quote_mint),
        )

    def _on_trade(self, event: dict[str, Any]) -> None:
        mint = event.get("mint")
        ts = event.get("timestamp")
        px = _reference_to_float(event.get("priceSol"))
        if not mint or not isinstance(ts, int) or px is None or px <= 0:
            return
        position = self.positions.get(mint)
        if position is not None:
            position.prints.append((ts, px))
            if ts >= position.last_ts:
                position.last_px = px
                position.last_ts = ts
        if event.get("action") != "buy":
            return
        notional = _reference_canonical_notional(event)
        if notional is None:
            return
        pending = self.pending.get(mint)
        if pending is None:
            return
        deadline_ts = pending.trigger_ts + (
            self.config.entry_deadline_ms
            if self.config.entry_deadline_ms > 0
            else self.config.entry_window_ms
        )
        if ts > deadline_ts or ts > pending.expires_ts:
            self._expire(pending)
            return
        if notional < self.config.min_notional_sol:
            return
        if (
            self.config.min_first_print_sol > 0
            and notional < self.config.min_first_print_sol
        ):
            self._skip("first_print_too_small")
            self.pending.pop(mint, None)
            return
        if (
            self.config.max_first_print_sol > 0
            and notional >= self.config.max_first_print_sol
        ):
            self._skip("first_print_too_large")
            self.pending.pop(mint, None)
            return
        self.first_print_accepted += 1
        del self.pending[mint]
        self.positions[mint] = _RefPosition(
            mint=mint,
            trigger_ts=pending.trigger_ts,
            entry_ts=ts,
            entry_px=px,
            notional_sol=self.config.notional_sol,
            liquidity_sol=pending.liquidity_sol,
            pool=pending.pool,
            mcap_sol=pending.mcap_sol,
            delay_ms=ts - pending.trigger_ts,
            entry_notional_sol=notional,
            quote_mint=pending.quote_mint,
            prints=[(ts, px)],
            last_px=px,
            last_ts=ts,
        )

    def _expire(self, pending: _RefPending) -> None:
        if self.pending.pop(pending.mint, None) is pending:
            self._skip("entry_window_expired")

    def expire_pending(self, now_ms: int) -> None:
        """Expire pending candidates whose entry window elapsed."""
        for pending in list(self.pending.values()):
            if now_ms > pending.expires_ts:
                self._expire(pending)

    def close_due(self, now_ms: int) -> None:
        """Close positions whose horizon elapsed at the last in-window print."""
        for position in list(self.positions.values()):
            deadline = position.entry_ts + self.config.horizon_ms
            if now_ms < deadline:
                continue
            exit_px = _reference_pick_exit_price(
                position.prints,
                deadline,
                freshness_ms=self.config.freshness_ms,
            )
            reason = "horizon" if exit_px is not None else "write_off"
            ret, pnl = _reference_trade_return(
                position.entry_px,
                exit_px,
                fee=self.config.fee,
                notional_sol=self.config.notional_sol,
            )
            self.trades.append(
                {
                    "mint": position.mint,
                    "trigger_ts": position.trigger_ts,
                    "entry_ts": position.entry_ts,
                    "entry_px": position.entry_px,
                    "exit_ts": deadline,
                    "exit_px": exit_px,
                    "return_pct": ret,
                    "pnl_sol": pnl,
                    "liquidity_sol": position.liquidity_sol,
                    "pool": position.pool,
                    "quote_mint": position.quote_mint,
                    "mcap_sol": position.mcap_sol,
                    "delay_ms": position.delay_ms,
                    "exit_reason": reason,
                    "entry_notional_sol": position.entry_notional_sol,
                }
            )
            del self.positions[position.mint]

    def balance_sol(self) -> float:
        """Paper cash ledger: starting SOL plus realized PnL minus open notional."""
        realised = sum(float(t["pnl_sol"]) for t in self.trades)
        deployed = len(self.positions) * self.config.notional_sol
        return self.config.starting_sol + realised - deployed

    def summary(self) -> ReplaySummary:
        """Return a normalized snapshot of the reference replay result."""
        return ReplaySummary(
            messages_seen=self.messages_seen,
            migrations_seen=self.migrations_seen,
            first_print_accepted=self.first_print_accepted,
            skips={k: v for k, v in sorted(self.skips.items()) if v},
            trades=[dict(trade) for trade in self.trades],
            open_positions=[
                {
                    "mint": position.mint,
                    **{
                        field: getattr(position, field)
                        for field in OPEN_POSITION_COMPARE_FIELDS
                    },
                }
                for position in self.positions.values()
            ],
            pending=[
                {
                    "mint": pending.mint,
                    **{
                        field: getattr(pending, field)
                        for field in PENDING_COMPARE_FIELDS
                    },
                }
                for pending in self.pending.values()
            ],
            balance_sol=self.balance_sol(),
        )


def _replay_config(config: LaneConfig, run_dir: Path) -> LaneConfig:
    """Force a paper, side-effect-free configuration for deterministic replay."""
    if config.mode != "paper":
        raise ValueError("replay validation supports paper mode only")
    return dataclasses.replace(
        config,
        run_dir=run_dir,
        mode="paper",
        execute=False,
        quote_checks=False,
        entry_quote_required=False,
        record_filters=False,
        notify=False,
        mark_log=False,
    )


def _position_row(position: Position) -> dict[str, Any]:
    return {
        "mint": position.mint,
        **{
            field: getattr(position, field)
            for field in OPEN_POSITION_COMPARE_FIELDS
        },
    }


def _pending_row(pending: PendingEntry) -> dict[str, Any]:
    return {
        "mint": pending.mint,
        **{
            field: getattr(pending, field)
            for field in PENDING_COMPARE_FIELDS
        },
    }


def _lane_summary(lane: Any) -> ReplaySummary:
    return ReplaySummary(
        messages_seen=lane.messages_seen,
        migrations_seen=lane.migrations_seen,
        first_print_accepted=lane.first_print_accepted,
        skips={k: int(v) for k, v in sorted(lane.skips.items()) if v},
        trades=[dict(trade) for trade in lane.trades],
        open_positions=[
            _position_row(position) for position in lane.positions.values()
        ],
        pending=[_pending_row(pending) for pending in lane.pending.values()],
        balance_sol=lane.balance_sol(),
    )


def _event_timestamp(event: Any) -> int | None:
    """Return the event timestamp when it participates in the replay clock."""
    if not isinstance(event, dict):
        return None
    if event.get("action") not in ("migrate", "buy", "sell"):
        return None
    ts = event.get("timestamp")
    if not isinstance(ts, int):
        return None
    return ts


def replay_pair(
    events: Iterable[Any],
    config: LaneConfig,
    *,
    work_dir: Path | None = None,
) -> tuple[ReplaySummary, ReplaySummary]:
    """Replay events through the real lane and reference; return both summaries.

    Returns ``(lane_summary, reference_summary)``. If ``work_dir`` is omitted a
    temporary run directory is created and removed after the replay.
    """
    from .engine import StreamMigrateLane  # local import avoids cycle at import time

    if work_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return replay_pair(events, config, work_dir=Path(tmp))
    run_dir = Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_config = _replay_config(config, run_dir)
    lane = StreamMigrateLane(replay_config, {})
    reference = _ReferenceReducer(replay_config)
    last_ts = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        raw = _dumps(event)
        ts = _event_timestamp(event)
        if ts is not None:
            last_ts = max(last_ts, ts)
            lane.expire_pending(ts)
            reference.expire_pending(ts)
            lane.handle_raw(raw)
            reference.handle_event(event)
            lane.close_due(ts)
            reference.close_due(ts)
        else:
            lane.handle_raw(raw)
            reference.handle_event(event)
    lane.close_due(last_ts)
    reference.close_due(last_ts)
    return _lane_summary(lane), reference.summary()


def replay_lane(
    events: Iterable[Any],
    config: LaneConfig,
    *,
    work_dir: Path | None = None,
) -> ReplaySummary:
    """Replay events through the real paper lane only."""
    summary, _ = replay_pair(events, config, work_dir=work_dir)
    return summary


def replay_reference(
    events: Iterable[Any],
    config: LaneConfig,
) -> ReplaySummary:
    """Replay events through the compact reference reducer only."""
    if config.mode != "paper":
        raise ValueError("replay validation supports paper mode only")
    reference = _ReferenceReducer(config)
    last_ts = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        ts = _event_timestamp(event)
        if ts is not None:
            last_ts = max(last_ts, ts)
            reference.expire_pending(ts)
            reference.handle_event(event)
            reference.close_due(ts)
        else:
            reference.handle_event(event)
    reference.close_due(last_ts)
    return reference.summary()


def _values_equal(expected: Any, actual: Any) -> bool:
    if expected is None or actual is None:
        return expected is actual
    if (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        return math.isclose(
            float(expected), float(actual), rel_tol=1e-12, abs_tol=1e-12
        )
    return expected == actual


def _compare_rows(
    scope: str,
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    fields: tuple[str, ...],
    *,
    key_fields: tuple[str, ...] = ("mint",),
) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    expected_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    actual_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in expected:
        key = tuple(row.get(field) for field in key_fields)
        expected_map[key] = row
    for row in actual:
        key = tuple(row.get(field) for field in key_fields)
        actual_map[key] = row
    for key in sorted(set(expected_map) - set(actual_map)):
        mismatches.append(
            {"scope": scope, "key": key, "field": "row", "expected": "present"}
        )
    for key in sorted(set(actual_map) - set(expected_map)):
        mismatches.append(
            {"scope": scope, "key": key, "field": "row", "actual": "present"}
        )
    for key in sorted(set(expected_map) & set(actual_map)):
        exp_row = expected_map[key]
        act_row = actual_map[key]
        for field in fields:
            exp = exp_row.get(field)
            act = act_row.get(field)
            if not _values_equal(exp, act):
                mismatches.append(
                    {
                        "scope": scope,
                        "key": key,
                        "field": field,
                        "expected": exp,
                        "actual": act,
                    }
                )
    if len(expected) != len(actual):
        mismatches.append(
            {
                "scope": scope,
                "key": "count",
                "field": "length",
                "expected": len(expected),
                "actual": len(actual),
            }
        )
    return mismatches


def compare_replays(
    expected: ReplaySummary,
    actual: ReplaySummary,
) -> list[dict[str, Any]]:
    """Return structured mismatches between a reference and lane replay."""
    mismatches: list[dict[str, Any]] = []
    for field in ("messages_seen", "migrations_seen", "first_print_accepted"):
        exp = getattr(expected, field)
        act = getattr(actual, field)
        if exp != act:
            mismatches.append(
                {
                    "scope": "summary",
                    "key": field,
                    "field": field,
                    "expected": exp,
                    "actual": act,
                }
            )
    if not _values_equal(expected.balance_sol, actual.balance_sol):
        mismatches.append(
            {
                "scope": "summary",
                "key": "balance_sol",
                "field": "balance_sol",
                "expected": expected.balance_sol,
                "actual": actual.balance_sol,
            }
        )
    all_skip_keys = sorted(set(expected.skips) | set(actual.skips))
    for key in all_skip_keys:
        exp = expected.skips.get(key, 0)
        act = actual.skips.get(key, 0)
        if exp != act:
            mismatches.append(
                {
                    "scope": "skips",
                    "key": key,
                    "field": key,
                    "expected": exp,
                    "actual": act,
                }
            )
    mismatches.extend(
        _compare_rows(
            "trade",
            expected.trades,
            actual.trades,
            TRADE_COMPARE_FIELDS,
            key_fields=("mint", "entry_ts"),
        )
    )
    mismatches.extend(
        _compare_rows(
            "open_position",
            expected.open_positions,
            actual.open_positions,
            OPEN_POSITION_COMPARE_FIELDS,
        )
    )
    mismatches.extend(
        _compare_rows(
            "pending",
            expected.pending,
            actual.pending,
            PENDING_COMPARE_FIELDS,
        )
    )
    return mismatches


def frozen_v8_printcap10_config(run_dir: Path) -> LaneConfig:
    """Return the frozen v8-printcap10 paper configuration used by the archive lane."""
    return LaneConfig(
        run_dir=run_dir,
        min_liquidity_sol=30.0,
        allowed_pools=frozenset({"pump-amm"}),
        horizon_ms=30_000,
        freshness_ms=60_000,
        entry_window_ms=5_000,
        entry_deadline_ms=150,
        min_notional_sol=0.01,
        min_first_print_sol=0.5,
        max_first_print_sol=10.0,
        notional_sol=0.2,
        fee=0.0125,
        max_open=10,
        record_filters=False,
        quote_checks=False,
        entry_quote_required=False,
        notify=False,
    )


def expand_sources(sources: Iterable[str]) -> list[Path]:
    """Expand file and directory source arguments for archive replay."""
    files: list[Path] = []
    for raw in sources:
        path = Path(raw)
        if path.is_dir():
            found = sorted(path.glob("*.jsonl.zst"))
            if not found:
                found = sorted(path.glob("*.jsonl"))
            if not found:
                raise SystemExit(f"no replay files under {path}")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"no such replay source: {path}")
    return files


def _iter_jsonl_binary(stream: Any) -> Iterator[bytes]:
    for line in stream:
        if line.strip():
            yield line


def iter_archive_events(
    paths: Iterable[Path],
    *,
    stats: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON-object events from plain or zstd JSONL files.

    When ``stats`` is supplied, ``scan_complete`` becomes true only after every
    source file has been read to EOF. A bounded consumer therefore leaves it
    false even when every line read so far was valid.
    """
    if stats is not None:
        stats.setdefault("lines", 0)
        stats.setdefault("parse_errors", 0)
        stats.setdefault("non_objects", 0)
        stats.setdefault("events", 0)
        stats["scan_complete"] = False
    for path in paths:
        if path.name.endswith(".zst"):
            try:
                import zstandard
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise SystemExit(
                    "reading .zst archives needs the optional zstandard package"
                ) from exc
            with path.open("rb") as handle:
                reader = zstandard.ZstdDecompressor().stream_reader(
                    handle, read_across_frames=True
                )
                buffered = io.BufferedReader(reader, buffer_size=1 << 20)
                lines: Iterable[bytes] = _iter_jsonl_binary(buffered)
                yield from _parse_event_lines(lines, stats)
        else:
            with path.open("rb") as handle:
                yield from _parse_event_lines(_iter_jsonl_binary(handle), stats)
    if stats is not None:
        stats["scan_complete"] = True


def _parse_event_lines(
    lines: Iterable[bytes],
    stats: dict[str, Any] | None,
) -> Iterator[dict[str, Any]]:
    for line in lines:
        if stats is not None:
            stats["lines"] = stats.get("lines", 0) + 1
        try:
            event = _loads(line)
        except Exception:
            if stats is not None:
                stats["parse_errors"] = stats.get("parse_errors", 0) + 1
            continue
        if not isinstance(event, dict):
            if stats is not None:
                stats["non_objects"] = stats.get("non_objects", 0) + 1
            continue
        if stats is not None:
            stats["events"] = stats.get("events", 0) + 1
        yield event


def _summary_payload(summary: ReplaySummary) -> dict[str, Any]:
    payload = asdict(summary)
    payload["closed"] = len(summary.trades)
    payload["pnl_sol"] = sum(
        float(trade.get("pnl_sol") or 0.0) for trade in summary.trades
    )
    return payload


def _archive_integrity(
    stats: dict[str, Any],
    *,
    allow_dirty: bool,
    allow_partial: bool,
    max_events: int,
) -> dict[str, Any]:
    """Separate archive input integrity/completeness from strategy equivalence."""
    parse_errors = int(stats.get("parse_errors", 0))
    non_objects = int(stats.get("non_objects", 0))
    lines = int(stats.get("lines", 0))
    events = int(stats.get("events", 0))
    scan_complete = bool(stats.get("scan_complete", False))
    clean = parse_errors == 0 and non_objects == 0
    dirty = not clean
    partial = not scan_complete
    if dirty and partial:
        status = "DIRTY_PARTIAL"
    elif dirty:
        status = "DIRTY"
    elif partial:
        status = "PARTIAL"
    else:
        status = "CLEAN"
    acceptable = (clean or bool(allow_dirty)) and (
        scan_complete or bool(allow_partial)
    )
    return {
        "status": status,
        "clean": clean,
        "dirty": dirty,
        "complete": scan_complete,
        "scan_complete": scan_complete,
        "partial": partial,
        "lines": lines,
        "events": events,
        "parse_errors": parse_errors,
        "non_objects": non_objects,
        "max_events": int(max_events),
        "allow_dirty": bool(allow_dirty),
        "allow_partial": bool(allow_partial),
        "acceptable": acceptable,
    }


def non_negative_int(value: str) -> int:
    """Argparse type for a non-negative integer CLI option."""
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be a non-negative integer"
        ) from exc
    if result < 0:
        raise argparse.ArgumentTypeError("must be greater than or equal to zero")
    return result


def build_parser() -> argparse.ArgumentParser:
    """Build the archive replay-equivalence CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Replay recorded PumpAPI events through the standalone paper lane "
            "and the frozen reference reducer; exit non-zero on divergence, "
            "dirty archive input, or an incomplete bounded scan."
        )
    )
    parser.add_argument(
        "sources",
        nargs="+",
        help="JSONL or .jsonl.zst archive file(s), or a directory of them",
    )
    parser.add_argument(
        "--max-events",
        type=non_negative_int,
        default=0,
        help=(
            "stop after this many parsed events (0 = all). A bounded run "
            "always reports partial archive integrity and fails validation "
            "unless --allow-partial is set"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON instead of text",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help=(
            "allow malformed/non-object archive lines to be skipped for "
            "explicit partial-archive analysis (integrity still reported dirty)"
        ),
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "permit a bounded --max-events prefix replay to pass validation "
            "when strategy-equivalent (archive integrity remains PARTIAL and "
            "scan_complete=false)"
        ),
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    """Run archive replay equivalence and return a process exit code."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    files = expand_sources(args.sources)
    stats: dict[str, Any] = {}
    event_iter: Iterable[dict[str, Any]] = iter_archive_events(
        files, stats=stats
    )
    if args.max_events > 0:
        # ``islice`` stops without pulling one extra parsed event, so the
        # reported line/event counts match what was actually replayed.
        event_iter = islice(event_iter, args.max_events)
    with tempfile.TemporaryDirectory() as tmp:
        config = frozen_v8_printcap10_config(Path(tmp))
        lane, reference = replay_pair(event_iter, config)
    mismatches = compare_replays(reference, lane)
    strategy_equivalent = not mismatches
    integrity = _archive_integrity(
        stats,
        allow_dirty=args.allow_dirty,
        allow_partial=args.allow_partial,
        max_events=args.max_events,
    )
    validation_passed = strategy_equivalent and bool(integrity["acceptable"])
    if args.json:
        print(
            json.dumps(
                {
                    "validation_passed": validation_passed,
                    "strategy_equivalent": strategy_equivalent,
                    "replayed_events": lane.messages_seen,
                    "archive_integrity": integrity,
                    "files": [str(path) for path in files],
                    "input": stats,
                    "lane": _summary_payload(lane),
                    "reference": _summary_payload(reference),
                    "mismatches": mismatches,
                },
                indent=2,
                sort_keys=True,
                default=str,
            )
        )
    else:
        print(
            "strategy equivalence: "
            + ("EQUIVALENT" if strategy_equivalent else "MISMATCH")
        )
        integrity_line = (
            f"{integrity['status']} (lines={integrity['lines']} "
            + f"events={integrity['events']} "
            + f"parse_errors={integrity['parse_errors']} "
            + f"non_objects={integrity['non_objects']}; "
            + (
                "scan complete"
                if integrity["scan_complete"]
                else "scan incomplete"
            )
            + ")"
        )
        if integrity["dirty"] and integrity["allow_dirty"]:
            integrity_line += "; dirty rows accepted via --allow-dirty"
        if integrity["partial"] and integrity["allow_partial"]:
            integrity_line += "; prefix replay accepted via --allow-partial"
        print(f"archive integrity: {integrity_line}")
        if validation_passed:
            result = "PASS"
            extras: list[str] = []
            if integrity["dirty"]:
                extras.append("dirty archive accepted")
            if integrity["partial"]:
                extras.append("partial archive")
            if extras:
                result += " (" + "; ".join(extras) + ")"
        elif not strategy_equivalent:
            result = "FAIL (strategy mismatch)"
        elif integrity["dirty"] and not integrity["allow_dirty"]:
            result = (
                "FAIL (dirty archive input; use --allow-dirty for "
                "partial analysis)"
            )
        else:
            result = (
                "PARTIAL (bounded/incomplete scan; use --allow-partial to "
                "accept a prefix replay)"
            )
        print(f"replay validation: {result}")
        print(
            f"files={len(files)} lines={stats.get('lines', 0)} "
            f"parsed_events={stats.get('events', 0)} "
            f"replayed_events={lane.messages_seen} "
            f"parse_errors={stats.get('parse_errors', 0)} "
            f"migrations={lane.migrations_seen} "
            f"accepted={lane.first_print_accepted} "
            f"closed={len(lane.trades)} open={len(lane.open_positions)} "
            f"pending={len(lane.pending)} "
            f"pnl_sol={_summary_payload(lane)['pnl_sol']:.9f}"
        )
        print(f"skips={json.dumps(lane.skips, sort_keys=True)}")
        for mismatch in mismatches[:20]:
            print(
                "mismatch "
                + json.dumps(mismatch, sort_keys=True, default=str)
            )
        if len(mismatches) > 20:
            print(f"... {len(mismatches) - 20} more mismatches")
    return 0 if validation_passed else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
