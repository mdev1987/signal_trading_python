"""Pure strategy calculations and JSON helpers shared by the lane and tests."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable

from .constants import DEFAULT_POOLS, RETURN_CAP, WSOL_MINT

try:
    import orjson

    def _loads(payload: bytes | str) -> Any:
        """Parse a JSON payload with orjson when available, falling back to stdlib json."""
        return orjson.loads(payload)

    def _dumps(value: Any) -> str:
        """Serialize a value to compact JSON text with deterministic string fallback."""
        return orjson.dumps(value).decode("utf-8")

except ImportError:  # pragma: no cover

    def _loads(payload: bytes | str) -> Any:
        """Parse a JSON payload with the stdlib fallback."""
        return json.loads(payload)

    def _dumps(value: Any) -> str:
        """Serialize a value to compact JSON text with deterministic string fallback."""
        return json.dumps(value, separators=(",", ":"), default=str)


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


def _sha256(value: str) -> str | None:
    """Stable digest of a secret-bearing string (RPC URL) for fingerprints."""
    text = (value or "").strip()
    if not text:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
