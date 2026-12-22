"""Direct-pool reserve parser and constant-product quote helpers.

This is the small subset of the original simulator used by the live/paper lane:
``snapshot_from_event`` parses supported PumpAPI pool reserve models and
``direct_buy_quote`` / ``direct_sell_quote`` price the local direct-pool
shadow comparison. It never replays a stream or makes trading decisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

WSOL_MINT = "So11111111111111111111111111111111111111112"
RELEVANT_ACTIONS = {"buy", "sell", "create", "createPool", "migrate", "add", "remove"}

# Pool models the simulator can price. Each entry names the reserve identity that
# the feed's own ``priceSol`` field agrees with on the replay corpus:
#
# * bonding curve   - ``vTokensInBondingCurve`` / ``vQuoteInBondingCurve``
#                     (pump and raydium-launchpad; price == vQuote / vTokens)
# * pump-amm        - ``tokensInPool`` plus a non-zero virtual reserve on one
#                     side only (price == (quoteInPool + virtualQuoteInPool) /
#                     tokensInPool or quoteInPool / (tokensInPool + virtualTokensInPool))
# * vault AMM       - ``tokensInPool`` / ``quoteInPool`` (raydium-cpmm and
#                     meteora-damm-v2; price == quoteInPool / tokensInPool)
# * launchpad curve - meteora-launchpad: price is linear in the quote raised,
#                     not ``quoteInPool / tokensInPool``, so the fill is priced
#                     against the reported price and a locally estimated slope.
#
# Concentrated-liquidity venues (CLMM, DLMM, Whirlpool) report a vault balance
# that is unrelated to the tradable depth inside the active tick range, so they
# stay explicitly unsupported instead of being silently approximated.
BONDING_CURVE_POOLS = frozenset({"pump", "raydium-launchpad"})
VAULT_CP_POOLS = frozenset({"raydium-cpmm", "meteora-damm-v2"})
LAUNCHPAD_CURVE_POOLS = frozenset({"meteora-launchpad"})
CONCENTRATED_LIQUIDITY_POOLS = frozenset(
    {"raydium-clmm", "meteora-dlmm", "orca-whirlpool"}
)
PUMP_AMM_POOL = "pump-amm"

# A pool that has been drained or closed reports dust reserves (the corpus has
# ``remove`` events leaving ``quoteInPool = tokensInPool = 1e-9``). Such a state
# has a "price" of 1.0 SOL/token and would otherwise poison marks and fills.
MIN_QUOTE_RESERVE_SOL = 1e-4
MIN_TOKEN_RESERVE = 1e-3


def _to_float(value: Any) -> float | None:
    """Parse a finite float from feed JSON, rejecting booleans and bad values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@dataclass(slots=True)
class PoolSnapshot:
    """Normalized post-event pool reserve snapshot for one mint/pool."""

    timestamp_ms: int
    mint: str
    pool_id: str
    pool: str
    quote_mint: str
    token_reserve: float | None
    quote_reserve: float | None
    fee_rate: float | None
    signature: str | None
    action: str
    reserve_model: str | None = None
    unsupported_reason: str | None = None
    # SOL per one unit of the pool's quote asset. 1.0 for WSOL-quoted pools;
    # for other quotes this is the feed's ``quotePriceSol`` oracle value.
    quote_price_sol: float | None = None
    # Pool fee in quote-asset units. ``fee_rate`` above is the all-in SOL fee
    # (the feed's ``solRouteFeeRate``), which composes the pool fee with the
    # SOL route fee for non-WSOL quotes.
    pool_fee_rate: float | None = None
    # SOL per token at the reported post-event state; required for the
    # launchpad price-curve model.
    price_sol: float | None = None
    # d(price_sol)/d(quote_in_pool) in 1/token, estimated from consecutive
    # observations for launchpad curve pools.
    curve_slope: float | None = None

    @property
    def key(self) -> tuple[str, str]:
        """Return the stable ``(mint, pool_id)`` identity key."""
        return self.mint, self.pool_id


def snapshot_from_event(event: dict[str, Any]) -> PoolSnapshot | None:
    """Extract post-event pool state from a PumpAPI event."""
    action = str(event.get("action") or "")
    if action not in RELEVANT_ACTIONS:
        return None

    mint = str(event.get("mint") or "").strip()
    pool_id = str(event.get("poolId") or "").strip()
    pool = str(event.get("pool") or "").strip().lower()
    quote_mint = str(event.get("quoteMint") or "").strip()
    timestamp = _to_float(event.get("timestamp", event.get("timestamp_ms")))

    if not mint or not pool_id or timestamp is None:
        return None

    timestamp_ms = int(timestamp)
    token_reserve: float | None = None
    quote_reserve: float | None = None
    reserve_model: str | None = None
    route_fee_rate = _to_float(event.get("solRouteFeeRate"))
    pool_fee_rate = _to_float(event.get("poolFeeRate"))
    if route_fee_rate is None:
        # Pre-2026-11 archives only carry poolFeeRate. For WSOL-quoted pools the
        # two agree, so the fallback is exact there and never applied elsewhere.
        route_fee_rate = pool_fee_rate
    price_sol = _to_float(event.get("priceSol"))
    quote_price_sol = (
        1.0
        if quote_mint == WSOL_MINT
        else _to_float(event.get("quotePriceSol"))
    )
    reason: str | None = None

    if quote_mint != WSOL_MINT and (
        quote_price_sol is None or quote_price_sol <= 0.0
    ):
        reason = "missing_quote_price"

    if reason is None:
        if pool in BONDING_CURVE_POOLS:
            token_reserve = _to_float(event.get("vTokensInBondingCurve"))
            quote_reserve = _to_float(event.get("vQuoteInBondingCurve"))
            reserve_model = "bonding_curve"
            if token_reserve is None or quote_reserve is None:
                reason = "missing_bonding_curve_reserves"
        elif pool == PUMP_AMM_POOL:
            tokens_in_pool = _to_float(event.get("tokensInPool"))
            quote_in_pool = _to_float(event.get("quoteInPool"))
            virtual_tokens = _to_float(event.get("virtualTokensInPool"))
            virtual_quote = _to_float(event.get("virtualQuoteInPool"))
            virtual_tokens_active = (
                virtual_tokens is not None and virtual_tokens != 0.0
            )
            virtual_quote_active = (
                virtual_quote is not None and virtual_quote != 0.0
            )

            if tokens_in_pool is None or quote_in_pool is None:
                reason = "missing_amm_reserves"
            elif virtual_tokens_active and virtual_quote_active:
                # The feed uses exactly one virtual reserve style per pool.
                # Seeing both non-zero makes the price identity ambiguous, so
                # refuse to guess.
                reason = "ambiguous_virtual_reserves"
            elif virtual_tokens_active:
                # Price identity: quoteInPool / (tokensInPool + virtualTokensInPool)
                token_reserve = tokens_in_pool + virtual_tokens
                quote_reserve = quote_in_pool
                reserve_model = "amm_virtual_tokens"
            elif virtual_quote is not None:
                # Price identity: (quoteInPool + virtualQuoteInPool) / tokensInPool
                token_reserve = tokens_in_pool
                quote_reserve = quote_in_pool + virtual_quote
                reserve_model = "amm_virtual_quote"
            else:
                reason = "missing_amm_reserves"
        elif pool in VAULT_CP_POOLS:
            token_reserve = _to_float(event.get("tokensInPool"))
            quote_reserve = _to_float(event.get("quoteInPool"))
            reserve_model = "amm_vault"
            if token_reserve is None or quote_reserve is None:
                reason = "missing_amm_reserves"
        elif pool in LAUNCHPAD_CURVE_POOLS:
            token_reserve = _to_float(event.get("tokensInPool"))
            quote_reserve = _to_float(event.get("quoteInPool"))
            reserve_model = "launchpad_linear_curve"
            if token_reserve is None or quote_reserve is None:
                reason = "missing_amm_reserves"
            elif price_sol is None or price_sol <= 0.0:
                reason = "missing_price_sol"
        elif pool in CONCENTRATED_LIQUIDITY_POOLS:
            reason = "unsupported_concentrated_liquidity"
        else:
            reason = "unsupported_pool_model"

    if reason is None and (
        token_reserve is None
        or quote_reserve is None
        or token_reserve <= 0
        or quote_reserve <= 0
    ):
        reason = "non_positive_reserves"

    if reason is None and (
        token_reserve < MIN_TOKEN_RESERVE
        or quote_reserve * (quote_price_sol or 1.0) < MIN_QUOTE_RESERVE_SOL
    ):
        reason = "pool_reserves_below_floor"

    if reason is None and (
        route_fee_rate is None or not 0.0 <= route_fee_rate < 1.0
    ):
        reason = "missing_or_invalid_pool_fee_rate"

    if reason is None and (
        pool_fee_rate is None or not 0.0 <= pool_fee_rate < 1.0
    ):
        reason = "missing_or_invalid_pool_fee_rate"

    return PoolSnapshot(
        timestamp_ms=timestamp_ms,
        mint=mint,
        pool_id=pool_id,
        pool=pool,
        quote_mint=quote_mint,
        token_reserve=token_reserve,
        quote_reserve=quote_reserve,
        fee_rate=route_fee_rate,
        signature=str(event.get("signature") or "") or None,
        action=action,
        reserve_model=reserve_model,
        unsupported_reason=reason,
        quote_price_sol=quote_price_sol,
        pool_fee_rate=pool_fee_rate,
        price_sol=price_sol,
    )


def direct_buy_quote(
    token_reserve: float,
    quote_reserve: float,
    fee_rate: float,
    notional_sol: float,
    quote_price_sol: float = 1.0,
) -> dict[str, float]:
    """Price a SOL buy against direct constant-product reserves.

    The lane uses this to record a direct-pool quote beside an aggregator quote
    without replaying a stream. ``token_out`` is in whole tokens; every price is SOL per
    token and ``average_price_sol`` includes the fee, matching the aggregator
    quote's ``price_sol`` definition.
    """
    if token_reserve <= 0 or quote_reserve <= 0 or notional_sol <= 0:
        raise ValueError("reserves and notional must be positive")
    if not 0.0 <= fee_rate < 1.0:
        raise ValueError("fee_rate must be in [0, 1)")
    if quote_price_sol <= 0:
        raise ValueError("quote_price_sol must be positive")
    quote_net = notional_sol * (1.0 - fee_rate)
    quote_net_quote = quote_net / quote_price_sol
    token_out = (
        token_reserve * quote_net_quote / (quote_reserve + quote_net_quote)
    )
    if token_out <= 0 or token_out >= token_reserve:
        raise ValueError("buy output outside reserve bounds")
    spot_sol = quote_reserve * quote_price_sol / token_reserve
    curve_average_sol = quote_net / token_out
    return {
        "token_out": token_out,
        "quote_net_sol": quote_net,
        "fee_sol": notional_sol - quote_net,
        "average_price_sol": notional_sol / token_out,
        "curve_average_price_sol": curve_average_sol,
        "spot_price_sol": spot_sol,
        "price_impact_bps": max(
            0.0, (curve_average_sol / spot_sol - 1.0) * 10_000.0
        ),
    }


def direct_sell_quote(
    token_reserve: float,
    quote_reserve: float,
    fee_rate: float,
    token_in: float,
    quote_price_sol: float = 1.0,
) -> dict[str, float]:
    """Price a token sell against direct constant-product reserves.

    ``average_price_sol`` is net of the fee, matching the aggregator sell
    quote's ``price_sol`` definition.
    """
    if token_reserve <= 0 or quote_reserve <= 0 or token_in <= 0:
        raise ValueError("reserves and token amount must be positive")
    if not 0.0 <= fee_rate < 1.0:
        raise ValueError("fee_rate must be in [0, 1)")
    if quote_price_sol <= 0:
        raise ValueError("quote_price_sol must be positive")
    if token_in >= token_reserve:
        raise ValueError("sell size is not smaller than the token reserve")
    quote_gross_quote = (
        quote_reserve * token_in / (token_reserve + token_in)
    )
    quote_gross_sol = quote_gross_quote * quote_price_sol
    quote_fee_sol = quote_gross_sol * fee_rate
    quote_net_sol = quote_gross_sol - quote_fee_sol
    spot_sol = quote_reserve * quote_price_sol / token_reserve
    curve_average_sol = quote_gross_sol / token_in
    return {
        "quote_gross_sol": quote_gross_sol,
        "quote_fee_sol": quote_fee_sol,
        "quote_net_sol": quote_net_sol,
        "average_price_sol": quote_net_sol / token_in,
        "curve_average_price_sol": curve_average_sol,
        "spot_price_sol": spot_sol,
        "price_impact_bps": max(
            0.0, (1.0 - curve_average_sol / spot_sol) * 10_000.0
        ),
    }
