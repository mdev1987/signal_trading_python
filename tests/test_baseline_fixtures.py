"""Baseline strategy fixtures pin the frozen v8-printcap10 decisions."""

from __future__ import annotations

import json
from pathlib import Path

from stream_migrate_lane import (
    WSOL_MINT,
    canonical_notional_sol,
    is_liquidity_candidate,
    pick_exit_price,
    quote_return,
    trade_return,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_migration_fixture_gates() -> None:
    """Valid pump-amm migration passes while non-WSOL/thin migrations fail."""
    events = _load("migration_events.json")
    valid = events["valid_pump_amm"]
    assert is_liquidity_candidate(
        valid["quoteInPool"],
        valid["pool"],
        min_liquidity_sol=30.0,
        allowed_pools=frozenset({"pump-amm"}),
        quote_mint=valid["quoteMint"],
    )
    assert not is_liquidity_candidate(
        events["non_wsol_quote"]["quoteInPool"],
        "pump-amm",
        min_liquidity_sol=30.0,
        allowed_pools=frozenset({"pump-amm"}),
        quote_mint=events["non_wsol_quote"]["quoteMint"],
    )
    assert not is_liquidity_candidate(
        events["thin_liquidity"]["quoteInPool"],
        "pump-amm",
        min_liquidity_sol=30.0,
        allowed_pools=frozenset({"pump-amm"}),
        quote_mint=events["thin_liquidity"]["quoteMint"],
    )


def test_trade_notional_precedence_and_entry_fixture() -> None:
    """Canonical notional uses WSOL quoteAmount, then token amount fallback."""
    trades = _load("trade_events.json")
    ok = trades["first_buy_ok"]
    dust = trades["first_buy_dust"]
    large = trades["first_buy_too_large"]
    assert canonical_notional_sol(ok) == 1.0
    assert canonical_notional_sol(dust) < 0.5
    assert canonical_notional_sol(large) >= 10.0
    assert ok["quoteMint"] == WSOL_MINT


def test_exit_mark_and_pnl_fixtures() -> None:
    """Exit mark selection, return cap and write-off match the frozen formula."""
    prints = [(1000, 0.01), (1050, 0.012), (1100, 0.011)]
    assert pick_exit_price(prints, 1050, freshness_ms=60_000) == 0.012
    assert pick_exit_price(prints, 5000, freshness_ms=500) is None
    ret, pnl = trade_return(0.01, 0.012, fee=0.0125, notional_sol=0.2)
    assert abs(ret - 0.2) < 1e-12
    assert abs(pnl - 0.2 * ((1.2 * (1 - 0.0125) / (1 + 0.0125)) - 1.0)) < 1e-12
    assert trade_return(0.01, None, fee=0.0125, notional_sol=0.2) == (-1.0, -0.2)
    quote_ret, quote_pnl = quote_return(0.2, 190_000_000)
    assert abs(quote_ret - (-0.05)) < 1e-12
    assert abs(quote_pnl - (-0.01)) < 1e-12


def test_quote_fixture_shape() -> None:
    """Representative quote fixtures preserve expected booleans and fields."""
    quotes = _load("quote_responses.json")
    assert quotes["entry_ok"]["ok"] is True
    assert quotes["entry_ok"]["out_amount"] > 0
    assert quotes["entry_timeout"]["ok"] is False
    assert quotes["exit_ok"]["out_amount"] > 0
