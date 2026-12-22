"""Minimal fill-quote model shared by Jupiter quoting and live execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

WSOL_MINT = "So11111111111111111111111111111111111111112"


@dataclass(slots=True)
class FillQuote:
    """A quoted or executed fill price plus the provenance of that price.

    ``price_sol`` is SOL per whole token. ``in_amount`` and ``out_amount`` are
    raw integer units (lamports or token base units) when known. The remaining
    fields record route diagnostics without affecting accounting directly.
    """

    price_sol: float
    source: str
    in_amount: int | None = None
    out_amount: int | None = None
    price_impact_pct: float | None = None
    router: str | None = None
    request_id: str | None = None
    latency_ms: int | None = None
    quoted_at_ms: int | None = None
    slippage_bps: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)
