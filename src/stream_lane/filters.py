"""PIT filter snapshot recorder for RugCheck, Helius and CabalSpy."""

from __future__ import annotations

import asyncio
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from .constants import LOGGER
from .helpers import _dumps, _result, _sampled_out, route_plan_summary, to_float
from .models import LaneConfig

class FilterRecorder:
    """PIT snapshot of RugCheck, Helius and CabalSpy for one migration.

    Runs off the critical path, never gates an entry, and records an error
    string per source instead of failing the lane.
    """

    def __init__(self, config: LaneConfig, env: dict[str, str]) -> None:
        """Initialize the HTTP client, concurrency semaphore and counters."""
        self.config = config
        self.env = env
        self.semaphore = asyncio.Semaphore(max(1, config.filter_concurrency))
        self.path = config.run_dir / "filters.jsonl"
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.filter_timeout_s)
        )
        self.tasks: set[asyncio.Task[None]] = set()
        self.credits_spent = 0.0
        self.cabalspy_calls = 0

    def schedule(
        self,
        mint: str,
        trigger_ts: int,
        liquidity_sol: float,
        pool: str,
        quote_mint: str | None = None,
    ) -> None:
        """Schedule an asynchronous filter snapshot if backlog capacity allows."""
        if len(self.tasks) >= 256:
            LOGGER.warning("filter recorder backlog full; dropping %s", mint)
            return
        task = asyncio.create_task(
            self._run(mint, trigger_ts, liquidity_sol, pool, quote_mint)
        )
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _run(
        self,
        mint: str,
        trigger_ts: int,
        liquidity_sol: float,
        pool: str,
        quote_mint: str | None = None,
    ) -> None:
        """Fetch all enabled filter sources and append one filters.jsonl row."""
        async with self.semaphore:
            started = time.monotonic()
            record_cabal = (
                self.config.cabalspy_sample >= 1.0
                or random.random() < self.config.cabalspy_sample
            )
            cab_coro = (
                self._cabalspy(mint) if record_cabal else _sampled_out()
            )
            rug, hel, cab = await asyncio.gather(
                self._rugcheck(mint),
                self._helius(mint),
                cab_coro,
                return_exceptions=True,
            )
            row = {
                "mint": mint,
                "trigger_ts": trigger_ts,
                "liquidity_sol": liquidity_sol,
                "pool": pool,
                "quote_mint": quote_mint,
                "recorded_at": int(time.time() * 1000),
                "total_ms": round((time.monotonic() - started) * 1000, 1),
                "rugcheck": _result(rug),
                "helius": _result(hel),
                "cabalspy": _result(cab),
            }
            self._append(row)

    def _append(self, row: dict[str, Any]) -> None:
        """Append one compact JSON row to filters.jsonl."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(row) + "\n")

    async def _rugcheck(self, mint: str) -> dict[str, Any]:
        """Fetch and normalize a RugCheck token report."""
        key = self.env.get("RUG_CHECK_API_KEY", "")
        started = time.monotonic()
        response = await self.client.get(
            f"https://api.rugcheck.xyz/v1/tokens/{mint}/report",
            headers={"X-API-KEY": key, "Accept": "application/json"},
        )
        response.raise_for_status()
        data = response.json()
        holders = data.get("topHolders") or []
        pcts = [to_float(h.get("pct")) for h in holders if isinstance(h, dict)]
        pcts = [p for p in pcts if p is not None]
        risks = data.get("risks") or []
        return {
            "ms": round((time.monotonic() - started) * 1000, 1),
            "score": data.get("score"),
            "score_normalised": data.get("score_normalised"),
            "lp_locked_pct": data.get("lpLockedPct"),
            "total_holders": data.get("totalHolders"),
            "top_holder_pct": pcts[0] if pcts else None,
            "top10_holder_pct": round(sum(pcts[:10]), 4) if pcts else None,
            "risk_levels": [r.get("level") for r in risks if isinstance(r, dict)],
            "risk_names": [r.get("name") for r in risks if isinstance(r, dict)],
        }

    async def _helius(self, mint: str) -> dict[str, Any]:
        """Fetch and normalize a Helius DAS getAsset response."""
        key = self.env.get("HELIUS_API_KEY", "")
        started = time.monotonic()
        response = await self.client.post(
            f"https://mainnet.helius-rpc.com/?api-key={key}",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getAsset",
                "params": {"id": mint},
            },
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        data = payload.get("result") or {}
        info = data.get("token_info") or {}
        metadata = (data.get("content") or {}).get("metadata") or {}
        return {
            "ms": round((time.monotonic() - started) * 1000, 1),
            "mutable": data.get("mutable"),
            "burnt": data.get("burnt"),
            "authorities": data.get("authorities"),
            "mint_authority": info.get("mint_authority"),
            "freeze_authority": info.get("freeze_authority"),
            "supply": info.get("supply"),
            "decimals": info.get("decimals"),
            "symbol": metadata.get("symbol"),
            "name": metadata.get("name"),
        }

    async def _cabalspy(self, mint: str) -> dict[str, Any]:
        """Fetch and normalize CabalSpy token stats and credit usage."""
        key = self.env.get("CABALSPY_API_KEY", "")
        started = time.monotonic()
        response = await self.client.get(
            "https://api.cabalspy.xyz/v1/tokens/stats",
            params={"blockchain": "solana", "mint": mint, "api_key": key},
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        credits = to_float(response.headers.get("x-credits-charged"))
        if credits is not None:
            self.credits_spent += credits
            self.cabalspy_calls += 1
        payload = response.json()
        data = payload.get("data") or {}
        holders = data.get("total_holders") or {}
        holdings = data.get("total_holdings") or {}
        stats = data.get("total_statistics") or {}
        traders = data.get("traders") or []
        types: dict[str, int] = defaultdict(int)
        for trader in traders:
            profile = trader.get("profile") or {}
            types[str(profile.get("type") or "unknown")] += 1
        return {
            "ms": round((time.monotonic() - started) * 1000, 1),
            "kol_count": holders.get("kol_count"),
            "smart_count": holders.get("smart_count"),
            "whale_count": holders.get("whale_count"),
            "still_holding_count": holders.get("still_holding_count"),
            "supply_pct": holdings.get("supply_pct"),
            "net_flow": stats.get("net_flow"),
            "buying_pressure": stats.get("buying_pressure"),
            "trader_count": len(traders),
            "trader_types": dict(types),
            "market_cap": (data.get("token") or {}).get("market_cap"),
            "credits": credits,
        }

    async def aclose(self) -> None:
        """Cancel pending snapshots and close the shared HTTP client."""
        if self.tasks:
            for task in list(self.tasks):
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.client.aclose()
