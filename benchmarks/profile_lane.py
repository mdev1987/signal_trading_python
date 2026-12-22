"""Lightweight baseline profiler for local event processing and strategy paths.

Run with:
    PYTHONPATH=src python benchmarks/profile_lane.py

It uses synthetic pump-amm migration/buy/sell events with external services
disabled, so it measures local JSON parsing and lane state handling rather than
network latency.
"""

from __future__ import annotations

import cProfile
import json
import pstats
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stream_migrate_lane import LaneConfig, StreamMigrateLane, WSOL_MINT  # noqa: E402


def _event(kind: str, mint: str, ts: int) -> dict:
    """Build one deterministic synthetic PumpAPI event."""
    if kind == "migrate":
        return {
            "action": "migrate",
            "mint": mint,
            "timestamp": ts,
            "quoteInPool": 40.0,
            "quoteMint": WSOL_MINT,
            "pool": "pump-amm",
            "poolId": f"pool-{mint}",
            "marketCapSol": 200.0,
        }
    if kind == "buy":
        return {
            "action": "buy",
            "mint": mint,
            "timestamp": ts,
            "priceSol": 0.01,
            "tokenAmount": 100.0,
            "quoteAmount": 1.0,
            "quoteMint": WSOL_MINT,
            "poolId": f"pool-{mint}",
        }
    return {
        "action": "sell",
        "mint": mint,
        "timestamp": ts,
        "priceSol": 0.012,
        "tokenAmount": 50.0,
        "quoteAmount": 0.6,
        "quoteMint": WSOL_MINT,
        "poolId": f"pool-{mint}",
    }


def run_profile(events: int = 20_000) -> dict:
    """Process synthetic events and return latency/profile metrics."""
    with tempfile.TemporaryDirectory() as tmp:
        config = LaneConfig(
            run_dir=Path(tmp),
            record_filters=False,
            notify=False,
            quote_checks=False,
            mode="paper",
            max_open=10,
        )
        lane = StreamMigrateLane(config, {})
        samples: list[float] = []
        profile = cProfile.Profile()
        profile.enable()
        for index in range(events):
            kind = ("migrate", "buy", "sell")[index % 3]
            mint = f"MINT{index // 3}"
            payload = json.dumps(_event(kind, mint, 1_000_000 + index))
            started = time.perf_counter()
            lane.handle_raw(payload)
            samples.append((time.perf_counter() - started) * 1000.0)
        profile.disable()
        ordered = sorted(samples)
        result = {
            "events": events,
            "python": sys.version.split()[0],
            "mean_ms": statistics.fmean(samples),
            "p50_ms": ordered[len(ordered) // 2],
            "p95_ms": ordered[int(len(ordered) * 0.95)],
            "p99_ms": ordered[int(len(ordered) * 0.99)],
            "max_ms": max(samples),
            "messages_seen": lane.messages_seen,
            "migrations_seen": lane.migrations_seen,
            "candidates_seen": lane.candidates_seen,
            "first_print_accepted": lane.first_print_accepted,
        }
    return result


def main() -> None:
    """Run the baseline profile and print JSON metrics."""
    result = run_profile()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
