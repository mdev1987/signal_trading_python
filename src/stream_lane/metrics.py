"""Lightweight in-process latency and throughput metrics.

The collector is intentionally allocation-light and bounded: each timing series
keeps a rolling window of recent samples, while counters and gauges are plain
ints/floats. Snapshotting computes p50/p95/p99/max/mean for local reporting
without introducing a metrics server dependency.
"""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict, deque
from typing import Any, Iterator


class Metrics:
    """Bounded timing, counter and gauge collector for one lane instance."""

    def __init__(self, *, max_samples: int = 2048) -> None:
        """Initialize empty bounded metric series."""
        self._max_samples = max(1, int(max_samples))
        self._timings: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._max_samples)
        )
        self._counters: dict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}

    def observe(self, name: str, milliseconds: float) -> None:
        """Record one timing sample in milliseconds for ``name``."""
        if milliseconds >= 0:
            self._timings[name].append(float(milliseconds))

    def increment(self, name: str, amount: int = 1) -> None:
        """Increment a named counter by ``amount``."""
        self._counters[name] += int(amount)

    def gauge(self, name: str, value: float) -> None:
        """Set the latest value of a named gauge."""
        self._gauges[name] = float(value)

    @contextlib.contextmanager
    def timer(self, name: str) -> Iterator[None]:
        """Context manager recording elapsed wall time in milliseconds."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, (time.perf_counter() - started) * 1000.0)

    @staticmethod
    def _summarize(samples: deque[float]) -> dict[str, float | int | None]:
        """Return count/mean/percentiles/max for a timing window."""
        if not samples:
            return {
                "count": 0,
                "mean_ms": None,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
                "max_ms": None,
            }
        ordered = sorted(samples)
        count = len(ordered)

        def percentile(q: float) -> float:
            index = min(count - 1, int(q * count))
            return ordered[index]

        return {
            "count": count,
            "mean_ms": sum(ordered) / count,
            "p50_ms": percentile(0.50),
            "p95_ms": percentile(0.95),
            "p99_ms": percentile(0.99),
            "max_ms": ordered[-1],
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of timings, counters and gauges."""
        return {
            "timings": {
                name: self._summarize(samples)
                for name, samples in sorted(self._timings.items())
            },
            "counters": dict(sorted(self._counters.items())),
            "gauges": dict(sorted(self._gauges.items())),
        }
