"""Bounded, ordered event pipeline between the WebSocket receiver and lane.

A single consumer task processes frames in arrival order. The receiver never
awaits strategy or external API work directly: it only enqueues bounded frames
and is back-pressured if the processor falls behind. Saturation is explicit:
after a bounded wait the frame is counted/logged as dropped rather than lost
silently.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from .constants import LOGGER
from .metrics import Metrics


class EventPipeline:
    """Bounded FIFO queue feeding one synchronous event handler."""

    def __init__(
        self,
        handler: Callable[[bytes | str], Any],
        *,
        metrics: Metrics | None = None,
        max_queue: int = 4096,
        submit_timeout_s: float = 5.0,
    ) -> None:
        """Create the pipeline; call :meth:`start` before submitting events."""
        self._handler = handler
        self.metrics = metrics or Metrics()
        self.max_queue = max(1, int(max_queue))
        self._submit_timeout_s = max(0.05, float(submit_timeout_s))
        self._queue: asyncio.Queue[tuple[bytes | str, float] | None] = (
            asyncio.Queue(maxsize=self.max_queue)
        )
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self.processed = 0
        self.dropped = 0
        self.max_depth = 0

    @property
    def queue_depth(self) -> int:
        """Current number of frames waiting in the bounded queue."""
        return self._queue.qsize()

    @property
    def closed(self) -> bool:
        """Whether the pipeline has stopped accepting new frames."""
        return self._closed

    def start(self) -> None:
        """Start the single ordered consumer task if not already running."""
        if self._task is None:
            self._task = asyncio.create_task(self._consume())

    async def submit(self, raw: bytes | str) -> bool:
        """Enqueue one frame, waiting bounded time; return False on saturation."""
        if self._closed:
            return False
        received = time.perf_counter()
        self.metrics.increment("events_received")
        try:
            await asyncio.wait_for(
                self._queue.put((raw, received)),
                timeout=self._submit_timeout_s,
            )
        except asyncio.TimeoutError:
            self.dropped += 1
            self.metrics.increment("events_dropped")
            LOGGER.error(
                "event queue full (%d); dropped frame after %.1fs wait",
                self.max_queue,
                self._submit_timeout_s,
            )
            return False
        self.metrics.observe(
            "event_receive_ms", (time.perf_counter() - received) * 1000.0
        )
        depth = self._queue.qsize()
        if depth > self.max_depth:
            self.max_depth = depth
        self.metrics.gauge("event_queue_depth", depth)
        return True

    async def _consume(self) -> None:
        """Process queued frames sequentially until the stop sentinel arrives."""
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            raw, received = item
            now = time.perf_counter()
            self.metrics.observe("queue_lag_ms", (now - received) * 1000.0)
            self.metrics.gauge("event_queue_depth", self._queue.qsize())
            started = time.perf_counter()
            try:
                result = self._handler(raw)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # noqa: BLE001 - one bad frame must not kill feed
                LOGGER.exception("event handler failed")
            finally:
                self.metrics.observe(
                    "handler_processing_ms",
                    (time.perf_counter() - started) * 1000.0,
                )
                self.processed += 1
                self.metrics.increment("events_processed")
                self._queue.task_done()

    async def drain(self, timeout: float = 10.0) -> bool:
        """Wait until all queued frames are processed or timeout expires."""
        if self._task is None:
            return True
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            LOGGER.error("event pipeline drain timed out with %d queued", self.queue_depth)
            return False

    async def aclose(self, drain_timeout: float = 10.0) -> None:
        """Stop accepting frames, drain what was accepted and join the task."""
        self._closed = True
        if self._task is None:
            return
        drained = await self.drain(drain_timeout)
        if not drained:
            # Never block shutdown on a full queue: cancel the stuck consumer.
            self._task.cancel()
        else:
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - shutdown must finish
            LOGGER.exception("event pipeline consumer failed during shutdown")
        self._task = None
