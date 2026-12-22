"""Bounded, ordered event pipeline between the WebSocket receiver and lane.

A single consumer task processes frames in arrival order. The receiver never
awaits strategy or external API work directly: it only enqueues bounded frames
and is back-pressured if the processor falls behind. Saturation is explicit and
fail-closed: overflow marks the pipeline unusable and returns ``False`` so the
lane can block entries and rebuild from a clean connection. Unexpected handler
errors are critical and stop the consumer; only errors explicitly classified
as :class:`RecoverableEventError` are allowed to skip a frame and continue.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, Callable

from .constants import LOGGER
from .metrics import Metrics


class RecoverableEventError(Exception):
    """An explicitly recoverable per-frame error; processing may continue."""


class CriticalEventError(Exception):
    """An explicitly non-recoverable event error; fail closed and stop feed."""


class EventPipeline:
    """Bounded FIFO queue feeding one event handler in strict order."""

    def __init__(
        self,
        handler: Callable[[bytes | str], Any],
        *,
        metrics: Metrics | None = None,
        max_queue: int = 4096,
        submit_timeout_s: float = 5.0,
        on_critical_error: Callable[[BaseException], Any] | None = None,
        on_consumer_stopped: (
            Callable[[str, "EventPipeline"], Any] | None
        ) = None,
    ) -> None:
        """Create the pipeline; call :meth:`start` before submitting events."""
        self._handler = handler
        self.metrics = metrics or Metrics()
        self.max_queue = max(1, int(max_queue))
        self._submit_timeout_s = max(0.05, float(submit_timeout_s))
        self._on_critical_error = on_critical_error
        self._on_consumer_stopped = on_consumer_stopped
        self._intentional_stop = False
        self._handler_accepts_received = False
        try:
            parameters = inspect.signature(handler).parameters
            self._handler_accepts_received = (
                "received_at_ms" in parameters
                or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            )
        except (TypeError, ValueError):
            self._handler_accepts_received = False
        self._queue: asyncio.Queue[tuple[bytes | str, float, int] | None] = (
            asyncio.Queue(maxsize=self.max_queue)
        )
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self.overflowed = False
        self.critical_error: BaseException | None = None
        self.processed = 0
        self.failed = 0
        self.recoverable_failed = 0
        self.dropped = 0
        self.discarded = 0
        self.max_depth = 0

    @property
    def queue_depth(self) -> int:
        """Current number of frames waiting in the bounded queue."""
        return self._queue.qsize()

    @property
    def closed(self) -> bool:
        """Whether the pipeline has stopped accepting new frames."""
        return self._closed

    @property
    def consumer_alive(self) -> bool:
        """True only while the ordered consumer task is actually running."""
        task = self._task
        return task is not None and not task.done()

    @property
    def accepting(self) -> bool:
        """True only when the pipeline can accept and process new frames."""
        return (
            not self._closed
            and not self.overflowed
            and self.critical_error is None
            and self.consumer_alive
        )

    def start(self) -> None:
        """Start the single ordered consumer task if not already running."""
        if self._task is None and not self._closed:
            self._intentional_stop = False
            self._task = asyncio.create_task(self._consume())
            self._task.add_done_callback(self._consumer_done)

    def _consumer_done(self, task: asyncio.Task[None]) -> None:
        """Notify the lane immediately if the consumer stops unexpectedly.

        A normal ``abort``/``aclose`` is intentional and must not be reported
        as a new incident. A critical handler error is already reported by the
        critical-error callback. Anything else means ordered frame processing
        stopped while the feed may still look connected: fail closed now
        instead of waiting for the next frame to discover it.
        """
        if self._intentional_stop:
            return
        if self.critical_error is not None:
            return
        reason = "event_consumer_dead"
        exc: BaseException | None = None
        if not task.cancelled():
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                exc = None
        if self._task is task:
            self._task = None
        self._closed = True
        self._discard_pending()
        self.metrics.increment("event_consumer_terminated")
        if exc is not None:
            LOGGER.error(
                "event consumer terminated unexpectedly: %s: %s",
                type(exc).__name__,
                exc,
            )
        if self._on_consumer_stopped is not None:
            try:
                self._on_consumer_stopped(reason, self)
            except Exception:  # noqa: BLE001 - callback must not hide error
                LOGGER.exception("event consumer stop callback failed")

    async def submit(self, raw: bytes | str) -> bool:
        """Enqueue one frame, waiting bounded time; return False on failure."""
        if not self.accepting:
            self.metrics.increment("events_rejected")
            return False
        received = time.perf_counter()
        received_at_ms = int(time.time() * 1000)
        self.metrics.increment("events_received")
        try:
            await asyncio.wait_for(
                self._queue.put((raw, received, received_at_ms)),
                timeout=self._submit_timeout_s,
            )
        except asyncio.TimeoutError:
            # Fail closed: the dropped frame makes market data incomplete. The
            # lane checks this result and blocks entries until recovery.
            self.overflowed = True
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

    def _discard_pending(self) -> int:
        """Mark queued frames done and count them as discarded during failure."""
        count = 0
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._queue.task_done()
            count += 1
        if count:
            self.discarded += count
            self.metrics.increment("events_discarded", count)
        return count

    async def _consume(self) -> None:
        """Process queued frames sequentially until stop or a critical error."""
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            raw, received, received_at_ms = item
            now = time.perf_counter()
            self.metrics.observe("queue_lag_ms", (now - received) * 1000.0)
            self.metrics.gauge("event_queue_depth", self._queue.qsize())
            started = time.perf_counter()
            critical = False
            try:
                if self._handler_accepts_received:
                    result = self._handler(raw, received_at_ms=received_at_ms)
                else:
                    result = self._handler(raw)
                if asyncio.iscoroutine(result):
                    await result
            except RecoverableEventError as exc:
                self.failed += 1
                self.recoverable_failed += 1
                self.metrics.increment("events_failed")
                self.metrics.increment("events_failed_recoverable")
                LOGGER.warning("recoverable event handler error: %s", exc)
            except Exception as exc:  # noqa: BLE001 - fail closed on strategy errors
                self.failed += 1
                self.critical_error = exc
                self._closed = True
                critical = True
                self.metrics.increment("events_failed")
                self.metrics.increment("events_failed_critical")
                LOGGER.exception("critical event handler failure; stopping feed")
                # Drop queued frames: continuing with incomplete data would be
                # unsafe. The lane marks feed unhealthy and rebuilds on reconnect.
                self._discard_pending()
                if self._on_critical_error is not None:
                    try:
                        self._on_critical_error(exc)
                    except Exception:  # noqa: BLE001 - callback must not hide error
                        LOGGER.exception("critical error callback failed")
            else:
                self.processed += 1
                self.metrics.increment("events_processed")
            finally:
                self.metrics.observe(
                    "handler_processing_ms",
                    (time.perf_counter() - started) * 1000.0,
                )
                self._queue.task_done()
            if critical:
                return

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

    async def abort(self) -> None:
        """Stop immediately, cancel the consumer and discard queued frames."""
        self._intentional_stop = True
        self._closed = True
        task = self._task
        self._task = None
        if task is not None:
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001 - abort must finish
                LOGGER.exception("event pipeline consumer failed during abort")
        self._discard_pending()

    async def aclose(self, drain_timeout: float = 10.0) -> None:
        """Stop accepting frames, drain what was accepted and join the task."""
        self._intentional_stop = True
        self._closed = True
        task = self._task
        if task is None:
            self._discard_pending()
            return
        drained = await self.drain(drain_timeout)
        if not drained:
            # Never block shutdown on a full queue: cancel the stuck consumer.
            task.cancel()
        elif not task.done():
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - shutdown must finish
            LOGGER.exception("event pipeline consumer failed during shutdown")
        self._task = None
        self._discard_pending()
