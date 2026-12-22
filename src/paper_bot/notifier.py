"""Best-effort async Telegram notification reporter for the lane.

Only the transport/lifecycle surface used by ``stream_migrate_lane.py`` is
kept here: markdown rendering, rate-limited sending, retry-after handling and
graceful start/stop/flush. Telegram failures are logged and never stop trading.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from dataclasses import dataclass
from typing import Any

import telegramify_markdown
from telegram import Bot, LinkPreviewOptions, MessageEntity
from telegram.error import RetryAfter, TelegramError

LOGGER = logging.getLogger(__name__)

DEFAULT_MIN_GAP_S = 1.1
MAX_MESSAGE_CHARS = 4_000


@dataclass(slots=True)
class ReporterConfig:
    """Telegram reporter connection and pacing settings."""

    bot_token: str | None = None
    chat_id: int | str | None = None
    enabled: bool = True
    commands: bool = False
    daily_summary: bool = False
    min_gap_s: float = DEFAULT_MIN_GAP_S


class TelegramReporter:
    """Best-effort async Telegram reporter with optional lifecycle support."""

    def __init__(self, config: ReporterConfig) -> None:
        """Store configuration and initialize per-process async state."""
        self.config = config
        self.stats: Any | None = None
        self.wallet: Any | None = None
        self.engine: Any | None = None
        self.rule: str = "baseline"
        self._bot: Bot | None = None
        self._app: Any | None = None
        self._lock = asyncio.Lock()
        self._last_sent = 0.0
        self._daily_task: asyncio.Task[None] | None = None
        self._pending: set[asyncio.Task[Any]] = set()
        self._started = False

    @classmethod
    def from_env(
        cls,
        env: dict[str, str],
        *,
        commands: bool = False,
        daily_summary: bool = False,
        min_gap_s: float = DEFAULT_MIN_GAP_S,
    ) -> "TelegramReporter":
        """Build a reporter from Telegram bot credentials in env/process env."""
        token = env.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
        raw_chat = env.get("TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
        chat_id: int | str | None = raw_chat
        if raw_chat:
            try:
                chat_id = int(raw_chat)
            except ValueError:
                chat_id = raw_chat
        return cls(
            ReporterConfig(
                bot_token=token,
                chat_id=chat_id,
                enabled=bool(token and chat_id),
                commands=commands,
                daily_summary=daily_summary,
                min_gap_s=min_gap_s,
            )
        )

    @property
    def enabled(self) -> bool:
        """Whether credentials are present and reporting is enabled."""
        return bool(
            self.config.enabled and self.config.bot_token and self.config.chat_id
        )

    async def start(self) -> bool:
        """Initialize the Telegram bot client; return whether startup succeeded."""
        if not self.enabled or self._started:
            return self._started
        assert self.config.bot_token is not None
        try:
            bot = Bot(self.config.bot_token)
            await bot.initialize()
            self._bot = bot
            self._started = True
            return True
        except Exception as exc:  # noqa: BLE001 - reporting is optional
            LOGGER.warning("Telegram reporter disabled: %s", exc)
            self._started = False
            return False

    async def stop(self) -> None:
        """Shut down the Telegram bot client and release its resources."""
        if self._daily_task is not None:
            self._daily_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._daily_task
            self._daily_task = None
        try:
            if self._bot is not None:
                await self._bot.shutdown()
        except Exception as exc:  # noqa: BLE001 - best effort shutdown
            LOGGER.warning("Telegram reporter shutdown failed: %s", exc)
        finally:
            self._app = None
            self._bot = None
            self._started = False

    def schedule(self, coro: Any) -> asyncio.Task[Any]:
        """Run a notification coroutine in the background and remember it."""
        task = asyncio.create_task(coro)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        return task

    async def flush(self, timeout: float = 20.0) -> None:
        """Wait for queued notifications so shutdown does not drop reports."""
        if not self._pending:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*list(self._pending), return_exceptions=True),
                timeout=timeout,
            )
        except TimeoutError:
            LOGGER.warning("Telegram reporter flush timed out")

    async def send_markdown(self, markdown: str, *, silent: bool = False) -> bool:
        """Render and send one Markdown message, retrying Telegram flood waits."""
        if not self.enabled or self._bot is None:
            LOGGER.debug("Telegram reporter disabled; dropping message")
            return False
        if len(markdown) > MAX_MESSAGE_CHARS:
            markdown = markdown[: MAX_MESSAGE_CHARS - 20] + "\n… (truncated)"
        try:
            text, entities = telegramify_markdown.convert(
                markdown, latex_escape=False
            )
        except Exception as exc:  # noqa: BLE001 - rendering failure is non-fatal
            LOGGER.warning("Telegram markdown render failed: %s", exc)
            return False

        ptb_entities = []
        for entity in entities or []:
            try:
                ptb_entities.append(MessageEntity.de_json(entity.to_dict(), self._bot))
            except Exception:  # noqa: BLE001 - skip bad entity, keep text
                continue

        async with self._lock:
            gap = self.config.min_gap_s - (
                asyncio.get_running_loop().time() - self._last_sent
            )
            if gap > 0:
                await asyncio.sleep(gap)
            try:
                await self._bot.send_message(
                    chat_id=self.config.chat_id,
                    text=text,
                    entities=ptb_entities or None,
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                    disable_notification=silent,
                )
                return True
            except RetryAfter as exc:
                LOGGER.warning("Telegram flood wait: %ss", exc.retry_after)
                await asyncio.sleep(float(exc.retry_after) + 1.0)
                return await self._retry_send(text, ptb_entities, silent)
            except TelegramError as exc:
                LOGGER.warning("Telegram send failed: %s", exc)
                return False
            finally:
                self._last_sent = asyncio.get_running_loop().time()

    async def _retry_send(
        self,
        text: str,
        entities: list[MessageEntity],
        silent: bool,
    ) -> bool:
        """Retry one Telegram send after a flood-wait delay."""
        assert self._bot is not None
        try:
            await self._bot.send_message(
                chat_id=self.config.chat_id,
                text=text,
                entities=entities or None,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=silent,
            )
            return True
        except TelegramError as exc:
            LOGGER.warning("Telegram retry failed: %s", exc)
            return False
