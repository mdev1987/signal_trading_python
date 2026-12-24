"""Shared imports and re-exports used by the lane mixins and engine."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import signal
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import httpx
import websockets

from config import apply_env_defaults, read_env_file
from execution_simulator import direct_buy_quote, direct_sell_quote, snapshot_from_event
from paper_bot.execution import (
    ATA_RENT_SOL,
    NETWORK_FEE_SOL,
    LiveExecutionConfig,
    LiveExecutionError,
    LiveFill,
    LiveSolanaExecutor,
    PreparedOrder,
    live_config_from_env,
)
from paper_bot.models import FillQuote
from paper_bot.notifier import TelegramReporter
from paper_bot.quotes import JupiterQuoteProvider, QuoteError, slippage_ladder

from .constants import (
    CANARY_V8,
    DEFAULT_POOLS,
    DEFAULT_URL,
    LIVE_STRATEGY_KEYS,
    LOGGER,
    MAX_PRINT_HISTORY,
    RETURN_CAP,
    STRATEGY_KEYS,
    WSOL_MINT,
)
from .filters import FilterRecorder
from .formatting import (
    _DIVIDER,
    _REASON_LABELS,
    _balance_line,
    _duration,
    _mint_short,
    _pct,
    _price,
    _quote_status,
    _rate,
    _utc,
    format_close_message,
    format_open_message,
)
from .helpers import (
    _dumps,
    _loads,
    _result,
    _sampled_out,
    _sha256,
    canonical_notional_sol,
    is_liquidity_candidate,
    pick_exit_price,
    quote_return,
    route_plan_summary,
    to_float,
    trade_return,
)
from .models import LaneConfig, PendingEntry, Position

__all__ = [
    "argparse", "asyncio", "contextlib", "fcntl", "hashlib", "json", "logging",
    "math", "os", "random", "signal", "sys", "time", "defaultdict", "deque",
    "asdict", "dataclass", "Path", "Any", "Iterable", "Mapping", "httpx",
    "websockets", "apply_env_defaults", "read_env_file", "direct_buy_quote",
    "direct_sell_quote", "snapshot_from_event", "ATA_RENT_SOL", "NETWORK_FEE_SOL",
    "LiveExecutionConfig", "LiveExecutionError", "LiveFill", "LiveSolanaExecutor",
    "PreparedOrder", "live_config_from_env", "FillQuote", "TelegramReporter",
    "JupiterQuoteProvider", "QuoteError", "slippage_ladder", "CANARY_V8", "DEFAULT_POOLS",
    "DEFAULT_URL", "LIVE_STRATEGY_KEYS", "LOGGER", "MAX_PRINT_HISTORY",
    "RETURN_CAP", "STRATEGY_KEYS", "WSOL_MINT", "FilterRecorder", "_DIVIDER",
    "_REASON_LABELS", "_balance_line", "_duration", "_mint_short", "_pct",
    "_price", "_quote_status", "_rate", "_utc", "format_close_message",
    "format_open_message", "_dumps", "_loads", "_result", "_sampled_out",
    "_sha256", "canonical_notional_sol", "is_liquidity_candidate",
    "pick_exit_price", "quote_return", "route_plan_summary", "to_float",
    "trade_return", "LaneConfig", "PendingEntry", "Position",
]
