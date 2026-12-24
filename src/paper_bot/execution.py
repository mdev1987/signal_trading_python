"""Live Solana execution through the Jupiter Swap API V2.

This module is the only place in the bot that signs or broadcasts a
transaction, and it is constructed only when ``--mode live`` is selected.
Paper mode never imports it, so a paper run cannot accidentally spend SOL.

Safety model
------------
* ``LIVE_TRADING_ENABLED=1`` is required in addition to ``--mode live``.
* The private key never leaves this process, is never logged, and is used only
  to sign the transaction Jupiter returns.
* A per-trade notional cap and an optional mint allowlist are enforced before
  the order request is built.
* Every failure is converted to :class:`~paper_bot.quotes.QuoteError` with a
  stable ``live_*`` reason, so the engine's existing retry/write-off paths keep
  working unchanged.

The API flow is::

    GET  /swap/v2/order    (with taker=pubkey) -> base64 transaction
    sign locally with solders
    POST /swap/v2/execute  -> confirmation + executed input/output amounts

The executed amounts, not the quote, are used for fill accounting.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .models import WSOL_MINT, FillQuote
from .quotes import (
    DEFAULT_MAX_SLIPPAGE_BPS,
    QuoteError,
    TokenMetadataResolver,
    normalize_price_impact_pct,
    slippage_ladder,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.jup.ag/swap/v2"
LAMPORTS_PER_SOL = 1_000_000_000
# Rent-exempt minimum for a 165-byte SPL token account (an ATA). Used as a
# conservative preflight estimate; recovered fills read the actual lamports
# from the transaction's account balances.
ATA_RENT_SOL = 0.00203928
# Base cluster fee for a swap, excluding the priority fee. Used only for the
# balance preflight; the executed fee is read from ``meta.fee``.
NETWORK_FEE_SOL = 0.000005
# Jupiter /order builds version 1 transactions. Solana RPC transaction reads
# must accept version 1 as well as legacy/version 0 transactions or they fail
# with a client version error after the swap has already confirmed.
RPC_MAX_SUPPORTED_TRANSACTION_VERSION = 1

# Marks the live path in logs and reports without exposing key material.
LIVE_QUOTE_SOURCE = "jupiter_live"

# RPC/transport failures during ATA maintenance that can succeed on a bounded
# retry with a fresh blockhash. Permanent configuration errors are excluded.
TRANSIENT_CLOSE_REASONS = frozenset(
    {
        "live_rpc_error",
        "live_rpc_timeout",
        "live_rpc_network",
        "live_rpc_http",
        "live_rpc_json",
        "live_rpc_blockhash",
        "live_rpc_send",
        "live_rpc_token_balance",
    }
)


def is_transient_close_reason(reason: str | None) -> bool:
    """Return True when an ATA close failure is worth retrying."""
    return reason in TRANSIENT_CLOSE_REASONS


# Bounded retries for ATA maintenance. Every retry builds and signs a fresh
# transaction/blockhash, so an expired blockhash or a transient RPC rejection
# cannot leave the rent locked after an otherwise successful sale.
CLOSE_ACCOUNT_ATTEMPTS = 3
CLOSE_ACCOUNT_RETRY_DELAY_S = 0.25


# Jupiter /order errorCode values that will not change by retrying the exact
# same request. "Inner terminal" short-circuits the retry loop at one
# tolerance; the outer slippage loop may still try a wider one, which is why a
# reason can appear in both sets. The names describe *which loop* the predicate
# stops, not whether the trade is abandoned.
_INNER_TERMINAL_LIVE_REASONS = frozenset(
    {
        "live_insufficient_funds",
        "live_insufficient_sol_for_gas",
        "live_swap_below_gasless_min",
        "live_missing_token_account",
        "live_order_build_failed",
    }
)

# Failures where a wider slippage tolerance can turn "no transaction" into a
# signed order. A fresh Pumpfun AMM pool is routinely unrouteable at 50 bps.
# Overlap with the inner-terminal set above is intentional (see its comment).
_OUTER_ESCALATABLE_LIVE_REASONS = frozenset(
    {
        "quote_no_route",
        "live_order_build_failed",
        "live_order_no_transaction",
        "live_order_rejected",
    }
)


def jupiter_error_reason(error_code: object, router: str | None = None) -> str:
    """Map a Jupiter /order ``errorCode`` to a stable reason string.

    From the Jupiter Swap API V2 docs (swap/v2 /order): when ``taker`` is
    defined and ``transaction`` is empty, ``errorCode`` is present. The
    meaning depends on the router that quoted the price, so callers must pass
    the response ``router`` field:

    Aggregator routers (metis, dflow, okx):
      - 1: Insufficient funds
      - 2: Insufficient SOL for gas
      - 3: Swap below minimum for gasless

    JupiterZ router:
      - 1: Insufficient balance to fund the swap
      - 2: Missing associated token account
      - 3: Quote could not be built into a transaction

    When ``router`` is missing or is not ``jupiterz``, the aggregator mapping
    is used. Unknown codes fall back to ``live_order_no_transaction``.
    """
    if error_code is None:
        return "live_order_no_transaction"
    try:
        code = int(error_code)
    except (TypeError, ValueError):
        return "live_order_no_transaction"
    if str(router or "").strip().lower() == "jupiterz":
        return {
            1: "live_insufficient_funds",
            2: "live_missing_token_account",
            3: "live_order_build_failed",
        }.get(code, "live_order_no_transaction")
    return {
        1: "live_insufficient_funds",
        2: "live_insufficient_sol_for_gas",
        3: "live_swap_below_gasless_min",
    }.get(code, "live_order_no_transaction")


class LiveExecutionError(QuoteError):
    """A live order failed before or during broadcast."""


@dataclass(frozen=True, slots=True)
class LiveExecutionConfig:
    """Runtime settings for signing and broadcasting swaps."""

    enabled: bool = False
    private_key: str = ""
    rpc_url: str = ""
    api_key: str = ""
    base_url: str = DEFAULT_BASE_URL
    slippage_bps: int = 50
    # Widest tolerance the order builder may try when the configured one does
    # not route. 10 % is the ceiling: past it the fill is no longer the trade
    # the backtest measured.
    max_slippage_bps: int = DEFAULT_MAX_SLIPPAGE_BPS
    max_notional_sol: float = 0.1
    allowlist: frozenset[str] = frozenset()
    timeout_s: float = 30.0
    retries: int = 2
    # Priority fee (lamports) and Jito MEV tip (lamports) help transactions
    # land faster during volatile pump launches, reducing entry slippage.
    # Set to 0 to let Jupiter determine fees automatically.
    priority_fee_lamports: int = 0
    jito_tip_lamports: int = 0
    # This lane trades freshly migrated pump-amm pools. The Pump.fun bonding
    # curve ("Pump.fun") is already complete at migration and any route through
    # it reverts with BondingCurveComplete (6005). Only Metis honours
    # excludeDexes, so force Metis and reject any non-AMM route before signing.
    exclude_routers: tuple[str, ...] = ("dflow", "okx", "jupiterz")
    exclude_dex_labels: tuple[str, ...] = ("Pump.fun",)
    allowed_route_labels: tuple[str, ...] = ("Pump.fun Amm",)

    def __post_init__(self) -> None:
        """Validate live execution caps, keys, fees and timeouts."""
        if self.slippage_bps < 0 or self.slippage_bps > 10_000:
            raise ValueError("slippage_bps must be in [0, 10000]")
        if self.max_slippage_bps < self.slippage_bps:
            raise ValueError("max_slippage_bps must be >= slippage_bps")
        if self.max_slippage_bps > 10_000:
            raise ValueError("max_slippage_bps must be <= 10000")
        if not math.isfinite(self.max_notional_sol) or self.max_notional_sol <= 0:
            raise ValueError("max_notional_sol must be positive and finite")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be a positive finite number")
        if self.retries < 1:
            raise ValueError("retries must be >= 1")
        if self.enabled and not self.private_key:
            raise ValueError(
                "live mode requires SOLANA_PRIVATE_KEY (base58 secret key)"
            )
        if self.priority_fee_lamports < 0:
            raise ValueError("priority_fee_lamports must be non-negative")
        if self.jito_tip_lamports < 0:
            raise ValueError("jito_tip_lamports must be non-negative")


@dataclass(slots=True)
class LiveFill:
    """Actual amounts reported by a confirmed on-chain swap."""

    price_sol: float
    size: float
    value_sol: float
    signature: str | None
    quote: FillQuote
    latency_ms: int | None = None
    fee_sol: float = 0.0
    fee_known: bool = False
    # Signed wallet lamport movement from token-account rent: positive when a
    # token account was created (SOL locked), negative when one was closed
    # (refunded). Rent is not trading PnL; the wallet ledger tracks it
    # separately.
    rent_sol: float = 0.0
    rent_known: bool = False
    confirmed_at_ms: int | None = None
    sign_ms: int | None = None
    broadcast_ms: int | None = None
    fill_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class CloseResult:
    """Outcome of closing one empty token account.

    ``state`` is one of:

    * ``closed`` — the account was closed and confirmed; refund fields are
      filled when the transaction could be read, otherwise ``None``.
    * ``already_closed`` — the account did not exist (nothing to reclaim).
    * ``not_empty`` — the account still holds tokens; it was not touched.
    * ``failed`` — the close transaction failed or could not be sent.
    * ``unconfirmed`` — sent but not confirmed before the deadline. Safe to
      retry: a still-open account fails the next preflight, a closed one is
      reported as ``already_closed``.
    """

    mint: str
    state: str
    signature: str | None = None
    slot: int | None = None
    # Cluster fee actually charged (includes priority fee).
    fee_sol: float | None = None
    # Gross rent returned to the owner (the closed account's lamport balance).
    refund_sol: float | None = None
    # Net wallet movement: refund minus fee.
    net_sol: float | None = None
    detail: str | None = None
    # Stable machine-readable failure reason, when one is known.
    reason: str | None = None
    # How many RPC attempts were spent on this result.
    attempts: int = 0


@dataclass(frozen=True, slots=True)
class PreparedOrder:
    """An unsigned Jupiter order plus the quote needed to guard it.

    ``prepare_buy`` / ``prepare_sell_raw`` build this without touching the
    private key. The caller can inspect the route, run the entry guards and
    only then call ``execute_prepared``. This is what keeps a rejected route
    from spending SOL: the old ``LiveQuoteProvider`` executed inside
    ``entry_quote``, before the migrate lane's guard could see it.
    """

    action: str
    side: str
    mint: str
    in_mint: str
    out_mint: str
    in_amount: int
    out_amount: int
    token_decimals: int
    price_sol: float
    price_impact_pct: float | None
    router: str | None
    request_id: str | None
    slippage_bps: int | None
    quoted_at_ms: int
    latency_ms: int | None
    transaction_b64: str
    raw: dict[str, Any]

    def to_row(self) -> dict[str, Any]:
        """Return the same shape the migrate lane records for a quote."""
        return {
            "kind": f"live_{self.action}",
            "mint": self.mint,
            "ok": True,
            "price_sol": self.price_sol,
            "in_amount": self.in_amount,
            "out_amount": self.out_amount,
            "price_impact_pct": self.price_impact_pct,
            "slippage_bps": self.slippage_bps,
            "latency_ms": self.latency_ms,
            "router": self.router,
            "request_id": self.request_id,
            "quoted_at": self.quoted_at_ms,
            "side": self.side,
        }


def _enabled(value: str | None) -> bool:
    """Return whether an environment flag string represents an enabled boolean."""
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def live_config_from_env(
    env: dict[str, str],
    *,
    enabled: bool,
    slippage_bps: int,
    max_notional_sol: float,
    priority_fee_lamports: int | None = None,
    jito_tip_lamports: int | None = None,
    max_slippage_bps: int | None = None,
) -> LiveExecutionConfig:
    """Build a live config from ``.env``/environment values.

    The caller must opt in twice: ``--mode live`` and
    ``LIVE_TRADING_ENABLED=1``. A missing key or RPC URL fails closed.

    Explicit ``priority_fee_lamports`` / ``jito_tip_lamports`` values (the CLI
    flags) take precedence over ``LIVE_PRIORITY_FEE_LAMPORTS`` /
    ``LIVE_JITO_TIP_LAMPORTS``. ``None`` means "not passed", so an explicit
    ``0`` can override a non-zero environment value.
    """
    import os

    def get(name: str, default: str = "") -> str:
        """Read one setting from the env mapping or process environment."""
        return (env.get(name) or os.environ.get(name) or default).strip()

    def parse_int(name: str, default: int) -> int:
        """Parse a required integer environment setting with a clear error."""
        raw = get(name, str(default)) or str(default)
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be an integer, got {raw!r}"
            ) from exc

    def parse_float(name: str, default: float) -> float:
        """Parse and finiteness-check a float environment setting."""
        raw = get(name, str(default)) or str(default)
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a number, got {raw!r}"
            ) from exc
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {raw!r}")
        return value

    def fee(cli_value: int | None, name: str) -> int:
        """Resolve an explicit CLI fee override or fallback environment fee."""
        if cli_value is not None:
            return cli_value
        return parse_int(name, 0)

    allow_raw = get("LIVE_MINT_ALLOWLIST")
    allowlist = frozenset(
        part.strip() for part in allow_raw.replace(",", " ").split() if part.strip()
    )
    if max_slippage_bps is None:
        max_slippage_bps = parse_int(
            "LIVE_MAX_SLIPPAGE_BPS", DEFAULT_MAX_SLIPPAGE_BPS
        )
    live_enabled = enabled and _enabled(get("LIVE_TRADING_ENABLED"))
    private_key = get("SOLANA_PRIVATE_KEY")
    if not private_key and live_enabled:
        # A password-encrypted envelope (SOLANA_PRIVATE_KEY_ENC) is decrypted
        # here, on boot, so the plain key never has to sit in .env. Imported
        # lazily so paper mode does not need cryptography.
        try:
            from key_crypto import KeyCryptoError, resolve_private_key
        except Exception as exc:  # noqa: BLE001 - missing crypto dependency
            raise LiveExecutionError(
                "live_key_unlock_failed",
                f"key crypto is unavailable: {type(exc).__name__}: {exc}",
            ) from exc
        try:
            private_key = resolve_private_key(env)
        except KeyCryptoError as exc:
            raise LiveExecutionError(
                "live_key_unlock_failed", str(exc)
            ) from exc
        except Exception as exc:  # noqa: BLE001 - unlock must fail closed
            raise LiveExecutionError(
                "live_key_unlock_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc
    return LiveExecutionConfig(
        enabled=live_enabled,
        private_key=private_key,
        rpc_url=get("SOLANA_RPC_URL"),
        api_key=get("JUPITER_API_KEY"),
        base_url=get("JUPITER_BASE_URL", DEFAULT_BASE_URL),
        slippage_bps=slippage_bps,
        max_slippage_bps=max_slippage_bps,
        max_notional_sol=max_notional_sol,
        allowlist=allowlist,
        timeout_s=parse_float("LIVE_HTTP_TIMEOUT_S", 30.0),
        retries=parse_int("LIVE_HTTP_RETRIES", 2),
        priority_fee_lamports=fee(
            priority_fee_lamports, "LIVE_PRIORITY_FEE_LAMPORTS"
        ),
        jito_tip_lamports=fee(jito_tip_lamports, "LIVE_JITO_TIP_LAMPORTS"),
    )


class LiveSolanaExecutor:
    """Sign and broadcast Jupiter swaps for a single taker wallet."""

    def __init__(
        self,
        config: LiveExecutionConfig,
        *,
        client: httpx.AsyncClient | None = None,
        metadata: TokenMetadataResolver | None = None,
    ) -> None:
        """Initialize the executor, metadata resolver and lazy key cache."""
        self.config = config
        self._client = client
        self._owns_client = client is None
        self.metadata = metadata or TokenMetadataResolver(
            api_key=config.api_key or None, timeout_s=config.timeout_s
        )
        self._keypair: Any | None = None
        self._pubkey: str | None = None
        # Some deployments reject maxSupportedTransactionVersion. Remember the
        # rejection so the slippage ladder does not pay a 400 at every level.
        self._v1_supported = True

    @property
    def enabled(self) -> bool:
        """Return whether live execution is explicitly enabled."""
        return bool(self.config.enabled)

    @property
    def public_key(self) -> str:
        """The taker wallet, derived from the key without exposing it."""
        return self._key()[1]

    def _key(self) -> tuple[Any, str]:
        """Load and cache the base58 ed25519 keypair and public wallet address."""
        if self._keypair is not None and self._pubkey is not None:
            return self._keypair, self._pubkey
        try:
            from solders.keypair import Keypair
        except ImportError as exc:  # pragma: no cover - packaging failure
            raise LiveExecutionError(
                "live_missing_solders",
                "install solders to enable live execution",
            ) from exc
        try:
            keypair = Keypair.from_base58_string(self.config.private_key)
        except Exception as exc:  # never echo the key material
            raise LiveExecutionError(
                "live_invalid_private_key", "SOLANA_PRIVATE_KEY is not base58"
            ) from exc
        self._keypair = keypair
        self._pubkey = str(keypair.pubkey())
        return keypair, self._pubkey

    def _client_or_create(self) -> httpx.AsyncClient:
        """Return the shared async HTTP client, creating it lazily."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.config.timeout_s),
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            )
        return self._client

    async def close(self) -> None:
        """Close owned HTTP and metadata clients."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
        if self.metadata is not None:
            await self.metadata.close()

    def _guard(self, mint: str, notional_sol: float | None) -> None:
        """Enforce live-enabled, notional cap and mint allowlist guards."""
        if not self.enabled:
            raise LiveExecutionError(
                "live_disabled",
                "live trading is off (set --mode live and LIVE_TRADING_ENABLED=1)",
            )
        if notional_sol is not None and notional_sol > self.config.max_notional_sol:
            raise LiveExecutionError(
                "live_notional_cap",
                f"{notional_sol} SOL > cap {self.config.max_notional_sol} SOL",
            )
        if self.config.allowlist and mint not in self.config.allowlist:
            raise LiveExecutionError("live_mint_not_allowlisted", mint)

    async def _order(
        self,
        params: dict[str, str],
        *,
        action: str,
        slippage_bps: int | None = None,
    ) -> dict[str, Any]:
        """Build a signed order, widening slippage when no route is found.

        The inner builder retries transient transport failures at one
        tolerance; this outer loop tries the tolerance ladder. Every live entry
        and exit goes through here, so neither can be dropped merely because
        the configured 50 bps did not route a seconds-old pool. An explicit
        ``slippage_bps`` starts at a pre-registered ladder level (used to
        escalate an exit after an on-chain slippage failure).
        """
        configured_base = max(0, int(self.config.slippage_bps))
        ladder = slippage_ladder(
            configured_base, self.config.max_slippage_bps
        )
        if slippage_bps is None:
            levels = ladder
        else:
            try:
                requested = int(slippage_bps)
            except (TypeError, ValueError) as exc:
                raise LiveExecutionError(
                    "live_slippage_invalid", f"invalid slippage: {slippage_bps!r}"
                ) from exc
            if requested not in ladder:
                raise LiveExecutionError(
                    "live_slippage_invalid",
                    f"{requested} bps is not in the live ladder {list(ladder)}",
                )
            levels = tuple(bps for bps in ladder if bps >= requested)
        last_error: LiveExecutionError | None = None
        for bps in levels:
            try:
                payload = await self._order_once(
                    {**params, "slippageBps": str(bps)}, action=action
                )
            except LiveExecutionError as exc:
                last_error = exc
                if exc.reason not in _OUTER_ESCALATABLE_LIVE_REASONS:
                    raise
                LOGGER.info(
                    "Jupiter %s found no order at %d bps (%s); widening",
                    action,
                    bps,
                    exc.reason,
                )
                continue
            except Exception as exc:  # noqa: BLE001 - normalize unexpected
                raise LiveExecutionError(
                    "live_order_failed",
                    f"{type(exc).__name__}: {exc}",
                ) from exc
            payload["_slippage_bps"] = bps
            if bps != levels[0]:
                LOGGER.warning(
                    "Jupiter %s needed %d bps (configured %d)",
                    action,
                    bps,
                    self.config.slippage_bps,
                )
            return payload
        assert last_error is not None
        raise last_error

    async def _order_once(
        self, params: dict[str, str], *, action: str
    ) -> dict[str, Any]:
        """Request one Jupiter /order at a fixed tolerance with bounded retries."""
        _, taker = self._key()
        request = {**params, "taker": taker}
        # Request v1 transactions when supported (more efficient, smaller).
        # Older deployments reject the parameter outright, so a 400 naming it
        # drops it and retries instead of failing every order.
        if self._v1_supported:
            request["maxSupportedTransactionVersion"] = "1"
        # Route only through migrated pump-amm liquidity. excludeDexes is a
        # Metis-only filter, so non-Metis routers are excluded first; the
        # response route is still validated before anything is signed.
        if self.config.exclude_routers:
            request["excludeRouters"] = ",".join(self.config.exclude_routers)
        if self.config.exclude_dex_labels:
            request["excludeDexes"] = ",".join(self.config.exclude_dex_labels)
        # Jupiter /order params that improve landing speed and efficiency
        # during volatile pump launches.
        if self.config.priority_fee_lamports > 0:
            request["priorityFeeLamports"] = str(self.config.priority_fee_lamports)
        if self.config.jito_tip_lamports > 0:
            request["jitoTipLamports"] = str(self.config.jito_tip_lamports)
        if (
            self.config.priority_fee_lamports > 0
            or self.config.jito_tip_lamports > 0
        ):
            # The configured priority fee and Jito tip are exact amounts, not
            # a ceiling Jupiter may silently lower.
            request["broadcastFeeType"] = "exactFee"
        client = self._client_or_create()
        headers = {"x-api-key": self.config.api_key} if self.config.api_key else {}
        last_error: QuoteError | None = None
        attempts = 0
        max_attempts = max(1, self.config.retries)
        while attempts < max_attempts:
            attempts += 1
            started = time.perf_counter()
            try:
                response = await client.get(
                    f"{self.config.base_url}/order", params=request, headers=headers
                )
            except httpx.TimeoutException as exc:
                last_error = LiveExecutionError("live_order_timeout", str(exc))
            except httpx.HTTPError as exc:
                last_error = LiveExecutionError("live_order_network", str(exc))
            except Exception as exc:  # noqa: BLE001 - normalize transport errors
                last_error = LiveExecutionError(
                    "live_order_network", f"{type(exc).__name__}: {exc}"
                )
            else:
                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        last_error = LiveExecutionError("live_order_json", str(exc))
                    else:
                        if not isinstance(payload, dict):
                            last_error = LiveExecutionError(
                                "live_order_json",
                                "Jupiter /order response is not a JSON object",
                            )
                        elif not payload.get("transaction"):
                            error_code = payload.get("errorCode")
                            error_msg = str(
                                payload.get("error")
                                or payload.get("errorMessage")
                                or ""
                            )
                            reason = jupiter_error_reason(
                                error_code, payload.get("router")
                            )
                            detail = (
                                f"{error_msg} (errorCode={error_code})"
                                if error_msg
                                else f"errorCode={error_code}"
                            )
                            last_error = LiveExecutionError(reason, detail)
                            if (
                                reason in _INNER_TERMINAL_LIVE_REASONS
                                or reason in _OUTER_ESCALATABLE_LIVE_REASONS
                            ):
                                # Either terminal at this tolerance or better
                                # tried with a wider one: repeating the identical
                                # order request only burns the entry window.
                                break
                        else:
                            payload["_latency_ms"] = int(
                                (time.perf_counter() - started) * 1000
                            )
                            payload["_quoted_at_ms"] = int(time.time() * 1000)
                            return payload
                elif response.status_code in (401, 403):
                    raise LiveExecutionError(
                        "live_order_auth", f"HTTP {response.status_code}"
                    )
                elif response.status_code == 400:
                    text = response.text[:300]
                    lowered = text.lower()
                    if (
                        "maxsupportedtransactionversion" in lowered
                        and "maxSupportedTransactionVersion" in request
                    ):
                        # The endpoint does not know the parameter: drop it for
                        # good (every later order and ladder level) and retry
                        # without spending one of the retry attempts.
                        self._v1_supported = False
                        request.pop("maxSupportedTransactionVersion")
                        attempts -= 1
                        continue
                    if "no route" in lowered or "not found" in lowered:
                        raise LiveExecutionError("quote_no_route", text)
                    last_error = LiveExecutionError("live_order_rejected", text)
                elif response.status_code == 429:
                    last_error = LiveExecutionError("live_rate_limited", "HTTP 429")
                else:
                    last_error = LiveExecutionError(
                        "live_order_server_error", f"HTTP {response.status_code}"
                    )
            if attempts < max_attempts:
                await asyncio.sleep(0.4 * (2 ** (attempts - 1)))
        assert last_error is not None
        raise last_error

    def _sign(self, transaction_b64: str) -> str:
        """Sign a base64 Jupiter transaction locally with the taker keypair."""
        try:
            from solders.transaction import VersionedTransaction
        except ImportError as exc:  # pragma: no cover - packaging failure
            raise LiveExecutionError(
                "live_missing_solders", "solders is required for live execution"
            ) from exc
        try:
            raw = base64.b64decode(transaction_b64, validate=True)
        except Exception as exc:  # never echo the transaction payload
            raise LiveExecutionError(
                "live_sign_failed",
                f"invalid transaction encoding: {type(exc).__name__}",
            ) from exc
        # v1 transactions use the 0x81 discriminator (SIMD-0385). solders
        # >= 0.29.0 is required to deserialize and sign them.
        is_v1 = bool(raw) and raw[0] == 0x81
        try:
            tx = VersionedTransaction.from_bytes(raw)
            keypair, _ = self._key()
            signed = VersionedTransaction(tx.message, [keypair])
        except LiveExecutionError:
            raise
        except Exception as exc:  # never echo the transaction payload
            if is_v1:
                raise LiveExecutionError(
                    "live_v1_unsupported",
                    "could not sign v1 transaction; require solders>=0.29.0",
                ) from exc
            raise LiveExecutionError(
                "live_sign_failed", f"could not sign transaction: {type(exc).__name__}"
            ) from exc
        return base64.b64encode(bytes(signed)).decode()

    def _signature(self, signed_b64: str) -> str | None:
        """Return the transaction signature without broadcasting it.

        The signature is computed from the locally signed bytes, so a journal
        can persist it *before* ``POST /execute``. If solders cannot parse the
        payload the caller still has the Jupiter ``requestId``; the trade is
        then marked unknown rather than retried blindly.
        """
        try:
            from solders.transaction import VersionedTransaction

            raw = base64.b64decode(signed_b64, validate=True)
            tx = VersionedTransaction.from_bytes(raw)
            return str(tx.signatures[0])
        except Exception:  # noqa: BLE001 - provenance only, never a trade failure
            return None

    def _validate_route(self, order: dict[str, Any]) -> None:
        """Reject a quote that is missing, unmigrated or off the pump-amm venue.

        A migrated pump token quotes on the Pump.fun AMM label. Jupiter can
        still return a stale route through the completed Pump.fun bonding-curve
        venue ("Pump.fun"), which reverts on-chain (BondingCurveComplete 6005)
        after fees are spent. Validate every hop before signing.
        """
        plan = order.get("routePlan")
        if not isinstance(plan, list) or not plan:
            raise LiveExecutionError(
                "live_route_missing", "order has no routePlan"
            )
        allowed = set(self.config.allowed_route_labels)
        for hop in plan:
            info = hop.get("swapInfo") if isinstance(hop, dict) else None
            label = info.get("label") if isinstance(info, dict) else None
            if label == "Pump.fun":
                raise LiveExecutionError(
                    "live_route_not_migrated",
                    "route uses the completed Pump.fun bonding curve",
                )
            if label not in allowed:
                raise LiveExecutionError(
                    "live_route_rejected",
                    f"route venue {label!r} is not allowed for live execution",
                )

    def _prepared_from_order(
        self,
        order: dict[str, Any],
        *,
        action: str,
        side: str,
        mint: str,
        token_decimals: int,
        in_mint: str,
        out_mint: str,
    ) -> PreparedOrder:
        """Validate an order response and build a PreparedOrder with quote metrics."""
        self._validate_route(order)
        in_raw = self._amount(order, "inAmount", "inputAmount")
        out_raw = self._amount(order, "outAmount", "outputAmount")
        if not in_raw or not out_raw:
            raise LiveExecutionError(
                "live_missing_quote_amounts", f"{action} order lacks amounts"
            )
        if side == "buy":
            size = out_raw / (10**token_decimals)
            value_sol = in_raw / LAMPORTS_PER_SOL
        else:
            size = in_raw / (10**token_decimals)
            value_sol = out_raw / LAMPORTS_PER_SOL
        if size <= 0 or value_sol <= 0:
            raise LiveExecutionError("live_zero_fill", f"{action} amounts are zero")
        transaction = order.get("transaction")
        if not transaction:
            raise LiveExecutionError(
                "live_order_no_transaction", f"{action} order has no transaction"
            )
        raw = {key: value for key, value in order.items() if key != "transaction"}
        return PreparedOrder(
            action=action,
            side=side,
            mint=mint,
            in_mint=in_mint,
            out_mint=out_mint,
            in_amount=int(in_raw),
            out_amount=int(out_raw),
            token_decimals=int(token_decimals),
            price_sol=value_sol / size,
            price_impact_pct=normalize_price_impact_pct(order),
            router=order.get("router"),
            request_id=order.get("requestId"),
            slippage_bps=order.get("_slippage_bps"),
            quoted_at_ms=int(order.get("_quoted_at_ms") or time.time() * 1000),
            latency_ms=order.get("_latency_ms"),
            transaction_b64=str(transaction),
            raw=raw,
        )

    async def _decimals(self, mint: str, decimals: int | None) -> int:
        """Resolve token decimals, normalizing every failure to a live error.

        ``TokenMetadataResolver`` raises plain ``QuoteError`` (for example
        ``unknown_decimals`` or ``token_metadata_http``) for non-pump mints.
        The live lane only catches ``LiveExecutionError`` at its execution
        boundaries, so convert metadata/transport failures here instead of
        letting a quote exception escape a live order path.
        """
        try:
            return await self.metadata.decimals(mint, decimals)
        except LiveExecutionError:
            raise
        except QuoteError as exc:
            detail = f"{exc.reason}: {exc.detail}" if exc.detail else exc.reason
            raise LiveExecutionError("live_metadata_failed", detail) from exc
        except Exception as exc:  # noqa: BLE001 - never leak metadata errors
            raise LiveExecutionError(
                "live_metadata_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    async def prepare_buy(
        self,
        mint: str,
        notional_sol: float,
        *,
        decimals: int | None = None,
    ) -> PreparedOrder:
        """Build and quote a buy without signing or broadcasting it."""
        try:
            self._guard(mint, notional_sol)
            amount = max(1, round(notional_sol * LAMPORTS_PER_SOL))
            order = await self._order(
                {
                    "inputMint": WSOL_MINT,
                    "outputMint": mint,
                    "amount": str(amount),
                    "swapMode": "ExactIn",
                },
                action="entry",
            )
            token_decimals = await self._decimals(mint, decimals)
            return self._prepared_from_order(
                order,
                action="entry",
                side="buy",
                mint=mint,
                token_decimals=token_decimals,
                in_mint=WSOL_MINT,
                out_mint=mint,
            )
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize prepare failures
            raise LiveExecutionError(
                "live_prepare_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    async def prepare_sell_raw(
        self,
        mint: str,
        raw_amount: int,
        *,
        decimals: int | None = None,
        slippage_bps: int | None = None,
    ) -> PreparedOrder:
        """Quote a sell of the exact raw token amount the buy returned."""
        try:
            self._guard(mint, None)
            if raw_amount <= 0:
                raise LiveExecutionError("live_zero_amount", str(raw_amount))
            order = await self._order(
                {
                    "inputMint": mint,
                    "outputMint": WSOL_MINT,
                    "amount": str(int(raw_amount)),
                    "swapMode": "ExactIn",
                },
                action="exit",
                slippage_bps=slippage_bps,
            )
            token_decimals = await self._decimals(mint, decimals)
            return self._prepared_from_order(
                order,
                action="exit",
                side="sell",
                mint=mint,
                token_decimals=token_decimals,
                in_mint=mint,
                out_mint=WSOL_MINT,
            )
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize prepare failures
            raise LiveExecutionError(
                "live_prepare_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    async def prepare_sell(
        self,
        mint: str,
        size_tokens: float,
        *,
        decimals: int | None = None,
    ) -> PreparedOrder:
        """Resolve decimals and prepare a whole-token sell order."""
        try:
            token_decimals = await self._decimals(mint, decimals)
            amount = round(size_tokens * (10**token_decimals))
            return await self.prepare_sell_raw(
                mint, amount, decimals=token_decimals
            )
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize prepare failures
            raise LiveExecutionError(
                "live_prepare_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    async def execute_prepared(
        self,
        prepared: PreparedOrder,
        *,
        before_broadcast: Any | None = None,
    ) -> LiveFill:
        """Sign and broadcast a prepared order, using executed amounts.

        ``before_broadcast`` runs after local signing and before the HTTP POST.
        The migrate lane uses it to persist the signature, so a timeout can be
        reconciled instead of retried.
        """
        started = time.perf_counter()
        signed = self._sign(prepared.transaction_b64)
        sign_ms = int((time.perf_counter() - started) * 1000)
        signature = self._signature(signed)
        if before_broadcast is not None:
            try:
                result = before_broadcast(prepared, signed, signature)
                if inspect.isawaitable(result):
                    await result
            except LiveExecutionError:
                raise
            except Exception as exc:  # noqa: BLE001 - journal/pre-broadcast
                raise LiveExecutionError(
                    "live_journal_failed",
                    f"{type(exc).__name__}: {exc}",
                ) from exc
        broadcast_started = time.perf_counter()
        try:
            result = await self._post_execute(
                signed, prepared.request_id, action=prepared.action
            )
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - broadcast is ambiguous
            raise LiveExecutionError(
                "live_execute_network", f"{type(exc).__name__}: {exc}"
            ) from exc
        broadcast_ms = int((time.perf_counter() - broadcast_started) * 1000)
        try:
            # Book the wallet amounts, not the swap-route result. Per the
            # Swap API V2 /execute contract, totalInputAmount includes a fee
            # collected in the input mint and totalOutputAmount excludes one
            # collected in the output mint; *AmountResult are the route
            # amounts around those fees. Both sets stay in ``raw['execute']``.
            in_raw = self._amount(result, "totalInputAmount")
            out_raw = self._amount(result, "totalOutputAmount")
            if in_raw is None or out_raw is None:
                # The response did not report both actual wallet amounts.
                # Falling back to the prepared quote would report a fill that
                # was never verified, so treat the outcome as ambiguous; the
                # caller rebuilds it from the confirmed transaction's deltas.
                raise LiveExecutionError(
                    "live_missing_executed_amounts",
                    "execution response omitted totalInputAmount or "
                    "totalOutputAmount",
                )
            if prepared.side == "buy":
                size = out_raw / (10**prepared.token_decimals)
                value_sol = in_raw / LAMPORTS_PER_SOL
                fill_ratio = (
                    out_raw / prepared.out_amount
                    if prepared.out_amount
                    else None
                )
            else:
                size = in_raw / (10**prepared.token_decimals)
                value_sol = out_raw / LAMPORTS_PER_SOL
                fill_ratio = (
                    in_raw / prepared.in_amount
                    if prepared.in_amount
                    else None
                )
            if size <= 0 or value_sol <= 0:
                raise LiveExecutionError(
                    "live_zero_fill", "executed amounts are zero"
                )
            quote = FillQuote(
                price_sol=value_sol / size,
                source=LIVE_QUOTE_SOURCE,
                in_amount=in_raw,
                out_amount=out_raw,
                price_impact_pct=prepared.price_impact_pct,
                router=prepared.router or "jupiter",
                request_id=prepared.request_id,
                latency_ms=prepared.latency_ms,
                quoted_at_ms=prepared.quoted_at_ms,
                slippage_bps=prepared.slippage_bps,
                raw={"prepared": prepared.raw, "execute": result},
            )
            return LiveFill(
                price_sol=quote.price_sol,
                size=size,
                value_sol=value_sol,
                signature=str(
                    result.get("signature")
                    or result.get("txid")
                    or signature
                    or ""
                ),
                quote=quote,
                latency_ms=prepared.latency_ms,
                confirmed_at_ms=int(time.time() * 1000),
                sign_ms=sign_ms,
                broadcast_ms=broadcast_ms,
                fill_ratio=fill_ratio,
            )
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize malformed result
            raise LiveExecutionError(
                "live_execute_result_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc

    async def _rpc(self, method: str, params: list[Any]) -> Any:
        """Call the configured Solana RPC; never log the URL or key."""
        if not self.config.rpc_url:
            raise LiveExecutionError("live_missing_rpc", "SOLANA_RPC_URL is empty")
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        try:
            client = self._client_or_create()
            response = await client.post(self.config.rpc_url, json=body)
        except httpx.TimeoutException as exc:
            raise LiveExecutionError("live_rpc_timeout", str(exc)) from exc
        except httpx.HTTPError as exc:
            raise LiveExecutionError("live_rpc_network", str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - normalize RPC transport errors
            raise LiveExecutionError(
                "live_rpc_network", f"{type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise LiveExecutionError(
                "live_rpc_http", f"HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LiveExecutionError("live_rpc_json", str(exc)) from exc
        if not isinstance(payload, dict):
            raise LiveExecutionError(
                "live_rpc_json", "RPC response is not a JSON object"
            )
        if payload.get("error"):
            raise LiveExecutionError(
                "live_rpc_error", str(payload["error"])[:240]
            )
        return payload.get("result")

    async def sol_balance(self) -> float:
        """Fetch the taker wallet native SOL balance via RPC."""
        try:
            _, pubkey = self._key()
            result = await self._rpc("getBalance", [pubkey])
            value = result.get("value") if isinstance(result, dict) else None
            if value is None or isinstance(value, bool):
                raise LiveExecutionError(
                    "live_rpc_balance", "getBalance returned no value"
                )
            lamports = float(value)
            if not math.isfinite(lamports) or lamports < 0:
                raise LiveExecutionError(
                    "live_rpc_balance", f"getBalance returned {value!r}"
                )
            return lamports / LAMPORTS_PER_SOL
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize malformed balance
            raise LiveExecutionError(
                "live_rpc_balance", f"{type(exc).__name__}: {exc}"
            ) from exc

    async def token_balance_raw(self, mint: str) -> int:
        """Sum raw token balances for one mint across owner token accounts."""
        try:
            _, pubkey = self._key()
            result = await self._rpc(
                "getTokenAccountsByOwner",
                [pubkey, {"mint": mint}, {"encoding": "jsonParsed"}],
            )
            if not isinstance(result, dict) or not isinstance(
                result.get("value"), list
            ):
                raise LiveExecutionError(
                    "live_rpc_token_balance",
                    "getTokenAccountsByOwner returned no account list",
                )
            accounts = result.get("value") or []
            total = 0
            for account in accounts:
                try:
                    total += int(
                        account["account"]["data"]["parsed"]["info"][
                            "tokenAmount"
                        ]["amount"]
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            return total
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize malformed accounts
            raise LiveExecutionError(
                "live_rpc_token_balance", f"{type(exc).__name__}: {exc}"
            ) from exc

    async def close_token_account(self, mint: str) -> str:
        """Close the owner's empty ATA for ``mint`` and reclaim its rent.

        Maintenance only, not a swap: the caller must first verify the account
        holds zero tokens. ``CloseAccount`` refuses a non-zero balance, so this
        can never move tokens; it returns the rent deposit to the owner. The
        transaction is built locally and sent through ``sendTransaction``
        rather than Jupiter.
        """
        try:
            from solders.hash import Hash
            from solders.pubkey import Pubkey

            from rent_reclaim import (
                TOKEN_PROGRAM_IDS,
                build_close_transaction,
            )
        except ImportError as exc:  # pragma: no cover - packaging failure
            raise LiveExecutionError(
                "live_missing_solders",
                "solders is required for ATA reclaim",
            ) from exc
        try:
            keypair, _ = self._key()
            result = await self._rpc(
                "getLatestBlockhash", [{"commitment": "confirmed"}]
            )
            value = result.get("value") if isinstance(result, dict) else None
            blockhash = value.get("blockhash") if isinstance(value, dict) else None
            if not blockhash:
                raise LiveExecutionError(
                    "live_rpc_blockhash",
                    "getLatestBlockhash returned no blockhash",
                )
            mint_info = await self._rpc(
                "getAccountInfo", [mint, {"encoding": "jsonParsed"}]
            )
            mint_value = (
                mint_info.get("value") if isinstance(mint_info, dict) else None
            )
            token_program_id = (
                mint_value.get("owner") if isinstance(mint_value, dict) else None
            )
            if token_program_id not in TOKEN_PROGRAM_IDS:
                raise LiveExecutionError(
                    "live_close_token_program",
                    f"mint {mint} has unexpected token program: "
                    f"{token_program_id!r}",
                )
            transaction = build_close_transaction(
                keypair,
                Pubkey.from_string(mint),
                Hash.from_string(blockhash),
                token_program_id,
            )
            signed = base64.b64encode(bytes(transaction)).decode()
            signature = await self._rpc(
                "sendTransaction",
                [
                    signed,
                    {
                        "encoding": "base64",
                        "skipPreflight": False,
                        "preflightCommitment": "confirmed",
                    },
                ],
            )
            if not isinstance(signature, str) or not signature:
                raise LiveExecutionError(
                    "live_rpc_send", "sendTransaction returned no signature"
                )
            return signature
        except LiveExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize close failures
            raise LiveExecutionError(
                "live_close_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _close_failure(exc: BaseException) -> tuple[str, str]:
        """Return a stable reason and the full (non-secret) error detail."""
        reason = str(getattr(exc, "reason", "") or type(exc).__name__)
        detail = str(exc) or reason
        return reason, detail[:500]

    async def close_account_and_confirm(
        self,
        mint: str,
        *,
        timeout_s: float = 30.0,
        poll_s: float = 1.0,
        attempts: int = CLOSE_ACCOUNT_ATTEMPTS,
        retry_delay_s: float = CLOSE_ACCOUNT_RETRY_DELAY_S,
    ) -> CloseResult:
        """Close an empty ATA, confirm it, and read the real refund.

        Idempotent by construction: it checks the token balance first and
        refuses to touch a non-empty account, and a missing account is reported
        as ``already_closed``. Transient RPC failures are retried up to
        ``attempts`` times; every attempt rebuys the blockhash and rebuilds the
        close transaction. A failed/unconfirmed result is safe to retry later
        because the next preflight distinguishes an open account from a closed
        one. Failure details and the stable reason are preserved for the
        journal.
        """
        from rent_reclaim import is_absent_account_error

        max_attempts = max(1, int(attempts))
        delay = max(0.0, float(retry_delay_s))
        last: CloseResult | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                raw = await self.token_balance_raw(mint)
            except Exception as exc:  # noqa: BLE001 - maintenance must not crash
                reason, detail = self._close_failure(exc)
                last = CloseResult(
                    mint=mint,
                    state="failed",
                    detail=detail,
                    reason=reason,
                    attempts=attempt,
                )
                if is_transient_close_reason(reason) and attempt < max_attempts:
                    await asyncio.sleep(delay)
                    continue
                return last
            if raw > 0:
                return CloseResult(
                    mint=mint,
                    state="not_empty",
                    detail=f"{raw} raw units",
                    reason="not_empty",
                    attempts=attempt,
                )
            try:
                signature = await self.close_token_account(mint)
            except Exception as exc:  # noqa: BLE001 - maintenance must not crash
                reason, detail = self._close_failure(exc)
                if is_absent_account_error(str(exc)):
                    return CloseResult(
                        mint=mint,
                        state="already_closed",
                        detail=detail,
                        reason=reason,
                        attempts=attempt,
                    )
                last = CloseResult(
                    mint=mint,
                    state="failed",
                    detail=detail,
                    reason=reason,
                    attempts=attempt,
                )
                if is_transient_close_reason(reason) and attempt < max_attempts:
                    await asyncio.sleep(delay)
                    continue
                return last

            deadline = time.monotonic() + max(1.0, timeout_s)
            status: dict[str, Any] = {"state": "not_found"}
            while True:
                try:
                    status = await self.signature_status(signature)
                except Exception as exc:  # noqa: BLE001 - maintenance must not crash
                    reason, detail = self._close_failure(exc)
                    status = {"state": "unknown", "err": detail}
                if status.get("state") in ("confirmed", "failed"):
                    break
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(max(0.2, poll_s))

            if status.get("state") == "failed":
                detail = str(status.get("err"))
                if is_absent_account_error(detail):
                    return CloseResult(
                        mint=mint,
                        state="already_closed",
                        signature=signature,
                        detail=detail,
                        reason="live_close_absent",
                        attempts=attempt,
                    )
                return CloseResult(
                    mint=mint,
                    state="failed",
                    signature=signature,
                    detail=detail,
                    reason="live_close_failed",
                    attempts=attempt,
                )
            if status.get("state") != "confirmed":
                return CloseResult(
                    mint=mint,
                    state="unconfirmed",
                    signature=signature,
                    detail=str(status.get("state")),
                    reason="live_close_unconfirmed",
                    attempts=attempt,
                )
            fee_sol, refund_sol, net_sol = await self._close_economics(signature)
            return CloseResult(
                mint=mint,
                state="closed",
                signature=signature,
                slot=status.get("slot"),
                fee_sol=fee_sol,
                refund_sol=refund_sol,
                net_sol=net_sol,
                attempts=attempt,
            )
        assert last is not None
        return last

    async def _close_economics(
        self, signature: str
    ) -> tuple[float | None, float | None, float | None]:
        """Read close transaction fee/refund/net wallet movement best-effort."""
        try:
            return await self._close_economics_inner(signature)
        except Exception:  # noqa: BLE001 - economics is best effort
            return None, None, None

    async def _close_economics_inner(
        self, signature: str
    ) -> tuple[float | None, float | None, float | None]:
        """Fee, gross rent refund and net wallet delta for a close transaction.

        A ``CloseAccount`` transaction only moves rent and pays the fee, so the
        owner's lamport delta is ``refund - fee``. Reading it from the on-chain
        balances keeps the ledger honest even if rent changes: nothing is
        assumed from the current constant.
        """
        try:
            result = await self._rpc(
                "getTransaction",
                [
                    signature,
                    {
                        "encoding": "jsonParsed",
                        "commitment": "confirmed",
                        "maxSupportedTransactionVersion": (
                            RPC_MAX_SUPPORTED_TRANSACTION_VERSION
                        ),
                    },
                ],
            )
        except LiveExecutionError:
            return None, None, None
        if not isinstance(result, dict):
            return None, None, None
        meta = result.get("meta")
        if not isinstance(meta, dict) or meta.get("err"):
            return None, None, None
        _, pubkey = self._key()
        transaction = result.get("transaction")
        if not isinstance(transaction, dict):
            return None, None, None
        message = transaction.get("message")
        if not isinstance(message, dict):
            return None, None, None
        account_keys = message.get("accountKeys") or []
        index = None
        for position, entry in enumerate(account_keys):
            key = entry.get("pubkey") if isinstance(entry, dict) else entry
            if key == pubkey:
                index = position
                break
        if index is None:
            return None, None, None
        pre_balances = meta.get("preBalances")
        post_balances = meta.get("postBalances")
        if (
            not isinstance(pre_balances, list)
            or not isinstance(post_balances, list)
            or index >= len(pre_balances)
            or index >= len(post_balances)
        ):
            return None, None, None
        try:
            net_sol = (
                int(post_balances[index]) - int(pre_balances[index])
            ) / LAMPORTS_PER_SOL
            fee_sol = max(0.0, int(meta.get("fee") or 0) / LAMPORTS_PER_SOL)
        except (TypeError, ValueError):
            return None, None, None
        return fee_sol, net_sol + fee_sol, net_sol

    async def signature_status(self, signature: str) -> dict[str, Any]:
        """Query and normalize RPC confirmation status for a signature."""
        result = await self._rpc(
            "getSignatureStatuses",
            [[signature], {"searchTransactionHistory": True}],
        )
        if not isinstance(result, dict) or "value" not in result:
            return {"state": "unknown"}
        values = result.get("value")
        if values is not None and not isinstance(values, list):
            return {"state": "unknown"}
        status = values[0] if values else None
        if status is None:
            return {"state": "not_found"}
        if not isinstance(status, dict):
            return {"state": "unknown"}
        if status.get("err"):
            return {"state": "failed", "err": status.get("err")}
        confirmation = str(status.get("confirmationStatus") or "processed")
        state = "confirmed" if confirmation in ("confirmed", "finalized") else "pending"
        return {
            "state": state,
            "confirmation_status": confirmation,
            "slot": status.get("slot"),
        }

    async def transaction_fee(self, signature: str | None) -> float | None:
        """Return the fee paid by a confirmed transaction, best effort.

        ``meta.fee`` is the total fee charged by the cluster, including the
        priority fee. A Jito tip is a transfer instruction and is not included;
        the canary audit reports it separately if a tip is configured.
        """
        if not signature:
            return None
        try:
            result = await self._rpc(
                "getTransaction",
                [
                    signature,
                    {
                        "encoding": "jsonParsed",
                        "commitment": "confirmed",
                        "maxSupportedTransactionVersion": (
                            RPC_MAX_SUPPORTED_TRANSACTION_VERSION
                        ),
                    },
                ],
            )
        except Exception:  # noqa: BLE001 - fee lookup is best effort
            return None
        if not isinstance(result, dict):
            return None
        meta = result.get("meta")
        fee = meta.get("fee") if isinstance(meta, dict) else None
        try:
            lamports = int(fee)
        except (TypeError, ValueError):
            return None
        return max(0.0, lamports / LAMPORTS_PER_SOL)

    async def transaction_deltas(
        self, signature: str | None, mint: str
    ) -> dict[str, float | int] | None:
        """Return confirmed SOL/token deltas and fee/rent components best-effort."""
        try:
            return await self._transaction_deltas_inner(signature, mint)
        except Exception:  # noqa: BLE001 - callers treat None as unresolved
            return None

    async def _transaction_deltas_inner(
        self, signature: str | None, mint: str
    ) -> dict[str, float | int] | None:
        """Actual SOL and token movement for ``mint`` in a confirmed tx.

        Returns the taker's net lamport change (negative on a buy), the raw
        token change (positive on a buy), and the non-swap SOL components that
        must not be booked as trade value:

        - ``fee_sol``: cluster fee from ``meta.fee`` (includes priority fee);
        - ``tip_sol``: the configured Jito tip, a transfer inside the tx;
        - ``rent_sol``: actual token-account rent movement read from the
          account balances (positive when an ATA was created, negative when
          one was closed);
        - ``rent_known``: false when the balances needed for ``rent_sol`` were
          unavailable, so callers do not treat zero as a verified value.

        ``None`` means the transaction or its balance entries are unavailable.
        Callers must treat that as unresolved, not as a zero fill.

        A Jupiter-built swap moves taker lamports only for the swap, the
        cluster fee, the configured tip and token-account rent, which is what
        this decomposition assumes. A transfer added to the same transaction by
        something else would remain in ``sol_delta``.
        """
        if not signature:
            return None
        try:
            result = await self._rpc(
                "getTransaction",
                [
                    signature,
                    {
                        "encoding": "jsonParsed",
                        "commitment": "confirmed",
                        "maxSupportedTransactionVersion": (
                            RPC_MAX_SUPPORTED_TRANSACTION_VERSION
                        ),
                    },
                ],
            )
        except Exception:  # noqa: BLE001 - best effort read
            return None
        if not isinstance(result, dict):
            return None
        meta = result.get("meta")
        if not isinstance(meta, dict) or meta.get("err"):
            return None
        _, pubkey = self._key()
        transaction = result.get("transaction")
        if not isinstance(transaction, dict):
            return None
        message = transaction.get("message")
        if not isinstance(message, dict):
            return None
        account_keys = message.get("accountKeys") or []
        index = None
        for position, entry in enumerate(account_keys):
            key = entry.get("pubkey") if isinstance(entry, dict) else entry
            if key == pubkey:
                index = position
                break
        if index is None:
            return None
        pre_balances = meta.get("preBalances")
        post_balances = meta.get("postBalances")
        if (
            not isinstance(pre_balances, list)
            or not isinstance(post_balances, list)
            or index >= len(pre_balances)
            or index >= len(post_balances)
        ):
            return None
        try:
            sol_delta = (
                int(post_balances[index]) - int(pre_balances[index])
            ) / LAMPORTS_PER_SOL
        except (TypeError, ValueError):
            return None

        def token_accounts(rows: object) -> tuple[int, set[int]] | None:
            """Sum the taker's target-mint tokens and collect token-account indices.

            Every token-account row contributes its account index, including
            accounts owned by fee recipients or intermediate routes: the taker
            pays to create any token account that appears in a Jupiter swap.
            Only target-mint rows owned by the taker contribute to the token
            balance delta.
            """
            if not isinstance(rows, list):
                return None
            total = 0
            indices: set[int] = set()
            for row in rows:
                if not isinstance(row, dict):
                    continue
                index = row.get("accountIndex")
                if isinstance(index, int):
                    indices.add(index)
                if row.get("mint") != mint or row.get("owner") != pubkey:
                    continue
                try:
                    total += int(
                        row["uiTokenAmount"]["amount"]  # type: ignore[index]
                    )
                except (KeyError, TypeError, ValueError):
                    return None
            return total, indices

        pre = token_accounts(meta.get("preTokenBalances"))
        post = token_accounts(meta.get("postTokenBalances"))
        if pre is None or post is None:
            return None
        pre_tokens, pre_indices = pre
        post_tokens, post_indices = post
        if pre_tokens == 0 and post_tokens == 0:
            # No token movement for this mint: not the swap we are recovering.
            return None
        # Rent is the actual lamport movement of token accounts that appeared
        # or disappeared in this transaction, read from the account balances
        # rather than assumed. The taker pays for every token account created
        # by a Jupiter swap, including fee-recipient accounts, so all token
        # balance rows contribute moved account indices. A created account
        # locks SOL (positive); a closed one refunds it (negative). An account
        # that exists both before and after moved no rent.
        pre_balances = meta.get("preBalances")
        post_balances = meta.get("postBalances")
        rent_lamports = 0
        rent_known = True
        moved = (pre_indices | post_indices) - (pre_indices & post_indices)
        if moved:
            if not isinstance(pre_balances, list) or not isinstance(
                post_balances, list
            ):
                rent_known = False
            else:
                try:
                    for index in moved:
                        if index in post_indices:
                            rent_lamports += int(post_balances[index])
                        else:
                            rent_lamports -= int(pre_balances[index])
                except (IndexError, TypeError, ValueError):
                    rent_lamports = 0
                    rent_known = False
        try:
            fee_lamports = int(meta.get("fee") or 0)
        except (TypeError, ValueError):
            fee_lamports = 0
        tip_lamports = int(self.config.jito_tip_lamports or 0)
        return {
            "sol_delta": sol_delta,
            "token_delta": post_tokens - pre_tokens,
            "fee_sol": max(0.0, fee_lamports / LAMPORTS_PER_SOL),
            "tip_sol": max(0.0, tip_lamports / LAMPORTS_PER_SOL),
            "rent_sol": rent_lamports / LAMPORTS_PER_SOL,
            "rent_known": rent_known,
        }

    async def reconcile(self, signature: str | None) -> str:
        """Classify a broadcast whose outcome is not known."""
        if not signature:
            return "unknown"
        try:
            status = await self.signature_status(signature)
        except Exception:  # noqa: BLE001 - unknown must block, never crash
            return "unknown"
        if not isinstance(status, dict):
            return "unknown"
        return str(status.get("state") or "unknown")

    async def _execute(
        self, order: dict[str, Any], *, action: str
    ) -> dict[str, Any]:
        """Sign and broadcast a legacy order payload directly."""
        signed = self._sign(str(order["transaction"]))
        return await self._post_execute(
            signed, order.get("requestId", ""), action=action
        )

    async def _post_execute(
        self, signed: str, request_id: str | None, *, action: str
    ) -> dict[str, Any]:
        """Submit a signed transaction to Jupiter /execute and validate its response."""
        headers = {"x-api-key": self.config.api_key} if self.config.api_key else {}
        body = {
            "signedTransaction": signed,
            "requestId": request_id or "",
        }
        try:
            client = self._client_or_create()
            response = await client.post(
                f"{self.config.base_url}/execute", json=body, headers=headers
            )
        except httpx.TimeoutException as exc:
            raise LiveExecutionError(
                "live_execute_timeout",
                f"{action} broadcast timed out; check the wallet before retrying",
            ) from exc
        except httpx.HTTPError as exc:
            raise LiveExecutionError("live_execute_network", str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - broadcast outcome is ambiguous
            raise LiveExecutionError(
                "live_execute_network", f"{type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code in (401, 403):
            raise LiveExecutionError(
                "live_execute_auth", f"HTTP {response.status_code}"
            )
        if response.status_code >= 500 or response.status_code in (408, 429):
            # A proxy or gateway can return this after the order reached the
            # swap endpoint. Treat it as ambiguous and reconcile by signature
            # instead of assuming the transaction did not land.
            raise LiveExecutionError(
                "live_execute_network",
                f"HTTP {response.status_code} after broadcast: "
                f"{response.text[:300]}",
            )
        if response.status_code >= 400:
            raise LiveExecutionError(
                "live_execute_rejected",
                f"HTTP {response.status_code}: {response.text[:300]}",
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LiveExecutionError("live_execute_json", str(exc)) from exc
        if not isinstance(payload, dict):
            raise LiveExecutionError(
                "live_execute_json",
                "execute response is not a JSON object",
            )
        status = str(payload.get("status") or "").strip().lower()
        if not status:
            # Per the Swap API V2 /execute contract, status is a required
            # field (Success/Failed). A 200 without it is not a confirmed fill;
            # treat it as ambiguous so the caller reconciles by signature.
            raise LiveExecutionError(
                "live_execute_result_failed",
                f"execution response omitted status for {action}",
            )
        if status != "success":
            raise LiveExecutionError(
                "live_swap_failed",
                f"status={payload.get('status')} code={payload.get('code')} "
                f"error={payload.get('error')}",
            )
        if not payload.get("signature") and not payload.get("txid"):
            raise LiveExecutionError(
                "live_missing_signature",
                f"unconfirmed {action}: {str(payload)[:200]}",
            )
        return payload

    @staticmethod
    def _amount(payload: dict[str, Any], *keys: str) -> int | None:
        """Parse the first positive integer amount field from a response object."""
        for key in keys:
            value = payload.get(key)
            if value is None or isinstance(value, bool):
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed
        return None

    async def buy(
        self,
        mint: str,
        notional_sol: float,
        *,
        decimals: int | None = None,
    ) -> LiveFill:
        """Prepare, sign and broadcast a live buy, returning the executed fill."""
        prepared = await self.prepare_buy(
            mint, notional_sol, decimals=decimals
        )
        return await self.execute_prepared(prepared)

    async def sell(
        self,
        mint: str,
        size_tokens: float,
        *,
        decimals: int | None = None,
    ) -> LiveFill:
        """Prepare, sign and broadcast a live sell, returning the executed fill."""
        prepared = await self.prepare_sell(
            mint, size_tokens, decimals=decimals
        )
        return await self.execute_prepared(prepared)


class LiveQuoteProvider:
    """Drop-in replacement for :class:`JupiterQuoteProvider` that executes.

    .. warning::

        ``entry_quote`` **buys immediately**. It is kept for the older engine
        that only knows the quote interface, and it cannot run the migrate
        lane's impact/price-gap guard before spending. The migrate lane uses
        ``prepare_buy`` → guard → ``execute_prepared`` instead.

    The engine only knows the ``entry_quote`` / ``exit_quote`` interface; this
    adapter keeps the state machine, broker accounting and reports unchanged
    while turning every quote into a signed and broadcast swap.

    Live fills are reported at the executed amounts, so the broker must run
    with ``fee=0`` and ``slippage=0`` (the on-chain swap already paid both).
    """

    def __init__(self, executor: LiveSolanaExecutor) -> None:
        """Wrap a live executor as a quote-provider-compatible interface."""
        self.executor = executor

    async def entry_quote(
        self,
        mint: str,
        notional_sol: float,
        reference_price_sol: float | None,
        *,
        decimals: int | None = None,
    ) -> FillQuote:
        """Execute a live buy and return its FillQuote; requires a signature."""
        fill = await self.executor.buy(mint, notional_sol, decimals=decimals)
        if (fill.signature or "") == "":
            raise LiveExecutionError(
                "live_missing_signature", "entry broadcast returned no signature"
            )
        return fill.quote

    async def exit_quote(
        self,
        mint: str,
        size_tokens: float,
        reference_price_sol: float | None,
        *,
        decimals: int | None = None,
        action: str = "exit",
    ) -> FillQuote:
        """Preflight or execute a live sell and return its FillQuote."""
        if action == "preflight":
            # A route check must never sell. Jupiter builds (but does not
            # broadcast) the transaction for a taker, which is enough to prove
            # the position is sellable.
            try:
                token_decimals = await self.executor.metadata.decimals(
                    mint, decimals
                )
                amount = round(size_tokens * (10**token_decimals))
            except LiveExecutionError:
                raise
            except QuoteError as exc:
                detail = (
                    f"{exc.reason}: {exc.detail}" if exc.detail else exc.reason
                )
                raise LiveExecutionError(
                    "live_metadata_failed", detail
                ) from exc
            except Exception as exc:  # noqa: BLE001 - preflight must not crash
                raise LiveExecutionError(
                    "live_metadata_failed",
                    f"{type(exc).__name__}: {exc}",
                ) from exc
            await self.executor._order(
                {
                    "inputMint": mint,
                    "outputMint": WSOL_MINT,
                    "amount": str(max(1, amount)),
                    "swapMode": "ExactIn",
                },
                action="preflight",
            )
            return FillQuote(price_sol=0.0, source="live_preflight")
        fill = await self.executor.sell(mint, size_tokens, decimals=decimals)
        if (fill.signature or "") == "":
            raise LiveExecutionError(
                "live_missing_signature", "exit broadcast returned no signature"
            )
        return fill.quote

    async def close(self) -> None:
        """Close the wrapped live executor clients."""
        await self.executor.close()


__all__ = [
    "LIVE_QUOTE_SOURCE",
    "LiveExecutionConfig",
    "LiveExecutionError",
    "LiveFill",
    "LiveQuoteProvider",
    "LiveSolanaExecutor",
    "PreparedOrder",
    "live_config_from_env",
]
