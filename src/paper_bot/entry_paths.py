"""Read-first entry execution path benchmark and timestamp contract.

This module compares the three entry execution routes without changing the
live lane or signing/broadcasting any transaction unless the caller explicitly
passes ``stage="broadcast"`` and ``approve_broadcast=True``. The default stage,
``"quote"``, only builds an unsigned transaction from the selected provider;
``"sign"`` additionally signs it locally but still never broadcasts it.

Paths:

* ``jupiter_order_execute`` - Jupiter ``/order`` (quote + transaction build),
  local signing, Jupiter ``/execute`` broadcast/confirmation.
* ``pumpapi_local_transaction`` - PumpAPI local transaction builder (public
  key only), local signing, direct Solana RPC ``sendTransaction`` and status
  polling.
* ``local_signing_jito_rpcfast_beam`` - PumpAPI local transaction builder,
  local signing, then delivery through the configured Jito Block Engine
  ``sendBundle`` or RPC Fast Beam ``sendTransaction`` endpoint with RPC status
  polling.

Secrets are never included in results, errors or reprs. Transport errors are
reported by exception type/HTTP status only because URLs may carry API keys.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

WSOL_MINT = "So11111111111111111111111111111111111111112"
LAMPORTS_PER_SOL = 1_000_000_000
PUMP_FUN_BONDING_CURVE_PROGRAM_ID = (
    "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
)
PUMP_FUN_AMM_PROGRAM_ID = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
PUMP_FUN_SWAP_PROGRAM_IDS = frozenset(
    {PUMP_FUN_BONDING_CURVE_PROGRAM_ID, PUMP_FUN_AMM_PROGRAM_ID}
)
DEFAULT_JITO_URL = (
    "https://frankfurt.mainnet.block-engine.jito.wtf/api/v1/bundles"
)
DEFAULT_MAX_NOTIONAL_SOL = 0.04
ONCHAIN_FILL_VERIFICATION_COMMITMENT = "confirmed"

ENTRY_TIMESTAMP_FIELDS: tuple[str, ...] = (
    "signal_received_ms",
    "quote_started_ms",
    "quote_completed_ms",
    "transaction_built_ms",
    "sign_completed_ms",
    "broadcast_started_ms",
    "rpc_accepted_ms",
    "transaction_processed_ms",
    "transaction_confirmed_ms",
    "actual_fill_ms",
)

# Additional observation timestamps kept separate from the ten requested
# entry-stage fields so confirmation observation is never conflated with a
# verified on-chain fill.
OBSERVATION_TIMESTAMP_FIELDS: tuple[str, ...] = (
    "transaction_confirmed_observed_ms",
    "provider_reported_fill_ms",
    "fill_verified_observed_ms",
    "actual_fill_block_time_ms",
)

JUPITER_ORDER_EXECUTE = "jupiter_order_execute"
PUMPAPI_LOCAL_TRANSACTION = "pumpapi_local_transaction"
LOCAL_SIGNING_JITO_RPCFAST_BEAM = "local_signing_jito_rpcfast_beam"

ENTRY_PATHS: tuple[str, ...] = (
    JUPITER_ORDER_EXECUTE,
    PUMPAPI_LOCAL_TRANSACTION,
    LOCAL_SIGNING_JITO_RPCFAST_BEAM,
)

STAGE_QUOTE = "quote"
STAGE_SIGN = "sign"
STAGE_BROADCAST = "broadcast"
ENTRY_STAGES: tuple[str, ...] = (STAGE_QUOTE, STAGE_SIGN, STAGE_BROADCAST)

DELIVERY_DIRECT_RPC = "direct_rpc"
DELIVERY_JITO_BUNDLE = "jito_bundle"
DELIVERY_RPCFAST_BEAM = "rpcfast_beam"

# Latency pairs are recorded in a stable order so reports stay comparable.
LATENCY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("quote_ms", "quote_started_ms", "quote_completed_ms"),
    ("build_ms", "quote_completed_ms", "transaction_built_ms"),
    ("sign_ms", "transaction_built_ms", "sign_completed_ms"),
    ("broadcast_ms", "broadcast_started_ms", "rpc_accepted_ms"),
    ("accepted_to_processed_ms", "rpc_accepted_ms", "transaction_processed_ms"),
    ("processed_to_confirmed_ms", "transaction_processed_ms", "transaction_confirmed_ms"),
    ("confirmed_to_fill_ms", "transaction_confirmed_ms", "actual_fill_ms"),
    ("total_ms", "signal_received_ms", "actual_fill_ms"),
    (
        "signal_to_quote_completed_ms",
        "signal_received_ms",
        "quote_completed_ms",
    ),
    (
        "signal_to_broadcast_started_ms",
        "signal_received_ms",
        "broadcast_started_ms",
    ),
    (
        "signal_to_rpc_accepted_ms",
        "signal_received_ms",
        "rpc_accepted_ms",
    ),
    (
        "signal_to_confirmed_ms",
        "signal_received_ms",
        "transaction_confirmed_ms",
    ),
)


class EntryBenchmarkError(RuntimeError):
    """Stable benchmark failure whose text never contains secrets or URLs."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _now_ms() -> int:
    """Return epoch milliseconds for timestamp stamping."""
    return int(time.time() * 1000)


@dataclass(slots=True)
class EntryExecutionTiming:
    """Requested entry-stage timestamps for one execution-path attempt."""

    signal_received_ms: int | None = None
    quote_started_ms: int | None = None
    quote_completed_ms: int | None = None
    transaction_built_ms: int | None = None
    sign_completed_ms: int | None = None
    broadcast_started_ms: int | None = None
    rpc_accepted_ms: int | None = None
    transaction_processed_ms: int | None = None
    transaction_confirmed_ms: int | None = None
    actual_fill_ms: int | None = None
    transaction_confirmed_observed_ms: int | None = None
    provider_reported_fill_ms: int | None = None
    fill_verified_observed_ms: int | None = None
    actual_fill_block_time_ms: int | None = None
    stage_notes: list[str] = field(default_factory=list)

    def mark(self, name: str, value: int | None = None) -> int:
        """Record one timestamp field exactly once and return its value."""
        if name not in ENTRY_TIMESTAMP_FIELDS:
            raise ValueError(f"unknown entry timestamp: {name}")
        stamp = int(_now_ms() if value is None else value)
        if getattr(self, name) is not None:
            raise ValueError(f"entry timestamp already recorded: {name}")
        setattr(self, name, stamp)
        return stamp

    def observe(self, name: str, value: int | None = None) -> int:
        """Record one supplemental observation timestamp exactly once."""
        if name not in OBSERVATION_TIMESTAMP_FIELDS:
            raise ValueError(f"unknown observation timestamp: {name}")
        stamp = int(_now_ms() if value is None else value)
        if getattr(self, name) is not None:
            raise ValueError(f"observation timestamp already recorded: {name}")
        setattr(self, name, stamp)
        return stamp

    def observation_timestamps(self) -> dict[str, int | None]:
        """Return supplemental observation timestamps."""
        return {
            name: getattr(self, name) for name in OBSERVATION_TIMESTAMP_FIELDS
        }

    def note(self, text: str) -> None:
        """Append an audit note explaining co-observed stages."""
        if text and text not in self.stage_notes:
            self.stage_notes.append(text)

    def timestamps(self) -> dict[str, int | None]:
        """Return the exact requested timestamp field mapping."""
        return {name: getattr(self, name) for name in ENTRY_TIMESTAMP_FIELDS}

    def latencies_ms(self) -> dict[str, int | None]:
        """Return derived intervals between consecutive/selected stages."""
        result: dict[str, int | None] = {}
        for label, start, end in LATENCY_PAIRS:
            start_ms = getattr(self, start)
            end_ms = getattr(self, end)
            result[label] = (
                max(0, int(end_ms) - int(start_ms))
                if start_ms is not None and end_ms is not None
                else None
            )
        return result


@dataclass(slots=True)
class EntryPathBenchmarkConfig:
    """Inputs for one independent entry-path measurement (no secret in repr)."""

    mint: str
    notional_sol: float
    taker_pubkey: str
    path: str = JUPITER_ORDER_EXECUTE
    delivery: str = DELIVERY_DIRECT_RPC
    jupiter_base_url: str = "https://api.jup.ag/swap/v2"
    jupiter_api_key: str = field(default="", repr=False)
    rpc_url: str = field(default="", repr=False)
    pumpapi_url: str = "https://api.pumpapi.io"
    jito_url: str = DEFAULT_JITO_URL
    jito_uuid: str = field(default="", repr=False)
    beam_url: str = field(default="", repr=False)
    beam_api_key: str = field(default="", repr=False)
    beam_mode: str = "fastest"
    beam_provider: str = ""
    beam_provider_tip_verified: bool = False
    expected_pool: str = ""
    # Function-level broadcast gate. CLI populates this from the loaded
    # dotenv/process env; direct callers default to the process env value and
    # must explicitly opt in when LIVE_TRADING_ENABLED=1 is set.
    live_trading_enabled: bool = field(
        default_factory=lambda: str(
            os.environ.get("LIVE_TRADING_ENABLED", "")
        ).strip()
        == "1",
        repr=False,
    )
    max_notional_sol: float = DEFAULT_MAX_NOTIONAL_SOL
    priority_fee_lamports: int = 2_000
    jito_tip_lamports: int = 10_000
    slippage_bps: int = 50
    timeout_s: float = 10.0
    poll_timeout_s: float = 20.0
    poll_interval_s: float = 0.25
    max_slippage_bps: int = 1_000
    exclude_routers: tuple[str, ...] = ("dflow", "okx", "jupiterz")
    exclude_dex_labels: tuple[str, ...] = ("Pump.fun",)

    def __post_init__(self) -> None:
        """Validate path, amounts and safety-relevant endpoint settings."""
        if self.path not in ENTRY_PATHS:
            raise ValueError(f"unknown entry path: {self.path}")
        if self.delivery not in {
            DELIVERY_DIRECT_RPC,
            DELIVERY_JITO_BUNDLE,
            DELIVERY_RPCFAST_BEAM,
        }:
            raise ValueError(f"unknown delivery: {self.delivery}")
        if not str(self.mint or "").strip():
            raise ValueError("mint is required")
        if not str(self.taker_pubkey or "").strip():
            raise ValueError("taker_pubkey is required")
        if not math.isfinite(self.notional_sol) or self.notional_sol <= 0:
            raise ValueError("notional_sol must be positive and finite")
        if (
            not math.isfinite(self.max_notional_sol)
            or self.max_notional_sol <= 0
        ):
            raise ValueError(
                "max_notional_sol must be positive and finite"
            )
        if self.slippage_bps < 0 or self.slippage_bps > 10_000:
            raise ValueError("slippage_bps must be in [0, 10000]")
        if self.max_slippage_bps < self.slippage_bps:
            raise ValueError("max_slippage_bps must be >= slippage_bps")
        if self.priority_fee_lamports < 0 or self.jito_tip_lamports < 0:
            raise ValueError("fees must be non-negative")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if not math.isfinite(self.poll_timeout_s) or self.poll_timeout_s <= 0:
            raise ValueError("poll_timeout_s must be positive")
        if self.poll_interval_s < 0:
            raise ValueError("poll_interval_s must be non-negative")
        if (
            self.path != LOCAL_SIGNING_JITO_RPCFAST_BEAM
            and self.delivery != DELIVERY_DIRECT_RPC
        ):
            raise ValueError(
                "delivery only applies to local_signing_jito_rpcfast_beam"
            )
        if self.path in {
            PUMPAPI_LOCAL_TRANSACTION,
            LOCAL_SIGNING_JITO_RPCFAST_BEAM,
        } and not str(self.pumpapi_url or "").strip():
            raise ValueError("pumpapi_url is required")
        if self.path == LOCAL_SIGNING_JITO_RPCFAST_BEAM:
            if self.delivery == DELIVERY_JITO_BUNDLE and not str(
                self.jito_url or ""
            ).strip():
                raise ValueError("jito_url is required for Jito delivery")
            if self.delivery == DELIVERY_RPCFAST_BEAM and not str(
                self.beam_url or ""
            ).strip():
                raise ValueError("beam_url is required for RPC Fast Beam")


SignerCallback = Callable[[str], Awaitable[str] | str]


def local_sign_transaction(
    private_key: str,
    transaction_b64: str,
) -> str:
    """Sign a base64 Solana transaction locally without broadcasting it."""
    try:
        from solders.keypair import Keypair
        from solders.transaction import VersionedTransaction
    except ImportError as exc:  # pragma: no cover - packaging failure
        raise EntryBenchmarkError("missing_solders") from exc
    try:
        raw = base64.b64decode(transaction_b64, validate=True)
        tx = VersionedTransaction.from_bytes(raw)
        keypair = Keypair.from_base58_string(private_key)
        signed = VersionedTransaction(tx.message, [keypair])
        return base64.b64encode(bytes(signed)).decode("ascii")
    except Exception as exc:  # never echo key or transaction payload
        raise EntryBenchmarkError(
            f"local_sign_failed:{type(exc).__name__}"
        ) from exc


def transaction_signature(signed_b64: str) -> str | None:
    """Return the first signature string from a locally signed transaction."""
    try:
        from solders.transaction import VersionedTransaction

        tx = VersionedTransaction.from_bytes(
            base64.b64decode(signed_b64, validate=True)
        )
        signatures = tx.signatures
        if not signatures:
            return None
        signature = str(signatures[0])
        # An unsigned transaction carries the all-zero (base58 "1...") signature.
        if signature and set(signature) == {"1"}:
            return None
        return signature or None
    except Exception:  # noqa: BLE001 - signature is optional metadata
        return None


def _int_or_none(value: Any) -> int | None:
    """Return a positive integer representation of a JSON amount if valid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def _inspect_pumpapi_transaction(
    transaction_b64: str,
    config: EntryPathBenchmarkConfig,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Inspect a PumpAPI unsigned transaction before path comparison.

    A PumpAPI local transaction must pay from the requested taker wallet and
    reference the requested mint. When ``expected_pool`` is configured the
    pool account must appear in the decoded account-index mapping of an
    actual instruction that also references the requested mint, not merely
    somewhere in the global account-key list. Input/output metadata is
    classified explicitly (provider metadata verified, missing, or
    independently corroborated by recognized Pump.fun instruction data)
    rather than treating missing metadata as verified.
    """
    try:
        from solders.transaction import VersionedTransaction

        raw = base64.b64decode(transaction_b64, validate=True)
        tx = VersionedTransaction.from_bytes(raw)
        account_keys = [str(key) for key in tx.message.account_keys]
    except Exception as exc:  # noqa: BLE001 - never echo transaction payload
        raise EntryBenchmarkError(
            f"pumpapi_local_transaction_invalid:{type(exc).__name__}"
        ) from exc
    if config.mint not in account_keys:
        raise EntryBenchmarkError("pumpapi_local_mint_mismatch")
    if config.taker_pubkey not in account_keys:
        raise EntryBenchmarkError("pumpapi_local_taker_mismatch")
    if not account_keys or account_keys[0] != config.taker_pubkey:
        raise EntryBenchmarkError("pumpapi_local_taker_not_fee_payer")

    decoded_instructions: list[dict[str, Any]] = []
    program_ids: list[str] = []
    try:
        for position, instruction in enumerate(tx.message.instructions):
            program_index = int(instruction.program_id_index)
            program_id = (
                account_keys[program_index]
                if 0 <= program_index < len(account_keys)
                else None
            )
            if program_id and program_id not in program_ids:
                program_ids.append(program_id)
            accounts: list[str] = []
            for raw_index in instruction.accounts:
                index = int(raw_index)
                if 0 <= index < len(account_keys):
                    accounts.append(account_keys[index])
            data = bytes(instruction.data)
            decoded_instructions.append(
                {
                    "index": position,
                    "program_id": program_id,
                    "accounts": accounts,
                    "data": data,
                }
            )
    except Exception as exc:  # noqa: BLE001 - decode failure is a mismatch
        raise EntryBenchmarkError(
            f"pumpapi_local_instruction_decode_failed:{type(exc).__name__}"
        ) from exc
    lookup_tables = getattr(tx.message, "address_table_lookups", None) or []
    uses_lookup_tables = bool(lookup_tables)
    requested_mint_in_instruction_accounts = any(
        config.mint in instruction["accounts"]
        for instruction in decoded_instructions
    )
    taker_in_instruction_accounts = any(
        config.taker_pubkey in instruction["accounts"]
        for instruction in decoded_instructions
    )

    expected_pool = str(config.expected_pool or "").strip()
    pool_present: bool | None = None
    pool_in_instruction_accounts: bool | None = None
    pool_instruction_indexes: list[int] = []
    pool_co_occurs_with_mint: bool | None = None
    if expected_pool:
        if expected_pool not in account_keys:
            if uses_lookup_tables:
                raise EntryBenchmarkError(
                    "pumpapi_local_pool_unverifiable_lookup_tables"
                )
            raise EntryBenchmarkError("pumpapi_local_pool_mismatch")
        pool_present = True
        pool_instruction_indexes = [
            int(instruction["index"])
            for instruction in decoded_instructions
            if expected_pool in instruction["accounts"]
        ]
        pool_in_instruction_accounts = bool(pool_instruction_indexes)
        if not pool_in_instruction_accounts:
            raise EntryBenchmarkError(
                "pumpapi_local_pool_not_in_instruction_accounts"
            )
        pool_co_occurs_with_mint = any(
            expected_pool in instruction["accounts"]
            and config.mint in instruction["accounts"]
            for instruction in decoded_instructions
        )
        if not pool_co_occurs_with_mint:
            raise EntryBenchmarkError(
                "pumpapi_local_pool_mint_mismatch"
            )

    requested_in_amount = max(
        1, round(float(config.notional_sol) * LAMPORTS_PER_SOL)
    )
    reported_in_amount = None
    for key in ("inAmount", "inputAmount", "amount"):
        candidate = _int_or_none(metadata.get(key))
        if candidate is not None:
            reported_in_amount = candidate
            break
    provider_metadata_status = (
        "verified"
        if reported_in_amount == requested_in_amount
        else "missing"
    )
    if (
        reported_in_amount is not None
        and reported_in_amount != requested_in_amount
    ):
        raise EntryBenchmarkError(
            "pumpapi_local_input_amount_mismatch"
        )
    reported_out_amount = None
    for key in ("outAmount", "outputAmount"):
        candidate = _int_or_none(metadata.get(key))
        if candidate is not None:
            reported_out_amount = candidate
            break
    reported_mint = str(
        metadata.get("mint") or metadata.get("outputMint") or ""
    ).strip()
    if reported_mint and reported_mint != config.mint:
        raise EntryBenchmarkError("pumpapi_local_response_mint_mismatch")
    response_pool = str(
        metadata.get("pool")
        or metadata.get("poolId")
        or metadata.get("pool_id")
        or ""
    ).strip()

    instruction_amount_candidates: list[dict[str, Any]] = []
    instruction_data_matches_requested = False
    for instruction in decoded_instructions:
        if instruction["program_id"] not in PUMP_FUN_SWAP_PROGRAM_IDS:
            continue
        data = instruction["data"]
        if len(data) < 16:
            continue
        values: list[int] = []
        # Anchor instruction arguments follow the 8-byte discriminator.
        for offset in range(8, len(data) - 7, 8):
            values.append(
                int.from_bytes(data[offset : offset + 8], "little")
            )
        if not values:
            continue
        if requested_in_amount in values:
            instruction_data_matches_requested = True
        instruction_amount_candidates.append(
            {
                "instruction_index": instruction["index"],
                "program_id": instruction["program_id"],
                "discriminator_hex": data[:8].hex(),
                "u64_args": values,
                "contains_requested_in_amount": (
                    requested_in_amount in values
                ),
            }
        )
    if (
        provider_metadata_status == "verified"
        and instruction_data_matches_requested
    ):
        input_amount_verification_status = (
            "provider_metadata_and_instruction_data_verified"
        )
        input_amount_verified = True
    elif provider_metadata_status == "verified":
        input_amount_verification_status = (
            "provider_metadata_verified"
        )
        input_amount_verified = True
    elif instruction_data_matches_requested:
        input_amount_verification_status = "instruction_data_verified"
        input_amount_verified = True
    elif instruction_amount_candidates:
        input_amount_verification_status = (
            "unverified_missing_provider_metadata"
        )
        input_amount_verified = False
    else:
        input_amount_verification_status = (
            "unverified_metadata_and_instruction_data_unavailable"
        )
        input_amount_verified = False
    return {
        "transaction_inspected": True,
        "instructions_inspected": len(decoded_instructions),
        "uses_address_lookup_tables": uses_lookup_tables,
        "requested_mint_present": True,
        "requested_mint_in_instruction_accounts": (
            requested_mint_in_instruction_accounts
        ),
        "requested_taker_present": True,
        "taker_in_instruction_accounts": taker_in_instruction_accounts,
        "taker_is_fee_payer": True,
        "expected_pool": expected_pool or None,
        "expected_pool_present": pool_present,
        "expected_pool_in_instruction_accounts": (
            pool_in_instruction_accounts
        ),
        "expected_pool_instruction_indexes": pool_instruction_indexes,
        "expected_pool_co_occurs_with_mint": pool_co_occurs_with_mint,
        "response_pool": response_pool or None,
        "reported_in_amount": reported_in_amount,
        "requested_in_amount": requested_in_amount,
        "provider_metadata_status": provider_metadata_status,
        "input_amount_verified": input_amount_verified,
        "input_amount_verification_status": (
            input_amount_verification_status
        ),
        "instruction_input_amount_candidates": (
            instruction_amount_candidates
        ),
        "instruction_data_matches_requested": (
            instruction_data_matches_requested
        ),
        "reported_out_amount": reported_out_amount,
        "program_ids": program_ids,
    }


def _response_json(
    response: httpx.Response, *, context: str
) -> dict[str, Any]:
    """Parse a JSON object response or raise a sanitized benchmark error."""
    if response.status_code >= 400:
        raise EntryBenchmarkError(f"{context}_http_{response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise EntryBenchmarkError(f"{context}_json") from exc
    if not isinstance(payload, dict):
        raise EntryBenchmarkError(f"{context}_json_object")
    return payload


def _first_amount(payload: dict[str, Any], *keys: str) -> int | None:
    """Parse the first positive integer amount present under one of keys."""
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        try:
            amount = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if amount > 0:
            return amount
    return None


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    body: dict[str, Any],
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    timeout_s: float,
    context: str,
) -> httpx.Response:
    """POST JSON without leaking URLs/API keys in exception messages."""
    try:
        return await client.post(
            url,
            json=body,
            headers=headers,
            params=params,
            timeout=timeout_s,
        )
    except httpx.TimeoutException as exc:
        raise EntryBenchmarkError(f"{context}_timeout") from exc
    except httpx.HTTPError as exc:
        raise EntryBenchmarkError(
            f"{context}_network:{type(exc).__name__}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise EntryBenchmarkError(
            f"{context}_network:{type(exc).__name__}"
        ) from exc


async def _get_order(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
) -> dict[str, Any]:
    """Request a Jupiter buy order and stamp quote/build completion."""
    params: dict[str, str] = {
        "inputMint": WSOL_MINT,
        "outputMint": config.mint,
        "amount": str(max(1, round(config.notional_sol * LAMPORTS_PER_SOL))),
        "slippageBps": str(config.slippage_bps),
        "swapMode": "ExactIn",
        "taker": config.taker_pubkey,
        "maxSupportedTransactionVersion": "1",
    }
    if config.priority_fee_lamports:
        params["priorityFeeLamports"] = str(config.priority_fee_lamports)
    if config.jito_tip_lamports:
        params["jitoTipLamports"] = str(config.jito_tip_lamports)
    if config.priority_fee_lamports or config.jito_tip_lamports:
        params["broadcastFeeType"] = "exactFee"
    if config.exclude_routers:
        params["excludeRouters"] = ",".join(config.exclude_routers)
    if config.exclude_dex_labels:
        params["excludeDexes"] = ",".join(config.exclude_dex_labels)
    headers = (
        {"x-api-key": config.jupiter_api_key} if config.jupiter_api_key else {}
    )
    timing.mark("quote_started_ms")
    try:
        response = await client.get(
            f"{config.jupiter_base_url.rstrip('/')}/order",
            params=params,
            headers=headers,
            timeout=config.timeout_s,
        )
    except httpx.TimeoutException as exc:
        raise EntryBenchmarkError("jupiter_order_timeout") from exc
    except httpx.HTTPError as exc:
        raise EntryBenchmarkError(
            f"jupiter_order_network:{type(exc).__name__}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise EntryBenchmarkError(
            f"jupiter_order_network:{type(exc).__name__}"
        ) from exc
    payload = _response_json(response, context="jupiter_order")
    if not payload.get("transaction"):
        raise EntryBenchmarkError("jupiter_order_no_transaction")
    if _first_amount(payload, "inAmount", "inputAmount") is None or _first_amount(
        payload, "outAmount", "outputAmount"
    ) is None:
        raise EntryBenchmarkError("jupiter_order_missing_amounts")
    timing.mark("quote_completed_ms")
    timing.mark("transaction_built_ms")
    timing.note("jupiter_order_returns_quote_and_transaction_together")
    return payload


async def _get_pumpapi_local_transaction(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
) -> dict[str, Any]:
    """Request an unsigned local PumpAPI transaction using only publicKey."""
    body: dict[str, Any] = {
        "publicKey": config.taker_pubkey,
        "action": "buy",
        "mint": config.mint,
        "amount": config.notional_sol,
        "denominatedInQuote": "true",
        "slippage": config.slippage_bps / 100.0,
    }
    if config.priority_fee_lamports:
        body["priorityFee"] = config.priority_fee_lamports / LAMPORTS_PER_SOL
    if (
        config.path == LOCAL_SIGNING_JITO_RPCFAST_BEAM
        and config.delivery == DELIVERY_JITO_BUNDLE
        and config.jito_tip_lamports
    ):
        body["jitoTip"] = config.jito_tip_lamports / LAMPORTS_PER_SOL
    timing.mark("quote_started_ms")
    response = await _post_json(
        client,
        config.pumpapi_url,
        body=body,
        timeout_s=config.timeout_s,
        context="pumpapi_local",
    )
    if response.status_code >= 400:
        raise EntryBenchmarkError(f"pumpapi_local_http_{response.status_code}")
    raw = response.content or b""
    if not raw:
        raise EntryBenchmarkError("pumpapi_local_empty_response")

    transaction_b64: str | None = None
    response_metadata: dict[str, Any] = {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        if parsed.get("err"):
            raise EntryBenchmarkError("pumpapi_local_rejected")
        response_metadata = parsed
        transaction = parsed.get("transaction")
        if isinstance(transaction, str) and transaction:
            transaction_b64 = transaction
    elif isinstance(parsed, (str, list)):
        if isinstance(parsed, list):
            if not parsed or not isinstance(parsed[0], str):
                raise EntryBenchmarkError("pumpapi_local_invalid_bundle")
            transaction_b64 = parsed[0]
        else:
            transaction_b64 = parsed
    if transaction_b64 is None:
        # The documented single local-transaction response is raw
        # VersionedTransaction bytes; accept base64 text as well. Never
        # strip binary wire bytes before base64-encoding them.
        try:
            text = raw.decode("ascii").strip()
        except UnicodeDecodeError:
            text = ""
        candidate_text: str | None = None
        if text and len(text) >= 32:
            try:
                decoded_text = base64.b64decode(text, validate=True)
            except Exception:  # noqa: BLE001 - treat as raw wire bytes
                decoded_text = b""
            if decoded_text:
                candidate_text = text
        transaction_b64 = (
            candidate_text
            if candidate_text is not None
            else base64.b64encode(raw).decode("ascii")
        )
    if not transaction_b64:
        raise EntryBenchmarkError("pumpapi_local_no_transaction")
    inspection = _inspect_pumpapi_transaction(
        transaction_b64, config, response_metadata
    )
    timing.mark("quote_completed_ms")
    timing.mark("transaction_built_ms")
    timing.note("pumpapi_local_returns_unsigned_transaction_directly")
    timing.note("pumpapi_local_transaction_inspected_before_comparison")
    request_id = (
        response_metadata.get("requestId")
        or response_metadata.get("request_id")
    )
    return {
        "transaction": transaction_b64,
        "request_pool": inspection.get("response_pool") or "",
        "request_id": request_id,
        "in_amount": inspection.get("reported_in_amount")
        or inspection["requested_in_amount"],
        "out_amount": inspection.get("reported_out_amount"),
        "router": "pumpapi_local",
        "inspection": inspection,
    }


async def _rpc_call(
    client: httpx.AsyncClient,
    rpc_url: str,
    method: str,
    params: list[Any],
    *,
    timeout_s: float,
    context: str,
) -> Any:
    """Call a Solana JSON-RPC method with sanitized failure handling."""
    if not rpc_url:
        raise EntryBenchmarkError(f"{context}_missing_rpc_url")
    response = await _post_json(
        client,
        rpc_url,
        body={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        timeout_s=timeout_s,
        context=context,
    )
    if response.status_code >= 400:
        raise EntryBenchmarkError(f"{context}_http_{response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise EntryBenchmarkError(f"{context}_json") from exc
    if not isinstance(payload, dict):
        raise EntryBenchmarkError(f"{context}_json_object")
    if payload.get("error"):
        raise EntryBenchmarkError(f"{context}_error")
    return payload.get("result")


async def _poll_confirmation(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    signature: str | None,
) -> None:
    """Poll getSignatureStatuses until processed then confirmed/finalized."""
    if not signature:
        raise EntryBenchmarkError("missing_signature_for_confirmation")
    deadline = time.monotonic() + config.poll_timeout_s
    while True:
        result = await _rpc_call(
            client,
            config.rpc_url,
            "getSignatureStatuses",
            [[signature], {"searchTransactionHistory": True}],
            timeout_s=config.timeout_s,
            context="get_signature_statuses",
        )
        value = result.get("value") if isinstance(result, dict) else None
        status = value[0] if isinstance(value, list) and value else None
        if isinstance(status, dict):
            if status.get("err"):
                raise EntryBenchmarkError("transaction_failed_onchain")
            confirmation = str(status.get("confirmationStatus") or "").lower()
            now = _now_ms()
            if confirmation in {"processed", "confirmed", "finalized"}:
                if timing.transaction_processed_ms is None:
                    timing.mark("transaction_processed_ms", now)
            if confirmation in {"confirmed", "finalized"}:
                if timing.transaction_confirmed_ms is None:
                    timing.mark("transaction_confirmed_ms", now)
                    timing.observe("transaction_confirmed_observed_ms", now)
                # Confirmation is only the receipt status. It is not an
                # actual fill; run_entry_path_benchmark verifies the on-chain
                # token balance delta separately before stamping
                # ``actual_fill_ms``.
                timing.note(
                    "transaction_confirmed_ms_is_confirmation_status_observation"
                )
                timing.note(
                    "actual_fill_ms_requires_onchain_balance_verification"
                )
                return
        if time.monotonic() >= deadline:
            raise EntryBenchmarkError("confirmation_timeout")
        await asyncio.sleep(config.poll_interval_s)


def _token_balance_breakdown(
    rows: object,
    *,
    mint: str,
    owner: str,
) -> dict[str, Any]:
    """Describe parsed token balances for one owner/mint pair.

    A present list with no matching row is an explicit zero (normal for a
    newly created token account whose pre-transaction balance is absent from
    the row set). A missing/non-list field or malformed matching row is
    ambiguous/unavailable, never silently treated as zero.
    """
    if not isinstance(rows, list):
        return {
            "available": False,
            "total": None,
            "matched_rows": 0,
            "basis": "missing_rows",
            "error": "missing_token_balance_list",
        }
    total = 0
    matched = 0
    for row in rows:
        if not isinstance(row, dict):
            return {
                "available": False,
                "total": None,
                "matched_rows": matched,
                "basis": "malformed_rows",
                "error": "malformed_token_balance_row",
            }
        if row.get("mint") != mint or row.get("owner") != owner:
            continue
        matched += 1
        try:
            total += int(row["uiTokenAmount"]["amount"])  # type: ignore[index]
        except (KeyError, TypeError, ValueError):
            return {
                "available": False,
                "total": None,
                "matched_rows": matched,
                "basis": "malformed_matching_row",
                "error": "malformed_token_balance_amount",
            }
    return {
        "available": True,
        "total": total,
        "matched_rows": matched,
        "basis": (
            "present"
            if matched
            else "zero_no_matching_row_in_present_list"
        ),
        "error": None,
    }


def _block_time_ms(result: dict[str, Any]) -> int | None:
    """Convert an RPC ``blockTime`` (Unix seconds) to epoch milliseconds."""
    block_time = result.get("blockTime")
    if isinstance(block_time, bool) or not isinstance(
        block_time, (int, float)
    ):
        return None
    if not math.isfinite(float(block_time)) or float(block_time) <= 0:
        return None
    value = round(float(block_time) * 1000)
    return int(value) if value > 0 else None


async def _verify_onchain_fill(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    signature: str | None,
) -> dict[str, Any]:
    """Verify the confirmed transaction moved the requested mint to the taker.

    This is intentionally separate from confirmation-status observation.
    Verification requires a positive post-minus-pre token balance delta for
    ``config.mint`` owned by ``config.taker_pubkey``. The verification
    observation time is stamped as ``fill_verified_observed_ms``.
    ``actual_fill_ms`` is stamped only from the transaction's on-chain
    ``blockTime`` (converted to epoch milliseconds, labeled with its
    one-second resolution) and stays null if ``blockTime`` is unavailable.
    It is never the RPC verification timestamp and never the earlier
    confirmation-status timestamp.
    """
    info: dict[str, Any] = {
        "status": "unavailable",
        "verified": False,
        "signature_present": bool(signature),
        "token_balance_delta_raw": None,
        "pre_token_balance": None,
        "post_token_balance": None,
        "pre_balance_basis": None,
        "post_balance_basis": None,
        "verified_at_ms": None,
        "actual_fill_block_time_ms": None,
        "block_time_resolution": "seconds_to_ms",
        "error": None,
    }
    if not signature:
        info["status"] = "unavailable_missing_signature"
        info["error"] = "missing_signature"
        timing.note("actual_fill_ms_unavailable_missing_signature")
        return info
    if not str(config.rpc_url or "").strip():
        info["status"] = "unavailable_missing_rpc_url"
        info["error"] = "missing_rpc_url"
        timing.note("actual_fill_ms_unavailable_missing_rpc_url")
        return info
    deadline = time.monotonic() + config.poll_timeout_s
    while True:
        try:
            result = await _rpc_call(
                client,
                config.rpc_url,
                "getTransaction",
                [
                    signature,
                    {
                        "encoding": "jsonParsed",
                        "commitment": ONCHAIN_FILL_VERIFICATION_COMMITMENT,
                        "maxSupportedTransactionVersion": 0,
                    },
                ],
                timeout_s=config.timeout_s,
                context="get_transaction",
            )
        except EntryBenchmarkError as exc:
            info["status"] = "rpc_error"
            info["error"] = exc.reason
            timing.note("actual_fill_ms_unavailable_onchain_verification_error")
            return info
        if isinstance(result, dict):
            meta = result.get("meta")
            if not isinstance(meta, dict):
                info["status"] = "meta_unavailable"
                info["error"] = "missing_meta"
                timing.note(
                    "actual_fill_ms_unavailable_missing_onchain_meta"
                )
                return info
            if meta.get("err"):
                raise EntryBenchmarkError("transaction_failed_onchain")
            block_time_ms = _block_time_ms(result)
            info["actual_fill_block_time_ms"] = block_time_ms
            pre = _token_balance_breakdown(
                meta.get("preTokenBalances"),
                mint=config.mint,
                owner=config.taker_pubkey,
            )
            post = _token_balance_breakdown(
                meta.get("postTokenBalances"),
                mint=config.mint,
                owner=config.taker_pubkey,
            )
            info["pre_balance_basis"] = pre["basis"]
            info["post_balance_basis"] = post["basis"]
            info["pre_token_balance"] = pre["total"]
            info["post_token_balance"] = post["total"]
            if not post["available"]:
                info["status"] = "meta_unavailable"
                info["error"] = (
                    f"post_token_balances:{post['error']}"
                )
                timing.note("actual_fill_ms_unavailable_post_token_balances")
                return info
            if not pre["available"]:
                info["status"] = "ambiguous_token_balances"
                info["error"] = f"pre_token_balances:{pre['error']}"
                timing.note("actual_fill_ms_unavailable_pre_token_balances")
                return info
            delta = int(post["total"]) - int(pre["total"])
            info["token_balance_delta_raw"] = delta
            if delta > 0:
                verified_ms = _now_ms()
                timing.observe("fill_verified_observed_ms", verified_ms)
                info["verified"] = True
                info["verified_at_ms"] = verified_ms
                if block_time_ms is not None:
                    timing.observe(
                        "actual_fill_block_time_ms", block_time_ms
                    )
                    try:
                        timing.mark("actual_fill_ms", block_time_ms)
                    except ValueError:
                        pass
                    timing.note(
                        "actual_fill_ms_is_onchain_block_time_seconds_resolution"
                    )
                    info["status"] = "verified"
                else:
                    timing.note(
                        "actual_fill_ms_unavailable_missing_onchain_block_time"
                    )
                    info["status"] = "verified_without_block_time"
                    info["error"] = "block_time_unavailable"
                return info
            info["status"] = "not_verified"
            info["error"] = "no_requested_mint_token_delta"
            timing.note(
                "actual_fill_ms_unavailable_no_requested_mint_delta"
            )
            return info
        if time.monotonic() >= deadline:
            info["status"] = "unavailable_timeout"
            info["error"] = "transaction_not_found"
            timing.note("actual_fill_ms_unavailable_transaction_not_found")
            return info
        await asyncio.sleep(config.poll_interval_s)


async def _sign_if_requested(
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    unsigned_b64: str,
    signer: SignerCallback | None,
) -> str | None:
    """Sign locally for the sign/broadcast stages without any network call."""
    if signer is None:
        raise EntryBenchmarkError("signer_required")
    try:
        result = signer(unsigned_b64)
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            result = await result
        signed = str(result)
        if not signed:
            raise EntryBenchmarkError("signer_returned_empty")
    except EntryBenchmarkError:
        raise
    except Exception as exc:  # noqa: BLE001 - never leak key/payload
        raise EntryBenchmarkError(f"sign_failed:{type(exc).__name__}") from exc
    timing.mark("sign_completed_ms")
    return signed


async def _broadcast_jupiter_execute(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    signed_b64: str,
    request_id: str | None,
) -> dict[str, Any]:
    """Broadcast via Jupiter /execute and stamp response-derived stages."""
    timing.mark("broadcast_started_ms")
    headers = (
        {"x-api-key": config.jupiter_api_key} if config.jupiter_api_key else {}
    )
    response = await _post_json(
        client,
        f"{config.jupiter_base_url.rstrip('/')}/execute",
        body={
            "signedTransaction": signed_b64,
            "requestId": request_id or "",
        },
        headers=headers,
        timeout_s=config.timeout_s,
        context="jupiter_execute",
    )
    payload = _response_json(response, context="jupiter_execute")
    timing.mark("rpc_accepted_ms")
    # The /execute response reports the accepted/confirmed swap result (or a
    # terminal failure) in one HTTP response; processed/confirmed are
    # co-observed. The provider-reported swap amounts are recorded separately
    # and are not treated as verified on-chain fill time.
    now = _now_ms()
    timing.mark("transaction_processed_ms", now)
    timing.mark("transaction_confirmed_ms", now)
    timing.observe("transaction_confirmed_observed_ms", now)
    timing.note(
        "jupiter_execute_reports_accepted_and_confirmed_in_one_response"
    )
    in_raw = _first_amount(payload, "totalInputAmount", "inAmount", "inputAmount")
    out_raw = _first_amount(payload, "totalOutputAmount", "outAmount", "outputAmount")
    if in_raw is None or out_raw is None:
        raise EntryBenchmarkError("jupiter_execute_missing_executed_amounts")
    reported_ms = _now_ms()
    timing.observe("provider_reported_fill_ms", reported_ms)
    timing.note(
        "provider_reported_fill_ms_is_jupiter_execute_response_observation"
    )
    timing.note(
        "actual_fill_ms_requires_onchain_balance_verification"
    )
    signature = str(payload.get("signature") or "") or transaction_signature(
        signed_b64
    )
    return {
        "signature": signature,
        "in_amount": in_raw,
        "out_amount": out_raw,
        "raw": {
            "status": payload.get("status"),
            "signature": payload.get("signature"),
        },
    }


async def _broadcast_direct_rpc(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    signed_b64: str,
) -> dict[str, Any]:
    """Broadcast a signed transaction with direct Solana RPC sendTransaction."""
    timing.mark("broadcast_started_ms")
    result = await _rpc_call(
        client,
        config.rpc_url,
        "sendTransaction",
        [
            signed_b64,
            {
                "encoding": "base64",
                "skipPreflight": False,
                "preflightCommitment": "confirmed",
            },
        ],
        timeout_s=config.timeout_s,
        context="send_transaction",
    )
    timing.mark("rpc_accepted_ms")
    signature = str(result or "") or transaction_signature(signed_b64)
    await _poll_confirmation(client, config, timing, signature)
    return {"signature": signature}


async def _broadcast_jito_bundle(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    signed_b64: str,
) -> dict[str, Any]:
    """Broadcast one signed transaction using Jito sendBundle."""
    timing.mark("broadcast_started_ms")
    url = config.jito_url
    params = {"uuid": config.jito_uuid} if config.jito_uuid else None
    response = await _post_json(
        client,
        url,
        body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "sendBundle",
            "params": [[signed_b64], {"encoding": "base64"}],
        },
        params=params,
        timeout_s=config.timeout_s,
        context="jito_send_bundle",
    )
    payload = _response_json(response, context="jito_send_bundle")
    if payload.get("error"):
        raise EntryBenchmarkError("jito_send_bundle_error")
    timing.mark("rpc_accepted_ms")
    signature = transaction_signature(signed_b64)
    await _poll_confirmation(client, config, timing, signature)
    return {
        "signature": signature,
        "bundle_id": payload.get("result"),
    }


async def _broadcast_rpcfast_beam(
    client: httpx.AsyncClient,
    config: EntryPathBenchmarkConfig,
    timing: EntryExecutionTiming,
    signed_b64: str,
) -> dict[str, Any]:
    """Broadcast one signed transaction through RPC Fast Beam."""
    if not config.beam_provider_tip_verified:
        raise EntryBenchmarkError("beam_provider_tip_not_verified")
    timing.mark("broadcast_started_ms")
    params: dict[str, str] = {"mode": config.beam_mode}
    if config.beam_provider:
        params["provider"] = config.beam_provider
    headers = (
        {"X-Token": config.beam_api_key} if config.beam_api_key else {}
    )
    response = await _post_json(
        client,
        config.beam_url,
        body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "sendTransaction",
            "params": [signed_b64, {"encoding": "base64"}],
        },
        params=params,
        headers=headers,
        timeout_s=config.timeout_s,
        context="rpcfast_beam_send",
    )
    payload = _response_json(response, context="rpcfast_beam_send")
    if payload.get("error"):
        raise EntryBenchmarkError("rpcfast_beam_send_error")
    timing.mark("rpc_accepted_ms")
    signature = str(payload.get("result") or "") or transaction_signature(
        signed_b64
    )
    await _poll_confirmation(client, config, timing, signature)
    return {"signature": signature}


async def run_entry_path_benchmark(
    config: EntryPathBenchmarkConfig,
    *,
    stage: str = STAGE_QUOTE,
    approve_broadcast: bool = False,
    signer: SignerCallback | None = None,
    client: httpx.AsyncClient | None = None,
    signal_received_ms: int | None = None,
) -> dict[str, Any]:
    """Measure one entry path and return its complete timestamp row.

    ``stage="quote"`` builds the unsigned transaction without signing or
    broadcasting. ``stage="sign"`` also signs locally and stops. Broadcast is
    refused inside this function unless ``stage="broadcast"``,
    ``approve_broadcast=True``, ``config.live_trading_enabled`` is true
    (populated from ``LIVE_TRADING_ENABLED=1`` by the CLI or environment),
    and ``notional_sol`` is finite, positive and within
    ``config.max_notional_sol``.

    ``signal_received_ms`` should be the original upstream signal event time;
    when omitted the benchmark call time is recorded and labeled as such.
    """
    if stage not in ENTRY_STAGES:
        raise ValueError(f"unknown stage: {stage}")
    if not math.isfinite(config.notional_sol) or config.notional_sol <= 0:
        raise EntryBenchmarkError("invalid_notional")
    if (
        not math.isfinite(config.max_notional_sol)
        or config.max_notional_sol <= 0
    ):
        raise EntryBenchmarkError("invalid_max_notional")
    if config.notional_sol > config.max_notional_sol:
        raise EntryBenchmarkError("notional_exceeds_hard_cap")
    if stage == STAGE_BROADCAST and not approve_broadcast:
        raise EntryBenchmarkError("broadcast_not_approved")
    if stage == STAGE_BROADCAST and not config.live_trading_enabled:
        raise EntryBenchmarkError("live_trading_not_enabled")
    if stage in {STAGE_SIGN, STAGE_BROADCAST} and signer is None:
        raise EntryBenchmarkError("signer_required")
    if (
        config.path == LOCAL_SIGNING_JITO_RPCFAST_BEAM
        and config.delivery == DELIVERY_RPCFAST_BEAM
        and stage == STAGE_BROADCAST
        and not config.beam_provider_tip_verified
    ):
        raise EntryBenchmarkError("beam_provider_tip_not_verified")
    if (
        stage == STAGE_BROADCAST
        and config.path != JUPITER_ORDER_EXECUTE
        and not str(config.rpc_url or "").strip()
    ):
        raise EntryBenchmarkError("broadcast_requires_rpc_url")
    if signal_received_ms is not None:
        if isinstance(signal_received_ms, bool):
            raise ValueError("signal_received_ms must be a positive integer")
        try:
            signal_value = int(signal_received_ms)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "signal_received_ms must be a positive integer"
            ) from exc
        if signal_value <= 0:
            raise ValueError("signal_received_ms must be a positive integer")
    else:
        signal_value = None

    timing = EntryExecutionTiming()
    if signal_value is None:
        timing.mark("signal_received_ms")
        signal_source = "benchmark_call_time"
        timing.note("signal_received_ms_is_benchmark_call_time")
    else:
        timing.mark("signal_received_ms", signal_value)
        signal_source = "caller_supplied_signal_event"
        timing.note("signal_received_ms_supplied_by_caller")
    owns_client = client is None
    active_client = client or httpx.AsyncClient()
    result: dict[str, Any] = {
        "kind": "entry_path_benchmark",
        "path": config.path,
        "delivery": (
            config.delivery
            if config.path == LOCAL_SIGNING_JITO_RPCFAST_BEAM
            else (
                "jupiter_execute"
                if config.path == JUPITER_ORDER_EXECUTE
                else DELIVERY_DIRECT_RPC
            )
        ),
        "stage": stage,
        "broadcast_approved": bool(stage == STAGE_BROADCAST and approve_broadcast),
        "mint": config.mint,
        "notional_sol": float(config.notional_sol),
        "max_notional_sol": float(config.max_notional_sol),
        "priority_fee_lamports": int(config.priority_fee_lamports),
        "jito_tip_lamports": int(config.jito_tip_lamports),
        "slippage_bps": int(config.slippage_bps),
        "signal_received_source": signal_source,
        "status": "in_progress",
        "error": None,
        "quote": None,
        "execution": None,
        "timestamps": {},
        "observations": {},
        "latencies_ms": {},
        "fill_verification": None,
    }
    try:
        if config.path == JUPITER_ORDER_EXECUTE:
            order = await _get_order(active_client, config, timing)
            transaction_b64 = str(order["transaction"])
            result["quote"] = {
                "source": "jupiter_order",
                "router": order.get("router"),
                "request_id": order.get("requestId"),
                "in_amount": _first_amount(order, "inAmount", "inputAmount"),
                "out_amount": _first_amount(order, "outAmount", "outputAmount"),
                "slippage_bps": config.slippage_bps,
            }
        else:
            order = await _get_pumpapi_local_transaction(
                active_client, config, timing
            )
            transaction_b64 = str(order["transaction"])
            result["quote"] = {
                "source": "pumpapi_local",
                "router": order.get("router"),
                "request_id": order.get("request_id"),
                "in_amount": order.get("in_amount"),
                "out_amount": order.get("out_amount"),
                "request_pool": order.get("request_pool") or None,
                "slippage_bps": config.slippage_bps,
                "inspection": order.get("inspection"),
            }

        signed: str | None = None
        if stage in {STAGE_SIGN, STAGE_BROADCAST}:
            signed = await _sign_if_requested(
                config, timing, transaction_b64, signer
            )
        if stage == STAGE_BROADCAST:
            assert signed is not None
            if config.path == JUPITER_ORDER_EXECUTE:
                execution = await _broadcast_jupiter_execute(
                    active_client,
                    config,
                    timing,
                    signed,
                    order.get("requestId") if isinstance(order, dict) else None,
                )
            elif config.path == PUMPAPI_LOCAL_TRANSACTION:
                execution = await _broadcast_direct_rpc(
                    active_client, config, timing, signed
                )
            elif config.delivery == DELIVERY_JITO_BUNDLE:
                execution = await _broadcast_jito_bundle(
                    active_client, config, timing, signed
                )
            elif config.delivery == DELIVERY_RPCFAST_BEAM:
                execution = await _broadcast_rpcfast_beam(
                    active_client, config, timing, signed
                )
            else:
                raise EntryBenchmarkError("unknown_delivery")
            result["execution"] = execution
            result["fill_verification"] = await _verify_onchain_fill(
                active_client,
                config,
                timing,
                (
                    str(execution.get("signature") or "")
                    if isinstance(execution, dict)
                    else None
                )
                or None,
            )
        result["status"] = "ok"
    except EntryBenchmarkError as exc:
        result["status"] = "error"
        result["error"] = exc.reason
    except Exception as exc:  # noqa: BLE001 - sanitized benchmark failure
        result["status"] = "error"
        result["error"] = f"unexpected:{type(exc).__name__}"
    finally:
        result["timestamps"] = timing.timestamps()
        result["observations"] = timing.observation_timestamps()
        result["latencies_ms"] = timing.latencies_ms()
        result["stage_notes"] = list(timing.stage_notes)
        result["recorded_at_ms"] = _now_ms()
        if owns_client:
            await active_client.aclose()
    return result


def compare_entry_path_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a compact per-path comparison without pooling rows."""
    paths: dict[str, Any] = {}
    for row in rows:
        path = str(row.get("path") or "unknown")
        delivery = str(row.get("delivery") or "")
        key = f"{path}:{delivery}" if path == LOCAL_SIGNING_JITO_RPCFAST_BEAM else path
        paths[key] = {
            "path": path,
            "delivery": delivery,
            "stage": row.get("stage"),
            "status": row.get("status"),
            "error": row.get("error"),
            "timestamps": row.get("timestamps"),
            "observations": row.get("observations"),
            "latencies_ms": row.get("latencies_ms"),
            "fill_verification": row.get("fill_verification"),
            "signal_received_source": row.get("signal_received_source"),
            "stage_notes": row.get("stage_notes"),
        }
    return {
        "kind": "entry_path_comparison",
        "paths": paths,
        "row_count": len(rows),
        "recorded_at_ms": _now_ms(),
    }


def _load_benchmark_env(env_file: str | None) -> dict[str, str]:
    """Load process env over an optional dotenv file without printing it."""
    import os
    from pathlib import Path

    from config import read_env_file

    values = read_env_file(Path(env_file or ".env"))
    values.update(os.environ)
    return values


def _private_key_for_benchmark(env: dict[str, str]) -> str:
    """Resolve the local signing key without exposing it in errors/logs."""
    key = str(env.get("SOLANA_PRIVATE_KEY") or "").strip()
    if key:
        return key
    if str(env.get("SOLANA_PRIVATE_KEY_ENC") or "").strip():
        try:
            from key_crypto import resolve_private_key

            return str(resolve_private_key(env))
        except Exception as exc:  # noqa: BLE001 - sanitized error only
            raise EntryBenchmarkError(
                f"key_unlock_failed:{type(exc).__name__}"
            ) from exc
    raise EntryBenchmarkError("missing_solana_private_key")


def _public_key_from_private_key(private_key: str) -> str:
    """Derive the taker public key locally without logging key material."""
    try:
        from solders.keypair import Keypair

        return str(Keypair.from_base58_string(private_key).pubkey())
    except Exception as exc:  # noqa: BLE001 - sanitized error only
        raise EntryBenchmarkError(
            f"invalid_solana_private_key:{type(exc).__name__}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    """CLI for read-first comparison of the three entry execution paths."""
    import argparse
    import os
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description=(
            "Measure entry execution timestamps for Jupiter Order/Execute, "
            "PumpAPI Local Transaction, and local signing + Jito/RPC Fast "
            "Beam. Default stage 'quote' never signs or broadcasts."
        )
    )
    parser.add_argument(
        "--env-file", default=".env", help="dotenv file for endpoint settings"
    )
    parser.add_argument(
        "--path",
        choices=ENTRY_PATHS,
        default=JUPITER_ORDER_EXECUTE,
        help="entry execution path to measure",
    )
    parser.add_argument(
        "--delivery",
        choices=(
            DELIVERY_DIRECT_RPC,
            DELIVERY_JITO_BUNDLE,
            DELIVERY_RPCFAST_BEAM,
        ),
        default=DELIVERY_DIRECT_RPC,
        help="delivery backend for local_signing_jito_rpcfast_beam",
    )
    parser.add_argument("--mint", required=True, help="token mint to buy")
    parser.add_argument(
        "--notional-sol", type=float, default=0.04, help="buy size in SOL"
    )
    parser.add_argument(
        "--max-notional-sol",
        type=float,
        default=0.04,
        help="hard cap for a benchmark buy (default 0.04 SOL)",
    )
    parser.add_argument(
        "--taker-public-key",
        default="",
        help="taker wallet public key (derived from key when omitted)",
    )
    parser.add_argument(
        "--priority-fee-lamports", type=int, default=2_000
    )
    parser.add_argument("--jito-tip-lamports", type=int, default=10_000)
    parser.add_argument("--slippage-bps", type=int, default=50)
    parser.add_argument("--timeout-s", type=float, default=10.0)
    parser.add_argument("--poll-timeout-s", type=float, default=20.0)
    parser.add_argument("--poll-interval-s", type=float, default=0.25)
    parser.add_argument(
        "--signal-received-ms",
        type=int,
        default=None,
        help=(
            "original upstream signal event epoch-ms; defaults to benchmark "
            "call time and is labeled accordingly"
        ),
    )
    parser.add_argument(
        "--expected-pool",
        default="",
        help="expected PumpAPI pool account pubkey to verify in the tx",
    )
    parser.add_argument(
        "--stage",
        choices=ENTRY_STAGES,
        default=STAGE_QUOTE,
        help=(
            "quote = build unsigned tx only; sign = local sign without "
            "broadcast; broadcast = send signed transaction (requires "
            "--approve-live-broadcast and LIVE_TRADING_ENABLED=1)"
        ),
    )
    parser.add_argument(
        "--approve-live-broadcast",
        action="store_true",
        default=False,
        help="explicit operator approval required for --stage broadcast",
    )
    parser.add_argument(
        "--beam-provider",
        default="",
        help="RPC Fast Beam provider override (astralane/bloxroute/nozomi/manka)",
    )
    parser.add_argument(
        "--beam-provider-tip-verified",
        action="store_true",
        default=False,
        help=(
            "operator attestation that the unsigned transaction already "
            "contains the selected Beam provider's required tip transfer"
        ),
    )
    parser.add_argument(
        "--output", default="", help="optional JSON result path"
    )
    args = parser.parse_args(argv)
    env = _load_benchmark_env(args.env_file)

    if not math.isfinite(args.notional_sol) or args.notional_sol <= 0:
        parser.error("--notional-sol must be positive and finite")
    if (
        not math.isfinite(args.max_notional_sol)
        or args.max_notional_sol <= 0
    ):
        parser.error("--max-notional-sol must be positive and finite")
    if args.notional_sol > args.max_notional_sol:
        parser.error(
            f"--notional-sol {args.notional_sol:g} exceeds hard cap "
            f"{args.max_notional_sol:g}"
        )
    if args.signal_received_ms is not None and args.signal_received_ms <= 0:
        parser.error("--signal-received-ms must be positive")
    if args.stage == STAGE_BROADCAST:
        if not args.approve_live_broadcast:
            parser.error(
                "--stage broadcast requires explicit --approve-live-broadcast"
            )
        if str(env.get("LIVE_TRADING_ENABLED", "")) != "1":
            parser.error("--stage broadcast requires LIVE_TRADING_ENABLED=1")

    private_key = ""
    signer: SignerCallback | None = None
    if args.stage in {STAGE_SIGN, STAGE_BROADCAST}:
        try:
            private_key = _private_key_for_benchmark(env)
        except EntryBenchmarkError as exc:
            print(json.dumps({"status": "error", "error": exc.reason}))
            return 2

    taker_pubkey = args.taker_public_key.strip()
    if not taker_pubkey:
        if not private_key:
            try:
                private_key = _private_key_for_benchmark(env)
            except EntryBenchmarkError as exc:
                print(json.dumps({"status": "error", "error": exc.reason}))
                return 2
        try:
            taker_pubkey = _public_key_from_private_key(private_key)
        except EntryBenchmarkError as exc:
            print(json.dumps({"status": "error", "error": exc.reason}))
            return 2
    if private_key and args.stage in {STAGE_SIGN, STAGE_BROADCAST}:
        signer = lambda b64: local_sign_transaction(private_key, b64)

    jito_uuid = str(env.get("JITO_UUID") or "").strip()
    config = EntryPathBenchmarkConfig(
        path=args.path,
        delivery=args.delivery,
        mint=args.mint.strip(),
        notional_sol=float(args.notional_sol),
        taker_pubkey=taker_pubkey,
        jupiter_base_url=str(
            env.get("JUPITER_BASE_URL") or "https://api.jup.ag/swap/v2"
        ),
        jupiter_api_key=str(env.get("JUPITER_API_KEY") or ""),
        rpc_url=str(env.get("SOLANA_RPC_URL") or ""),
        pumpapi_url=str(
            env.get("PUMPAPI_URL") or "https://api.pumpapi.io"
        ),
        jito_url=str(
            env.get("JITO_BLOCK_ENGINE_URL") or DEFAULT_JITO_URL
        ),
        jito_uuid=jito_uuid,
        beam_url=str(env.get("RPCFAST_BEAM") or ""),
        beam_api_key=str(env.get("RPCFAST_API_KEY") or ""),
        beam_mode=str(env.get("RPCFAST_BEAM_MODE") or "fastest"),
        beam_provider=args.beam_provider.strip()
        or str(env.get("RPCFAST_BEAM_PROVIDER") or ""),
        beam_provider_tip_verified=bool(args.beam_provider_tip_verified),
        expected_pool=args.expected_pool.strip(),
        live_trading_enabled=(
            str(env.get("LIVE_TRADING_ENABLED", "")).strip() == "1"
        ),
        max_notional_sol=float(args.max_notional_sol),
        priority_fee_lamports=int(args.priority_fee_lamports),
        jito_tip_lamports=int(args.jito_tip_lamports),
        slippage_bps=int(args.slippage_bps),
        timeout_s=float(args.timeout_s),
        poll_timeout_s=float(args.poll_timeout_s),
        poll_interval_s=float(args.poll_interval_s),
    )
    try:
        result = asyncio.run(
            run_entry_path_benchmark(
                config,
                stage=args.stage,
                approve_broadcast=bool(args.approve_live_broadcast),
                signer=signer,
                signal_received_ms=args.signal_received_ms,
            )
        )
    except EntryBenchmarkError as exc:
        result = {
            "kind": "entry_path_benchmark",
            "path": args.path,
            "delivery": args.delivery,
            "stage": args.stage,
            "status": "error",
            "error": exc.reason,
        }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
