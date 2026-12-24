"""Mocked unit tests for Jupiter quoting and live Solana execution safety.

These tests never contact the network or broadcast a transaction: they use
fake HTTP/RPC responses and a throwaway local test keypair.
"""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from paper_bot.execution import (
    ATA_RENT_SOL,
    NETWORK_FEE_SOL,
    CloseResult,
    LiveExecutionConfig,
    LiveExecutionError,
    LiveFill,
    LiveQuoteProvider,
    LiveSolanaExecutor,
    PreparedOrder,
    jupiter_error_reason,
    live_config_from_env,
)
from paper_bot.models import FillQuote, WSOL_MINT
from paper_bot.quotes import (
    QuoteError,
    JupiterQuoteProvider,
    TokenMetadataResolver,
    is_terminal_exit_error,
    is_transient_quote_error,
    normalize_price_impact_pct,
    slippage_ladder,
)

MINT = "So11111111111111111111111111111111111111112"
TEST_PRIVATE_KEY = (
    "3ccLLgBmuNJBpjuVgCt9SNTPN3TTqh3EEPhbuqj3eEDg4NppbFKxZmqmbmGr9CZtsrs4"
    "ojpfKEPtYqrjBhQC9LuA"
)

class JupiterErrorReasonTests(unittest.TestCase):
    def test_error_code_1_is_insufficient_funds(self) -> None:
        self.assertEqual(
            jupiter_error_reason(1), "live_insufficient_funds"
        )

    def test_error_code_2_is_insufficient_sol_for_gas(self) -> None:
        self.assertEqual(
            jupiter_error_reason(2), "live_insufficient_sol_for_gas"
        )

    def test_error_code_3_is_below_gasless_min(self) -> None:
        self.assertEqual(
            jupiter_error_reason(3), "live_swap_below_gasless_min"
        )

    def test_unknown_code_falls_back_to_no_transaction(self) -> None:
        self.assertEqual(
            jupiter_error_reason(99), "live_order_no_transaction"
        )
        self.assertEqual(
            jupiter_error_reason(None), "live_order_no_transaction"
        )
        self.assertEqual(
            jupiter_error_reason("not-a-number"), "live_order_no_transaction"
        )

    def test_jupiterz_codes_use_router_specific_meanings(self) -> None:
        self.assertEqual(
            jupiter_error_reason(1, "jupiterz"), "live_insufficient_funds"
        )
        self.assertEqual(
            jupiter_error_reason(2, "jupiterz"), "live_missing_token_account"
        )
        self.assertEqual(
            jupiter_error_reason(3, "jupiterz"), "live_order_build_failed"
        )

    def test_router_match_is_case_insensitive(self) -> None:
        self.assertEqual(
            jupiter_error_reason(2, "JupiterZ"), "live_missing_token_account"
        )


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = ""

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class _FakeHttpClient:
    """Minimal httpx.AsyncClient stand-in for the /order and /execute paths."""

    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def get(
        self,
        url: str,
        params: dict | None = None,
        headers: dict | None = None,
    ) -> _FakeResponse:
        self.calls.append(
            {
                "method": "get",
                "url": url,
                "params": dict(params or {}),
                "headers": dict(headers or {}),
            }
        )
        return self._responses.pop(0)

    async def post(
        self,
        url: str,
        json: dict | None = None,
        headers: dict | None = None,
    ) -> _FakeResponse:
        self.calls.append(
            {
                "method": "post",
                "url": url,
                "json": dict(json or {}),
                "headers": dict(headers or {}),
            }
        )
        return self._responses.pop(0)


class _FakeMetadata:
    def __init__(self, decimals: int = 6) -> None:
        self.value = decimals
        self.calls: list[tuple[str, int | None]] = []

    async def decimals(self, mint: str, fallback: int | None = None) -> int:
        self.calls.append((mint, fallback))
        return int(fallback if fallback is not None else self.value)


def _signed_transaction_b64() -> str:
    """Build a real versioned transaction the executor can re-sign locally."""
    from solders.hash import Hash
    from solders.keypair import Keypair
    from solders.message import MessageV0
    from solders.transaction import VersionedTransaction

    keypair = Keypair.from_base58_string(TEST_PRIVATE_KEY)
    message = MessageV0.try_compile(
        keypair.pubkey(), [], [], Hash.default()
    )
    return base64.b64encode(
        bytes(VersionedTransaction(message, [keypair]))
    ).decode()


class LiveOrderTests(unittest.IsolatedAsyncioTestCase):
    def executor(
        self, client: _FakeHttpClient, **overrides: object
    ) -> LiveSolanaExecutor:
        config = LiveExecutionConfig(
            enabled=True,
            private_key=TEST_PRIVATE_KEY,
            **overrides,
        )
        return LiveSolanaExecutor(config, client=client)  # type: ignore[arg-type]

    async def test_order_sends_fee_and_version_params(self) -> None:
        client = _FakeHttpClient(
            [_FakeResponse(200, {"transaction": "signed-tx", "router": "metis"})]
        )
        executor = self.executor(
            client, priority_fee_lamports=2000, jito_tip_lamports=10000
        )
        order = await executor._order({"inputMint": "a"}, action="entry")
        self.assertEqual(order["transaction"], "signed-tx")
        params = client.calls[0]["params"]
        self.assertEqual(params["priorityFeeLamports"], "2000")
        self.assertEqual(params["jitoTipLamports"], "10000")
        self.assertEqual(params["broadcastFeeType"], "exactFee")
        self.assertEqual(params["maxSupportedTransactionVersion"], "1")
        self.assertIn("taker", params)
        self.assertEqual(params["excludeRouters"], "dflow,okx,jupiterz")
        self.assertEqual(params["excludeDexes"], "Pump.fun")

    async def test_order_omits_zero_fees(self) -> None:
        client = _FakeHttpClient([_FakeResponse(200, {"transaction": "signed-tx"})])
        executor = self.executor(client)
        await executor._order({"inputMint": "a"}, action="entry")
        params = client.calls[0]["params"]
        self.assertNotIn("priorityFeeLamports", params)
        self.assertNotIn("jitoTipLamports", params)
        self.assertNotIn("broadcastFeeType", params)
        self.assertEqual(params["maxSupportedTransactionVersion"], "1")

    async def test_terminal_error_is_not_retried(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "transaction": "",
                        "errorCode": 2,
                        "router": "metis",
                        "errorMessage": "no gas",
                    },
                )
            ]
        )
        executor = self.executor(client, retries=3)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._order({}, action="entry")
        self.assertEqual(caught.exception.reason, "live_insufficient_sol_for_gas")
        self.assertEqual(len(client.calls), 1)

    async def test_jupiterz_error_code_is_router_specific(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "transaction": "",
                        "errorCode": 2,
                        "router": "jupiterz",
                        "errorMessage": "missing ata",
                    },
                )
            ]
        )
        executor = self.executor(client, retries=1)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._order({}, action="entry")
        self.assertEqual(caught.exception.reason, "live_missing_token_account")
        self.assertIn("errorCode=2", caught.exception.detail)

    async def test_transient_error_is_retried(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(500),
                _FakeResponse(200, {"transaction": "signed-tx"}),
            ]
        )
        executor = self.executor(client, retries=2)
        order = await executor._order({}, action="entry")
        self.assertEqual(order["transaction"], "signed-tx")
        self.assertEqual(len(client.calls), 2)

    async def test_server_error_after_broadcast_is_ambiguous(self) -> None:
        response = _FakeResponse(502)
        response.text = "bad gateway"
        client = _FakeHttpClient([response])
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as raised:
            await executor._post_execute("signed", "rid", action="entry")
        # A gateway can fail after forwarding the order; reconcile by
        # signature instead of assuming the swap did not land.
        self.assertEqual(raised.exception.reason, "live_execute_network")

    async def test_client_error_after_broadcast_is_definitive(self) -> None:
        response = _FakeResponse(400)
        response.text = "bad request"
        client = _FakeHttpClient([response])
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as raised:
            await executor._post_execute("signed", "rid", action="entry")
        self.assertEqual(raised.exception.reason, "live_execute_rejected")

    async def test_missing_transaction_widens_slippage(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {"transaction": "", "errorCode": 99, "router": "metis"},
                ),
                _FakeResponse(200, {"transaction": "signed-tx"}),
            ]
        )
        executor = self.executor(client)
        order = await executor._order({"inputMint": "a"}, action="entry")
        self.assertEqual(order["transaction"], "signed-tx")
        self.assertEqual(
            [call["params"]["slippageBps"] for call in client.calls],
            ["50", "100"],
        )
        self.assertEqual(order["_slippage_bps"], 100)

    async def test_explicit_exit_slippage_starts_at_requested_ladder_rung(
        self,
    ) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {"transaction": "", "errorCode": 99, "router": "metis"},
                ),
                _FakeResponse(200, {"transaction": "signed-tx"}),
            ]
        )
        executor = self.executor(
            client, slippage_bps=500, max_slippage_bps=1000
        )
        order = await executor._order(
            {"inputMint": "a"}, action="exit", slippage_bps=500
        )
        self.assertEqual(order["_slippage_bps"], 1000)
        self.assertEqual(
            [call["params"]["slippageBps"] for call in client.calls],
            ["500", "1000"],
        )

        client = _FakeHttpClient(
            [_FakeResponse(200, {"transaction": "signed-tx"})]
        )
        executor = self.executor(
            client, slippage_bps=500, max_slippage_bps=1000
        )
        order = await executor._order(
            {"inputMint": "a"}, action="exit", slippage_bps=1000
        )
        self.assertEqual(order["_slippage_bps"], 1000)
        self.assertEqual(
            [call["params"]["slippageBps"] for call in client.calls],
            ["1000"],
        )

    async def test_explicit_slippage_rejects_a_rung_outside_the_ladder(
        self,
    ) -> None:
        client = _FakeHttpClient([])
        executor = self.executor(
            client, slippage_bps=500, max_slippage_bps=1000
        )
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._order(
                {"inputMint": "a"}, action="exit", slippage_bps=750
            )
        self.assertEqual(caught.exception.reason, "live_slippage_invalid")
        self.assertEqual(client.calls, [])

    async def test_non_object_order_json_is_a_stable_error(self) -> None:
        client = _FakeHttpClient(
            [_FakeResponse(200, ["not", "an", "object"])]  # type: ignore[arg-type]
        )
        executor = self.executor(client, retries=1)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._order({}, action="entry")
        self.assertEqual(caught.exception.reason, "live_order_json")

    async def test_unexpected_order_transport_error_is_normalized(self) -> None:
        class _ExplodingClient:
            def __init__(self) -> None:
                self.calls = 0

            async def get(self, *args: object, **kwargs: object) -> object:
                self.calls += 1
                raise RuntimeError("socket exploded")

        client = _ExplodingClient()
        executor = LiveSolanaExecutor(
            LiveExecutionConfig(
                enabled=True,
                private_key=TEST_PRIVATE_KEY,
                retries=2,
            ),
            client=client,  # type: ignore[arg-type]
        )
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._order({}, action="entry")
        self.assertEqual(caught.exception.reason, "live_order_network")
        self.assertEqual(client.calls, 2)


class LivePrepareExecuteTests(unittest.IsolatedAsyncioTestCase):
    """The prepare/execute split is what keeps a rejected route from spending."""

    def executor(
        self,
        client: _FakeHttpClient,
        metadata: _FakeMetadata | None = None,
        **overrides: object,
    ) -> LiveSolanaExecutor:
        config = LiveExecutionConfig(
            enabled=True,
            private_key=TEST_PRIVATE_KEY,
            **overrides,
        )
        return LiveSolanaExecutor(
            config,  # type: ignore[arg-type]
            client=client,  # type: ignore[arg-type]
            metadata=metadata or _FakeMetadata(),  # type: ignore[arg-type]
        )

    def order_response(self, **overrides: object) -> _FakeResponse:
        payload = {
            "transaction": _signed_transaction_b64(),
            "inAmount": "20000000",
            "outAmount": "900000000",
            "requestId": "rid-1",
            "router": "metis",
            "priceImpactPct": "-0.5",
            "routePlan": [
                {
                    "swapInfo": {
                        "label": "Pump.fun Amm",
                        "ammKey": "POOL-1",
                        "inAmount": "20000000",
                        "outAmount": "900000000",
                    }
                }
            ],
        }
        payload.update(overrides)
        return _FakeResponse(200, payload)

    async def test_prepare_buy_never_signs_or_broadcasts(self) -> None:
        client = _FakeHttpClient([self.order_response()])
        executor = self.executor(client)
        prepared = await executor.prepare_buy("MINT", 0.02)
        self.assertEqual([call["method"] for call in client.calls], ["get"])
        self.assertEqual(prepared.side, "buy")
        self.assertEqual(prepared.in_amount, 20_000_000)
        self.assertEqual(prepared.out_amount, 900_000_000)
        self.assertEqual(prepared.token_decimals, 6)
        self.assertAlmostEqual(prepared.price_sol, 0.02 / 900.0)
        self.assertEqual(prepared.request_id, "rid-1")
        self.assertNotIn("transaction", prepared.raw)

    async def test_prepare_rejects_completed_bonding_curve_route(self) -> None:
        client = _FakeHttpClient(
            [
                self.order_response(
                    routePlan=[
                        {
                            "swapInfo": {
                                "label": "Pump.fun",
                                "ammKey": "CURVE",
                                "inAmount": "20000000",
                                "outAmount": "900000000",
                            }
                        }
                    ]
                )
            ]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor.prepare_buy("MINT", 0.02)
        self.assertEqual(caught.exception.reason, "live_route_not_migrated")
        self.assertEqual([call["method"] for call in client.calls], ["get"])

    async def test_prepare_rejects_unexpected_route_venue(self) -> None:
        client = _FakeHttpClient(
            [
                self.order_response(
                    routePlan=[
                        {
                            "swapInfo": {
                                "label": "Raydium",
                                "ammKey": "POOL",
                                "inAmount": "20000000",
                                "outAmount": "900000000",
                            }
                        }
                    ]
                )
            ]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor.prepare_buy("MINT", 0.02)
        self.assertEqual(caught.exception.reason, "live_route_rejected")
        self.assertEqual([call["method"] for call in client.calls], ["get"])

    async def test_prepare_rejects_missing_route_plan(self) -> None:
        client = _FakeHttpClient([self.order_response(routePlan=[])])
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor.prepare_buy("MINT", 0.02)
        self.assertEqual(caught.exception.reason, "live_route_missing")

    async def test_guard_rejection_spends_no_http(self) -> None:
        client = _FakeHttpClient([])
        executor = self.executor(client, max_notional_sol=0.01)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor.prepare_buy("MINT", 0.02)
        self.assertEqual(caught.exception.reason, "live_notional_cap")
        self.assertEqual(client.calls, [])

    async def test_prepare_sell_raw_uses_the_exact_token_amount(self) -> None:
        client = _FakeHttpClient(
            [
                self.order_response(
                    inputMint="MINT",
                    outputMint=WSOL_MINT,
                    inAmount="900000000",
                    outAmount="20000000",
                )
            ]
        )
        executor = self.executor(client)
        prepared = await executor.prepare_sell_raw("MINT", 900_000_000)
        params = client.calls[0]["params"]
        self.assertEqual(params["inputMint"], "MINT")
        self.assertEqual(params["outputMint"], WSOL_MINT)
        self.assertEqual(params["amount"], "900000000")
        self.assertEqual(prepared.side, "sell")
        self.assertAlmostEqual(prepared.price_sol, 0.02 / 900.0)

    async def test_prepare_sell_raw_uses_explicit_slippage_rung(self) -> None:
        client = _FakeHttpClient(
            [
                self.order_response(
                    inputMint="MINT",
                    outputMint=WSOL_MINT,
                    inAmount="900000000",
                    outAmount="20000000",
                )
            ]
        )
        executor = self.executor(
            client, slippage_bps=500, max_slippage_bps=1000
        )
        prepared = await executor.prepare_sell_raw(
            "MINT", 900_000_000, slippage_bps=1000
        )
        self.assertEqual(client.calls[0]["params"]["slippageBps"], "1000")
        self.assertEqual(prepared.slippage_bps, 1000)

    async def test_execute_prepared_accounts_from_wallet_total_amounts(self) -> None:
        client = _FakeHttpClient(
            [
                self.order_response(),
                _FakeResponse(
                    200,
                    {
                        "status": "Success",
                        "signature": "sig-exec",
                        "inputAmountResult": "19980000",
                        "outputAmountResult": "1000000000",
                        "totalInputAmount": "20000000",
                        "totalOutputAmount": "1000000000",
                    },
                ),
            ]
        )
        executor = self.executor(client)
        prepared = await executor.prepare_buy("MINT", 0.02)
        seen: dict[str, str | None] = {}

        async def before_broadcast(_prepared, _signed, signature):
            seen["signature"] = signature

        fill = await executor.execute_prepared(
            prepared, before_broadcast=before_broadcast
        )
        self.assertEqual(fill.signature, "sig-exec")
        # Booked from totalInputAmount (wallet debit), not inputAmountResult.
        self.assertAlmostEqual(fill.value_sol, 0.02)
        self.assertEqual(fill.size, 1000.0)
        self.assertAlmostEqual(fill.price_sol, 0.00002)
        self.assertEqual([call["method"] for call in client.calls], ["get", "post"])
        self.assertIsNotNone(seen["signature"])
        self.assertEqual(fill.quote.in_amount, 20_000_000)
        self.assertEqual(fill.quote.out_amount, 1_000_000_000)
        raw_execute = fill.quote.raw["execute"]
        self.assertEqual(raw_execute["inputAmountResult"], "19980000")
        self.assertEqual(raw_execute["totalInputAmount"], "20000000")
        self.assertIsNotNone(fill.sign_ms)
        self.assertIsNotNone(fill.broadcast_ms)
        self.assertAlmostEqual(fill.fill_ratio or 0.0, 1_000_000_000 / 900_000_000)

    async def test_buy_without_both_wallet_amounts_is_unresolved(self) -> None:
        # Even with the route-result fields present, a success response that
        # omits a wallet total must not fall back to the route result or the
        # prepared quote; the lane rebuilds it from chain deltas.
        client = _FakeHttpClient(
            [
                self.order_response(),
                _FakeResponse(
                    200,
                    {
                        "status": "Success",
                        "signature": "sig-buy",
                        "inputAmountResult": "20000000",
                        "outputAmountResult": "1000000000",
                        "totalInputAmount": "20000000",
                    },
                ),
            ]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as raised:
            await executor.buy("MINT", 0.02)
        self.assertEqual(raised.exception.reason, "live_missing_executed_amounts")
        self.assertEqual([call["method"] for call in client.calls], ["get", "post"])

    async def test_metadata_quote_error_is_normalized_for_buy_and_sell(
        self,
    ) -> None:
        class _BrokenMetadata:
            def __init__(self, exc: Exception) -> None:
                self.exc = exc

            async def decimals(
                self, mint: str, fallback: int | None = None
            ) -> int:
                raise self.exc

        cases = (
            ("buy", QuoteError("unknown_decimals", "MINT")),
            ("buy", RuntimeError("metadata crashed")),
            ("sell_raw", QuoteError("token_metadata_http", "HTTP 500")),
        )
        for side, error in cases:
            with self.subTest(side=side, error=type(error).__name__):
                if side == "buy":
                    client = _FakeHttpClient([self.order_response()])
                else:
                    client = _FakeHttpClient(
                        [
                            self.order_response(
                                inputMint="MINT",
                                outputMint=WSOL_MINT,
                                inAmount="900000000",
                                outAmount="20000000",
                            )
                        ]
                    )
                executor = self.executor(
                    client,
                    metadata=_BrokenMetadata(error),  # type: ignore[arg-type]
                )
                with self.assertRaises(LiveExecutionError) as caught:
                    if side == "buy":
                        await executor.prepare_buy("MINT", 0.02)
                    else:
                        await executor.prepare_sell_raw("MINT", 900_000_000)
                self.assertEqual(
                    caught.exception.reason, "live_metadata_failed"
                )
                self.assertEqual(
                    [call["method"] for call in client.calls], ["get"]
                )

    async def test_journal_failure_blocks_the_broadcast(self) -> None:
        client = _FakeHttpClient(
            [
                self.order_response(),
                _FakeResponse(
                    200,
                    {
                        "status": "Success",
                        "signature": "sig-exec",
                        "totalInputAmount": "20000000",
                        "totalOutputAmount": "1000000000",
                    },
                ),
            ]
        )
        executor = self.executor(client)
        prepared = await executor.prepare_buy("MINT", 0.02)

        async def broken_journal(*_args: object) -> None:
            raise RuntimeError("disk full")

        with self.assertRaises(LiveExecutionError) as caught:
            await executor.execute_prepared(
                prepared, before_broadcast=broken_journal
            )
        self.assertEqual(caught.exception.reason, "live_journal_failed")
        # Only the /order GET happened; the signed swap was never POSTed.
        self.assertEqual([call["method"] for call in client.calls], ["get"])

    async def test_unexpected_execute_transport_error_is_ambiguous(self) -> None:
        class _ExplodingPostClient:
            async def post(self, *args: object, **kwargs: object) -> object:
                raise RuntimeError("connection dropped")

        executor = self.executor(
            _ExplodingPostClient(),  # type: ignore[arg-type]
        )
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._post_execute("signed", "rid", action="entry")
        self.assertEqual(caught.exception.reason, "live_execute_network")

    async def test_missing_execute_status_is_not_accepted(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "signature": "sig-exec",
                        "totalInputAmount": "20000000",
                        "totalOutputAmount": "1000000000",
                    },
                )
            ]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._post_execute("signed", "rid", action="entry")
        self.assertEqual(caught.exception.reason, "live_execute_result_failed")

    async def test_failed_execute_status_is_reported(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "status": "Failed",
                        "signature": "sig-exec",
                        "error": "transaction failed",
                        "code": -1000,
                    },
                )
            ]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._post_execute("signed", "rid", action="entry")
        self.assertEqual(caught.exception.reason, "live_swap_failed")

    async def test_non_object_execute_json_is_a_stable_error(self) -> None:
        client = _FakeHttpClient(
            [_FakeResponse(200, ["not", "an", "object"])]  # type: ignore[arg-type]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._post_execute("signed", "rid", action="entry")
        self.assertEqual(caught.exception.reason, "live_execute_json")

    async def test_malformed_execute_result_is_normalized(self) -> None:
        from dataclasses import replace

        client = _FakeHttpClient([self.order_response()])
        executor = self.executor(client)
        prepared = await executor.prepare_buy("MINT", 0.02)
        broken = replace(prepared, token_decimals=None)  # type: ignore[arg-type]
        execute_client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "status": "Success",
                        "signature": "sig-exec",
                        "totalInputAmount": "20000000",
                        "totalOutputAmount": "1000000000",
                    },
                )
            ]
        )
        execute_executor = self.executor(execute_client)
        with self.assertRaises(LiveExecutionError) as caught:
            await execute_executor.execute_prepared(broken)
        self.assertEqual(caught.exception.reason, "live_execute_result_failed")
        self.assertEqual(
            [call["method"] for call in execute_client.calls], ["post"]
        )

    async def test_rpc_malformed_payloads_are_normalized(self) -> None:
        client = _FakeHttpClient(
            [_FakeResponse(200, ["not", "a", "dict"])]  # type: ignore[arg-type]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        with self.assertRaises(LiveExecutionError) as caught:
            await executor._rpc("getBalance", [])
        self.assertEqual(caught.exception.reason, "live_rpc_json")

        bad_balance = self.executor(
            _FakeHttpClient(
                [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": "bad"})]
            ),
            rpc_url="https://rpc.invalid",
        )
        with self.assertRaises(LiveExecutionError) as caught:
            await bad_balance.sol_balance()
        self.assertEqual(caught.exception.reason, "live_rpc_balance")

        non_finite_balance = self.executor(
            _FakeHttpClient(
                [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": {"value": True}})]
            ),
            rpc_url="https://rpc.invalid",
        )
        with self.assertRaises(LiveExecutionError) as caught:
            await non_finite_balance.sol_balance()
        self.assertEqual(caught.exception.reason, "live_rpc_balance")

        class _ExplodingRpc:
            async def post(self, *args: object, **kwargs: object) -> object:
                raise RuntimeError("rpc socket exploded")

        exploding = self.executor(
            _ExplodingRpc(), rpc_url="https://rpc.invalid"  # type: ignore[arg-type]
        )
        with self.assertRaises(LiveExecutionError) as caught:
            await exploding._rpc("getBalance", [])
        self.assertEqual(caught.exception.reason, "live_rpc_network")

    async def test_malformed_signature_status_is_unknown(self) -> None:
        payloads = (
            {"jsonrpc": "2.0", "id": 1},
            {"jsonrpc": "2.0", "id": 1, "result": ["not-an-object"]},
            {"jsonrpc": "2.0", "id": 1, "result": {"value": "not-a-list"}},
            {"jsonrpc": "2.0", "id": 1, "result": {"value": [42]}},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                reconcile_executor = self.executor(
                    _FakeHttpClient([_FakeResponse(200, payload)]),
                    rpc_url="https://rpc.invalid",
                )
                self.assertEqual(await reconcile_executor.reconcile("sig"), "unknown")
                status_executor = self.executor(
                    _FakeHttpClient([_FakeResponse(200, payload)]),
                    rpc_url="https://rpc.invalid",
                )
                self.assertEqual(
                    await status_executor.signature_status("sig"),
                    {"state": "unknown"},
                )

    async def test_reconcile_classifies_the_broadcast(self) -> None:
        def client_for(value: dict) -> _FakeHttpClient:
            return _FakeHttpClient(
                [
                    _FakeResponse(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": {"value": [value]},
                        },
                    )
                ]
            )

        confirmed = self.executor(
            client_for(
                {"slot": 9, "err": None, "confirmationStatus": "confirmed"}
            ),
            rpc_url="https://rpc.invalid",
        )
        self.assertEqual(await confirmed.reconcile("sig"), "confirmed")

        failed = self.executor(
            client_for(
                {
                    "slot": 9,
                    "err": {"InstructionError": [0, "Custom"]},
                    "confirmationStatus": "confirmed",
                }
            ),
            rpc_url="https://rpc.invalid",
        )
        self.assertEqual(await failed.reconcile("sig"), "failed")

        missing = self.executor(
            _FakeHttpClient(
                [
                    _FakeResponse(
                        200,
                        {"jsonrpc": "2.0", "id": 1, "result": {"value": [None]}},
                    )
                ]
            ),
            rpc_url="https://rpc.invalid",
        )
        self.assertEqual(await missing.reconcile("sig"), "not_found")

    async def test_transaction_fee_reads_the_confirmed_fee(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {"meta": {"fee": 5_000}},
                    },
                )
            ]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        fee = await executor.transaction_fee("sig")
        self.assertAlmostEqual(fee or 0.0, 5_000 / 1_000_000_000)
        self.assertIsNone(await executor.transaction_fee(None))
        options = client.calls[0]["json"]["params"][1]
        self.assertEqual(options["maxSupportedTransactionVersion"], 1)

    async def test_transaction_fee_is_best_effort(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {"meta": {"fee": None}},
                    },
                )
            ]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        self.assertIsNone(await executor.transaction_fee("sig"))
        self.assertIsNone(await executor.transaction_fee(None))
        self.assertIsNone(await executor.transaction_fee(""))

    async def test_transaction_deltas_reads_the_taker_change(self) -> None:
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "transaction": {
                                "message": {
                                    "accountKeys": [
                                        {"pubkey": pubkey},
                                        {"pubkey": "someone-else"},
                                    ]
                                }
                            },
                            "meta": {
                                "err": None,
                                "fee": 5_000,
                                "preBalances": [1_000_000_000, 0],
                                "postBalances": [899_000_000, 0],
                                "preTokenBalances": [],
                                "postTokenBalances": [
                                    {
                                        "mint": "MINT",
                                        "owner": pubkey,
                                        "uiTokenAmount": {"amount": "1000000"},
                                    }
                                ],
                            },
                        },
                    },
                )
            ]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        deltas = await executor.transaction_deltas("sig", "MINT")
        assert deltas is not None
        self.assertAlmostEqual(float(deltas["sol_delta"]), -0.101)
        self.assertEqual(int(deltas["token_delta"]), 1_000_000)
        self.assertAlmostEqual(float(deltas["fee_sol"]), 0.000005)
        options = client.calls[0]["json"]["params"][1]
        self.assertEqual(options["maxSupportedTransactionVersion"], 1)

    async def test_transaction_deltas_counts_every_created_token_account(
        self,
    ) -> None:
        # A Jupiter route can also create token accounts for fee recipients.
        # The taker funds all of them, so their rent is token-account rent;
        # only the taker-owned row counts toward the target token delta.
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        rent = 767_350
        fee = 5_000
        tip = 100_000
        swap_sol = 20_000_000
        wallet_pre = 1_000_000_000
        wallet_post = wallet_pre - swap_sol - fee - tip - 3 * rent
        result = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        {"pubkey": pubkey},
                        {"pubkey": "pool"},
                        {"pubkey": "ata-user"},
                        {"pubkey": "ata-fee-1"},
                        {"pubkey": "ata-fee-2"},
                    ]
                }
            },
            "meta": {
                "err": None,
                "fee": fee,
                "preBalances": [wallet_pre, 0, 0, 0, 0],
                "postBalances": [wallet_post, 0, rent, rent, rent],
                "preTokenBalances": [],
                "postTokenBalances": [
                    {
                        "mint": "MINT",
                        "owner": pubkey,
                        "accountIndex": 2,
                        "uiTokenAmount": {"amount": "1000000"},
                    },
                    {
                        "mint": "MINT",
                        "owner": "fee-recipient-1",
                        "accountIndex": 3,
                        "uiTokenAmount": {"amount": "55021978"},
                    },
                    {
                        "mint": "MINT",
                        "owner": "fee-recipient-2",
                        "accountIndex": 4,
                        "uiTokenAmount": {"amount": "55021978"},
                    },
                ],
            },
        }
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(
            client, rpc_url="https://rpc.invalid", jito_tip_lamports=tip
        )
        deltas = await executor.transaction_deltas("sig", "MINT")
        assert deltas is not None
        self.assertEqual(int(deltas["token_delta"]), 1_000_000)
        self.assertTrue(bool(deltas["rent_known"]))
        self.assertAlmostEqual(
            float(deltas["rent_sol"]), (3 * rent) / 1_000_000_000
        )
        self.assertAlmostEqual(float(deltas["fee_sol"]), fee / 1_000_000_000)
        self.assertAlmostEqual(float(deltas["tip_sol"]), tip / 1_000_000_000)
        self.assertAlmostEqual(float(deltas["sol_delta"]), -0.02240705)
        # Removing fee, tip and all token-account rent leaves the swap value.
        self.assertAlmostEqual(
            -float(deltas["sol_delta"])
            - float(deltas["fee_sol"])
            - float(deltas["tip_sol"])
            - float(deltas["rent_sol"]),
            0.02,
        )

    async def test_transaction_deltas_reports_a_created_token_account(self) -> None:
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        result = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        {"pubkey": pubkey},
                        {"pubkey": "pool"},
                        {"pubkey": "ata"},
                    ]
                }
            },
            "meta": {
                "err": None,
                "fee": 5_000,
                "preBalances": [1_000_000_000, 0, 0],
                "postBalances": [977_855_720, 0, 2_039_280],
                "preTokenBalances": [],
                "postTokenBalances": [
                    {
                        "mint": "MINT",
                        "owner": pubkey,
                        "accountIndex": 2,
                        "uiTokenAmount": {"amount": "1000000"},
                    }
                ],
            },
        }
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(
            client, rpc_url="https://rpc.invalid", jito_tip_lamports=100_000
        )
        deltas = await executor.transaction_deltas("sig", "MINT")
        assert deltas is not None
        # SOL went out for the swap, the fee, the tip and ATA rent.
        self.assertAlmostEqual(float(deltas["sol_delta"]), -0.02214428)
        self.assertAlmostEqual(float(deltas["rent_sol"]), ATA_RENT_SOL)
        self.assertAlmostEqual(float(deltas["tip_sol"]), 0.0001)
        self.assertAlmostEqual(float(deltas["fee_sol"]), 0.000005)
        # The swap itself is 0.02 SOL once every other movement is removed.
        self.assertAlmostEqual(
            -float(deltas["sol_delta"])
            - float(deltas["fee_sol"])
            - float(deltas["tip_sol"])
            - float(deltas["rent_sol"]),
            0.02,
        )

    async def test_transaction_deltas_reads_actual_rent_from_balances(self) -> None:
        # The rent comes from the account balance, not the ATA_RENT_SOL
        # estimate: a different lamport value must be reported verbatim.
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        result = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        {"pubkey": pubkey},
                        {"pubkey": "pool"},
                        {"pubkey": "ata"},
                    ]
                }
            },
            "meta": {
                "err": None,
                "fee": 5_000,
                "preBalances": [1_000_000_000, 0, 0],
                "postBalances": [977_794_720, 0, 2_100_000],
                "preTokenBalances": [],
                "postTokenBalances": [
                    {
                        "mint": "MINT",
                        "owner": pubkey,
                        "accountIndex": 2,
                        "uiTokenAmount": {"amount": "1000000"},
                    }
                ],
            },
        }
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(
            client, rpc_url="https://rpc.invalid", jito_tip_lamports=100_000
        )
        deltas = await executor.transaction_deltas("sig", "MINT")
        assert deltas is not None
        self.assertAlmostEqual(float(deltas["rent_sol"]), 0.0021)
        self.assertTrue(bool(deltas["rent_known"]))

    async def test_transaction_deltas_marks_rent_unknown_without_balances(
        self,
    ) -> None:
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        result = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        {"pubkey": pubkey},
                        {"pubkey": "pool"},
                        {"pubkey": "ata"},
                    ]
                }
            },
            "meta": {
                "err": None,
                "fee": 5_000,
                "preBalances": [1_000_000_000, 0, 0],
                "postBalances": [977_794_720, 0, 2_100_000],
                "preTokenBalances": [],
                "postTokenBalances": [
                    {
                        "mint": "MINT",
                        "owner": pubkey,
                        "accountIndex": 2,
                        "uiTokenAmount": {"amount": "1000000"},
                    }
                ],
            },
        }
        # Truncate the balance arrays below the token-account index: the signer
        # balance is still there, so the trade is readable but rent is not.
        result["meta"]["postBalances"] = [977_794_720, 0]
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        deltas = await executor.transaction_deltas("sig", "MINT")
        assert deltas is not None
        self.assertEqual(float(deltas["rent_sol"]), 0.0)
        self.assertFalse(bool(deltas["rent_known"]))

    async def test_transaction_deltas_reports_a_closed_token_account(self) -> None:
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        result = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        {"pubkey": pubkey},
                        {"pubkey": "pool"},
                        {"pubkey": "ata"},
                    ]
                }
            },
            "meta": {
                "err": None,
                "fee": 5_000,
                "preBalances": [1_000_000_000, 0, 2_039_280],
                "postBalances": [1_031_934_275, 0, 0],
                "preTokenBalances": [
                    {
                        "mint": "MINT",
                        "owner": pubkey,
                        "accountIndex": 2,
                        "uiTokenAmount": {"amount": "1000000"},
                    }
                ],
                "postTokenBalances": [],
            },
        }
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(
            client, rpc_url="https://rpc.invalid", jito_tip_lamports=100_000
        )
        deltas = await executor.transaction_deltas("sig", "MINT")
        assert deltas is not None
        # Proceeds plus the rent refund, minus the fee and tip.
        self.assertAlmostEqual(float(deltas["sol_delta"]), 0.031934275)
        self.assertAlmostEqual(float(deltas["rent_sol"]), -ATA_RENT_SOL)
        self.assertAlmostEqual(
            float(deltas["sol_delta"])
            + float(deltas["fee_sol"])
            + float(deltas["tip_sol"])
            + float(deltas["rent_sol"]),
            0.03,
        )

    async def test_transaction_deltas_is_unresolved_without_movement(self) -> None:
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        result = {
            "transaction": {"message": {"accountKeys": [{"pubkey": pubkey}]}},
            "meta": {
                "err": None,
                "fee": 5_000,
                "preBalances": [1_000_000_000],
                "postBalances": [1_000_000_000],
                "preTokenBalances": [],
                "postTokenBalances": [],
            },
        }
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        self.assertIsNone(await executor.transaction_deltas("sig", "MINT"))
        self.assertIsNone(await executor.transaction_deltas(None, "MINT"))

    async def test_transaction_deltas_refuses_a_failed_transaction(self) -> None:
        from solders.keypair import Keypair

        pubkey = str(Keypair.from_base58_string(TEST_PRIVATE_KEY).pubkey())
        result = {
            "transaction": {"message": {"accountKeys": [{"pubkey": pubkey}]}},
            "meta": {
                "err": {"InstructionError": [0, "Custom"]},
                "fee": 5_000,
                "preBalances": [1_000_000_000],
                "postBalances": [899_000_000],
                "preTokenBalances": [],
                "postTokenBalances": [
                    {
                        "mint": "MINT",
                        "owner": pubkey,
                        "uiTokenAmount": {"amount": "1000000"},
                    }
                ],
            },
        }
        client = _FakeHttpClient(
            [_FakeResponse(200, {"jsonrpc": "2.0", "id": 1, "result": result})]
        )
        executor = self.executor(client, rpc_url="https://rpc.invalid")
        self.assertIsNone(await executor.transaction_deltas("sig", "MINT"))


class QuoteRobustnessTests(unittest.IsolatedAsyncioTestCase):
    """A pool seconds old is often unindexed; both sides must survive that."""

    def test_slippage_ladder_is_monotonic_and_capped(self) -> None:
        self.assertEqual(
            slippage_ladder(50, 1000), (50, 100, 200, 400, 800, 1000)
        )
        self.assertEqual(slippage_ladder(0, 100), (50, 100))
        self.assertEqual(slippage_ladder(300, 200), (300,))
        # A zero ceiling stays zero; the old floor silently exceeded it.
        self.assertEqual(slippage_ladder(0, 0), (0,))

    def test_provider_rejects_a_max_below_the_base(self) -> None:
        with self.assertRaises(ValueError):
            JupiterQuoteProvider(
                api_key=None, slippage_bps=200, max_slippage_bps=100
            )

    def test_no_route_is_transient_for_entries_but_terminal_for_exits(self) -> None:
        self.assertTrue(is_transient_quote_error("quote_no_route"))
        self.assertFalse(is_transient_quote_error("quote_bad_request"))
        self.assertTrue(is_terminal_exit_error("quote_no_route"))
        self.assertFalse(is_terminal_exit_error("quote_server_error"))

    def test_zero_out_is_retried_then_terminal_for_an_exit(self) -> None:
        # A seconds-old pool can quote zero once and route on the next print,
        # but a zero sell after the exit timeout means there is nothing there.
        self.assertTrue(is_transient_quote_error("quote_zero_out"))
        self.assertFalse(is_terminal_exit_error("quote_missing_out_amount"))
        self.assertTrue(is_terminal_exit_error("quote_zero_out"))

    async def test_not_ready_is_not_burst_retried_inside_one_call(self) -> None:
        responses = []
        for _ in range(3):
            response = _FakeResponse(400)
            response.text = "pool not indexed"
            responses.append(response)
        client = _FakeHttpClient(responses)
        provider = JupiterQuoteProvider(
            api_key=None,
            retries=3,
            backoff_s=0.0,
            slippage_bps=50,
            max_slippage_bps=1000,
            client=client,  # type: ignore[arg-type]
        )
        with self.assertRaises(QuoteError) as caught:
            await provider._order({"inputMint": "a"}, action="entry")
        self.assertEqual(caught.exception.reason, "quote_not_ready")
        # One attempt per BUY print: the engine retries with a backoff.
        self.assertEqual(len(client.calls), 1)

    async def test_bad_request_does_not_widen_the_ladder(self) -> None:
        response = _FakeResponse(400)
        response.text = "invalid amount"
        client = _FakeHttpClient([response, response, response])
        provider = JupiterQuoteProvider(
            api_key=None,
            retries=1,
            slippage_bps=50,
            max_slippage_bps=1000,
            client=client,  # type: ignore[arg-type]
        )
        with self.assertRaises(QuoteError) as caught:
            await provider._order_with_escalation(
                {"inputMint": "a"}, action="exit"
            )
        self.assertEqual(caught.exception.reason, "quote_bad_request")
        self.assertEqual(len(client.calls), 1)

    async def test_entry_quote_widens_slippage_until_routed(self) -> None:
        client = _FakeHttpClient(
            [
                _FakeResponse(200, {"transaction": None}),
                _FakeResponse(
                    200, {"transaction": None, "outAmount": "2000000"}
                ),
            ]
        )
        provider = JupiterQuoteProvider(
            api_key=None,
            retries=1,
            slippage_bps=50,
            max_slippage_bps=1000,
            client=client,  # type: ignore[arg-type]
        )
        quote = await provider.entry_quote("mintpump", 0.05, 0.01, decimals=6)
        self.assertEqual(
            [call["params"]["slippageBps"] for call in client.calls],
            ["50", "100"],
        )
        self.assertEqual(quote.slippage_bps, 100)

    async def test_observation_controls_pin_one_slippage_and_attempt(self) -> None:
        # Observer requests must not fan out across the slippage ladder or
        # re-run the provider's internal retry loop.
        response = _FakeResponse(400)
        response.text = "no route found"
        client = _FakeHttpClient([response for _ in range(8)])
        provider = JupiterQuoteProvider(
            api_key=None,
            retries=3,
            backoff_s=0.0,
            slippage_bps=50,
            max_slippage_bps=1000,
            client=client,  # type: ignore[arg-type]
        )
        with self.assertRaises(QuoteError) as caught:
            await provider._order_with_escalation(
                {"inputMint": "a"},
                action="exit",
                single_slippage_bps=50,
                max_attempts=1,
            )
        self.assertEqual(caught.exception.reason, "quote_no_route")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["params"]["slippageBps"], "50")

        server_error = _FakeResponse(500)
        client = _FakeHttpClient([server_error, server_error, server_error])
        provider = JupiterQuoteProvider(
            api_key=None,
            retries=3,
            backoff_s=0.0,
            slippage_bps=50,
            max_slippage_bps=1000,
            client=client,  # type: ignore[arg-type]
        )
        with self.assertRaises(QuoteError) as caught:
            await provider._order_with_escalation(
                {"inputMint": "a"},
                action="exit",
                single_slippage_bps=50,
                max_attempts=1,
            )
        self.assertEqual(caught.exception.reason, "quote_server_error")
        self.assertEqual(len(client.calls), 1)

    async def test_pump_mint_decimals_fall_back_when_unindexed(self) -> None:
        client = _FakeHttpClient([_FakeResponse(404)])
        resolver = TokenMetadataResolver(
            api_key=None, client=client  # type: ignore[arg-type]
        )
        self.assertEqual(await resolver.decimals("brandnewpump"), 6)
        self.assertEqual(await resolver.decimals("brandnewpump"), 6)
        self.assertEqual(len(client.calls), 1)

    async def test_unknown_non_pump_decimals_still_fail(self) -> None:
        client = _FakeHttpClient([_FakeResponse(404)])
        resolver = TokenMetadataResolver(
            api_key=None, client=client  # type: ignore[arg-type]
        )
        with self.assertRaises(QuoteError) as caught:
            await resolver.decimals("someothermint")
        self.assertEqual(caught.exception.reason, "token_metadata_http")


class CloseAccountTests(unittest.IsolatedAsyncioTestCase):
    OWNER = "8tyAik6H5Xa8EKxf6xm1Lf6wpDzFa8WjQkUjr6zQ1tuc"
    MINT = "2wWesVzCW6vQ74LVFiwxsY5aaME9oarK4ARVuVqjpump"
    TOKEN_2022_ATA = "HU3QgR6mEgi42KhgmgwnYt3jNdgtB79dAVzvo3dw13ib"

    def executor(
        self, client: _FakeHttpClient, **overrides: object
    ) -> LiveSolanaExecutor:
        config = LiveExecutionConfig(
            enabled=True,
            private_key=TEST_PRIVATE_KEY,
            rpc_url="https://rpc.invalid",
            **overrides,
        )
        return LiveSolanaExecutor(config, client=client)  # type: ignore[arg-type]

    def test_token_2022_ata_derivation_and_program(self) -> None:
        from solders.pubkey import Pubkey

        from rent_reclaim import (
            ASSOCIATED_TOKEN_PROGRAM_ID,
            TOKEN_2022_PROGRAM_ID,
            TOKEN_PROGRAM_ID,
            close_account_instruction,
            derive_ata,
        )

        owner = Pubkey.from_string(self.OWNER)
        mint = Pubkey.from_string(self.MINT)
        self.assertEqual(
            str(derive_ata(owner, mint, TOKEN_2022_PROGRAM_ID)),
            self.TOKEN_2022_ATA,
        )
        self.assertNotEqual(
            derive_ata(owner, mint, TOKEN_PROGRAM_ID),
            derive_ata(owner, mint, TOKEN_2022_PROGRAM_ID),
        )
        self.assertEqual(
            str(derive_ata(owner, mint)),
            "CHP25U722uh8z2wioa33yDMrzxARvJFQx4nKq5n5qD4w",
        )
        instruction = close_account_instruction(
            owner, mint, TOKEN_2022_PROGRAM_ID
        )
        self.assertEqual(str(instruction.program_id), TOKEN_2022_PROGRAM_ID)
        self.assertEqual(instruction.data, bytes([9]))
        self.assertEqual(str(instruction.accounts[0].pubkey), self.TOKEN_2022_ATA)
        self.assertEqual(
            instruction.accounts[1].pubkey, owner
        )
        self.assertEqual(
            instruction.accounts[2].pubkey, owner
        )
        self.assertNotEqual(
            str(instruction.program_id), TOKEN_PROGRAM_ID
        )

    async def test_close_token_account_uses_mints_token_program(self) -> None:
        from solders.hash import Hash
        from solders.pubkey import Pubkey
        from solders.transaction import VersionedTransaction

        from rent_reclaim import TOKEN_2022_PROGRAM_ID, derive_ata

        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "value": {
                                "blockhash": str(Hash.default()),
                                "lastValidBlockHeight": 1,
                            }
                        },
                    },
                ),
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "value": {
                                "owner": TOKEN_2022_PROGRAM_ID,
                                "data": {"parsed": {"type": "mint"}},
                            }
                        },
                    },
                ),
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": "close-signature",
                    },
                ),
            ]
        )
        executor = self.executor(client)
        signature = await executor.close_token_account(self.MINT)
        self.assertEqual(signature, "close-signature")
        self.assertEqual(
            [call["json"]["method"] for call in client.calls],
            ["getLatestBlockhash", "getAccountInfo", "sendTransaction"],
        )
        owner = _owner_from_key(TEST_PRIVATE_KEY)
        mint = Pubkey.from_string(self.MINT)
        self.assertEqual(
            client.calls[1]["json"]["params"],
            [self.MINT, {"encoding": "jsonParsed"}],
        )
        signed = client.calls[2]["json"]["params"][0]
        transaction = VersionedTransaction.from_bytes(base64.b64decode(signed))
        message = transaction.message
        program = Pubkey.from_string(TOKEN_2022_PROGRAM_ID)
        self.assertIn(program, message.account_keys)
        instruction = message.instructions[0]
        self.assertEqual(
            message.account_keys[instruction.program_id_index], program
        )
        self.assertEqual(
            message.account_keys[instruction.accounts[0]],
            derive_ata(owner, mint, TOKEN_2022_PROGRAM_ID),
        )
        self.assertEqual(message.account_keys[instruction.accounts[1]], owner)

    async def test_close_token_account_rejects_unknown_mint_owner(self) -> None:
        from solders.hash import Hash

        client = _FakeHttpClient(
            [
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "value": {
                                "blockhash": str(Hash.default()),
                                "lastValidBlockHeight": 1,
                            }
                        },
                    },
                ),
                _FakeResponse(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {"value": {"owner": "NotATokenProgram"}},
                    },
                ),
            ]
        )
        executor = self.executor(client)
        with self.assertRaises(LiveExecutionError) as caught:
            await executor.close_token_account(self.MINT)
        self.assertEqual(caught.exception.reason, "live_close_token_program")
        self.assertEqual(len(client.calls), 2)


    async def test_close_account_retries_transient_rpc_failure(self) -> None:
        executor = self.executor(_FakeHttpClient([]))
        close_attempts: list[str] = []
        balance_calls: list[str] = []

        async def token_balance_raw(mint: str) -> int:
            balance_calls.append(mint)
            return 0

        async def close_token_account(mint: str) -> str:
            close_attempts.append(mint)
            if len(close_attempts) == 1:
                raise LiveExecutionError("live_rpc_error", "blockhash expired")
            return "SIG-OK"

        async def signature_status(signature: str) -> dict[str, Any]:
            self.assertEqual(signature, "SIG-OK")
            return {"state": "confirmed", "slot": 42}

        async def close_economics(signature: str) -> tuple[float, float, float]:
            self.assertEqual(signature, "SIG-OK")
            return 0.000005, ATA_RENT_SOL, ATA_RENT_SOL - 0.000005

        executor.token_balance_raw = token_balance_raw  # type: ignore[method-assign]
        executor.close_token_account = close_token_account  # type: ignore[method-assign]
        executor.signature_status = signature_status  # type: ignore[method-assign]
        executor._close_economics = close_economics  # type: ignore[method-assign]
        slept: list[float] = []

        async def fake_sleep(delay: float) -> None:
            slept.append(delay)

        with mock.patch(
            "paper_bot.execution.asyncio.sleep", new=fake_sleep
        ):
            result = await executor.close_account_and_confirm(
                self.MINT, timeout_s=1.0, attempts=3, retry_delay_s=0.25
            )
        self.assertEqual(result.state, "closed")
        self.assertEqual(result.signature, "SIG-OK")
        self.assertEqual(result.slot, 42)
        self.assertEqual(result.attempts, 2)
        self.assertIsNone(result.reason)
        self.assertAlmostEqual(result.net_sol or 0.0, ATA_RENT_SOL - 0.000005)
        self.assertEqual(close_attempts, [self.MINT, self.MINT])
        self.assertEqual(balance_calls, [self.MINT, self.MINT])
        self.assertEqual(slept, [0.25])

    async def test_close_account_exhausted_rpc_failure_preserves_reason(
        self,
    ) -> None:
        executor = self.executor(_FakeHttpClient([]))
        close_attempts: list[str] = []

        async def token_balance_raw(mint: str) -> int:
            return 0

        async def close_token_account(mint: str) -> str:
            close_attempts.append(mint)
            raise LiveExecutionError(
                "live_rpc_error", "sendTransaction unavailable"
            )

        executor.token_balance_raw = token_balance_raw  # type: ignore[method-assign]
        executor.close_token_account = close_token_account  # type: ignore[method-assign]
        slept: list[float] = []

        async def fake_sleep(delay: float) -> None:
            slept.append(delay)

        with mock.patch(
            "paper_bot.execution.asyncio.sleep", new=fake_sleep
        ):
            result = await executor.close_account_and_confirm(
                self.MINT, attempts=3, retry_delay_s=0.1
            )
        self.assertEqual(result.state, "failed")
        self.assertEqual(result.reason, "live_rpc_error")
        self.assertIn("sendTransaction unavailable", result.detail or "")
        self.assertEqual(result.attempts, 3)
        self.assertEqual(len(close_attempts), 3)
        self.assertEqual(slept, [0.1, 0.1])

    async def test_close_account_permanent_failure_is_not_retried(self) -> None:
        executor = self.executor(_FakeHttpClient([]))
        close_attempts: list[str] = []

        async def token_balance_raw(mint: str) -> int:
            return 0

        async def close_token_account(mint: str) -> str:
            close_attempts.append(mint)
            raise LiveExecutionError(
                "live_close_token_program", "mint owner is not a token program"
            )

        executor.token_balance_raw = token_balance_raw  # type: ignore[method-assign]
        executor.close_token_account = close_token_account  # type: ignore[method-assign]
        slept: list[float] = []

        async def fake_sleep(delay: float) -> None:
            slept.append(delay)

        with mock.patch(
            "paper_bot.execution.asyncio.sleep", new=fake_sleep
        ):
            result = await executor.close_account_and_confirm(
                self.MINT, attempts=3, retry_delay_s=0.1
            )
        self.assertEqual(result.state, "failed")
        self.assertEqual(result.reason, "live_close_token_program")
        self.assertIn("token program", result.detail or "")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(close_attempts, [self.MINT])
        self.assertEqual(slept, [])

    async def test_close_account_non_empty_is_terminal_not_empty(self) -> None:
        executor = self.executor(_FakeHttpClient([]))

        async def token_balance_raw(mint: str) -> int:
            return 5

        async def close_token_account(mint: str) -> str:
            raise AssertionError("must not close a non-empty token account")

        executor.token_balance_raw = token_balance_raw  # type: ignore[method-assign]
        executor.close_token_account = close_token_account  # type: ignore[method-assign]
        result = await executor.close_account_and_confirm(
            self.MINT, attempts=3, retry_delay_s=0.0
        )
        self.assertEqual(result.state, "not_empty")
        self.assertEqual(result.reason, "not_empty")
        self.assertIn("5 raw units", result.detail or "")
        self.assertEqual(result.attempts, 1)

    async def test_close_account_unconfirmed_preserves_state_and_detail(
        self,
    ) -> None:
        executor = self.executor(_FakeHttpClient([]))

        async def token_balance_raw(mint: str) -> int:
            return 0

        async def close_token_account(mint: str) -> str:
            return "SIG-PENDING"

        async def signature_status(signature: str) -> dict[str, Any]:
            return {"state": "not_found"}

        executor.token_balance_raw = token_balance_raw  # type: ignore[method-assign]
        executor.close_token_account = close_token_account  # type: ignore[method-assign]
        executor.signature_status = signature_status  # type: ignore[method-assign]
        slept: list[float] = []

        async def fake_sleep(delay: float) -> None:
            slept.append(delay)

        with mock.patch(
            "paper_bot.execution.asyncio.sleep", new=fake_sleep
        ), mock.patch(
            "paper_bot.execution.time.monotonic",
            side_effect=[0.0, 2.0],
        ):
            result = await executor.close_account_and_confirm(
                self.MINT, timeout_s=1.0, attempts=3, retry_delay_s=0.0
            )
        self.assertEqual(result.state, "unconfirmed")
        self.assertEqual(result.signature, "SIG-PENDING")
        self.assertEqual(result.reason, "live_close_unconfirmed")
        self.assertEqual(result.detail, "not_found")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(slept, [])


def _owner_from_key(private_key: str) -> "object":
    from solders.keypair import Keypair

    return Keypair.from_base58_string(private_key).pubkey()


class _FakeExecutor:
    def __init__(self) -> None:
        self.config = LiveExecutionConfig(enabled=True, private_key="x")
        self.orders: list[tuple[dict[str, str], str]] = []
        self.metadata = self

    async def _order(self, params: dict[str, str], *, action: str) -> dict:
        self.orders.append((params, action))
        return {}

    async def decimals(self, mint: str, event_decimals: int | None = None) -> int:
        return 6

    async def buy(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("preflight must not buy")

    async def sell(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("preflight must not sell")


class LiveQuoteProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_preflight_only_builds_an_order(self) -> None:
        executor = _FakeExecutor()
        provider = LiveQuoteProvider(executor)  # type: ignore[arg-type]
        quote = await provider.exit_quote(
            MINT, 1_000.0, 0.01, decimals=6, action="preflight"
        )
        self.assertEqual(quote.source, "live_preflight")
        self.assertEqual(len(executor.orders), 1)
        params, action = executor.orders[0]
        self.assertEqual(action, "preflight")
        self.assertEqual(params["amount"], "1000000000")

    async def test_preflight_metadata_failures_are_live_errors(self) -> None:
        class _BrokenExecutor(_FakeExecutor):
            def __init__(self, exc: Exception) -> None:
                super().__init__()
                self.exc = exc

            async def decimals(
                self, mint: str, event_decimals: int | None = None
            ) -> int:
                raise self.exc

        for error in (
            QuoteError("unknown_decimals", "MINT"),
            RuntimeError("metadata crashed"),
        ):
            with self.subTest(error=type(error).__name__):
                provider = LiveQuoteProvider(
                    _BrokenExecutor(error)  # type: ignore[arg-type]
                )
                with self.assertRaises(LiveExecutionError) as caught:
                    await provider.exit_quote(
                        MINT, 1_000.0, 0.01, decimals=6, action="preflight"
                    )
                self.assertEqual(
                    caught.exception.reason, "live_metadata_failed"
                )

