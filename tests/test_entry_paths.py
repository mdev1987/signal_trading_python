"""Tests for the read-first entry execution path benchmark."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import httpx

from paper_bot import entry_paths
from paper_bot.entry_paths import (
    DEFAULT_JITO_URL,
    DELIVERY_DIRECT_RPC,
    DELIVERY_JITO_BUNDLE,
    DELIVERY_RPCFAST_BEAM,
    ENTRY_TIMESTAMP_FIELDS,
    JUPITER_ORDER_EXECUTE,
    LOCAL_SIGNING_JITO_RPCFAST_BEAM,
    PUMPAPI_LOCAL_TRANSACTION,
    PUMP_FUN_AMM_PROGRAM_ID,
    STAGE_BROADCAST,
    STAGE_QUOTE,
    STAGE_SIGN,
    EntryBenchmarkError,
    EntryExecutionTiming,
    EntryPathBenchmarkConfig,
    WSOL_MINT,
    compare_entry_path_results,
    local_sign_transaction,
    run_entry_path_benchmark,
    transaction_signature,
)


def _base_config(**overrides) -> EntryPathBenchmarkConfig:
    values = dict(
        mint="MINT",
        notional_sol=0.04,
        taker_pubkey="TAKER",
    )
    values.update(overrides)
    return EntryPathBenchmarkConfig(**values)


def _request_json(request: httpx.Request) -> dict:
    return json.loads(request.content.decode("utf-8"))


def _unsigned_transaction_b64(
    mint: str,
    taker: str,
    pool: str | None = None,
    *,
    pool_as_program: bool = False,
    program_id: str | None = None,
    instruction_data: bytes = b"buy",
) -> str:
    """Build a decodable unsigned Solana transaction for PumpAPI mocks."""
    from solders.hash import Hash
    from solders.instruction import AccountMeta, Instruction
    from solders.message import Message
    from solders.pubkey import Pubkey
    from solders.signature import Signature
    from solders.transaction import VersionedTransaction

    payer = Pubkey.from_string(taker)
    metas = [
        AccountMeta(payer, True, True),
        AccountMeta(Pubkey.from_string(mint), False, True),
    ]
    if pool and not pool_as_program:
        metas.append(AccountMeta(Pubkey.from_string(pool), False, False))
    if program_id:
        program = Pubkey.from_string(program_id)
    elif pool_as_program and pool:
        program = Pubkey.from_string(pool)
    else:
        program = Pubkey.new_unique()
    instruction = Instruction(program, instruction_data, metas)
    message = Message.new_with_blockhash(
        [instruction], payer, Hash.default()
    )
    tx = VersionedTransaction.populate(message, [Signature.default()])
    return base64.b64encode(bytes(tx)).decode("ascii")


def _fill_meta(
    mint: str,
    taker: str,
    amount: str = "1000000",
    *,
    block_time: int | None = 1_700_000_000,
    pre_rows: list | None = None,
    omit_pre_rows: bool = False,
) -> dict:
    meta: dict = {
        "err": None,
        "postTokenBalances": [
            {
                "mint": mint,
                "owner": taker,
                "uiTokenAmount": {"amount": amount},
            }
        ],
    }
    if not omit_pre_rows:
        meta["preTokenBalances"] = [] if pre_rows is None else pre_rows
    return {
        "meta": meta,
        "blockTime": block_time,
        "transaction": {"message": {"accountKeys": []}},
    }


class EntryPathBenchmarkTests(unittest.TestCase):
    def test_timing_contract_records_all_ten_timestamps_and_latencies(self) -> None:
        self.assertEqual(
            ENTRY_TIMESTAMP_FIELDS,
            (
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
            ),
        )
        timing = EntryExecutionTiming()
        values = {
            "signal_received_ms": 1000,
            "quote_started_ms": 1005,
            "quote_completed_ms": 1025,
            "transaction_built_ms": 1030,
            "sign_completed_ms": 1032,
            "broadcast_started_ms": 1035,
            "rpc_accepted_ms": 1040,
            "transaction_processed_ms": 1050,
            "transaction_confirmed_ms": 1080,
            "actual_fill_ms": 1085,
        }
        for name in ENTRY_TIMESTAMP_FIELDS:
            self.assertEqual(timing.mark(name, values[name]), values[name])
        self.assertEqual(timing.timestamps(), values)
        latencies = timing.latencies_ms()
        self.assertEqual(latencies["quote_ms"], 20)
        self.assertEqual(latencies["build_ms"], 5)
        self.assertEqual(latencies["sign_ms"], 2)
        self.assertEqual(latencies["broadcast_ms"], 5)
        self.assertEqual(latencies["accepted_to_processed_ms"], 10)
        self.assertEqual(latencies["processed_to_confirmed_ms"], 30)
        self.assertEqual(latencies["confirmed_to_fill_ms"], 5)
        self.assertEqual(latencies["total_ms"], 85)
        self.assertEqual(latencies["signal_to_confirmed_ms"], 80)
        with self.assertRaises(ValueError):
            timing.mark("signal_received_ms", 2000)
        with self.assertRaises(ValueError):
            timing.mark("not_a_stage", 2000)
        timing.note("first")
        timing.note("first")
        self.assertEqual(timing.stage_notes, ["first"])

    def test_local_signing_and_unsigned_signature_guard(self) -> None:
        from solders.hash import Hash
        from solders.keypair import Keypair
        from solders.message import Message
        from solders.signature import Signature
        from solders.system_program import TransferParams, transfer
        from solders.transaction import VersionedTransaction

        payer = Keypair()
        instruction = transfer(
            TransferParams(
                from_pubkey=payer.pubkey(),
                to_pubkey=Keypair().pubkey(),
                lamports=1,
            )
        )
        message = Message.new_with_blockhash(
            [instruction], payer.pubkey(), Hash.default()
        )
        unsigned = VersionedTransaction.populate(
            message, [Signature.default()]
        )
        unsigned_b64 = base64.b64encode(bytes(unsigned)).decode("ascii")
        self.assertIsNone(transaction_signature(unsigned_b64))
        signed_b64 = local_sign_transaction(str(payer), unsigned_b64)
        signature = transaction_signature(signed_b64)
        self.assertIsNotNone(signature)
        self.assertNotEqual(signature, "1" * 64)
        signed = VersionedTransaction.from_bytes(
            base64.b64decode(signed_b64, validate=True)
        )
        self.assertEqual(signature, str(signed.signatures[0]))
        secret_error_key = "THIS_IS_NOT_A_KEY_SECRET"
        with self.assertRaises(EntryBenchmarkError) as raised:
            local_sign_transaction(secret_error_key, unsigned_b64)
        self.assertIn("local_sign_failed", raised.exception.reason)
        self.assertNotIn(secret_error_key, str(raised.exception))
        self.assertIsNone(transaction_signature("not-base64"))

    def test_jupiter_order_quote_sign_and_broadcast_stages(self) -> None:
        calls: list[httpx.Request] = []
        execute_bodies: list[dict] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.method == "GET" and request.url.path.endswith("/order"):
                return httpx.Response(
                    200,
                    json={
                        "transaction": "UNSIGNED_TX",
                        "inAmount": "40000000",
                        "outAmount": "123456789",
                        "requestId": "REQ-1",
                        "router": "jupiterz",
                    },
                )
            if request.method == "POST" and request.url.path.endswith("/execute"):
                execute_bodies.append(_request_json(request))
                return httpx.Response(
                    200,
                    json={
                        "status": "Success",
                        "signature": "EXEC_SIG",
                        "totalInputAmount": "40000000",
                        "totalOutputAmount": "120000000",
                    },
                )
            return httpx.Response(404, json={"error": "unexpected"})

        config = _base_config(
            path=JUPITER_ORDER_EXECUTE,
            jupiter_api_key="JUP_SECRET",
            live_trading_enabled=True,
        )
        async def scenario():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                quote_result = await run_entry_path_benchmark(
                    config, stage=STAGE_QUOTE, client=client
                )
                self.assertEqual(len(calls), 1)
                order_request = calls[0]
                self.assertEqual(order_request.method, "GET")
                self.assertEqual(
                    order_request.url.path, "/swap/v2/order"
                )
                params = order_request.url.params
                self.assertEqual(params["inputMint"], WSOL_MINT)
                self.assertEqual(params["outputMint"], "MINT")
                self.assertEqual(params["amount"], "40000000")
                self.assertEqual(params["slippageBps"], "50")
                self.assertEqual(params["taker"], "TAKER")
                self.assertEqual(params["priorityFeeLamports"], "2000")
                self.assertEqual(params["jitoTipLamports"], "10000")
                self.assertEqual(params["broadcastFeeType"], "exactFee")
                self.assertEqual(
                    params["excludeRouters"], "dflow,okx,jupiterz"
                )
                self.assertEqual(params["excludeDexes"], "Pump.fun")
                self.assertEqual(
                    order_request.headers.get("x-api-key"), "JUP_SECRET"
                )
                self.assertEqual(quote_result["status"], "ok")
                self.assertEqual(quote_result["stage"], STAGE_QUOTE)
                self.assertFalse(quote_result["broadcast_approved"])
                self.assertEqual(quote_result["path"], JUPITER_ORDER_EXECUTE)
                self.assertEqual(
                    quote_result["delivery"], "jupiter_execute"
                )
                self.assertEqual(
                    quote_result["quote"]["source"], "jupiter_order"
                )
                self.assertEqual(quote_result["quote"]["in_amount"], 40_000_000)
                self.assertEqual(
                    quote_result["quote"]["out_amount"], 123_456_789
                )
                self.assertEqual(quote_result["quote"]["request_id"], "REQ-1")
                timestamps = quote_result["timestamps"]
                self.assertEqual(
                    tuple(timestamps.keys()), ENTRY_TIMESTAMP_FIELDS
                )
                self.assertIsNotNone(timestamps["signal_received_ms"])
                self.assertLessEqual(
                    timestamps["signal_received_ms"],
                    timestamps["quote_started_ms"],
                )
                self.assertLessEqual(
                    timestamps["quote_started_ms"],
                    timestamps["quote_completed_ms"],
                )
                self.assertLessEqual(
                    timestamps["quote_completed_ms"],
                    timestamps["transaction_built_ms"],
                )
                for field in (
                    "sign_completed_ms",
                    "broadcast_started_ms",
                    "rpc_accepted_ms",
                    "transaction_processed_ms",
                    "transaction_confirmed_ms",
                    "actual_fill_ms",
                ):
                    self.assertIsNone(timestamps[field])
                self.assertIsNotNone(
                    quote_result["latencies_ms"]["quote_ms"]
                )
                self.assertIsNone(quote_result["latencies_ms"]["total_ms"])
                self.assertIsNone(quote_result["execution"])
                self.assertEqual(quote_result["error"], None)
                self.assertIn(
                    "jupiter_order_returns_quote_and_transaction_together",
                    quote_result["stage_notes"],
                )
                self.assertNotIn(
                    "JUP_SECRET", json.dumps(quote_result, sort_keys=True)
                )

                signer_inputs: list[str] = []

                def signer(value: str) -> str:
                    signer_inputs.append(value)
                    return "SIGNED_TX"

                sign_result = await run_entry_path_benchmark(
                    config,
                    stage=STAGE_SIGN,
                    signer=signer,
                    client=client,
                )
                self.assertEqual(signer_inputs, ["UNSIGNED_TX"])
                self.assertEqual(sign_result["status"], "ok")
                self.assertEqual(len(calls), 2)
                self.assertEqual(len(execute_bodies), 0)
                self.assertIsNotNone(
                    sign_result["timestamps"]["sign_completed_ms"]
                )
                self.assertIsNone(
                    sign_result["timestamps"]["broadcast_started_ms"]
                )
                self.assertIsNone(sign_result["execution"])

                broadcast_result = await run_entry_path_benchmark(
                    config,
                    stage=STAGE_BROADCAST,
                    approve_broadcast=True,
                    signer=signer,
                    client=client,
                )
                self.assertEqual(len(calls), 4)
                self.assertEqual(len(execute_bodies), 1)
                self.assertEqual(
                    execute_bodies[0]["signedTransaction"], "SIGNED_TX"
                )
                self.assertEqual(execute_bodies[0]["requestId"], "REQ-1")
                self.assertEqual(calls[2].method, "GET")
                self.assertEqual(calls[3].method, "POST")
                self.assertEqual(
                    calls[3].headers.get("x-api-key"), "JUP_SECRET"
                )
                self.assertEqual(broadcast_result["status"], "ok")
                self.assertTrue(broadcast_result["broadcast_approved"])
                self.assertEqual(
                    broadcast_result["execution"]["signature"], "EXEC_SIG"
                )
                bts = broadcast_result["timestamps"]
                for field in ENTRY_TIMESTAMP_FIELDS:
                    if field == "actual_fill_ms":
                        # No RPC URL is configured for the Jupiter path in
                        # this test, so on-chain fill verification is
                        # explicitly unavailable rather than conflated with
                        # the confirmation-status timestamp.
                        self.assertIsNone(bts[field], field)
                    else:
                        self.assertIsNotNone(bts[field], field)
                self.assertLessEqual(
                    bts["signal_received_ms"], bts["broadcast_started_ms"]
                )
                self.assertLessEqual(
                    bts["broadcast_started_ms"], bts["rpc_accepted_ms"]
                )
                self.assertLessEqual(
                    bts["rpc_accepted_ms"],
                    bts["transaction_processed_ms"],
                )
                self.assertLessEqual(
                    bts["transaction_processed_ms"],
                    bts["transaction_confirmed_ms"],
                )
                observations = broadcast_result["observations"]
                self.assertEqual(
                    observations["transaction_confirmed_observed_ms"],
                    bts["transaction_confirmed_ms"],
                )
                self.assertIsNotNone(
                    observations["provider_reported_fill_ms"]
                )
                self.assertIsNone(
                    observations["fill_verified_observed_ms"]
                )
                self.assertIsNone(
                    observations["actual_fill_block_time_ms"]
                )
                self.assertEqual(
                    broadcast_result["fill_verification"]["status"],
                    "unavailable_missing_rpc_url",
                )
                self.assertIsNone(
                    broadcast_result["latencies_ms"]["total_ms"]
                )
                self.assertNotIn(
                    "JUP_SECRET",
                    json.dumps(broadcast_result, sort_keys=True),
                )

        asyncio.run(scenario())
        with self.assertRaises(EntryBenchmarkError) as raised:
            asyncio.run(
                run_entry_path_benchmark(
                    config,
                    stage=STAGE_BROADCAST,
                    approve_broadcast=False,
                    signer=lambda value: value,
                )
            )
        self.assertEqual(raised.exception.reason, "broadcast_not_approved")
        with self.assertRaises(EntryBenchmarkError) as raised:
            asyncio.run(
                run_entry_path_benchmark(config, stage=STAGE_SIGN)
            )
        self.assertEqual(raised.exception.reason, "signer_required")
        with self.assertRaises(ValueError):
            asyncio.run(
                run_entry_path_benchmark(
                    config, stage="not_a_stage", client=httpx.AsyncClient()
                )
            )

    def test_failures_and_http_errors_are_sanitized(self) -> None:
        def run_with(handler):
            async def scenario():
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(handler)
                ) as client:
                    return await run_entry_path_benchmark(
                        _base_config(
                            jupiter_api_key="JUP_SECRET",
                            rpc_url="https://rpc.example/?api_key=RPC_SECRET",
                        ),
                        client=client,
                    )

            return asyncio.run(scenario())

        async def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout(
                "timeout with SECRET https://api.example/?api_key=JUP_SECRET",
                request=request,
            )

        timed_out = run_with(timeout_handler)
        self.assertEqual(timed_out["status"], "error")
        self.assertEqual(timed_out["error"], "jupiter_order_timeout")
        self.assertNotIn(
            "SECRET", json.dumps(timed_out, sort_keys=True)
        )

        async def network_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                "boom SECRET_URL", request=request
            )

        network = run_with(network_handler)
        self.assertEqual(network["error"], "jupiter_order_network:ConnectError")
        self.assertNotIn("SECRET", json.dumps(network, sort_keys=True))

        async def http_error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500, text="server error SECRET_BODY"
            )

        http_error = run_with(http_error_handler)
        self.assertEqual(http_error["error"], "jupiter_order_http_500")
        self.assertNotIn("SECRET", json.dumps(http_error, sort_keys=True))

        async def missing_tx_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"inAmount": "1", "outAmount": "2"})

        missing_tx = run_with(missing_tx_handler)
        self.assertEqual(missing_tx["error"], "jupiter_order_no_transaction")

        async def missing_amounts_handler(
            request: httpx.Request,
        ) -> httpx.Response:
            return httpx.Response(200, json={"transaction": "TX"})

        missing_amounts = run_with(missing_amounts_handler)
        self.assertEqual(
            missing_amounts["error"], "jupiter_order_missing_amounts"
        )

        async def pump_timeout_handler(
            request: httpx.Request,
        ) -> httpx.Response:
            raise httpx.ReadTimeout(
                "pump timeout SECRET", request=request
            )

        async def scenario():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(pump_timeout_handler)
            ) as client:
                return await run_entry_path_benchmark(
                    _base_config(
                        path=PUMPAPI_LOCAL_TRANSACTION,
                        pumpapi_url="https://pump.example/?key=SECRET",
                    ),
                    client=client,
                )

        pump_timeout = asyncio.run(scenario())
        self.assertEqual(pump_timeout["error"], "pumpapi_local_timeout")
        self.assertNotIn("SECRET", json.dumps(pump_timeout, sort_keys=True))

    def test_pumpapi_local_transaction_quote_sign_and_direct_rpc_broadcast(
        self,
    ) -> None:
        from solders.keypair import Keypair

        mint_key = str(Keypair().pubkey())
        taker_key = str(Keypair().pubkey())
        pool_key = str(Keypair().pubkey())
        expected_b64 = _unsigned_transaction_b64(
            mint_key, taker_key, pool_key
        )
        raw_wire = base64.b64decode(expected_b64)
        pump_bodies: list[dict] = []
        rpc_calls: list[tuple[str, list]] = []
        status_calls = 0

        async def pump_handler(request: httpx.Request) -> httpx.Response:
            pump_bodies.append(_request_json(request))
            return httpx.Response(200, content=raw_wire)

        signer_inputs: list[str] = []

        def signer(value: str) -> str:
            signer_inputs.append(value)
            return "SIGNED_TX"

        config = _base_config(
            mint=mint_key,
            taker_pubkey=taker_key,
            expected_pool=pool_key,
            path=PUMPAPI_LOCAL_TRANSACTION,
            pumpapi_url="https://pump.example/api",
            rpc_url="https://rpc.example/?api_key=RPC_SECRET",
            priority_fee_lamports=2000,
            jito_tip_lamports=10000,
            poll_interval_s=0.0,
            live_trading_enabled=True,
        )

        async def scenario():
            nonlocal status_calls
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(pump_handler)
            ) as client:
                quote_result = await run_entry_path_benchmark(
                    config, stage=STAGE_QUOTE, client=client
                )
                self.assertEqual(quote_result["status"], "ok")
                self.assertEqual(
                    quote_result["quote"]["source"], "pumpapi_local"
                )
                self.assertIsNone(quote_result["quote"]["out_amount"])
                inspection = quote_result["quote"]["inspection"]
                self.assertTrue(inspection["transaction_inspected"])
                self.assertTrue(inspection["requested_mint_present"])
                self.assertTrue(inspection["expected_pool_present"])
                self.assertEqual(
                    inspection["expected_pool"], pool_key
                )
                self.assertEqual(len(pump_bodies), 1)
                body = pump_bodies[0]
                self.assertNotIn("privateKey", body)
                self.assertNotIn("apiKey", body)
                self.assertEqual(body["publicKey"], taker_key)
                self.assertEqual(body["action"], "buy")
                self.assertEqual(body["mint"], mint_key)
                self.assertEqual(body["amount"], 0.04)
                self.assertTrue(body["denominatedInQuote"])
                self.assertEqual(body["slippage"], 0.5)
                self.assertAlmostEqual(body["priorityFee"], 0.000002)
                self.assertNotIn("jitoTip", body)
                self.assertIsNone(quote_result["timestamps"]["sign_completed_ms"])
                self.assertNotIn(
                    "RPC_SECRET", json.dumps(quote_result, sort_keys=True)
                )

                sign_result = await run_entry_path_benchmark(
                    config,
                    stage=STAGE_SIGN,
                    signer=signer,
                    client=client,
                )
                self.assertEqual(sign_result["status"], "ok")
                self.assertEqual(signer_inputs, [expected_b64])
                self.assertEqual(len(pump_bodies), 2)
                self.assertIsNotNone(
                    sign_result["timestamps"]["sign_completed_ms"]
                )
                self.assertIsNone(
                    sign_result["timestamps"]["broadcast_started_ms"]
                )

            async def handler(request: httpx.Request) -> httpx.Response:
                nonlocal status_calls
                if request.url.host == "pump.example":
                    return httpx.Response(
                        200,
                        json={
                            "transaction": expected_b64,
                            "requestId": "REQ-P",
                            "inAmount": "40000000",
                            "outAmount": "120000000",
                            "pool": pool_key,
                            "mint": mint_key,
                        },
                    )
                self.assertEqual(request.url.host, "rpc.example")
                payload = _request_json(request)
                rpc_calls.append((payload["method"], payload["params"]))
                if payload["method"] == "sendTransaction":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": "RPC_SIG",
                        },
                    )
                if payload["method"] == "getSignatureStatuses":
                    status_calls += 1
                    confirmation = (
                        "processed" if status_calls == 1 else "confirmed"
                    )
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": {
                                "value": [
                                    {"confirmationStatus": confirmation}
                                ]
                            },
                        },
                    )
                if payload["method"] == "getTransaction":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": _fill_meta(mint_key, taker_key),
                        },
                    )
                raise AssertionError(f"unexpected method {payload['method']}")

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                broadcast_result = await run_entry_path_benchmark(
                    config,
                    stage=STAGE_BROADCAST,
                    approve_broadcast=True,
                    signer=signer,
                    client=client,
                )
            self.assertEqual(broadcast_result["status"], "ok")
            self.assertEqual(
                broadcast_result["execution"]["signature"], "RPC_SIG"
            )
            self.assertEqual(
                [method for method, _ in rpc_calls],
                [
                    "sendTransaction",
                    "getSignatureStatuses",
                    "getSignatureStatuses",
                    "getTransaction",
                ],
            )
            self.assertEqual(rpc_calls[0][1][0], "SIGNED_TX")
            self.assertEqual(
                rpc_calls[0][1][1],
                {
                    "encoding": "base64",
                    "skipPreflight": False,
                    "preflightCommitment": "confirmed",
                },
            )
            self.assertEqual(
                rpc_calls[1][1],
                [["RPC_SIG"], {"searchTransactionHistory": True}],
            )
            self.assertEqual(rpc_calls[3][1][0], "RPC_SIG")
            self.assertEqual(
                broadcast_result["fill_verification"]["status"], "verified"
            )
            self.assertTrue(
                broadcast_result["fill_verification"]["verified"]
            )
            self.assertEqual(
                broadcast_result["fill_verification"]["pre_balance_basis"],
                "zero_no_matching_row_in_present_list",
            )
            bts = broadcast_result["timestamps"]
            for field in ENTRY_TIMESTAMP_FIELDS:
                self.assertIsNotNone(bts[field], field)
            observations = broadcast_result["observations"]
            self.assertEqual(
                observations["transaction_confirmed_observed_ms"],
                bts["transaction_confirmed_ms"],
            )
            self.assertIsNotNone(
                observations["fill_verified_observed_ms"]
            )
            self.assertGreaterEqual(
                observations["fill_verified_observed_ms"],
                bts["transaction_confirmed_ms"],
            )
            self.assertEqual(
                observations["actual_fill_block_time_ms"],
                1_700_000_000_000,
            )
            self.assertEqual(
                bts["actual_fill_ms"], 1_700_000_000_000
            )
            self.assertEqual(
                broadcast_result["fill_verification"][
                    "actual_fill_block_time_ms"
                ],
                1_700_000_000_000,
            )
            self.assertEqual(
                broadcast_result["fill_verification"]["verified_at_ms"],
                observations["fill_verified_observed_ms"],
            )
            self.assertLessEqual(
                bts["signal_received_ms"], bts["quote_started_ms"]
            )
            self.assertLessEqual(
                bts["quote_started_ms"], bts["quote_completed_ms"]
            )
            self.assertLessEqual(
                bts["quote_completed_ms"], bts["transaction_built_ms"]
            )
            self.assertLessEqual(
                bts["transaction_built_ms"], bts["sign_completed_ms"]
            )
            self.assertLessEqual(
                bts["sign_completed_ms"], bts["broadcast_started_ms"]
            )
            self.assertLessEqual(
                bts["broadcast_started_ms"], bts["rpc_accepted_ms"]
            )
            self.assertLessEqual(
                bts["rpc_accepted_ms"], bts["transaction_processed_ms"]
            )
            self.assertLessEqual(
                bts["transaction_processed_ms"],
                bts["transaction_confirmed_ms"],
            )
            self.assertIsNotNone(broadcast_result["latencies_ms"]["total_ms"])
            self.assertNotIn(
                "RPC_SECRET",
                json.dumps(broadcast_result, sort_keys=True),
            )

        asyncio.run(scenario())

    def test_jito_and_beam_delivery_paths_and_beam_tip_guard(self) -> None:
        from solders.keypair import Keypair

        mint_key = str(Keypair().pubkey())
        taker_key = str(Keypair().pubkey())
        unsigned_b64 = _unsigned_transaction_b64(mint_key, taker_key)
        jito_requests: list[tuple[httpx.Request, dict]] = []
        beam_requests: list[tuple[httpx.Request, dict]] = []
        rpc_status_methods: list[str] = []

        async def test_handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "pump.example":
                return httpx.Response(
                    200, json={"transaction": unsigned_b64}
                )
            if request.url.host == "jito.example":
                body = _request_json(request)
                jito_requests.append((request, body))
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": "BUNDLE_ID",
                    },
                )
            if request.url.host == "beam.example":
                body = _request_json(request)
                beam_requests.append((request, body))
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": "BEAM_SIG",
                    },
                )
            if request.url.host == "rpc.example":
                payload = _request_json(request)
                rpc_status_methods.append(payload["method"])
                if payload["method"] == "getSignatureStatuses":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": {
                                "value": [
                                    {"confirmationStatus": "confirmed"}
                                ]
                            },
                        },
                    )
                if payload["method"] == "getTransaction":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": _fill_meta(mint_key, taker_key),
                        },
                    )
                raise AssertionError(
                    f"unexpected method {payload['method']}"
                )
            raise AssertionError(f"unexpected host {request.url.host}")

        async def scenario():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(test_handler)
            ) as client:
                jito_config = _base_config(
                    mint=mint_key,
                    taker_pubkey=taker_key,
                    path=LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                    delivery=DELIVERY_JITO_BUNDLE,
                    pumpapi_url="https://pump.example/api",
                    rpc_url="https://rpc.example/?api_key=RPC_SECRET",
                    jito_url="https://jito.example/api/v1/bundles",
                    jito_uuid="JITO_UUID_SECRET",
                    poll_interval_s=0.0,
                    live_trading_enabled=True,
                )
                with mock.patch(
                    "paper_bot.entry_paths.transaction_signature",
                    return_value="SIGNED_SIG",
                ):
                    jito_result = await run_entry_path_benchmark(
                        jito_config,
                        stage=STAGE_BROADCAST,
                        approve_broadcast=True,
                        signer=lambda value: "SIGNED_TX",
                        client=client,
                    )
                self.assertEqual(jito_result["status"], "ok")
                self.assertEqual(
                    jito_result["execution"]["signature"], "SIGNED_SIG"
                )
                self.assertEqual(
                    jito_result["execution"]["bundle_id"], "BUNDLE_ID"
                )
                self.assertEqual(len(jito_requests), 1)
                jito_request, jito_body = jito_requests[0]
                self.assertEqual(
                    jito_request.url.params["uuid"], "JITO_UUID_SECRET"
                )
                self.assertEqual(jito_body["method"], "sendBundle")
                self.assertEqual(
                    jito_body["params"], [["SIGNED_TX"], {"encoding": "base64"}]
                )
                for field in ENTRY_TIMESTAMP_FIELDS:
                    self.assertIsNotNone(
                        jito_result["timestamps"][field], field
                    )
                self.assertNotIn(
                    "JITO_UUID_SECRET",
                    json.dumps(jito_result, sort_keys=True),
                )

                beam_config = _base_config(
                    mint=mint_key,
                    taker_pubkey=taker_key,
                    path=LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                    delivery=DELIVERY_RPCFAST_BEAM,
                    pumpapi_url="https://pump.example/api",
                    rpc_url="https://rpc.example/?api_key=RPC_SECRET",
                    beam_url="https://beam.example/?api_key=BEAM_URL_SECRET",
                    beam_api_key="BEAM_SECRET",
                    beam_provider="astralane",
                    beam_mode="fastest",
                    beam_provider_tip_verified=True,
                    poll_interval_s=0.0,
                    live_trading_enabled=True,
                )
                with mock.patch(
                    "paper_bot.entry_paths.transaction_signature",
                    return_value="SIGNED_SIG",
                ):
                    beam_result = await run_entry_path_benchmark(
                        beam_config,
                        stage=STAGE_BROADCAST,
                        approve_broadcast=True,
                        signer=lambda value: "SIGNED_TX",
                        client=client,
                    )
                self.assertEqual(beam_result["status"], "ok")
                self.assertEqual(
                    beam_result["execution"]["signature"], "BEAM_SIG"
                )
                self.assertEqual(len(beam_requests), 1)
                beam_request, beam_body = beam_requests[0]
                self.assertEqual(
                    beam_request.headers.get("X-Token"), "BEAM_SECRET"
                )
                self.assertEqual(
                    beam_request.url.params["mode"], "fastest"
                )
                self.assertEqual(
                    beam_request.url.params["provider"], "astralane"
                )
                self.assertEqual(beam_body["method"], "sendTransaction")
                self.assertEqual(
                    beam_body["params"],
                    ["SIGNED_TX", {"encoding": "base64"}],
                )
                self.assertEqual(
                    rpc_status_methods,
                    [
                        "getSignatureStatuses",
                        "getTransaction",
                        "getSignatureStatuses",
                        "getTransaction",
                    ],
                )
                for field in ENTRY_TIMESTAMP_FIELDS:
                    self.assertIsNotNone(
                        beam_result["timestamps"][field], field
                    )
                rendered = json.dumps(beam_result, sort_keys=True)
                self.assertNotIn("BEAM_SECRET", rendered)
                self.assertNotIn("BEAM_URL_SECRET", rendered)
                self.assertNotIn("RPC_SECRET", rendered)

                unverified = _base_config(
                    mint=mint_key,
                    taker_pubkey=taker_key,
                    path=LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                    delivery=DELIVERY_RPCFAST_BEAM,
                    pumpapi_url="https://pump.example/api",
                    rpc_url="https://rpc.example/?api_key=RPC_SECRET",
                    beam_url="https://beam.example/?api_key=BEAM_URL_SECRET",
                    beam_provider_tip_verified=False,
                    live_trading_enabled=True,
                )
                quote_only = await run_entry_path_benchmark(
                    unverified,
                    stage=STAGE_QUOTE,
                    client=client,
                )
                self.assertEqual(quote_only["status"], "ok")
                self.assertIsNone(quote_only["timestamps"]["sign_completed_ms"])
                with self.assertRaises(EntryBenchmarkError) as raised:
                    await run_entry_path_benchmark(
                        unverified,
                        stage=STAGE_BROADCAST,
                        approve_broadcast=True,
                        signer=lambda value: "SIGNED",
                        client=client,
                    )
                self.assertEqual(
                    raised.exception.reason, "beam_provider_tip_not_verified"
                )

        asyncio.run(scenario())

    def test_config_validation_and_broadcast_rpc_requirement(self) -> None:
        with self.assertRaises(ValueError):
            _base_config(path="unknown_path")
        with self.assertRaises(ValueError):
            _base_config(delivery="unknown_delivery")
        with self.assertRaises(ValueError):
            _base_config(delivery=DELIVERY_JITO_BUNDLE)
        with self.assertRaises(ValueError):
            _base_config(mint=" ")
        with self.assertRaises(ValueError):
            _base_config(taker_pubkey="")
        with self.assertRaises(ValueError):
            _base_config(notional_sol=0)
        with self.assertRaises(ValueError):
            _base_config(notional_sol=float("nan"))
        with self.assertRaises(ValueError):
            _base_config(slippage_bps=-1)
        with self.assertRaises(ValueError):
            _base_config(slippage_bps=100, max_slippage_bps=50)
        with self.assertRaises(ValueError):
            _base_config(priority_fee_lamports=-1)
        with self.assertRaises(ValueError):
            _base_config(timeout_s=0)
        with self.assertRaises(ValueError):
            _base_config(poll_timeout_s=0)
        with self.assertRaises(ValueError):
            _base_config(poll_interval_s=-0.1)
        with self.assertRaises(ValueError):
            _base_config(max_notional_sol=0)
        with self.assertRaises(ValueError):
            _base_config(max_notional_sol=float("inf"))
        with self.assertRaises(ValueError):
            _base_config(
                path=PUMPAPI_LOCAL_TRANSACTION, pumpapi_url=" "
            )
        with self.assertRaises(ValueError):
            _base_config(
                path=LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                pumpapi_url="https://pump.example",
                delivery=DELIVERY_JITO_BUNDLE,
                jito_url=" ",
            )
        with self.assertRaises(ValueError):
            _base_config(
                path=LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                pumpapi_url="https://pump.example",
                delivery=DELIVERY_RPCFAST_BEAM,
                beam_url="",
            )
        self.assertEqual(_base_config().delivery, DELIVERY_DIRECT_RPC)
        self.assertEqual(_base_config().jito_url, DEFAULT_JITO_URL)
        self.assertEqual(
            DEFAULT_JITO_URL,
            "https://frankfurt.mainnet.block-engine.jito.wtf/api/v1/bundles",
        )
        local_direct = _base_config(
            path=PUMPAPI_LOCAL_TRANSACTION,
            pumpapi_url="https://pump.example",
            live_trading_enabled=True,
        )
        with self.assertRaises(EntryBenchmarkError) as raised:
            asyncio.run(
                run_entry_path_benchmark(
                    local_direct,
                    stage=STAGE_BROADCAST,
                    approve_broadcast=True,
                    signer=lambda value: "SIGNED",
                )
            )
        self.assertEqual(raised.exception.reason, "broadcast_requires_rpc_url")

    def test_function_level_broadcast_gate_notional_cap_and_signal_time(
        self,
    ) -> None:
        base = _base_config()
        with self.assertRaises(EntryBenchmarkError) as raised:
            asyncio.run(
                run_entry_path_benchmark(
                    base,
                    stage=STAGE_BROADCAST,
                    approve_broadcast=True,
                    signer=lambda value: value,
                )
            )
        self.assertEqual(
            raised.exception.reason, "live_trading_not_enabled"
        )
        over_cap = _base_config(notional_sol=0.05)
        with self.assertRaises(EntryBenchmarkError) as raised:
            asyncio.run(run_entry_path_benchmark(over_cap))
        self.assertEqual(
            raised.exception.reason, "notional_exceeds_hard_cap"
        )
        tight_cap = _base_config(notional_sol=0.04, max_notional_sol=0.03)
        with self.assertRaises(EntryBenchmarkError) as raised:
            asyncio.run(run_entry_path_benchmark(tight_cap))
        self.assertEqual(
            raised.exception.reason, "notional_exceeds_hard_cap"
        )
        with self.assertRaises(ValueError):
            asyncio.run(
                run_entry_path_benchmark(
                    _base_config(), signal_received_ms=0
                )
            )

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "transaction": "UNSIGNED_TX",
                    "inAmount": "40000000",
                    "outAmount": "120000000",
                },
            )

        async def scenario():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                result = await run_entry_path_benchmark(
                    _base_config(),
                    stage=STAGE_QUOTE,
                    client=client,
                    signal_received_ms=1_700_000_000_123,
                )
            return result

        result = asyncio.run(scenario())
        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            result["timestamps"]["signal_received_ms"],
            1_700_000_000_123,
        )
        self.assertEqual(
            result["signal_received_source"],
            "caller_supplied_signal_event",
        )
        self.assertIn(
            "signal_received_ms_supplied_by_caller",
            result["stage_notes"],
        )

    def test_pumpapi_transaction_inspection_rejects_mismatches(self) -> None:
        from solders.keypair import Keypair

        mint_key = str(Keypair().pubkey())
        taker_key = str(Keypair().pubkey())
        other_key = str(Keypair().pubkey())
        pool_key = str(Keypair().pubkey())
        valid_b64 = _unsigned_transaction_b64(
            mint_key, taker_key, pool_key
        )
        wrong_mint_b64 = _unsigned_transaction_b64(
            other_key, taker_key, pool_key
        )
        wrong_taker_b64 = _unsigned_transaction_b64(
            mint_key, other_key, pool_key
        )

        async def run_quote(
            transaction_b64: str,
            *,
            expected_pool: str = "",
            response_extra: dict | None = None,
        ) -> dict:
            payload = {"transaction": transaction_b64}
            if response_extra:
                payload.update(response_extra)

            async def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json=payload)

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                return await run_entry_path_benchmark(
                    _base_config(
                        mint=mint_key,
                        taker_pubkey=taker_key,
                        expected_pool=expected_pool,
                        path=PUMPAPI_LOCAL_TRANSACTION,
                        pumpapi_url="https://pump.example/api",
                    ),
                    stage=STAGE_QUOTE,
                    client=client,
                )

        wrong_mint = asyncio.run(run_quote(wrong_mint_b64))
        self.assertEqual(wrong_mint["status"], "error")
        self.assertEqual(
            wrong_mint["error"], "pumpapi_local_mint_mismatch"
        )
        wrong_taker = asyncio.run(run_quote(wrong_taker_b64))
        self.assertEqual(
            wrong_taker["error"], "pumpapi_local_taker_mismatch"
        )
        wrong_pool = asyncio.run(
            run_quote(valid_b64, expected_pool=other_key)
        )
        self.assertEqual(
            wrong_pool["error"], "pumpapi_local_pool_mismatch"
        )
        pool_only_in_keys_b64 = _unsigned_transaction_b64(
            mint_key,
            taker_key,
            pool_key,
            pool_as_program=True,
        )
        pool_not_in_instruction = asyncio.run(
            run_quote(pool_only_in_keys_b64, expected_pool=pool_key)
        )
        self.assertEqual(
            pool_not_in_instruction["error"],
            "pumpapi_local_pool_not_in_instruction_accounts",
        )
        wrong_input = asyncio.run(
            run_quote(
                valid_b64,
                expected_pool=pool_key,
                response_extra={"inAmount": "41000000"},
            )
        )
        self.assertEqual(
            wrong_input["error"], "pumpapi_local_input_amount_mismatch"
        )
        wrong_response_mint = asyncio.run(
            run_quote(
                valid_b64,
                response_extra={"mint": other_key},
            )
        )
        self.assertEqual(
            wrong_response_mint["error"],
            "pumpapi_local_response_mint_mismatch",
        )
        valid = asyncio.run(
            run_quote(
                valid_b64,
                expected_pool=pool_key,
                response_extra={
                    "inAmount": "40000000",
                    "outAmount": "120000000",
                    "pool": pool_key,
                    "requestId": "REQ-1",
                },
            )
        )
        self.assertEqual(valid["status"], "ok")
        inspection = valid["quote"]["inspection"]
        self.assertTrue(inspection["transaction_inspected"])
        self.assertEqual(inspection["requested_in_amount"], 40_000_000)
        self.assertTrue(inspection["input_amount_verified"])
        self.assertEqual(
            inspection["input_amount_verification_status"],
            "provider_metadata_verified",
        )
        self.assertEqual(inspection["provider_metadata_status"], "verified")
        self.assertTrue(inspection["expected_pool_in_instruction_accounts"])
        self.assertTrue(inspection["expected_pool_co_occurs_with_mint"])
        self.assertEqual(inspection["reported_out_amount"], 120_000_000)
        self.assertEqual(valid["quote"]["request_pool"], pool_key)
        self.assertEqual(valid["quote"]["request_id"], "REQ-1")

        metadata_missing = asyncio.run(
            run_quote(valid_b64, expected_pool=pool_key)
        )
        self.assertEqual(metadata_missing["status"], "ok")
        missing_inspection = metadata_missing["quote"]["inspection"]
        self.assertEqual(
            missing_inspection["provider_metadata_status"], "missing"
        )
        self.assertFalse(missing_inspection["input_amount_verified"])
        self.assertEqual(
            missing_inspection["input_amount_verification_status"],
            "unverified_metadata_and_instruction_data_unavailable",
        )
        instruction_data = (
            bytes(range(8))
            + (40_000_000).to_bytes(8, "little")
            + (123).to_bytes(8, "little")
        )
        instruction_verified_b64 = _unsigned_transaction_b64(
            mint_key,
            taker_key,
            pool_key,
            program_id=PUMP_FUN_AMM_PROGRAM_ID,
            instruction_data=instruction_data,
        )
        instruction_verified = asyncio.run(
            run_quote(
                instruction_verified_b64,
                expected_pool=pool_key,
            )
        )
        self.assertEqual(instruction_verified["status"], "ok")
        instr_inspection = instruction_verified["quote"]["inspection"]
        self.assertEqual(
            instr_inspection["provider_metadata_status"], "missing"
        )
        self.assertTrue(instr_inspection["input_amount_verified"])
        self.assertEqual(
            instr_inspection["input_amount_verification_status"],
            "instruction_data_verified",
        )
        self.assertTrue(
            instr_inspection["instruction_data_matches_requested"]
        )

    def test_missing_onchain_token_delta_does_not_set_actual_fill(
        self,
    ) -> None:
        from solders.keypair import Keypair

        mint_key = str(Keypair().pubkey())
        taker_key = str(Keypair().pubkey())
        unsigned_b64 = _unsigned_transaction_b64(mint_key, taker_key)

        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "pump.example":
                return httpx.Response(
                    200, json={"transaction": unsigned_b64}
                )
            payload = _request_json(request)
            if payload["method"] == "sendTransaction":
                return httpx.Response(
                    200,
                    json={"jsonrpc": "2.0", "id": 1, "result": "RPC_SIG"},
                )
            if payload["method"] == "getSignatureStatuses":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "value": [
                                {"confirmationStatus": "confirmed"}
                            ]
                        },
                    },
                )
            if payload["method"] == "getTransaction":
                # Confirmed transaction with no delta for the requested mint.
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "meta": {
                                "err": None,
                                "preTokenBalances": [],
                                "postTokenBalances": [],
                            }
                        },
                    },
                )
            raise AssertionError(f"unexpected method {payload['method']}")

        async def scenario():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                return await run_entry_path_benchmark(
                    _base_config(
                        mint=mint_key,
                        taker_pubkey=taker_key,
                        path=PUMPAPI_LOCAL_TRANSACTION,
                        pumpapi_url="https://pump.example/api",
                        rpc_url="https://rpc.example",
                        poll_interval_s=0.0,
                        live_trading_enabled=True,
                    ),
                    stage=STAGE_BROADCAST,
                    approve_broadcast=True,
                    signer=lambda value: "SIGNED_TX",
                    client=client,
                )

        result = asyncio.run(scenario())
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["timestamps"]["actual_fill_ms"])
        self.assertIsNotNone(
            result["timestamps"]["transaction_confirmed_ms"]
        )
        self.assertEqual(
            result["fill_verification"]["status"], "not_verified"
        )
        self.assertFalse(result["fill_verification"]["verified"])
        self.assertIsNone(result["observations"]["fill_verified_observed_ms"])
        self.assertIsNone(
            result["observations"]["actual_fill_block_time_ms"]
        )
        self.assertIsNone(result["latencies_ms"]["total_ms"])

    def test_fill_block_time_and_token_balance_edge_cases(self) -> None:
        from solders.keypair import Keypair

        mint_key = str(Keypair().pubkey())
        taker_key = str(Keypair().pubkey())
        unsigned_b64 = _unsigned_transaction_b64(mint_key, taker_key)

        async def run_with_fill(
            fill: dict,
        ) -> dict:
            async def handler(request: httpx.Request) -> httpx.Response:
                if request.url.host == "pump.example":
                    return httpx.Response(
                        200, json={"transaction": unsigned_b64}
                    )
                payload = _request_json(request)
                if payload["method"] == "sendTransaction":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": "RPC_SIG",
                        },
                    )
                if payload["method"] == "getSignatureStatuses":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": {
                                "value": [
                                    {"confirmationStatus": "confirmed"}
                                ]
                            },
                        },
                    )
                if payload["method"] == "getTransaction":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": fill,
                        },
                    )
                raise AssertionError(
                    f"unexpected method {payload['method']}"
                )

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                return await run_entry_path_benchmark(
                    _base_config(
                        mint=mint_key,
                        taker_pubkey=taker_key,
                        path=PUMPAPI_LOCAL_TRANSACTION,
                        pumpapi_url="https://pump.example/api",
                        rpc_url="https://rpc.example",
                        poll_interval_s=0.0,
                        live_trading_enabled=True,
                    ),
                    stage=STAGE_BROADCAST,
                    approve_broadcast=True,
                    signer=lambda value: "SIGNED_TX",
                    client=client,
                )

        without_block_time = asyncio.run(
            run_with_fill(
                _fill_meta(
                    mint_key,
                    taker_key,
                    block_time=None,
                )
            )
        )
        self.assertEqual(without_block_time["status"], "ok")
        self.assertEqual(
            without_block_time["fill_verification"]["status"],
            "verified_without_block_time",
        )
        self.assertTrue(
            without_block_time["fill_verification"]["verified"]
        )
        self.assertIsNone(
            without_block_time["timestamps"]["actual_fill_ms"]
        )
        self.assertIsNone(
            without_block_time["observations"][
                "actual_fill_block_time_ms"
            ]
        )
        self.assertIsNotNone(
            without_block_time["observations"][
                "fill_verified_observed_ms"
            ]
        )

        missing_pre_rows = asyncio.run(
            run_with_fill(
                _fill_meta(
                    mint_key,
                    taker_key,
                    omit_pre_rows=True,
                )
            )
        )
        self.assertEqual(missing_pre_rows["status"], "ok")
        self.assertFalse(missing_pre_rows["fill_verification"]["verified"])
        self.assertEqual(
            missing_pre_rows["fill_verification"]["status"],
            "ambiguous_token_balances",
        )
        self.assertEqual(
            missing_pre_rows["fill_verification"]["pre_balance_basis"],
            "missing_rows",
        )
        self.assertIsNone(
            missing_pre_rows["timestamps"]["actual_fill_ms"]
        )

    def test_compare_results_and_config_repr_redaction(self) -> None:
        secret_config = _base_config(
            path=LOCAL_SIGNING_JITO_RPCFAST_BEAM,
            delivery=DELIVERY_RPCFAST_BEAM,
            pumpapi_url="https://pump.example",
            jupiter_api_key="JUP_REPR_SECRET",
            rpc_url="https://rpc.example/?api_key=RPC_REPR_SECRET",
            jito_uuid="JITO_REPR_SECRET",
            beam_url="https://beam.example/?api_key=BEAM_URL_REPR_SECRET",
            beam_api_key="BEAM_REPR_SECRET",
        )
        rendered_repr = repr(secret_config)
        for secret in (
            "JUP_REPR_SECRET",
            "RPC_REPR_SECRET",
            "JITO_REPR_SECRET",
            "BEAM_URL_REPR_SECRET",
            "BEAM_REPR_SECRET",
        ):
            self.assertNotIn(secret, rendered_repr)
        comparison = compare_entry_path_results(
            [
                {
                    "path": JUPITER_ORDER_EXECUTE,
                    "delivery": "jupiter_execute",
                    "stage": STAGE_QUOTE,
                    "status": "ok",
                    "timestamps": {"signal_received_ms": 1},
                    "latencies_ms": {"total_ms": None},
                },
                {
                    "path": LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                    "delivery": DELIVERY_JITO_BUNDLE,
                    "stage": STAGE_SIGN,
                    "status": "ok",
                    "timestamps": {"signal_received_ms": 2},
                    "latencies_ms": {"total_ms": None},
                },
                {
                    "path": LOCAL_SIGNING_JITO_RPCFAST_BEAM,
                    "delivery": DELIVERY_RPCFAST_BEAM,
                    "stage": STAGE_QUOTE,
                    "status": "error",
                    "error": "rpcfast_beam_send_error",
                },
            ]
        )
        self.assertEqual(comparison["row_count"], 3)
        self.assertEqual(
            set(comparison["paths"]),
            {
                JUPITER_ORDER_EXECUTE,
                f"{LOCAL_SIGNING_JITO_RPCFAST_BEAM}:{DELIVERY_JITO_BUNDLE}",
                f"{LOCAL_SIGNING_JITO_RPCFAST_BEAM}:{DELIVERY_RPCFAST_BEAM}",
            },
        )
        self.assertEqual(
            comparison["paths"][JUPITER_ORDER_EXECUTE]["stage"], STAGE_QUOTE
        )
        self.assertEqual(
            comparison["paths"][
                f"{LOCAL_SIGNING_JITO_RPCFAST_BEAM}:{DELIVERY_RPCFAST_BEAM}"
            ]["error"],
            "rpcfast_beam_send_error",
        )

    def test_cli_broadcast_guards_env_config_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_file = tmp_path / ".env"
            env_file.write_text(
                "LIVE_TRADING_ENABLED=0\nSOLANA_PRIVATE_KEY=CLI_SECRET_KEY\nJUPITER_API_KEY=JUP_CLI_SECRET\n",
                encoding="utf-8",
            )
            stderr_buffer = io.StringIO()
            stdout_buffer = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(
                stdout_buffer
            ), redirect_stderr(stderr_buffer):
                with self.assertRaises(SystemExit) as raised:
                    entry_paths.main(
                        [
                            "--env-file",
                            str(env_file),
                            "--mint",
                            "MINT",
                            "--taker-public-key",
                            "TAKER",
                            "--path",
                            PUMPAPI_LOCAL_TRANSACTION,
                            "--stage",
                            "broadcast",
                        ]
                    )
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(
                "--approve-live-broadcast", stderr_buffer.getvalue()
            )
            self.assertNotIn(
                "CLI_SECRET_KEY", stderr_buffer.getvalue()
            )

            stderr_buffer = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), redirect_stderr(
                stderr_buffer
            ):
                with self.assertRaises(SystemExit) as raised:
                    entry_paths.main(
                        [
                            "--env-file",
                            str(env_file),
                            "--mint",
                            "MINT",
                            "--taker-public-key",
                            "TAKER",
                            "--path",
                            PUMPAPI_LOCAL_TRANSACTION,
                            "--stage",
                            "broadcast",
                            "--approve-live-broadcast",
                        ]
                    )
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(
                "requires LIVE_TRADING_ENABLED=1", stderr_buffer.getvalue()
            )
            self.assertNotIn(
                "CLI_SECRET_KEY", stderr_buffer.getvalue()
            )

            live_env_file = tmp_path / "live.env"
            live_env_file.write_text(
                "LIVE_TRADING_ENABLED=1\nJUPITER_API_KEY=JUP_CLI_SECRET\n",
                encoding="utf-8",
            )
            stdout_buffer = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(
                stdout_buffer
            ):
                code = entry_paths.main(
                    [
                        "--env-file",
                        str(live_env_file),
                        "--mint",
                        "MINT",
                        "--taker-public-key",
                        "TAKER",
                        "--path",
                        PUMPAPI_LOCAL_TRANSACTION,
                        "--stage",
                        "broadcast",
                        "--approve-live-broadcast",
                    ]
                )
            self.assertEqual(code, 2)
            payload = json.loads(stdout_buffer.getvalue())
            self.assertEqual(payload["error"], "missing_solana_private_key")
            self.assertNotIn("SECRET", stdout_buffer.getvalue())

            from solders.keypair import Keypair

            payer = Keypair()
            env_file.write_text(
                "\n".join(
                    [
                        "LIVE_TRADING_ENABLED=0",
                        f"SOLANA_PRIVATE_KEY={payer}",
                        "JUPITER_API_KEY=JUP_HIDDEN_SECRET",
                        "SOLANA_RPC_URL=https://rpc.example/?api_key=RPC_HIDDEN_SECRET",
                        "RPCFAST_BEAM=https://beam.example/?api_key=BEAM_URL_HIDDEN_SECRET",
                        "RPCFAST_API_KEY=BEAM_HIDDEN_SECRET",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            captured: dict = {}

            async def fake_run(config, **kwargs):
                captured["config"] = config
                captured.update(kwargs)
                return {
                    "kind": "entry_path_benchmark",
                    "path": config.path,
                    "stage": kwargs.get("stage"),
                    "status": "ok",
                    "timestamps": EntryExecutionTiming().timestamps(),
                }

            output_file = tmp_path / "result.json"
            stdout_buffer = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
                "paper_bot.entry_paths.run_entry_path_benchmark",
                side_effect=fake_run,
            ), redirect_stdout(stdout_buffer):
                code = entry_paths.main(
                    [
                        "--env-file",
                        str(env_file),
                        "--mint",
                        "MINT",
                        "--notional-sol",
                        "0.04",
                        "--path",
                        JUPITER_ORDER_EXECUTE,
                        "--signal-received-ms",
                        "1700000000123",
                        "--output",
                        str(output_file),
                    ]
                )
            self.assertEqual(code, 0)
            built_config = captured["config"]
            self.assertEqual(built_config.taker_pubkey, str(payer.pubkey()))
            self.assertEqual(
                built_config.jupiter_api_key, "JUP_HIDDEN_SECRET"
            )
            self.assertEqual(
                built_config.rpc_url,
                "https://rpc.example/?api_key=RPC_HIDDEN_SECRET",
            )
            self.assertEqual(
                built_config.beam_url,
                "https://beam.example/?api_key=BEAM_URL_HIDDEN_SECRET",
            )
            self.assertEqual(
                built_config.beam_api_key, "BEAM_HIDDEN_SECRET"
            )
            self.assertEqual(built_config.jito_url, DEFAULT_JITO_URL)
            self.assertEqual(built_config.max_notional_sol, 0.04)
            self.assertFalse(built_config.live_trading_enabled)
            self.assertEqual(captured["stage"], STAGE_QUOTE)
            self.assertFalse(captured["approve_broadcast"])
            self.assertIsNone(captured["signer"])
            self.assertEqual(captured["signal_received_ms"], 1700000000123)
            rendered = stdout_buffer.getvalue()
            self.assertNotIn("JUP_HIDDEN_SECRET", rendered)
            self.assertNotIn("RPC_HIDDEN_SECRET", rendered)
            self.assertNotIn("BEAM_HIDDEN_SECRET", rendered)
            self.assertTrue(output_file.exists())
            self.assertNotIn(
                "HIDDEN_SECRET",
                output_file.read_text(encoding="utf-8"),
            )

            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(
                stdout_buffer
            ), redirect_stderr(stderr_buffer):
                with self.assertRaises(SystemExit) as raised:
                    entry_paths.main(
                        [
                            "--env-file",
                            str(env_file),
                            "--mint",
                            "MINT",
                            "--taker-public-key",
                            "TAKER",
                            "--notional-sol",
                            "0.05",
                            "--max-notional-sol",
                            "0.04",
                        ]
                    )
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("exceeds hard cap", stderr_buffer.getvalue())
            self.assertNotIn("HIDDEN_SECRET", stderr_buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
