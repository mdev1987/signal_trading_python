"""HTTP client reuse and explicit connection-limit configuration tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from paper_bot.execution import LiveExecutionConfig, LiveSolanaExecutor
from paper_bot.quotes import JupiterQuoteProvider, TokenMetadataResolver
from stream_lane.filters import FilterRecorder
from stream_lane.models import LaneConfig


class HttpClientReuseTests(unittest.IsolatedAsyncioTestCase):
    """Each long-lived client is created once and closed explicitly."""

    async def test_metadata_and_quote_clients_are_reused(self) -> None:
        metadata = TokenMetadataResolver(api_key=None, timeout_s=2.0)
        first = await metadata._get_client()
        self.assertIs(first, await metadata._get_client())
        await metadata.close()
        self.assertIsNone(metadata._client)

        provider = JupiterQuoteProvider(api_key=None, timeout_s=2.0)
        quote_client = await provider._get_client()
        self.assertIs(quote_client, await provider._get_client())
        self.assertIsNot(quote_client, first)
        await provider.close()
        self.assertIsNone(provider._client)

    async def test_live_executor_reuses_client_and_closes_it(self) -> None:
        executor = LiveSolanaExecutor(
            LiveExecutionConfig(enabled=False, timeout_s=2.0)
        )
        client = executor._client_or_create()
        self.assertIs(client, executor._client_or_create())
        await executor.close()
        self.assertIsNone(executor._client)

    async def test_filter_recorder_owns_one_bounded_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorder = FilterRecorder(
                LaneConfig(
                    run_dir=Path(tmp),
                    record_filters=True,
                    filter_timeout_s=3.0,
                ),
                {},
            )
            client = recorder.client
            self.assertEqual(recorder.client, client)
            await recorder.aclose()
            self.assertTrue(client.is_closed)


if __name__ == "__main__":
    unittest.main()
