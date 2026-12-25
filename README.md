# v8-printcap10 Solana Migration Lane

A standalone Python project containing only the running **v8-printcap10** strategy and the code it depends on: PumpAPI migration/trade ingestion, Jupiter Swap API V2 quoting and live swapping, PIT RugCheck/Helius/CabalSpy snapshots, SQLite-free JSON/JSONL persistence, and Telegram notifications.

Source of truth: the deployed paper lane on the VPS (`stream-migrate`), which tracks the `main` branch of this standalone project. Research scripts, replay tools, old docs, old bot lanes and unrelated packages are intentionally omitted.

## Strategy in one screen

- **Signal:** PumpAPI `migrate` event with `quoteMint == WSOL`, `quoteInPool >= LANE_MIN_LIQUIDITY_SOL`, and `pool` in `LANE_ALLOWED_POOLS`.
- **Entry:** first qualifying `buy` print within `LANE_ENTRY_DEADLINE_MS` (default 150 ms) whose canonical SOL notional is at least `LANE_MIN_NOTIONAL_SOL`. Running paper lane also:
  - abandons a first buy below `LANE_MIN_FIRST_PRINT_SOL` (0.5 SOL),
  - abandons a first buy at or above `LANE_MAX_FIRST_PRINT_SOL` (10 SOL),
  - requires a Jupiter entry quote (paper) or prepares, guards, signs and broadcasts one (live).
- **Quote guards:** impact ceiling 25% (paper; fallback to direct pump-amm model enabled), symmetric price-gap guard 3×, slippage ladder 50..1000 bps, up to eight outer entry attempts, `quote_not_ready` retry threshold 8. Live mode adds an optional asymmetric entry-premium ceiling (`--live-max-entry-premium-pct`, `0` off): a buy quote priced above the signal print by more than the configured premium is rejected with `entry_quote_premium_cap` before the price-gap check. Paper/replay ignore it.
- **Exit:** at `LANE_HORIZON_S` (30 s), paper marks at the last print at/before the deadline (stale print = −100% write-off); live prepares and executes a real sell of the exact token amount, retrying separately while the position remains open. Live mode also supports an optional stop-loss (`--live-stop-loss-pct`, `0` off): a fresh feed mark at or below `entry_px × (1 − pct)` latches an early exit (persisted as `exit_trigger_ts`/`exit_trigger_reason`) and keeps retrying until sold, so a rebound cannot cancel it. Stale marks never trigger it, and paper/replay ignore it. Optional live-only exit robustness (`--live-exit-retry-s`, `--live-exit-slippage-escalation`, off by default for older presets) fast-retries a definitive exit failure and re-quotes at the next frozen slippage-ladder rung.
- **Costs:** paper model uses 1.25% per side; live PnL uses actual on-chain fill amounts, fees, Jito tip and token-account rent.
- **Filter snapshots:** RugCheck, Helius `getAsset`, and optionally CabalSpy are recorded to `filters.jsonl` for qualifying migrations, before liquidity/pause gates. They never gate entries.

## Project layout

```text
src/
  stream_migrate_lane.py    # compatibility facade, CLI parser and entry point
  stream_lane/
    engine.py               # lane orchestration, event loop, run/shutdown
    events.py               # bounded ordered EventPipeline, failure handling
    feed_health.py          # fail-closed feed health state machine
    metrics.py              # bounded latency/throughput metrics
    storage.py              # atomic JSON writes and durable JSONL appends
    models.py               # LaneConfig, Position, PendingEntry
    constants.py            # frozen v8-printcap10 strategy constants
    helpers.py              # pure strategy calculations and JSON helpers
    formatting.py           # Telegram message formatting
    filters.py              # RugCheck/Helius/CabalSpy PIT snapshots
    quote_handling.py       # Jupiter quote handling and direct shadows
    persistence.py          # state, trades, summary, resume recovery
    replay.py               # deterministic archive replay equivalence harness
    notifications.py        # Telegram lifecycle notifications
    live.py                 # live execution, reconciliation, close/reclaim
    shared.py               # shared re-exports for compatibility
  config.py                 # LANE_* environment defaults for CLI flags
  execution_simulator.py    # direct-pool reserve parser and shadow pricing
  key_crypto.py             # password-encrypted wallet key envelope
  rent_reclaim.py           # SPL CloseAccount transaction builder
  paper_bot/
    models.py               # WSOL mint + FillQuote
    quotes.py               # Jupiter read-only quote client + metadata resolver
    execution.py            # Jupiter live order/sign/execute + Solana RPC helpers
    notifier.py             # best-effort Telegram reporter
benchmarks/
  profile_lane.py           # synthetic local event-processing benchmark
  baseline_metrics.json     # pre-optimization baseline results
  optimized_metrics.json    # recorded optimized results
tests/                      # unit, pipeline, feed-health, execution and replay tests
README.md
.env.example                # full configuration template (secrets blank)
.env                        # local running configuration (chmod 600, never commit)
pyproject.toml
uv.lock                     # pinned dependency resolution (including dev tools)
oxfile.toml                 # paper app definition for oxmgr
oxfile.canary.toml          # frozen canary-v8 definition (not approved/started)
oxfile.canary.printcap10.toml # pre-registered canary-v8-printcap10 (0.1 SOL) definition (not approved/started)
oxfile.canary.printcap10.small.toml # pre-registered v3 canary-v8-printcap10-small (0.04 SOL) definition, completed sample on record
oxfile.canary.printcap10.small.v4.toml # completed v4 small canary (0.04 SOL) definition, frozen on record
oxfile.canary.printcap10.small.v5.toml # new pre-registered v5 small canary (0.04 SOL) definition, not approved/started
```

## Event pipeline and feed safety

WebSocket frames enter a bounded FIFO `EventPipeline`; one consumer processes
frames in arrival order. The receiver records both a local monotonic receipt
time (for latency metrics) and wall-clock reception time (for stale-event
checks). Strategy event-time rules are unchanged, but migrations and first
prints older than the configured entry window at receipt or at processing time
are rejected, so buffered/replayed frames and frames delayed behind a backlog
cannot initiate entries after the window has elapsed.

The pipeline fails closed:

- Queue overflow marks the pipeline unusable and returns `False`; the lane
  blocks new entries, clears non-in-flight pending candidates and requires a
  fresh pipeline after reconnect.
- Unexpected handler errors are critical: the consumer stops, queued frames are
  discarded, and feed health becomes `unhealthy`. Only explicit
  `RecoverableEventError` instances are skipped while processing continues.
- Pipeline readiness includes consumer-task liveness; a dead/cancelled consumer
  cannot report `accepting=True`. A consumer done callback notifies the lane
  immediately without waiting for another WebSocket frame: feed health becomes
  `unhealthy`, non-in-flight pending candidates are cleared, pending quote tasks
  cannot open positions, and live entries recheck health before signing and
  again before broadcast. The active WebSocket receive task is interrupted as
  well, so an idle-but-open connection is closed and reconnected to a fresh
  pipeline without requiring another incoming frame. Intentional cancellation
  during shutdown or reconnect is not classified as a new incident.
- Malformed JSON or non-object frames are critical (`malformed_frame`) and are
  counted in failure metrics; unknown valid event actions are ignored and
  counted separately.
- Feed health is a `healthy → unhealthy → recovering → healthy` state machine.
  WebSocket exceptions and normal remote closures both mark the feed unhealthy,
  preserve in-flight live orders for reconciliation, abort the old pipeline,
  and apply reconnect backoff. Recovery completes only after a fresh pipeline
  is running and a new WebSocket connection is verified.

Persistence uses atomic replace plus `fsync` for `state.json`/`summary.json`
and durable synchronous appends for critical journals (`trades.jsonl`,
`intents.jsonl`). `stream_lane/metrics.py` records handler/queue/quote/live and
persistence latency snapshots; the lane status log prints p95/p99 values.

## Install

Requires Python 3.11+ (the VPS runs Python 3.14).

```bash
cd /home/mdev/Programming/signals_trading_v8_printcap10_standalone
python -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -e .
```

Or with `uv` (recommended; uses `uv.lock` and installs dev test tools):

```bash
uv sync
```

## Configure

`.env` is already populated from the running VPS lane and is ignored by Git. Keep it private:

```bash
chmod 600 .env
```

Use `.env.example` as the complete reference for every variable. Secrets live only in `.env` (or the process environment), never in strategy fingerprints or logs.

Precedence matches the Python lane:

```text
CLI flag > process environment > .env file > built-in default
```

## Tests and benchmark

The official test command is pytest (all tests also use standard unittest
classes where practical):

```bash
uv sync --dev
uv run pytest -q
```

Without `uv`:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Run the synthetic local event-processing benchmark (external quote/filter
services disabled; this measures local parsing/state handling only, not
real-world Jupiter/RPC latency):

```bash
PYTHONPATH=src .venv/bin/python benchmarks/profile_lane.py
```

Recorded baseline vs optimized synthetic metrics live in
`benchmarks/baseline_metrics.json` and `benchmarks/optimized_metrics.json`.

## Replay equivalence validation

`stream_lane/replay.py` replays recorded PumpAPI `migrate`/`buy`/`sell` events
through both the real paper lane (external quotes, filters, notifications and
WebSocket disabled) and an independent reference reducer of the frozen
v8-printcap10 signal contract. It compares skip counters, trade fields, entry
and exit timestamps/prices, PnL, open positions, pending candidates and the
paper balance. The harness is validation tooling only and never changes the
strategy, fingerprint or live path.

Replay a local fixture or recorded JSONL archive (`.jsonl.zst` archives need
the optional `zstandard` package):

```bash
PYTHONPATH=src .venv/bin/python -m stream_lane.replay \
  tests/fixtures/replay_equivalence_events.jsonl
PYTHONPATH=src .venv/bin/python -m stream_lane.replay \
  /path/to/PumpAPI_Replay_Zst/2026-11-22/10.jsonl.zst --json
```

The command exits non-zero on strategy divergence. Archive integrity is
validated separately: malformed JSON lines or non-object JSON rows make the
command exit non-zero even when strategy outputs match, and both statuses are
reported in text and JSON output. A bounded `--max-events` run always reports
archive integrity as `PARTIAL` with `scan_complete=false`, because unread
archive lines were not validated, and exits non-zero by default;
`--allow-partial` permits it to pass validation when strategy-equivalent while
archive integrity remains `PARTIAL` and `scan_complete=false`. Negative
`--max-events` values are rejected. Use `--allow-dirty` and `--allow-partial`
only for explicit partial-archive analysis. Regression tests in
`tests/test_replay_validation.py` also pin fixture trades/PnL, deterministic
repeat runs, restart equivalence from a persisted open-position checkpoint,
frozen edge-case vectors, and deterministic offline Jupiter quote replay.

## Run the paper lane (matches VPS)

The current VPS lane is paper-only:

```bash
PYTHONPATH=src .venv/bin/python src/stream_migrate_lane.py \
  --run-dir output/paper/stream_migrate_v8_printcap10_20261218
```

`.env` supplies the strategy settings (`LANE_MAX_FIRST_PRINT_SOL=10`, 0.2 SOL notional, 30 s horizon, etc.) and `LIVE_TRADING_ENABLED=0`. The lane writes:

- `state.json` — positions, counters, strategy fingerprint
- `summary.json` — atomically replaced stats/config snapshot
- `trades.jsonl` — closed paper/live trades
- `quotes.jsonl` — entry, round-trip and exit quote rows with direct/direct-locked shadows
- `filters.jsonl` — RugCheck/Helius/CabalSpy snapshots
- `prints.jsonl` — print journal between state checkpoints
- `marks.jsonl` — optional closed-position intrabar marks (`LANE_MARK_LOG=1`)
- `execution.jsonl` — optional paper-only execution-aware PnL observations (`LANE_EXECUTION_AWARE_PAPER=1`)
- `intents.jsonl` — live broadcast/confirm/unknown/ATA-reclaim journal

Do not point two processes at the same run directory. `lane.lock` enforces one process per directory.

### Execution-aware paper observation (optional, off by default)

Before changing any strategy rule, the paper lane can observe the execution
gap on the same frozen trades. This mode is **paper-only**, requires
`--quote-checks` / `LANE_QUOTE_CHECKS=1`, and refuses `--mode live` (the lane
also refuses to construct live mode with the flag). It is additive and off by
default: primary paper entries, exits, marks, skips, balance and the strategy
fingerprint are unchanged.

```bash
PYTHONPATH=src .venv/bin/python src/stream_migrate_lane.py \
  --execution-aware-paper \
  --run-dir output/paper/stream_migrate_execution_aware_YYYYMMDD
```

Each closed trade is appended to `execution.jsonl` with three primary PnL
conventions side by side plus an expected-output variant:

- `mark_pnl` — the existing paper trade mark (`pnl_sol` on `trades.jsonl`).
- `quoted_pnl` — actual Jupiter entry quote output sold through the primary
  paper exit quote's actual Jupiter sell quote at the paper exit time; no
  extra fees or slippage haircut. The observer reuses the already-issued
  `_quote_exit` row instead of sending a duplicate sell request.
- `execution_adjusted_pnl` — the conservative path: an actual Jupiter buy
  quote taken after a deterministically sampled delay from the 17 observed
  live signal-to-fill delays (722–1632 ms), executed at the quote's slippage
  threshold (`otherAmountThreshold` / `slippageBps`, or the override), sold
  through an actual Jupiter sell quote taken after a deterministically sampled
  live exit delay from the 16 observed successful horizon exits (433–1021 ms)
  at its slippage threshold, minus modeled network fee, priority fee and Jito
  tip on each transaction, with quote failures, retries and optional
  per-attempt modeled on-chain failures. Failed transactions pay network +
  priority fee; the Jito tip is only paid when the bundle lands. ATA rent is
  reported separately (recoverable capital, not a swap cost). Only quotes
  whose source is Jupiter are accepted; replay quotes are rejected.
  `execution_adjusted_pnl` and `execution_expected_pnl` are simulated
  delayed-quote results, not proof that a transaction would have landed;
  confirmed fills require actual execution.
- `execution_expected_pnl` — the same execution path using each quote's
  expected output (`outAmount`) instead of the conservative slippage
  threshold, reported separately so expected and conservative fills are never
  conflated. Because this is paper-only, `confirmed_entry_fill_out_amount`
  and `confirmed_exit_fill_out_amount` are explicit nulls; quote-derived
  simulation fills are marked `exit_fill_is_simulated`. With the deployed
  default `LANE_EXECUTION_FAILURE_PROBABILITY=0`, label results
  **execution-aware, without modeled on-chain failures** (`model.result_scope
  = execution_aware_without_modeled_onchain_failures`); they must not be
  interpreted as including live failure behavior.

The row carries the full audit under `entry_execution`, `quoted_exit`,
`execution_exit`, `execution_expected_exit` and `model`: quote
latency/impact/router/route plan, expected output and slippage threshold,
sampled entry and exit delays, target and observed timestamps, attempt list
with errors/retries, fee components, `observation_delay_ms`, and statuses such
as `ok`, `entry_quote_unavailable`, `quote_unavailable`,
`execution_failure_exhausted`, `entry_observation_unavailable_after_restart`
or `exit_observation_unavailable_after_restart`. Observations are persisted in
`state.json` until recorded. On restart, a pending entry/exit observation whose
target time already passed while the process was down is recorded as
unavailable after restart with null PnL; it is never priced with a current
post-restart quote. Pending future targets resume, and rows already in
`execution.jsonl` are deduplicated. A replayed/closed-trade row must never be
edited into `trades.jsonl` or `quotes.jsonl`.

Observer quote traffic is isolated from the primary paper quote path: it uses
a dedicated concurrency limit (`LANE_EXECUTION_MAX_CONCURRENT_QUOTES`, default
1) and per-trade request budget
(`LANE_EXECUTION_QUOTE_BUDGET_PER_TRADE`, default 9), and yields for up to
`LANE_EXECUTION_MAX_PRIMARY_DEFER_MS` (default 2000) while a primary
entry/round-trip/exit quote is active. Waiting behind another observer request
uses a separate queue timeout (`LANE_EXECUTION_OBSERVER_QUEUE_TIMEOUT_S`, 0 =
`quote_timeout_s + 2`), so a queued observer is not cut off merely because the
primary-defer interval elapsed. Each observer attempt is pinned to one
slippage tolerance and one provider attempt, so retries do not multiply
through the provider's slippage ladder. A skipped request is recorded with
status `quote_budget_exhausted`, `deferred_for_primary_quote` or
`observer_quote_concurrency_timeout` and null PnL, never as a zero fill.
`queue_wait_ms` is recorded per attempt, separately from Jupiter request
latency.

`summary.json["execution_aware"]` reports sums alongside completion coverage.
Coverage denominators are all primary closed trades: `primary_closed`
(alias `closed`), `completed_observations` (alias `observed_closed`),
`pending_observations`, `missing_observations`,
`observation_coverage_pct`, `quoted_closed`, `execution_closed`,
`execution_expected_closed`, `quoted_coverage_pct`, `execution_coverage_pct`,
`execution_expected_coverage_pct`, `incomplete_trades`,
`incomplete_primary_closed`, unresolved pending entry counts, status counts
(including `execution_expected_statuses`, so an expected-output
failure is visible separately even when the conservative path succeeded),
`failure_modeling_enabled` and `result_scope`. Evaluate coverage and skipped
statuses together with aggregate PnL; incomplete observations are not silently
treated as fills.

### Entry-delay sensitivity sweep (optional, off by default)

The single sampled live entry delay is insufficient to separate entry latency
from execution-path cost. Add `--execution-entry-delay-sweep`
(`LANE_EXECUTION_ENTRY_DELAY_SWEEP=1`) to capture five **distinct** actual
Jupiter buy quotes at **100, 250, 500, 750 and 1000 ms after `entry_ts`** in
addition to the main sampled-latency observation. It is additive, default off,
paper-only, requires `--execution-aware-paper` / `--quote-checks`, and requires
a fresh `--run-dir` (the flag cannot be changed on an existing state). It can
never change primary paper entries, exits, marks, skips, balance, trades,
quotes or strategy fingerprint.

The sweep clock starts at the **original accepted entry print**, before any
primary entry quote or position open. Pending sweep records are staged in
memory and promoted into execution state only if the primary entry actually
opens; rejected/expired entries abandon their staged sweep work. The schedule
is therefore independent of how long the primary entry quote or open takes.

Each interval record is stored in the trade row under `entry_delay_sweep`
with `delay_ms`, `target_ts`, `request_deadline_ts`, `started_at_ms`,
`request_started_at_ms`, `request_start_delay_ms`, `request_alignment`,
`quote_completed_at_ms`, `quote_provider_latency_ms`, `observed_at_ms`,
`observation_delay_ms`, quote audit, output/threshold, fees, attempts and
status. Each interval waits for its own target time and makes one separate
observer quote request (`max_attempts=1`, pinned observer slippage, same
observer semaphore/deferral/budget as the existing observer); no quote is
reused between intervals. Intervals run as independent tasks so a higher
`LANE_EXECUTION_MAX_CONCURRENT_QUOTES` can capture overlapping intervals.

An interval is a valid observation only when its outbound HTTP request starts
inside the inclusive `±50 ms` window around `target_ts`
(`request_earliest_ts = target_ts - 50 ms`, `request_deadline_ts = target_ts +
50 ms`). If a task wakes before the earliest boundary it waits until the
earliest permitted start rather than sending early. If primary-quote priority
or the observer queue prevents meeting the window (including when an early
interval target is blocked by a slow primary quote), the interval is **not
sent** and is recorded with `status = entry_delay_unavailable_start_late` and
`request_alignment = late` (`not_started` for deferred/queue-timeout paths,
`missed_after_restart` for downtime misses). Out-of-window intervals carry no
quote output, ratio or PnL estimate and do not consume quote budget. Late
quotes never appear as `status = ok`. A target whose time passed during a
restart is marked `entry_delay_unavailable_after_restart` with no substitute
quote; only future intervals resume.

The primary sweep measurement is the entry-quote output ratio versus the
primary quote (`entry_quote_output_ratio_vs_primary`); per-delay
`execution_adjusted_pnl_estimate` / `execution_expected_pnl_estimate` are
explicitly approximate, scaling the primary/main exit quote price by that
interval's entry output, never a fresh exit quote. Row and model metadata
record the alignment tolerance, late-exclusion policy, primary measurement
field and estimate label. `summary.json["execution_aware"]
["entry_delay_sweep"]` reports per-delay observation/status counts,
`request_alignment_counts`, `request_start_delay_max_abs_ms`, ratio count/mean
and estimate counts/sums under `by_delay_ms`. The sweep requires
`LANE_EXECUTION_QUOTE_BUDGET_PER_TRADE >= 6`; for default retry headroom use
`>= 5 + 3 * LANE_EXECUTION_MAX_ATTEMPTS` (14 with defaults). Budget
exhaustion is recorded per interval as `quote_budget_exhausted`.

Useful environment flags (all off/neutral by default in `.env.example`):
`LANE_EXECUTION_AWARE_PAPER`, `LANE_EXECUTION_ENTRY_DELAY_SWEEP`,
`LANE_EXECUTION_LATENCY_SEED`, `LANE_EXECUTION_PRIORITY_FEE_LAMPORTS` (2000),
`LANE_EXECUTION_JITO_TIP_LAMPORTS` (10000),
`LANE_EXECUTION_FAILURE_PROBABILITY` (0),
`LANE_EXECUTION_MAX_ATTEMPTS` (3),
`LANE_EXECUTION_RETRY_DELAY_MS` (500),
`LANE_EXECUTION_SLIPPAGE_BPS` (0 = quote threshold),
`LANE_EXECUTION_MAX_CONCURRENT_QUOTES` (1),
`LANE_EXECUTION_QUOTE_BUDGET_PER_TRADE` (9),
`LANE_EXECUTION_MAX_PRIMARY_DEFER_MS` (2000),
`LANE_EXECUTION_OBSERVER_QUEUE_TIMEOUT_S` (0 = `quote_timeout_s + 2`). Use a new
run directory
for each validation run; do not reuse or edit old canary/paper run directories.
Enabling execution-aware mode on a directory whose `state.json` was written by
the normal paper lane is refused (`fresh --run-dir` required).

### Entry execution path benchmark (read-first, no signing/broadcast by default)

`src/paper_bot/entry_paths.py` independently measures the three entry paths
without changing the live lane:

- `jupiter_order_execute` — Jupiter `/order` quote + unsigned transaction,
  local signing, Jupiter `/execute`.
- `pumpapi_local_transaction` — PumpAPI local unsigned transaction
  (`publicKey` only; no `privateKey`/`apiKey`), local signing, direct RPC
  `sendTransaction` + status polling.
- `local_signing_jito_rpcfast_beam` — PumpAPI local unsigned transaction,
  local signing, Jito `sendBundle` or RPC Fast Beam `sendTransaction` + RPC
  status polling.

Every result records the ten requested timestamps
(`signal_received_ms`, `quote_started_ms`, `quote_completed_ms`,
`transaction_built_ms`, `sign_completed_ms`, `broadcast_started_ms`,
`rpc_accepted_ms`, `transaction_processed_ms`, `transaction_confirmed_ms`,
`actual_fill_ms`) and derived latencies, plus supplemental `observations`
(`transaction_confirmed_observed_ms`, `provider_reported_fill_ms`,
`fill_verified_observed_ms`, `actual_fill_block_time_ms`) and a
`fill_verification` block. Co-observed stages are noted in `stage_notes`.

- `signal_received_ms` is the original upstream signal event time when passed
  via `--signal-received-ms` / the `signal_received_ms=` function argument;
  otherwise the benchmark call time is stamped and explicitly labeled in
  `signal_received_source` and `stage_notes`.
- Confirmation observation is separate from actual fill. Confirmation-polled
  paths stamp `transaction_confirmed_ms` and
  `transaction_confirmed_observed_ms` when `confirmed`/`finalized` is
  observed. Jupiter `/execute` returns a provider-reported swap result, whose
  response time is recorded as `provider_reported_fill_ms`, never as on-chain
  fill.
- `actual_fill_ms` uses the transaction's on-chain `blockTime` converted from
  Unix seconds to epoch milliseconds (`observations.actual_fill_block_time_ms`),
  and is stamped only after a separate Solana RPC `getTransaction` check
  proves the requested mint's post-minus-pre token balance delta for the
  taker is positive. The RPC verification time is retained separately as
  `observations.fill_verified_observed_ms`; it is not `actual_fill_ms`.
  `actual_fill_ms` is labeled with its one-second block-time resolution. If
  `blockTime` is missing, `actual_fill_ms` stays null while
  `fill_verification.status = verified_without_block_time` and
  `fill_verified_observed_ms` is still recorded. If `getTransaction` is
  unavailable, times out, has ambiguous token-balance rows, or shows no
  requested-mint delta, `actual_fill_ms` stays null with an explicit
  `fill_verification` reason.
- Token-balance parsing distinguishes an explicit zero from missing/ambiguous
  data: a present balance list with no matching taker/mint row is treated as
  zero (normal for a newly created token account's pre-balance), while absent
  or malformed balance rows are reported as `ambiguous_token_balances` or
  `meta_unavailable` rather than silently zero.
- PumpAPI unsigned transactions are decoded and inspected before path
  comparison. The requested mint and taker fee payer must be present, and the
  decoded instruction account-index mapping must reference the requested
  mint and (when `--expected-pool` is configured) the expected pool inside an
  instruction that also references that mint. Account-key presence alone is
  not accepted for pool verification. Provider-returned mint/pool/input/output
  metadata must match the request. Input amount verification is explicitly
  classified as `provider_metadata_verified`,
  `provider_metadata_and_instruction_data_verified`,
  `instruction_data_verified`, `unverified_missing_provider_metadata`, or
  `unverified_metadata_and_instruction_data_unavailable`; missing metadata is
  never reported as verified. Mismatches fail the row with a sanitized
  `pumpapi_local_*` error. Jupiter requests use the production exclusions
  (`excludeRouters=dflow,okx,jupiterz`, `excludeDexes=Pump.fun`).
- Default `--stage quote` never signs or broadcasts; `--stage sign` signs
  locally only; `--stage broadcast` requires `--approve-live-broadcast` and
  `LIVE_TRADING_ENABLED=1` **inside `run_entry_path_benchmark()`** (not only
  CLI), plus `--beam-provider-tip-verified` for RPC Fast Beam. Notional must
  be finite, positive and within `max_notional_sol` (default 0.04 SOL) inside
  the function as well as the CLI.
- The default Jito Block Engine URL is the Frankfurt regional endpoint
  `https://frankfurt.mainnet.block-engine.jito.wtf/api/v1/bundles`; override
  with `JITO_BLOCK_ENGINE_URL` when needed. Config reprs, results and sanitized
  errors exclude API keys, URLs and private keys.

```bash
PYTHONPATH=src .venv/bin/python -m paper_bot.entry_paths \
  --env-file .env --mint <MINT> --path jupiter_order_execute --stage quote
```

## Run live (opt-in twice)

Live mode is implemented but **not approved for live execution** pending full
regression/replay validation, persistence/recovery review and operational
sign-off. It is intentionally disabled by default. Enable only with a dedicated
wallet, a separate live run directory, and explicit operator approval:

1. Configure `SOLANA_RPC_URL`, and either `SOLANA_PRIVATE_KEY` or `SOLANA_PRIVATE_KEY_ENC` + `SOLANA_KEY_PASSWORD`.
2. Set `LIVE_TRADING_ENABLED=1` in `.env`.
3. Start with both `--mode live` and `--execute`:

```bash
PYTHONPATH=src .venv/bin/python src/stream_migrate_lane.py \
  --mode live --execute \
  --run-dir output/live/stream_migrate_v8_printcap10_live
```

The live path is `prepare unsigned order → run entry guards → sign locally → journal signature → POST /execute → confirm`:

- Caps: `LANE_LIVE_MAX_NOTIONAL_SOL`, mint allowlist `LIVE_MINT_ALLOWLIST`, daily loss cap `LANE_LIVE_MAX_DAILY_LOSS_SOL`, reserve `LANE_LIVE_MIN_SOL_RESERVE`, fee budget `LANE_LIVE_MAX_FEE_SOL`.
- Wallet drift reconciliation: `LANE_LIVE_RECONCILE_INTERVAL_S`, `LANE_LIVE_WALLET_DRIFT_SOL`.
- On `SIGTERM`, open live positions can be closed within `LANE_LIVE_STOP_CLOSE_S` (configurable via `LANE_LIVE_CLOSE_ON_STOP`), and unsold positions remain persisted for operator reconciliation.
- After a full exit, empty token accounts can be closed to reclaim ATA rent (`LANE_LIVE_RECLAIM_ATA_RENT=1`).
- Live-only tail controls (off by default, ignored by paper/replay): `LANE_LIVE_STOP_LOSS_PCT` exits on a fresh mark at `≤ entry × (1 − pct)` with a persisted retry latch; `LANE_LIVE_MAX_ENTRY_PREMIUM_PCT` rejects a buy route priced more than the premium above the signal print (`entry_quote_premium_cap`). Both are frozen into the live strategy fingerprint and `summary.json`.
- Ambiguous broadcasts are reconciled from confirmed on-chain transaction deltas; unresolved entries block new entries instead of retrying blindly.

**Safety:** this project can sign and broadcast Solana transactions when live mode is explicitly armed. Never commit `.env`, never put a wallet key in a shell command, and test with a small dedicated wallet first.

## Telegram bot

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` (and `LANE_NOTIFY=1`). The lane sends best-effort lifecycle notifications for startup, pause/resume (`SIGUSR1`), position open, position close and graceful shutdown. Sends are rate-limited and Telegram outages never block trading.

## Process signals

- `SIGINT` / `SIGTERM`: graceful shutdown, persist state/summary, flush notifications; live mode attempts bounded close if enabled.
- `SIGUSR1`: toggle pause/resume for new entries (open positions continue to exit).

## Canary gate readiness

The standalone project includes five pre-registered live-canary presets with
separate oxmgr definitions:

- `oxfile.canary.toml` / `--preset canary-v8`: the original frozen canary
  (`stream-migrate-canary`, run directory
  `output/live/stream_migrate_v8_printcap10_canary01`). Its first four closed
  live trades were all losses, and it was stopped by the operator. It remains
  frozen and must not be edited or restarted without explicit approval.
- `oxfile.canary.printcap10.toml` / `--preset canary-v8-printcap10`: the 0.1
  SOL pre-registration (`stream-migrate-canary-printcap10`, run directory
  `output/live/stream_migrate_v8_printcap10_canary02`), documented in the
  research repository at `docs/V8_PRINTCAP10_LIVE_CANARY_PREREGISTRATION.md`.
  It had zero fills and two failed entry attempts (`Slippage tolerance
  exceeded`) before being stopped; it remains pending until the small smoke
  canary proves the live path.
- `oxfile.canary.printcap10.small.toml` /
  `--preset canary-v8-printcap10-small`: the 0.04 SOL smoke canary
  (`stream-migrate-canary-printcap10-small`, run directory
  `output/live/stream_migrate_v8_printcap10_canary02_small_v3`), documented at
  `docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V3.md`. It inherits
  every `canary-v8-printcap10` rule, sizes the stake/max notional to
  `0.04 SOL`, widens the entry/exit slippage ladder to `500..1000 bps`, and
  adds live route hardening (force Metis, exclude the completed Pump.fun
  bonding curve and require every signed route hop to be `Pump.fun Amm`). The
  earlier `..._canary02_small` (v1, `100..200 bps`) and
  `..._canary02_small_v2` (v2, `500..1000 bps`) directories are superseded
  with zero fills (v1 `BuyV2` slippage revert; v2 routed through the
  completed bonding curve and reverted `BondingCurveComplete` 6005) and are
  not reused. The v3 small run completed 11 closed live trades
  (`5W/6L`, `-0.005873 SOL`) and was stopped after operator review; its run
  directory and preset stay frozen on record.
- `oxfile.canary.printcap10.small.v4.toml` /
  `--preset canary-v8-printcap10-small-v4`: the 0.04 SOL small preset
  (`stream-migrate-canary-printcap10-small-v4`, run directory
  `output/live/stream_migrate_v8_printcap10_canary02_small_v4`), documented at
  `docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V4.md`. It inherits
  v3 small but tightens the live entry-premium cap from `+50%` to `+15%`,
  reduces the live quote-retry sleep from `400 ms` to `150 ms`, and anchors
  the live exit horizon to the signal print timestamp instead of fill
  confirmation. It completed 2 closed live trades (`0W/2L`,
  `-0.036895209 SOL`) and was stopped by the operator for review; its run
  directory and preset stay frozen on record.
- `oxfile.canary.printcap10.small.v5.toml` /
  `--preset canary-v8-printcap10-small-v5`: the new 0.04 SOL small preset
  (`stream-migrate-canary-printcap10-small-v5`, run directory
  `output/live/stream_migrate_v8_printcap10_canary02_small_v5`), documented at
  `docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V5.md`. It inherits
  every v4 small value and adds the two live exit changes from the v4 trade
  review: a definitive exit failure retries after `500 ms` instead of the
  full `5 s` close interval, and the retry re-quotes at the next ladder rung
  (`500 -> 1000 bps`) persisted on the position. ATA maintenance also gains
  bounded transient-RPC close retries and failed/unconfirmed reclaim rows are
  retried on startup.

All five are pre-registered definitions and are never armed or started by the
paper deployment. The original `canary-v8` (4 closed trades), v3 small (11)
and v4 small (2) samples are completed and stopped; the 0.1 SOL `canary02` and
v1/v2 small presets have no fills; v5 is pre-registered but not launched.
Complete validation and the activation checklist below before considering any
live canary. The paper lane must stay stopped while a canary runs on this
host: both would share the PumpAPI websocket and double the Jupiter quote
load.

The frozen `canary-v8` preset pins:

| item | value |
|---|---|
| app / run directory | `stream-migrate-canary` / `output/live/stream_migrate_v8_printcap10_canary01` |
| rule / venue | v8, WSOL, `pump-amm`, ≥30 SOL liquidity |
| entry | first BUY ≤150 ms, ≥0.5 SOL floor, no first-print cap |
| stake / concurrency | `0.1 SOL`, `max_open=1` |
| impact guard | `--entry-impact-source price`, price gap 3× (fallback off) |
| quote retries | 8, `quote_not_ready` threshold 8 |
| live caps | max notional `0.1 SOL`, reserve `0.05 SOL`, daily loss `0.15 SOL` |
| fee ceiling | `0.0025 SOL` (priority + Jito + network) |
| close rules | retry 5 s, alert after 12 attempts, close-on-stop on, 30 s stop deadline |
| ATA rent reclaim | off in canary preset |
| live tail controls | stop-loss off (`0.0`), entry premium cap off (`0.0`) |
| files | separate live run directory, guaranteed by separate app name |

The new `canary-v8-printcap10` preset inherits every `canary-v8` value except:

| item | value |
|---|---|
| app / run directory | `stream-migrate-canary-printcap10` / `output/live/stream_migrate_v8_printcap10_canary02` |
| first-print cap | first qualifying BUY `≥10 SOL` abandoned (`max_first_print_sol=10.0`) |
| ATA rent reclaim | on (`live_reclaim_ata_rent=True`) |
| live stop-loss | `-40%` on a fresh mark, latched and retried (`live_stop_loss_pct=0.40`) |
| live entry premium cap | rejects buy quote `> +50%` over signal print (`live_max_entry_premium_pct=0.50`) |
| files | new fingerprint/run directory; never pooled with `canary01` or paper |

These two live controls are tail-risk guardrails, not a proven edge claim: the
exit-policy and v9 stop studies rejected hard stops as edge-improving. In
particular `-40%` is below the worst observed `canary01` return (`-32.3%`), so
it targets catastrophic marks rather than those four ordinary losses. Both
controls are off in paper/replay and frozen in the live fingerprint; changing
them requires a new preset and new pre-registration.

The `canary-v8-printcap10-small` preset inherits every
`canary-v8-printcap10` value except:

| item | value |
|---|---|
| app / run directory | `stream-migrate-canary-printcap10-small` / `output/live/stream_migrate_v8_printcap10_canary02_small_v3` |
| stake / live max notional | `0.04 SOL` (`notional_sol=0.04`, `live_max_notional_sol=0.04`) |
| paper quote slippage ladder | `500..1000 bps` (`quote_slippage_bps=500`, `quote_max_slippage_bps=1000`) |
| live order slippage ladder | `500..1000 bps` (`live_slippage_bps=500`, `live_max_slippage_bps=1000`) |
| live route policy | `excludeRouters=dflow,okx,jupiterz` (Metis only), `excludeDexes=Pump.fun`, every signed hop must be `Pump.fun Amm`; stale routes retried in the entry window |
| live timing | entry quote retry `400 ms`; exit horizon anchored to fill confirmation |
| files | new fingerprint/run directory; never pooled with `canary01`, `canary02`, the v1/v2 small runs or paper |

The completed v3 small canary (`..._canary02_small_v3`, 11 closed live trades,
stopped after operator review) stays frozen on record and is not reused. The
new `canary-v8-printcap10-small-v4` preset inherits every v3 small value
except:

| item | value |
|---|---|
| app / run directory | `stream-migrate-canary-printcap10-small-v4` / `output/live/stream_migrate_v8_printcap10_canary02_small_v4` |
| live entry premium cap | reject buy quote `> +15%` over signal print (`live_max_entry_premium_pct=0.15`) |
| live entry retry cadence | `150 ms` (`live_entry_retry_s=0.15`) |
| live exit horizon anchor | signal print timestamp (`live_exit_from_signal=True`) |
| files | new fingerprint/run directory; never pooled with any earlier canary or paper |

The completed v4 small canary (`..._canary02_small_v4`, 2 closed live trades,
`0W/2L`, `-0.036895209 SOL`, stopped by the operator after review) stays
frozen on record and is not reused. The new `canary-v8-printcap10-small-v5`
preset inherits every v4 small value except:

| item | value |
|---|---|
| app / run directory | `stream-migrate-canary-printcap10-small-v5` / `output/live/stream_migrate_v8_printcap10_canary02_small_v5` |
| live exit retry delay | `0.5 s` after a definitive exit execution failure (`live_exit_retry_s=0.5`), inherited `5 s` interval otherwise |
| live exit slippage escalation | on: after a definitive exit failure the retry starts at the next ladder rung, persisted on the position (`live_exit_slippage_escalation=True`, `500 -> 1000 bps`) |
| files | new fingerprint/run directory; never pooled with any earlier canary or paper |

The v5 changes are live-robustness fixes from the v4 trade review, not a
retune of entry rules: v4's `+15%` entry-premium cap and Metis /
`Pump.fun Amm` route validation worked, but trade 2 collapsed quickly, its
first stop-loss exit failed with `Slippage tolerance exceeded` (`code=6001`)
and the retry waited the full `5 s`, and its ATA reclaim failed with
`live_rpc_error` leaving rent locked. The executor now retries transient ATA
close RPC failures with a fresh blockhash/transaction (bounded, preserving
the stable reason and detail), failed/unconfirmed reclaim rows are retried on
startup, and definitive exit failures fast-retry with ladder escalation.
Ambiguous exit broadcasts still block instead of risking a second sell.

The v4 changes are live-rule changes from the v3 loss review, not a retune of
an active sample: the v3 run had high entry premium correlated with losses
and live exits landing later than paper because the horizon started at fill
confirmation. Switching to the 0.1 SOL `canary-v8-printcap10` preset later
requires a passing smoke run and explicit operator approval, including a new
pre-registration/run directory if any rule differs from its stored
fingerprint. On a definitive failed broadcast the lane reports the real
failure reason (for example `live_swap_failed`) in `skips` instead of folding
it into `entry_quote_unavailable`, and `prepared` intent rows record the
executed `slippage_bps`, `router` and validated `route_plan`.

### Canary secret launcher

All five oxmgr definitions (`oxfile.canary.toml`,
`oxfile.canary.printcap10.toml`, `oxfile.canary.printcap10.small.toml`,
`oxfile.canary.printcap10.small.v4.toml` and
`oxfile.canary.printcap10.small.v5.toml`) launch the lane through
`deploy/run_canary_secret.sh`.
The wrapper reads `SOLANA_KEY_PASSWORD` from
`~/.config/signals_trading/canary.keypass` (override with
`SIGNALS_TRADING_CANARY_KEYPASS_FILE`), outside Git and `.env`. It fails closed
unless the file is a regular, non-symlink file owned by the service user with
mode `0600` or `0400`, and contains a password of at least 12 characters.

Create the password file interactively (input is not echoed or written to shell
history):

```bash
bash -c 'install -d -m 700 "$HOME/.config/signals_trading"; install -m 600 /dev/null "$HOME/.config/signals_trading/canary.keypass"; read -rsp "Canary key password: " pw; echo; printf "%s" "$pw" > "$HOME/.config/signals_trading/canary.keypass"; unset pw'
```

Never put the password in `.env`, `oxfile.canary*.toml`, Git, or a command-line
argument.

Activation checklist (all required before real funds are used, for any preset;
new live rules require the new `canary-v8-printcap10-small-v5` smoke preset or
the 0.1 SOL `canary-v8-printcap10` preset and their own run directories):

- [ ] Dedicated small hot wallet funded for the canary (about `0.4 SOL` total);
      use the matching preset's fresh run directory, never reuse
      `stream_migrate_v8_printcap10_canary01` or another preset's directory.
- [ ] New small canary runs use
      `stream_migrate_v8_printcap10_canary02_small_v5`; the completed v4
      directory (`..._canary02_small_v4`), completed v3 directory
      (`..._canary02_small_v3`) and the v1/v2 directories
      (`..._canary02_small`, `..._canary02_small_v2`) are frozen/superseded on
      record and are not reused.
- [ ] `SOLANA_RPC_URL` and wallet key configured; prefer the encrypted
      `SOLANA_PRIVATE_KEY_ENC` envelope with `SOLANA_KEY_PASSWORD` supplied by
      a secret launcher/environment (never stored in `.env` or Git).
- [ ] Canary app environment explicitly sets `LIVE_TRADING_ENABLED=1` (only
      the selected `oxfile.canary*.toml` does this; the paper `.env` stays
      `LIVE_TRADING_ENABLED=0`) and starts with `--mode live --execute` and
      the matching preset (`--preset canary-v8`,
      `--preset canary-v8-printcap10`,
      `--preset canary-v8-printcap10-small`,
      `--preset canary-v8-printcap10-small-v4` or
      `--preset canary-v8-printcap10-small-v5`).
- [ ] The paper lane is stopped on this host while the canary runs, so the two
      lanes do not share the PumpAPI websocket or double Jupiter quote load.
- [ ] Operator records the paper comparator before launch:
      `python3 src/v8_regime_monitor.py` is not part of this standalone project;
      record `summary.json`/`trades.jsonl` metrics manually or via the deployed
      monitor.
- [ ] Operator verifies the kill switch (`oxmgr stop <canary app name>`) and
      places the **first live trade manually**, checking the signature on-chain.
- [ ] Named operator watches the first session; stop rules from
      `docs/V8_LIVE_CANARY_PREREGISTRATION.md` (and
      `docs/V8_PRINTCAP10_LIVE_CANARY_PREREGISTRATION.md` /
      `docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V3.md` /
      `docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V4.md` /
      `docs/V8_PRINTCAP10_SMALL_LIVE_CANARY_PREREGISTRATION_V5.md` for the
      presets) apply (≥95% confirmations, zero unknown broadcasts, latency p90
      ≤500 ms, 15/30-trade PnL/haircut gates, daily loss cap stops new
      entries).
- [ ] Never run the paper and canary apps against the same run directory; the
      canary must use its own directory and app. Changing live rules requires
      a new pre-registration and run directory, never an edit to a live
      sample.
- [ ] The original `canary-v8` run directory `..._canary01` predates the two
      new live-fingerprint keys; do not resume it with the updated code
      without an explicit audit, and do not edit its frozen rules.

Verify the preset/gates locally before any launch consideration:

```bash
uv run pytest -q
```

Then, only when the checklist is complete, the operator has explicitly
approved a restart, and the matching pre-registration is committed:

```bash
# Original frozen preset (still not approved to restart):
oxmgr validate oxfile.canary.toml
oxmgr apply oxfile.canary.toml
oxmgr status stream-migrate-canary

# v5 0.04 SOL smoke canary (new app and run directory, not launched):
oxmgr validate oxfile.canary.printcap10.small.v5.toml
oxmgr apply oxfile.canary.printcap10.small.v5.toml
oxmgr status stream-migrate-canary-printcap10-small-v5

# Completed v4 0.04 SOL smoke canary (kept on record, do not restart):
oxmgr validate oxfile.canary.printcap10.small.v4.toml
oxmgr apply oxfile.canary.printcap10.small.v4.toml
oxmgr status stream-migrate-canary-printcap10-small-v4

# Completed v3 0.04 SOL smoke canary (kept on record, do not restart):
oxmgr validate oxfile.canary.printcap10.small.toml
oxmgr apply oxfile.canary.printcap10.small.toml
oxmgr status stream-migrate-canary-printcap10-small

# 0.1 SOL canary after the smoke test passes and operator approves switching:
oxmgr validate oxfile.canary.printcap10.toml
oxmgr apply oxfile.canary.printcap10.toml
oxmgr status stream-migrate-canary-printcap10
```

A canary runs with real funds when armed. Keep `LIVE_TRADING_ENABLED=0` in the
paper `.env`; do not copy live key material into the paper lane until live
execution is explicitly approved.

## Notes

- Paper and live positions/trades share the same code path; live fills are booked from actual executed amounts and chain fees/rent, not from paper marks.
- The strategy fingerprint refuses to resume a run directory when any strategy/live-environment setting changes.
- Keep `LANE_CABALSPY_SAMPLE=0` unless you have a CabalSpy credit budget; each billed call costs credits.
