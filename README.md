# v8-printcap10 Solana Migration Lane

A standalone Python project containing only the running **v8-printcap10** strategy and the code it depends on: PumpAPI migration/trade ingestion, Jupiter Swap API V2 quoting and live swapping, PIT RugCheck/Helius/CabalSpy snapshots, SQLite-free JSON/JSONL persistence, and Telegram notifications.

Source of truth: the deployed paper lane on the VPS (`stream-migrate`), which tracks the `main` branch of this standalone project. Research scripts, replay tools, old docs, old bot lanes and unrelated packages are intentionally omitted.

## Strategy in one screen

- **Signal:** PumpAPI `migrate` event with `quoteMint == WSOL`, `quoteInPool >= LANE_MIN_LIQUIDITY_SOL`, and `pool` in `LANE_ALLOWED_POOLS`.
- **Entry:** first qualifying `buy` print within `LANE_ENTRY_DEADLINE_MS` (default 150 ms) whose canonical SOL notional is at least `LANE_MIN_NOTIONAL_SOL`. Running paper lane also:
  - abandons a first buy below `LANE_MIN_FIRST_PRINT_SOL` (0.5 SOL),
  - abandons a first buy at or above `LANE_MAX_FIRST_PRINT_SOL` (10 SOL),
  - requires a Jupiter entry quote (paper) or prepares, guards, signs and broadcasts one (live).
- **Quote guards:** impact ceiling 25% (paper; fallback to direct pump-amm model enabled), symmetric price-gap guard 3×, slippage ladder 50..1000 bps, up to eight outer entry attempts, `quote_not_ready` retry threshold 8.
- **Exit:** at `LANE_HORIZON_S` (30 s), paper marks at the last print at/before the deadline (stale print = −100% write-off); live prepares and executes a real sell of the exact token amount, retrying separately while the position remains open.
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
oxfile.canary.toml          # pre-registered live-canary definition (not approved/started)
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
- `intents.jsonl` — live broadcast/confirm/unknown/ATA-reclaim journal

Do not point two processes at the same run directory. `lane.lock` enforces one process per directory.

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
- Ambiguous broadcasts are reconciled from confirmed on-chain transaction deltas; unresolved entries block new entries instead of retrying blindly.

**Safety:** this project can sign and broadcast Solana transactions when live mode is explicitly armed. Never commit `.env`, never put a wallet key in a shell command, and test with a small dedicated wallet first.

## Telegram bot

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` (and `LANE_NOTIFY=1`). The lane sends best-effort lifecycle notifications for startup, pause/resume (`SIGUSR1`), position open, position close and graceful shutdown. Sends are rate-limited and Telegram outages never block trading.

## Process signals

- `SIGINT` / `SIGTERM`: graceful shutdown, persist state/summary, flush notifications; live mode attempts bounded close if enabled.
- `SIGUSR1`: toggle pause/resume for new entries (open positions continue to exit).

## Canary gate readiness

The standalone project includes the pre-registered v8 live-canary preset and a
separate oxmgr definition (`oxfile.canary.toml`). It is **pre-registered only**:
it is **not approved for launch**, **not armed** and **not started** by the
paper deployment. Complete validation and the activation checklist below
before considering any live canary.

The canary preset pins:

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
| files | separate live run directory, guaranteed by separate app name |

### Canary secret launcher

`oxfile.canary.toml` launches the lane through `deploy/run_canary_secret.sh`.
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

Never put the password in `.env`, `oxfile.canary.toml`, Git, or a command-line
argument.

Activation checklist (all required before real funds are used):

- [ ] Dedicated small hot wallet funded for the canary (about `0.4 SOL` total).
- [ ] `SOLANA_RPC_URL` and wallet key configured; prefer the encrypted
      `SOLANA_PRIVATE_KEY_ENC` envelope with `SOLANA_KEY_PASSWORD` supplied by
      a secret launcher/environment (never stored in `.env` or Git).
- [ ] Canary app environment explicitly sets `LIVE_TRADING_ENABLED=1` (the
      included `oxfile.canary.toml` does this) and starts with
      `--mode live --execute --preset canary-v8`.
- [ ] Operator records the paper comparator before launch:
      `python3 src/v8_regime_monitor.py` is not part of this standalone project;
      record `summary.json`/`trades.jsonl` metrics manually or via the deployed
      monitor.
- [ ] Operator verifies the kill switch (`oxmgr stop stream-migrate-canary`) and
      places the **first live trade manually**, checking the signature on-chain.
- [ ] Named operator watches the first session; stop rules from
      `docs/V8_LIVE_CANARY_PREREGISTRATION.md` apply (≥95% confirmations,
      zero unknown broadcasts, latency p90 ≤500 ms, 15/30-trade PnL/haircut
      gates, daily loss cap stops new entries).
- [ ] Never run the paper and canary apps against the same run directory; the
      canary must use its own directory and app.

Verify the preset/gates locally before any launch consideration:

```bash
uv run pytest -q
```

Then, only when the checklist is complete and the operator is ready:

```bash
oxmgr validate oxfile.canary.toml
oxmgr apply oxfile.canary.toml
oxmgr status stream-migrate-canary
```

The canary would run with real funds when armed. Keep
`LIVE_TRADING_ENABLED=0` in the paper `.env`; do not copy live key material
into the paper lane until live execution is explicitly approved.

## Notes

- Paper and live positions/trades share the same code path; live fills are booked from actual executed amounts and chain fees/rent, not from paper marks.
- The strategy fingerprint refuses to resume a run directory when any strategy/live-environment setting changes.
- Keep `LANE_CABALSPY_SAMPLE=0` unless you have a CabalSpy credit budget; each billed call costs credits.
