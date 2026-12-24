#!/usr/bin/env bash
# Launch the v8 live canary with SOLANA_KEY_PASSWORD read from a private file.
#
# The password file is outside Git and .env:
#   ${XDG_CONFIG_HOME:-$HOME/.config}/signals_trading/canary.keypass
# Override with SIGNALS_TRADING_CANARY_KEYPASS_FILE. The file must be owned by
# the service user and mode 0600 or 0400; a missing, empty, symlinked or
# group/world-readable file fails closed before the lane starts.
#
# This wrapper only supplies SOLANA_KEY_PASSWORD. LIVE_TRADING_ENABLED=1,
# --mode live --execute, the selected --preset and all strategy flags stay
# explicit in the operator's oxfile (oxfile.canary.toml for canary-v8,
# oxfile.canary.printcap10.toml for canary-v8-printcap10,
# oxfile.canary.printcap10.small.toml for canary-v8-printcap10-small,
# oxfile.canary.printcap10.small.v4.toml for ...-small-v4,
# oxfile.canary.printcap10.small.v5.toml for ...-small-v5) or command.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASSWORD_FILE="${SIGNALS_TRADING_CANARY_KEYPASS_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/signals_trading/canary.keypass}"

fail() {
    printf 'run_canary_secret: %s\n' "$1" >&2
    exit 78
}

if [[ -L "$PASSWORD_FILE" ]]; then
    fail "refusing symlink password file: $PASSWORD_FILE"
fi
if [[ ! -f "$PASSWORD_FILE" || ! -r "$PASSWORD_FILE" ]]; then
    fail "unreadable password file: $PASSWORD_FILE"
fi
if [[ "$(stat -c '%u' "$PASSWORD_FILE")" != "$(id -u)" ]]; then
    fail "password file must be owned by the service user: $PASSWORD_FILE"
fi

MODE="$(stat -c '%a' "$PASSWORD_FILE")"
case "$MODE" in
    400|600) ;;
    *) fail "password file must be mode 600 or 400 (found $MODE): $PASSWORD_FILE" ;;
esac

PASSWORD="$(<"$PASSWORD_FILE")"
if [[ -z "$PASSWORD" || ${#PASSWORD} -lt 12 ]]; then
    fail "password file is empty or shorter than 12 characters: $PASSWORD_FILE"
fi

export SOLANA_KEY_PASSWORD="$PASSWORD"
unset PASSWORD

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" "$ROOT/src/stream_migrate_lane.py" "$@"
