"""Lane settings from the environment, so the launch command stays short.

Every long option of the ``stream_migrate`` lane can be set in ``.env`` (or the
process environment) under an upper-cased name: ``--notional-sol`` becomes
``LANE_NOTIONAL_SOL``, ``--allowed-pools`` becomes ``LANE_ALLOWED_POOLS``, and
so on. A flag given on the command line always wins, so an explicit
``--notional-sol 0.1`` overrides ``LANE_NOTIONAL_SOL=0.2``.

Precedence (highest first):

    command line  >  process environment  >  .env file  >  built-in default

``read_env_file`` returns only the file; the lane's ``load_env`` layers
``os.environ`` on top, matching dotenv conventions.

What is deliberately NOT read from the environment, because it is the sample's
identity or the run's mode and must stay explicit and auditable on the command
line: ``--env-file``, ``--preset``, ``--execute``, ``--allow-legacy-state``,
``--mode`` and ``--log-level``.

Secrets (``JUPITER_API_KEY``, ``SOLANA_PRIVATE_KEY``, tokens, ...) are read from
the same ``.env`` by the lane and are never part of the strategy fingerprint.
Moving strategy knobs into ``.env`` does not weaken the fingerprint: the run
directory still records the fully resolved strategy config in ``state.json``
and refuses to resume if it changes. ``.env.example`` in the repository is the
versioned copy of the deployed settings.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values

# A malformed line is dropped by python-dotenv; do not print a warning for it
# on every startup. A well-formed .env is silent either way.
logging.getLogger("dotenv.main").setLevel(logging.ERROR)

PREFIX = "LANE_"

# Flags that stay on the command line: identity, mode and the bootstrap file.
SKIP_FLAGS = frozenset(
    {
        "env-file",
        "preset",
        "execute",
        "allow-legacy-state",
        "mode",
        "log-level",
    }
)

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def env_name(flag: str) -> str:
    """``--notional-sol`` -> ``LANE_NOTIONAL_SOL``."""
    return PREFIX + flag.lstrip("-").replace("-", "_").upper()


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a ``KEY=VALUE`` file with python-dotenv (no interpolation).

    Quotes and an ``export`` prefix are syntax, not data. A key with no value
    is dropped. ``${VAR}`` interpolation is off so a literal ``$`` in a token is
    preserved; the process environment is layered on top by the caller.
    """
    if not path.exists():
        return {}
    values = dotenv_values(path, interpolate=False)
    return {str(key): str(value) for key, value in values.items() if value is not None}


def is_bool_action(action: argparse.Action) -> bool:
    """Implement is bool action."""
    return isinstance(action, argparse.BooleanOptionalAction) or isinstance(
        action, (argparse._StoreTrueAction, argparse._StoreFalseAction)
    )


def apply_env_defaults(
    parser: argparse.ArgumentParser,
    env: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Set parser defaults from ``LANE_*`` environment values.

    A non-boolean value is left as a string and handed to argparse, which
    applies the option's own ``type`` conversion to string defaults; a boolean
    option is converted here because argparse does not type-check its default.

    Returns the ``{dest: applied_value}`` mapping, for tests and logging.
    """
    applied: dict[str, Any] = {}
    if not env:
        return applied
    actions = {a.dest: a for a in parser._actions if getattr(a, "dest", None)}
    for action in actions.values():
        longs = [o for o in action.option_strings if o.startswith("--")]
        if not longs:
            continue
        flag = longs[0][2:]
        if flag in SKIP_FLAGS:
            continue
        raw = env.get(env_name(flag))
        if raw is None or raw == "":
            continue
        if is_bool_action(action):
            value = raw.strip().lower()
            if value in _TRUE:
                action.default = True
            elif value in _FALSE:
                action.default = False
            else:
                continue
        else:
            # argparse converts a string default through ``action.type``.
            action.default = raw
        applied[action.dest] = action.default
    return applied
