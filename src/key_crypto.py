"""Encrypt the taker wallet's private key at rest, decrypt it on boot.

The live key no longer has to sit in ``.env`` as base58. Store a
password-encrypted envelope instead, and let the process decrypt it in memory
when live mode starts::

    SOLANA_PRIVATE_KEY=                 # leave blank
    SOLANA_PRIVATE_KEY_ENC=v1:<salt>:<token>

At live boot the password is asked for on the terminal (``getpass``); a
wrong password fails the envelope's HMAC, never returns a partial key.

Crypto: PBKDF2-HMAC-SHA256 (600 000 iterations, 16-byte salt) derives a Fernet
key (AES-128-CBC + HMAC-SHA256, authenticated). The salt is fresh per
encryption and stored in the envelope; the version tag allows a format change
later.

For a supervised service with no terminal (oxmgr/systemd) the password can be
supplied as ``SOLANA_KEY_PASSWORD``; prefer the interactive prompt where a
terminal exists, and the prompt is refused (not silently skipped) when there is
none.

CLI::

    env PYTHONPATH=src .venv/bin/python src/key_crypto.py encrypt
    env PYTHONPATH=src .venv/bin/python src/key_crypto.py pubkey
"""

from __future__ import annotations

import argparse
import base64
import getpass
import os
import sys
from typing import Mapping

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

ENV_PLAIN = "SOLANA_PRIVATE_KEY"
ENV_ENC = "SOLANA_PRIVATE_KEY_ENC"
ENV_PASSWORD = "SOLANA_KEY_PASSWORD"

VERSION = "v1"
ITERATIONS = 600_000
SALT_BYTES = 16
MIN_PASSWORD = 12


class KeyCryptoError(RuntimeError):
    """A key envelope could not be produced, read or decrypted."""


def _derive(password: str, salt: bytes) -> bytes:
    """Derive the Fernet key from a password and salt using PBKDF2-HMAC-SHA256."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def encrypt_private_key(private_key: str, password: str) -> str:
    """Return a ``v1:<salt>:<token>`` envelope for ``private_key``."""
    if not private_key:
        raise KeyCryptoError("no private key to encrypt")
    if len(password) < MIN_PASSWORD:
        raise KeyCryptoError(
            f"password must be at least {MIN_PASSWORD} characters"
        )
    salt = os.urandom(SALT_BYTES)
    token = Fernet(_derive(password, salt)).encrypt(private_key.encode("utf-8"))
    return f"{VERSION}:{base64.b64encode(salt).decode()}:{token.decode()}"


def decrypt_private_key(envelope: str, password: str) -> str:
    """Return the base58 private key, or raise on a wrong password."""
    parts = (envelope or "").strip().split(":", 2)
    if len(parts) != 3 or parts[0] != VERSION:
        raise KeyCryptoError("malformed key envelope")
    try:
        salt = base64.b64decode(parts[1])
    except Exception as exc:  # noqa: BLE001 - any decode error is malformed
        raise KeyCryptoError("malformed key envelope salt") from exc
    try:
        return Fernet(_derive(password, salt)).decrypt(parts[2].encode()).decode(
            "utf-8"
        )
    except InvalidToken as exc:
        raise KeyCryptoError("wrong password or corrupted key envelope") from exc


def _lookup(env: Mapping[str, str], name: str) -> str:
    """Read one non-empty environment value from the mapping or process environment."""
    return (env.get(name) or os.environ.get(name) or "").strip()


def password_for_boot(
    env: Mapping[str, str],
    *,
    prompt: bool = True,
) -> str:
    """The password for the encrypted key: env var first, otherwise a prompt."""
    supplied = _lookup(env, ENV_PASSWORD)
    if supplied:
        return supplied
    if not prompt:  # pragma: no cover - exercised via tests with a TTY stub
        raise KeyCryptoError("no password provided")
    if not sys.stdin.isatty():
        raise KeyCryptoError(
            f"{ENV_ENC} is set but there is no terminal to ask for the "
            f"password; run it interactively or set {ENV_PASSWORD} for the "
            "service"
        )
    return getpass.getpass("Wallet password: ")


def resolve_private_key(
    env: Mapping[str, str],
    *,
    prompt: bool = True,
) -> str:
    """The base58 private key: plain if present, else the decrypted envelope.

    Returns ``""`` when neither is configured (the caller fails closed).
    """
    plain = _lookup(env, ENV_PLAIN)
    if plain:
        return plain
    envelope = _lookup(env, ENV_ENC)
    if not envelope:
        return ""
    return decrypt_private_key(envelope, password_for_boot(env, prompt=prompt))


def _public_key(private_key: str) -> str:
    """Return the base58 public wallet address for a base58 secret key."""
    from solders.keypair import Keypair

    return str(Keypair.from_base58_string(private_key).pubkey())


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for encrypting a key or printing the envelope public key."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    enc = sub.add_parser("encrypt", help="print SOLANA_PRIVATE_KEY_ENC")
    enc.add_argument(
        "--key",
        help="base58 key; if omitted it is read from stdin without echo",
    )

    sub.add_parser("pubkey", help="print the wallet address from the envelope")

    args = parser.parse_args(argv)

    if args.command == "encrypt":
        private_key = args.key or getpass.getpass("Base58 private key: ")
        password = getpass.getpass("Password (min 12 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            raise SystemExit("passwords do not match")
        envelope = encrypt_private_key(private_key.strip(), password)
        print(f"{ENV_ENC}={envelope}")
        print("# Leave SOLANA_PRIVATE_KEY blank and keep this line secret.")
        return 0

    if args.command == "pubkey":
        envelope = _lookup({}, ENV_ENC)
        if not envelope:
            raise SystemExit(f"{ENV_ENC} is not set")
        key = decrypt_private_key(envelope, password_for_boot({}))
        print(_public_key(key))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
