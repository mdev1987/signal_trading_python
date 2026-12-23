"""Build token ``CloseAccount`` transactions that reclaim ATA rent.

A token account holds rent-exempt deposit. Jupiter swaps do not close the
account after a full sell, so that deposit stays locked for every mint the lane
touches. Closing the empty account returns the rent to the owner.

This module is deliberately small and pure: it derives the associated token
account, builds the one-instruction message, and signs it. It never talks to
the network. The executor and the ``reclaim_ata_rent`` CLI do that.

``CloseAccount`` is instruction 9 of both the legacy SPL Token program and
Token-2022, with accounts ``[token account (w), destination (w), owner (s)]``.
The associated token address depends on the token program, so the caller must
pass the mint's actual program (legacy by default for compatibility). It fails
if the token account still holds a balance, which is the safety property the
caller relies on: a sweep can never sell or move tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:  # pragma: no cover - typing only
    from solders.hash import Hash
    from solders.instruction import Instruction
    from solders.keypair import Keypair
    from solders.message import MessageV0
    from solders.pubkey import Pubkey
    from solders.transaction import VersionedTransaction

TOKEN_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM_ID = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
TOKEN_PROGRAM_IDS = frozenset({TOKEN_PROGRAM_ID, TOKEN_2022_PROGRAM_ID})
ASSOCIATED_TOKEN_PROGRAM_ID = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"
# Rent-exempt minimum for a 165-byte SPL token account.
ATA_RENT_SOL = 0.00203928
CLOSE_ACCOUNT_INSTRUCTION = 9

# Preflight messages that mean the account is already gone. Closing an absent
# account is a no-op, not an error: a previous sweep, or a Jupiter route that
# closed it, already returned the rent.
_ABSENT_ACCOUNT_MARKERS = (
    "could not find account",
    "account not found",
    "accountnotfound",
    "invalid param",
)


def is_absent_account_error(message: str) -> bool:
    """True when a close failure means the token account does not exist."""
    lowered = (message or "").lower()
    return any(marker in lowered for marker in _ABSENT_ACCOUNT_MARKERS)


def token_program(token_program_id: str | None = None) -> "Pubkey":
    """Return one supported token program public key (legacy by default)."""
    from solders.pubkey import Pubkey

    program_id = token_program_id or TOKEN_PROGRAM_ID
    if program_id not in TOKEN_PROGRAM_IDS:
        raise ValueError(f"unsupported token program: {program_id}")
    return Pubkey.from_string(program_id)


def derive_ata(
    owner: "Pubkey",
    mint: "Pubkey",
    token_program_id: str | None = None,
) -> "Pubkey":
    """The associated token account for ``owner``, ``mint`` and token program."""
    from solders.pubkey import Pubkey

    program = token_program(token_program_id)
    ata, _ = Pubkey.find_program_address(
        [bytes(owner), bytes(program), bytes(mint)],
        Pubkey.from_string(ASSOCIATED_TOKEN_PROGRAM_ID),
    )
    return ata


def close_account_instruction(
    owner: "Pubkey",
    mint: "Pubkey",
    token_program_id: str | None = None,
) -> "Instruction":
    """Build the token CloseAccount instruction for an owner/mint pair."""
    from solders.instruction import AccountMeta, Instruction

    ata = derive_ata(owner, mint, token_program_id)
    return Instruction(
        program_id=token_program(token_program_id),
        accounts=[
            AccountMeta(ata, False, True),
            AccountMeta(owner, False, True),
            AccountMeta(owner, True, False),
        ],
        data=bytes([CLOSE_ACCOUNT_INSTRUCTION]),
    )


def build_close_message(
    owner: "Pubkey",
    mint: "Pubkey",
    recent_blockhash: "Hash",
    token_program_id: str | None = None,
) -> "MessageV0":
    """Compile the close instruction into a v0 message."""
    from solders.message import MessageV0

    return MessageV0.try_compile(
        owner,
        [close_account_instruction(owner, mint, token_program_id)],
        [],
        recent_blockhash,
    )


def build_close_transaction(
    signer: "Keypair",
    mint: "Pubkey",
    recent_blockhash: "Hash",
    token_program_id: str | None = None,
) -> "VersionedTransaction":
    """Sign a one-instruction close transaction with ``signer``."""
    from solders.transaction import VersionedTransaction

    message = build_close_message(
        signer.pubkey(), mint, recent_blockhash, token_program_id
    )
    return VersionedTransaction(message, [signer])


@dataclass(frozen=True)
class ReclaimItem:
    """One mint whose ATA can be closed."""

    mint: str
    ata: str
    rent_sol: float


def plan_reclaim(
    owner: "Pubkey",
    mints: Iterable[str],
    token_program_id: str | None = None,
) -> dict[str, Any]:
    """Describe the sweep without touching the network.

    Duplicate mints are collapsed: closing the same ATA twice would fail, and a
    run records the same mint at most once per position but may be resumed.
    """
    from solders.pubkey import Pubkey

    seen: set[str] = set()
    items: list[ReclaimItem] = []
    duplicates: list[str] = []
    for raw in mints:
        mint = str(raw).strip()
        if not mint:
            continue
        if mint in seen:
            duplicates.append(mint)
            continue
        seen.add(mint)
        items.append(
            ReclaimItem(
                mint=mint,
                ata=str(
                    derive_ata(
                        owner, Pubkey.from_string(mint), token_program_id
                    )
                ),
                rent_sol=ATA_RENT_SOL,
            )
        )
    return {
        "owner": str(owner),
        "mints": len(items),
        "duplicates": duplicates,
        "ata_rent_sol_each": ATA_RENT_SOL,
        "max_refund_sol": round(len(items) * ATA_RENT_SOL, 9),
        "items": [asdict(item) for item in items],
    }
