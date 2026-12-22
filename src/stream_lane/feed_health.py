"""Fail-closed feed health state used to gate new entries.

A healthy feed allows normal strategy processing. Any data-integrity incident
(queue overflow or a critical handler failure) moves the lane to ``unhealthy``
and blocks new entries. Recovery is an explicit two-step transition so entries
cannot resume merely because a callback fired: the lane must begin recovery
(typically on a fresh connection) and then complete it after the ordered
pipeline has been rebuilt and pending candidates reconciled.
"""

from __future__ import annotations

from typing import Any


class FeedHealth:
    """Small explicit state machine for feed integrity and entry gating."""

    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    RECOVERING = "recovering"

    def __init__(self) -> None:
        """Start healthy before the first feed frame arrives."""
        self.state = self.HEALTHY
        self.reason: str | None = None
        self.incidents = 0
        self.recoveries = 0

    @property
    def healthy(self) -> bool:
        """True only when entries are allowed by feed integrity."""
        return self.state == self.HEALTHY

    @property
    def recovering(self) -> bool:
        """True while a recovery attempt is in progress (entries still blocked)."""
        return self.state == self.RECOVERING

    def mark_unhealthy(self, reason: str) -> bool:
        """Block entries and record a new incident; return True on transition."""
        changed = self.state != self.UNHEALTHY
        if changed:
            self.incidents += 1
        self.state = self.UNHEALTHY
        self.reason = reason
        return changed

    def begin_recovery(self, reason: str = "reconnect") -> bool:
        """Enter recovering state without yet allowing entries."""
        if self.state != self.UNHEALTHY:
            return False
        self.state = self.RECOVERING
        if not self.reason:
            self.reason = reason
        return True

    def complete_recovery(self) -> bool:
        """Allow entries again only after a begun recovery completes."""
        if self.state != self.RECOVERING:
            return False
        self.state = self.HEALTHY
        self.reason = None
        self.recoveries += 1
        return True

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable view for status and persisted state."""
        return {
            "state": self.state,
            "reason": self.reason,
            "healthy": self.healthy,
            "incidents": self.incidents,
            "recoveries": self.recoveries,
        }
