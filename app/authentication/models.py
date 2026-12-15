"""Framework-neutral private authentication models."""

from dataclasses import dataclass

__all__: tuple[str, ...] = ()


@dataclass(frozen=True)
class _VerifiedIdentity:
    """Minimal identity produced by successful Local Operator proof."""

    subject: str = "local_operator"


@dataclass(frozen=True)
class _SessionRecord:
    """Minimal process-local Authentication Session state."""

    identity: _VerifiedIdentity
    created_at: float
    expires_at: float
    active: bool = True
