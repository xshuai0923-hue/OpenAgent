"""Bounded process-local Authentication Session store."""

import asyncio
import base64
import hashlib
import secrets
import time
from collections.abc import Callable

from .models import _SessionRecord, _VerifiedIdentity
from .verifier import _decode_base64url

__all__: tuple[str, ...] = ()


class _SessionCapacityError(Exception):
    """The bounded Session store has no available capacity."""


class _SessionStore:
    """Own process-local Session state without retaining Cookie references."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        random_bytes: Callable[[int], bytes] = secrets.token_bytes,
        maximum_sessions: int = 16,
        ttl_seconds: float = 28_800.0,
    ) -> None:
        self._clock = clock
        self._random_bytes = random_bytes
        self._maximum_sessions = maximum_sessions
        self._ttl_seconds = ttl_seconds
        self._records: dict[bytes, _SessionRecord] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _digest_reference(reference: str) -> bytes | None:
        try:
            _decode_base64url(reference, 32)
        except ValueError:
            return None
        return hashlib.sha256(reference.encode("ascii")).digest()

    def _remove_expired(self, now: float) -> None:
        expired = [
            digest
            for digest, record in self._records.items()
            if not record.active or record.expires_at <= now
        ]
        for digest in expired:
            del self._records[digest]

    async def create(
        self,
        identity: _VerifiedIdentity,
        *,
        replace_reference: str | None = None,
    ) -> str:
        reference = base64.urlsafe_b64encode(self._random_bytes(32)).rstrip(b"=")
        encoded_reference = reference.decode("ascii")
        digest = hashlib.sha256(encoded_reference.encode("ascii")).digest()
        now = self._clock()
        replace_digest = (
            self._digest_reference(replace_reference) if replace_reference else None
        )
        async with self._lock:
            self._remove_expired(now)
            replacing = replace_digest is not None and replace_digest in self._records
            if len(self._records) >= self._maximum_sessions and not replacing:
                raise _SessionCapacityError("Authentication Session capacity reached")
            if replacing:
                del self._records[replace_digest]
            self._records[digest] = _SessionRecord(
                identity=identity,
                created_at=now,
                expires_at=now + self._ttl_seconds,
            )
        return encoded_reference

    async def is_active(self, reference: str) -> bool:
        digest = self._digest_reference(reference)
        if digest is None:
            return False
        async with self._lock:
            self._remove_expired(self._clock())
            record = self._records.get(digest)
            return record is not None and record.active

    async def invalidate(self, reference: str) -> None:
        digest = self._digest_reference(reference)
        if digest is None:
            return
        async with self._lock:
            self._records.pop(digest, None)

    async def clear(self) -> None:
        async with self._lock:
            self._records.clear()

    async def active_count(self) -> int:
        async with self._lock:
            self._remove_expired(self._clock())
            return len(self._records)
