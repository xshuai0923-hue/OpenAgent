"""Tests for bounded in-memory Authentication Sessions."""

import base64

import pytest

from app.authentication.models import _VerifiedIdentity
from app.authentication.store import _SessionCapacityError, _SessionStore


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _RandomBytes:
    def __init__(self) -> None:
        self.value = 0

    def __call__(self, length: int) -> bytes:
        self.value += 1
        return self.value.to_bytes(length, "big")


@pytest.mark.anyio
async def test_session_creation_lookup_expiry_and_invalidation() -> None:
    clock = _Clock()
    store = _SessionStore(
        clock=clock,
        random_bytes=_RandomBytes(),
        ttl_seconds=10,
    )
    reference = await store.create(_VerifiedIdentity())

    assert len(base64.urlsafe_b64decode(reference + "=")) == 32
    assert await store.is_active(reference)

    await store.invalidate(reference)
    assert not await store.is_active(reference)

    expiring = await store.create(_VerifiedIdentity())
    clock.now += 10
    assert not await store.is_active(expiring)
    assert await store.active_count() == 0


@pytest.mark.anyio
async def test_session_replacement_and_capacity_are_atomic() -> None:
    store = _SessionStore(
        random_bytes=_RandomBytes(),
        maximum_sessions=1,
    )
    first = await store.create(_VerifiedIdentity())

    with pytest.raises(_SessionCapacityError):
        await store.create(_VerifiedIdentity())
    assert await store.is_active(first)

    replacement = await store.create(
        _VerifiedIdentity(),
        replace_reference=first,
    )
    assert not await store.is_active(first)
    assert await store.is_active(replacement)


@pytest.mark.anyio
async def test_process_restart_invalidates_sessions_by_construction() -> None:
    random_bytes = _RandomBytes()
    first_store = _SessionStore(random_bytes=random_bytes)
    reference = await first_store.create(_VerifiedIdentity())

    restarted_store = _SessionStore(random_bytes=random_bytes)

    assert not await restarted_store.is_active(reference)
