"""Local Operator Authentication orchestration."""

from .store import _SessionStore
from .throttle import _ProofThrottle
from .verifier import _CredentialVerifier

__all__: tuple[str, ...] = ()


class _AuthenticationService:
    """Join proof verification to server-managed Session authority."""

    def __init__(
        self,
        verifier: _CredentialVerifier,
        throttle: _ProofThrottle,
        store: _SessionStore,
    ) -> None:
        self._verifier = verifier
        self._throttle = throttle
        self._store = store

    async def establish(
        self,
        credential: str,
        *,
        replace_reference: str | None = None,
    ) -> str | None:
        identity = None
        credential_has_valid_shape = self._verifier.accepts_shape(credential)

        def verify() -> bool:
            nonlocal identity
            identity = self._verifier.verify(credential)
            return identity is not None

        if (
            not await self._throttle.verify(
                verify,
                count_failure=credential_has_valid_shape,
            )
            or identity is None
        ):
            return None
        return await self._store.create(
            identity,
            replace_reference=replace_reference,
        )

    async def is_active(self, reference: str) -> bool:
        return await self._store.is_active(reference)

    async def invalidate(self, reference: str) -> None:
        await self._store.invalidate(reference)

    async def close(self) -> None:
        await self._store.clear()
        await self._throttle.clear()
