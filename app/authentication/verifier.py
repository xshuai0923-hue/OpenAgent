"""Local Operator credential verifier."""

import base64
import binascii
import hashlib
import hmac
import re
from dataclasses import dataclass, field

from .models import _VerifiedIdentity

__all__: tuple[str, ...] = ()

_BASE64URL = re.compile(r"^[A-Za-z0-9_-]+$")
_CREDENTIAL_LENGTH = 43
_DIGEST_LENGTH = 32


def _decode_base64url(value: str, expected_length: int) -> bytes:
    if not value or _BASE64URL.fullmatch(value) is None:
        raise ValueError("invalid base64url value")
    try:
        decoded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64url value") from exc
    if len(decoded) != expected_length:
        raise ValueError("invalid decoded length")
    encoded = base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii")
    if encoded != value:
        raise ValueError("non-canonical base64url value")
    return decoded


def _validate_verifier_format(value: str) -> None:
    """Validate the deployment verifier without exposing its material."""
    _parse_verifier(value)


def _parse_verifier(value: str) -> bytes:
    parts = value.split("$")
    if len(parts) != 3 or parts[0] != "v1" or parts[1] != "sha256":
        raise ValueError("invalid verifier format")
    return _decode_base64url(parts[2], _DIGEST_LENGTH)


@dataclass(frozen=True)
class _CredentialVerifier:
    """Verify one generated Local Operator credential."""

    _digest: bytes = field(repr=False)

    @classmethod
    def from_encoded(cls, value: str) -> "_CredentialVerifier":
        return cls(_digest=_parse_verifier(value))

    @staticmethod
    def accepts_shape(credential: str) -> bool:
        if len(credential) != _CREDENTIAL_LENGTH:
            return False
        try:
            _decode_base64url(credential, _DIGEST_LENGTH)
        except ValueError:
            return False
        return True

    def verify(self, credential: str) -> _VerifiedIdentity | None:
        if not self.accepts_shape(credential):
            return None
        submitted = hashlib.sha256(credential.encode("utf-8")).digest()
        if not hmac.compare_digest(submitted, self._digest):
            return None
        return _VerifiedIdentity()
