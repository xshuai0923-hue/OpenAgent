"""Tests for the Local Operator credential verifier."""

import base64
import hashlib

import pytest

from app.authentication.verifier import (
    _CredentialVerifier,
    _validate_verifier_format,
)


def _credential_and_verifier() -> tuple[str, str]:
    credential = base64.urlsafe_b64encode(b"c" * 32).rstrip(b"=").decode()
    digest = hashlib.sha256(credential.encode()).digest()
    encoded_digest = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return credential, f"v1$sha256${encoded_digest}"


def test_verifier_accepts_exact_generated_credential() -> None:
    credential, encoded_verifier = _credential_and_verifier()
    verifier = _CredentialVerifier.from_encoded(encoded_verifier)

    identity = verifier.verify(credential)

    assert identity is not None
    assert identity.subject == "local_operator"
    assert credential not in repr(verifier)
    assert encoded_verifier not in repr(verifier)


@pytest.mark.parametrize(
    "credential",
    ["", "short", "!" * 43, "A" * 42, "A" * 44],
)
def test_verifier_rejects_invalid_or_mismatched_credential(credential: str) -> None:
    _, encoded_verifier = _credential_and_verifier()

    assert _CredentialVerifier.from_encoded(encoded_verifier).verify(credential) is None


@pytest.mark.parametrize(
    "encoded_verifier",
    ["", "v2$sha256$invalid", "v1$other$invalid", "v1$sha256$invalid"],
)
def test_verifier_format_validation_is_strict(encoded_verifier: str) -> None:
    with pytest.raises(ValueError, match="invalid"):
        _validate_verifier_format(encoded_verifier)
