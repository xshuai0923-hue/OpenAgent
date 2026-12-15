"""Negative security tests for the HTTP Authentication Boundary."""

import base64
import hashlib

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.authentication import (
    _AuthenticationService,
    _CredentialVerifier,
    _OriginPolicy,
    _ProofThrottle,
    _SessionStore,
)
from app.transport.http.authentication import _HttpAuthenticationBoundary
from app.transport.http.router import _router

_ORIGIN = "http://127.0.0.1:8000"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _credential() -> str:
    return base64.urlsafe_b64encode(b"s" * 32).rstrip(b"=").decode()


def _boundary() -> _HttpAuthenticationBoundary:
    credential = _credential()
    digest = hashlib.sha256(credential.encode()).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return _HttpAuthenticationBoundary(
        _AuthenticationService(
            _CredentialVerifier.from_encoded(f"v1$sha256${encoded}"),
            _ProofThrottle(minimum_failure_seconds=0),
            _SessionStore(),
        ),
        _OriginPolicy.from_value(_ORIGIN),
    )


def _app(boundary: _HttpAuthenticationBoundary) -> FastAPI:
    application = FastAPI()
    application.state._http_authentication = boundary
    application.include_router(_router)
    return application


@pytest.mark.anyio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"origin": "null"},
        {"origin": "https://attacker.invalid"},
        {"origin": _ORIGIN, "sec-fetch-site": "cross-site"},
        {"origin": _ORIGIN, "sec-fetch-site": "same-site"},
        {"origin": _ORIGIN, "sec-fetch-site": "none"},
    ],
)
async def test_untrusted_origin_evidence_is_rejected_before_proof(
    headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = _boundary()
    proof_calls = 0

    async def fail_if_proof_runs(*args: object, **kwargs: object) -> str | None:
        nonlocal proof_calls
        proof_calls += 1
        raise AssertionError("proof must not run before CSRF validation")

    monkeypatch.setattr(boundary._service, "establish", fail_if_proof_runs)
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary)),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=headers,
        )

    assert response.status_code == 403
    assert response.json() == {
        "error": {"code": "request_rejected", "message": "Request rejected"}
    }
    assert proof_calls == 0
    assert "set-cookie" not in response.headers
    await boundary.close()


@pytest.mark.anyio
async def test_authentication_service_failure_hides_exception_and_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = _boundary()
    secret = _credential()

    async def fail(*args: object, **kwargs: object) -> str | None:
        raise RuntimeError(f"verifier={secret}; provider detail")

    monkeypatch.setattr(boundary._service, "establish", fail)
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary)),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/auth/session",
            json={"credential": secret},
            headers={"origin": _ORIGIN, "sec-fetch-site": "same-origin"},
        )

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "authentication_service_failure",
            "message": "Authentication service failure",
        }
    }
    assert secret not in response.text
    assert "provider" not in response.text.lower()
    assert "traceback" not in response.text.lower()
    assert "set-cookie" not in response.headers
    await boundary.close()


@pytest.mark.anyio
async def test_session_store_retains_digest_not_raw_cookie_reference() -> None:
    store = _SessionStore()
    identity = _CredentialVerifier.from_encoded(
        "v1$sha256$"
        + base64.urlsafe_b64encode(hashlib.sha256(_credential().encode()).digest())
        .rstrip(b"=")
        .decode()
    ).verify(_credential())
    assert identity is not None

    reference = await store.create(identity)

    assert "reference" not in store.__dict__
    assert all(isinstance(key, bytes) for key in store._records)
    assert reference not in repr(store.__dict__)
