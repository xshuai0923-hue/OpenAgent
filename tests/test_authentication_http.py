"""HTTP contract tests for Local Operator Authentication."""

import base64
import hashlib
from dataclasses import dataclass, field

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.adapters.runtime import _RuntimeAdapterInput, _RuntimeAdapterResult
from app.authentication import (
    _AuthenticationService,
    _CredentialVerifier,
    _OriginPolicy,
    _ProofThrottle,
    _SessionStore,
)
from app.transport.http.adapter import _HttpTransportAdapter
from app.transport.http.authentication import _HttpAuthenticationBoundary
from app.transport.http.router import _router

_ORIGIN = "http://127.0.0.1:8000"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _credential() -> str:
    return base64.urlsafe_b64encode(b"c" * 32).rstrip(b"=").decode()


def _verifier(credential: str) -> str:
    digest = hashlib.sha256(credential.encode()).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return f"v1$sha256${encoded}"


@dataclass
class _RuntimeProbe:
    calls: list[_RuntimeAdapterInput] = field(default_factory=list)
    failure: BaseException | None = None

    async def run(self, adapter_input: _RuntimeAdapterInput) -> _RuntimeAdapterResult:
        self.calls.append(adapter_input)
        if self.failure is not None:
            raise self.failure
        return _RuntimeAdapterResult(response="agent output")


def _authentication(
    *,
    clock=None,
) -> _HttpAuthenticationBoundary:
    credential = _credential()
    store_options = {} if clock is None else {"clock": clock}
    return _HttpAuthenticationBoundary(
        _AuthenticationService(
            _CredentialVerifier.from_encoded(_verifier(credential)),
            _ProofThrottle(minimum_failure_seconds=0),
            _SessionStore(**store_options),
        ),
        _OriginPolicy.from_value(_ORIGIN),
    )


def _app(
    authentication: _HttpAuthenticationBoundary,
    probe: _RuntimeProbe,
) -> FastAPI:
    application = FastAPI()
    application.state._http_authentication = authentication
    application.state._http_adapter = _HttpTransportAdapter(probe)  # type: ignore[arg-type]
    application.include_router(_router)
    return application


def _headers(*, origin: str = _ORIGIN) -> dict[str, str]:
    return {"origin": origin, "sec-fetch-site": "same-origin"}


@pytest.mark.anyio
async def test_capabilities_uses_authenticated_read_boundary() -> None:
    boundary = _authentication()
    application = _app(boundary, _RuntimeProbe())
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url=_ORIGIN
    ) as client:
        denied = await client.get("/capabilities")
        login = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )
        allowed = await client.get("/capabilities")

    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "authentication_required"
    assert login.status_code == 204
    assert allowed.status_code == 200
    assert allowed.json() == {"tools": {"enabled": False, "names": []}}
    await boundary.close()


@pytest.mark.anyio
async def test_session_establishment_sets_opaque_cookie_and_returns_204() -> None:
    boundary = _authentication()
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, probe)),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )

    assert response.status_code == 204
    assert response.content == b""
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("openagent_session=")
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie
    assert "Path=/" in cookie
    assert "Domain=" not in cookie
    assert "Max-Age=" not in cookie
    assert "Expires=" not in cookie
    assert "WWW-Authenticate" not in response.headers
    await boundary.close()


@pytest.mark.anyio
async def test_invalid_credential_returns_sanitized_403_without_challenge() -> None:
    boundary = _authentication()
    secret = "invalid-secret-sentinel"
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, _RuntimeProbe())),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/auth/session",
            json={"credential": secret},
            headers=_headers(),
        )

    assert response.status_code == 403
    assert response.json() == {
        "error": {
            "code": "authentication_failed",
            "message": "Authentication failed",
        }
    }
    assert secret not in response.text
    assert "WWW-Authenticate" not in response.headers
    assert "set-cookie" not in response.headers
    await boundary.close()


@pytest.mark.anyio
async def test_authentication_csrf_failure_returns_request_rejected() -> None:
    boundary = _authentication()
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, _RuntimeProbe())),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(origin="https://attacker.invalid"),
        )

    assert response.status_code == 403
    assert response.json() == {
        "error": {"code": "request_rejected", "message": "Request rejected"}
    }
    assert "set-cookie" not in response.headers
    assert "WWW-Authenticate" not in response.headers
    await boundary.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"json": {}},
        {"json": {"credential": None}},
        {"json": {"credential": ""}},
        {"json": {"credential": _credential(), "extra": True}},
        {"content": b'{"credential":', "headers": {"content-type": "application/json"}},
        {"content": b"credential", "headers": {"content-type": "text/plain"}},
    ],
)
async def test_invalid_authentication_wire_input_returns_exact_400(
    request_kwargs: dict[str, object],
) -> None:
    boundary = _authentication()
    headers = _headers()
    headers.update(request_kwargs.pop("headers", {}))  # type: ignore[arg-type]
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, _RuntimeProbe())),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/auth/session",
            headers=headers,
            **request_kwargs,
        )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "code": "invalid_authentication_request",
            "message": "Invalid authentication request",
        }
    }
    assert "set-cookie" not in response.headers
    await boundary.close()


@pytest.mark.anyio
async def test_missing_session_is_cleaned_and_runtime_is_not_called() -> None:
    boundary = _authentication()
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, probe)),
        base_url=_ORIGIN,
    ) as client:
        response = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(),
        )

    assert response.status_code == 403
    assert response.json() == {
        "error": {
            "code": "authentication_required",
            "message": "Authentication required",
        }
    }
    assert "openagent_session=" in response.headers["set-cookie"]
    assert "Max-Age=0" in response.headers["set-cookie"]
    assert "WWW-Authenticate" not in response.headers
    assert probe.calls == []
    await boundary.close()


@pytest.mark.anyio
async def test_csrf_is_rejected_before_session_lookup_without_cookie_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = _authentication()
    probe = _RuntimeProbe()
    lookup_calls = 0

    async def fail_if_session_is_read(reference: str) -> bool:
        nonlocal lookup_calls
        lookup_calls += 1
        raise AssertionError("session lookup must not occur before CSRF validation")

    monkeypatch.setattr(boundary._service, "is_active", fail_if_session_is_read)
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, probe)),
        base_url=_ORIGIN,
    ) as client:
        client.cookies.set("openagent_session", "x" * 43)
        response = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(origin="https://attacker.invalid"),
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "request_rejected"
    assert "set-cookie" not in response.headers
    assert lookup_calls == 0
    assert probe.calls == []
    await boundary.close()


@pytest.mark.anyio
async def test_authenticated_agent_request_preserves_runtime_input_contract() -> None:
    boundary = _authentication()
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, probe)),
        base_url=_ORIGIN,
    ) as client:
        login = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )
        response = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(),
        )

    assert login.status_code == 204
    assert response.status_code == 200
    assert response.json() == {"output": "agent output"}
    assert probe.calls == [
        _RuntimeAdapterInput(
            user_prompt="hello",
            system_prompt=None,
            enable_rag=False,
            enable_tools=False,
        )
    ]
    assert not hasattr(probe.calls[0], "identity")
    assert not hasattr(probe.calls[0], "session")
    await boundary.close()


@pytest.mark.anyio
async def test_expired_session_returns_authentication_required_and_cleanup() -> None:
    now = 0.0
    boundary = _authentication(clock=lambda: now)
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, probe)),
        base_url=_ORIGIN,
    ) as client:
        login = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )
        now = 28_801.0
        response = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(),
        )

    assert login.status_code == 204
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "authentication_required"
    assert "Max-Age=0" in response.headers["set-cookie"]
    assert probe.calls == []
    await boundary.close()


@pytest.mark.anyio
async def test_revoked_and_replaced_sessions_share_inactive_contract() -> None:
    boundary = _authentication()
    probe = _RuntimeProbe()
    application = _app(boundary, probe)
    async with AsyncClient(
        transport=ASGITransport(app=application),
        base_url=_ORIGIN,
    ) as client:
        first_login = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )
        first_reference = first_login.cookies["openagent_session"]
        second_login = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )
        second_reference = second_login.cookies["openagent_session"]

        client.cookies.set("openagent_session", first_reference)
        replaced = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(),
        )

        await boundary._service.invalidate(second_reference)
        client.cookies.set("openagent_session", second_reference)
        revoked = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(),
        )

    expected = {
        "error": {
            "code": "authentication_required",
            "message": "Authentication required",
        }
    }
    assert replaced.status_code == revoked.status_code == 403
    assert replaced.json() == revoked.json() == expected
    assert "Max-Age=0" in replaced.headers["set-cookie"]
    assert "Max-Age=0" in revoked.headers["set-cookie"]
    assert probe.calls == []
    await boundary.close()


@pytest.mark.anyio
async def test_adr_0025_failures_remain_exact_after_authentication() -> None:
    boundary = _authentication()
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(boundary, probe)),
        base_url=_ORIGIN,
    ) as client:
        login = await client.post(
            "/auth/session",
            json={"credential": _credential()},
            headers=_headers(),
        )
        invalid = await client.post(
            "/agent/run",
            json={},
            headers=_headers(),
        )
        probe.failure = RuntimeError("provider-secret-exception-sentinel")
        failed = await client.post(
            "/agent/run",
            json={"input": "hello"},
            headers=_headers(),
        )

    assert login.status_code == 204
    assert invalid.status_code == 400
    assert invalid.json() == {
        "error": {"code": "invalid_input", "message": "Invalid input"}
    }
    assert failed.status_code == 500
    assert failed.json() == {
        "error": {
            "code": "runtime_failure",
            "message": "Runtime execution failed",
        }
    }
    assert "provider-secret-exception-sentinel" not in failed.text
    await boundary.close()
