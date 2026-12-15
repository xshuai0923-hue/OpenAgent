"""Private HTTP Authentication Boundary."""

from http.cookies import SimpleCookie

from fastapi import Request
from starlette.responses import JSONResponse, Response

from app.authentication import _AuthenticationService, _OriginPolicy

from .authentication_models import _AuthenticationError, _AuthenticationErrorDetail

__all__: tuple[str, ...] = ()

_SESSION_COOKIE = "openagent_session"


def _authentication_error(
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    body = _AuthenticationError(
        error=_AuthenticationErrorDetail(code=code, message=message)
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _cookie_reference(request: Request) -> str | None:
    cookie_headers = request.headers.getlist("cookie")
    if not cookie_headers:
        return None
    occurrences = 0
    for header in cookie_headers:
        for pair in header.split(";"):
            name, separator, _ = pair.strip().partition("=")
            if separator and name == _SESSION_COOKIE:
                occurrences += 1
    if occurrences != 1:
        return None
    references: list[str] = []
    for header in cookie_headers:
        cookie = SimpleCookie()
        try:
            cookie.load(header)
        except Exception:
            return None
        if _SESSION_COOKIE in cookie:
            references.append(cookie[_SESSION_COOKIE].value)
    return references[0] if len(references) == 1 and references[0] else None


class _HttpAuthenticationBoundary:
    """Keep Authentication and framework types above the HTTP transport."""

    def __init__(
        self,
        service: _AuthenticationService,
        origin_policy: _OriginPolicy,
    ) -> None:
        self._service = service
        self._origin_policy = origin_policy

    def validate_csrf(self, request: Request) -> JSONResponse | None:
        if self._origin_policy.accepts(
            request.headers.getlist("origin"),
            request.headers.getlist("sec-fetch-site"),
        ):
            return None
        return _authentication_error(403, "request_rejected", "Request rejected")

    async def establish(self, request: Request, credential: str) -> Response:
        try:
            reference = await self._service.establish(
                credential,
                replace_reference=_cookie_reference(request),
            )
        except Exception:
            return _authentication_error(
                500,
                "authentication_service_failure",
                "Authentication service failure",
            )
        if reference is None:
            return _authentication_error(
                403,
                "authentication_failed",
                "Authentication failed",
            )
        response = Response(status_code=204)
        response.set_cookie(
            key=_SESSION_COOKIE,
            value=reference,
            path="/",
            secure=self._origin_policy.secure_cookie,
            httponly=True,
            samesite="strict",
        )
        return response

    async def enforce(self, request: Request) -> JSONResponse | None:
        csrf_error = self.validate_csrf(request)
        if csrf_error is not None:
            return csrf_error
        return await self.enforce_read(request)

    async def enforce_read(self, request: Request) -> JSONResponse | None:
        """Validate a session for a read-only route without a CSRF check."""
        reference = _cookie_reference(request)
        try:
            active = reference is not None and await self._service.is_active(reference)
        except Exception:
            return _authentication_error(
                500,
                "authentication_service_failure",
                "Authentication service failure",
            )
        if active:
            return None
        response = _authentication_error(
            403,
            "authentication_required",
            "Authentication required",
        )
        response.delete_cookie(
            key=_SESSION_COOKIE,
            path="/",
            secure=self._origin_policy.secure_cookie,
            httponly=True,
            samesite="strict",
        )
        return response

    async def close(self) -> None:
        await self._service.close()
