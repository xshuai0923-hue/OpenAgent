"""Tests for the bounded no-credential Ollama Provider profile."""

from collections.abc import Callable

import httpx
import pytest

from app.providers.base import BaseProvider
from app.providers.exceptions import ProviderError
from app.providers.models import (
    GenerationRequest,
    GenerationResponse,
    Message,
    _NoCredentialProviderConfig,
)
from app.providers.ollama import OllamaProvider
from app.tools import ToolDefinition


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def provider_config() -> _NoCredentialProviderConfig:
    return _NoCredentialProviderConfig(
        base_url="http://127.0.0.1:11434/v1",
        model="local-model",
        timeout=10,
        tool_capability="unsupported",
    )


def create_provider(
    config: _NoCredentialProviderConfig,
    handler: Callable[[httpx.Request], httpx.Response],
) -> OllamaProvider:
    return OllamaProvider(config, transport=httpx.MockTransport(handler))


def generation_request() -> GenerationRequest:
    return GenerationRequest(messages=[Message(role="user", content="hello")])


@pytest.mark.anyio
async def test_generate_uses_tested_subset_without_authorization(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == "http://127.0.0.1:11434/v1/chat/completions"
        assert "Authorization" not in request.headers
        assert request.read() == (
            b'{"model":"local-model","messages":[{"role":"system",'
            b'"content":"Be concise"},{"role":"user","content":"hello"}],'
            b'"temperature":0.2,"max_tokens":64}'
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "world"}}]},
        )

    provider = create_provider(provider_config, handler)
    try:
        response = await provider.generate(
            GenerationRequest(
                messages=[
                    Message(role="system", content="Be concise"),
                    Message(role="user", content="hello"),
                ],
                temperature=0.2,
                max_tokens=64,
            )
        )
    finally:
        await provider.close()

    assert response == GenerationResponse(text="world")
    assert isinstance(provider, BaseProvider)


@pytest.mark.anyio
async def test_tool_request_is_rejected_before_transport(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    transport_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        return httpx.Response(200, request=request)

    provider = create_provider(provider_config, handler)
    try:
        with pytest.raises(ProviderError, match="does not support tool requests"):
            await provider.generate(
                GenerationRequest(
                    messages=[Message(role="user", content="hello")],
                    tools=(ToolDefinition(name="search", description="Search"),),
                )
            )
    finally:
        await provider.close()

    assert transport_calls == 0


@pytest.mark.anyio
async def test_tool_message_is_rejected_before_transport(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    transport_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        return httpx.Response(200, request=request)

    provider = create_provider(provider_config, handler)
    try:
        with pytest.raises(ProviderError, match="does not support tool messages"):
            await provider.generate(
                GenerationRequest(
                    messages=[
                        Message(
                            role="tool",
                            content="result",
                            tool_call_id="call_123",
                        )
                    ]
                )
            )
    finally:
        await provider.close()

    assert transport_calls == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response_kwargs",
    [
        {"content": b"not-json"},
        {"json": {}},
        {"json": {"choices": []}},
        {"json": {"choices": [{"message": {"content": None}}]}},
        {
            "json": {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_123",
                                    "function": {
                                        "name": "search",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        },
    ],
)
async def test_generate_rejects_unapproved_response_shapes(
    provider_config: _NoCredentialProviderConfig,
    response_kwargs: dict[str, object],
) -> None:
    provider = create_provider(
        provider_config,
        lambda request: httpx.Response(
            200,
            request=request,
            **response_kwargs,  # type: ignore[arg-type]
        ),
    )
    try:
        with pytest.raises(ProviderError, match="invalid response"):
            await provider.generate(generation_request())
    finally:
        await provider.close()


@pytest.mark.anyio
async def test_generate_sanitizes_timeout(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("raw local detail", request=request)

    provider = create_provider(provider_config, handler)
    try:
        with pytest.raises(ProviderError, match="timed out") as exc_info:
            await provider.generate(generation_request())
    finally:
        await provider.close()

    assert "raw local detail" not in str(exc_info.value)


@pytest.mark.anyio
async def test_generate_sanitizes_connection_failure(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("raw endpoint detail", request=request)

    provider = create_provider(provider_config, handler)
    try:
        with pytest.raises(ProviderError, match="connection failed") as exc_info:
            await provider.generate(generation_request())
    finally:
        await provider.close()

    assert "raw endpoint detail" not in str(exc_info.value)


@pytest.mark.anyio
async def test_generate_sanitizes_http_failure(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    provider = create_provider(
        provider_config,
        lambda request: httpx.Response(
            503,
            content=b"raw provider failure",
            request=request,
        ),
    )
    try:
        with pytest.raises(ProviderError, match="HTTP error") as exc_info:
            await provider.generate(generation_request())
    finally:
        await provider.close()

    assert "raw provider failure" not in str(exc_info.value)


@pytest.mark.anyio
async def test_close_releases_transport(
    provider_config: _NoCredentialProviderConfig,
) -> None:
    provider = create_provider(
        provider_config,
        lambda request: httpx.Response(200, request=request),
    )

    await provider.close()

    assert provider._client.is_closed
