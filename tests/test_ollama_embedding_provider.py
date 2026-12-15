"""MockTransport coverage for the native Ollama embedding API."""

import json
from collections.abc import Callable

import httpx
import pytest

from app.embeddings import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingTransportError,
    OllamaEmbeddingProvider,
    OllamaEmbeddingProviderConfig,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _provider(
    handler: Callable[[httpx.Request], httpx.Response],
) -> OllamaEmbeddingProvider:
    return OllamaEmbeddingProvider(
        OllamaEmbeddingProviderConfig(
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text",
            timeout=3,
        ),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.anyio
async def test_ollama_uses_native_batch_contract_without_authorization() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://127.0.0.1:11434/api/embed"
        assert "authorization" not in request.headers
        assert json.loads(request.content) == {
            "model": "nomic-embed-text",
            "input": ["first", "second"],
        }
        return httpx.Response(200, json={"embeddings": [[1, 0], [0, 1]]})

    provider = _provider(handler)
    try:
        response = await provider.embed(EmbeddingRequest(["first", "second"]))
    finally:
        await provider.close()

    assert response.embeddings == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={"embeddings": []}),
        httpx.Response(200, json={"embeddings": [[True]]}),
        httpx.Response(200, json={"embeddings": [[1.0], [1.0]]}),
        httpx.Response(200, json={"embeddings": [[1.0], [1.0, 2.0]]}),
    ],
)
async def test_ollama_rejects_invalid_responses(response: httpx.Response) -> None:
    provider = _provider(
        lambda request: httpx.Response(
            response.status_code,
            content=response.content,
            headers=response.headers,
            request=request,
        )
    )
    try:
        with pytest.raises(EmbeddingError):
            await provider.embed(EmbeddingRequest(["one"]))
    finally:
        await provider.close()


@pytest.mark.anyio
@pytest.mark.parametrize(("status", "retryable"), [(400, False), (503, True)])
async def test_ollama_sanitizes_and_classifies_http_error(
    status: int, retryable: bool
) -> None:
    provider = _provider(lambda request: httpx.Response(status, request=request))
    try:
        with pytest.raises(EmbeddingTransportError, match="HTTP error") as captured:
            await provider.embed(EmbeddingRequest(["secret input"]))
    finally:
        await provider.close()
    assert "secret input" not in str(captured.value)
    assert captured.value.retryable is retryable


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["timeout", "network"])
async def test_ollama_classifies_retryable_transport_failures(kind: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if kind == "timeout":
            raise httpx.ReadTimeout("sensitive timeout", request=request)
        raise httpx.ConnectError("sensitive network", request=request)

    provider = _provider(handler)
    try:
        with pytest.raises(EmbeddingTransportError) as captured:
            await provider.embed(EmbeddingRequest(["secret input"]))
    finally:
        await provider.close()
    assert captured.value.retryable is True
    assert "sensitive" not in str(captured.value)
    assert "secret input" not in str(captured.value)
