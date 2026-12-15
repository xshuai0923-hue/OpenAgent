"""OpenAI-compatible embedding provider implementation."""

import math
from typing import Any

import httpx

from app.embeddings.base import EmbeddingProvider
from app.embeddings.config import EmbeddingProviderConfig
from app.embeddings.exceptions import EmbeddingError, EmbeddingTransportError
from app.embeddings.models import EmbeddingRequest, EmbeddingResponse


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Create embeddings through an OpenAI-compatible HTTP API."""

    def __init__(
        self,
        config: EmbeddingProviderConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize the provider and take ownership of its HTTP client."""
        self._config = config
        self._client = client if client is not None else httpx.AsyncClient()

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Request embeddings and return vectors in response order."""
        if len(request.texts) > self._config.max_batch_size:
            raise EmbeddingError("Embedding request exceeds batch limit")
        url = f"{self._config.base_url.rstrip('/')}/embeddings"
        payload = {"model": self._config.model, "input": request.texts}

        try:
            response = await self._client.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {self._config.api_key}"},
                timeout=self._config.timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise EmbeddingTransportError(
                "Embedding request timed out", retryable=True
            ) from error
        except httpx.HTTPStatusError as error:
            raise EmbeddingTransportError(
                "Embedding provider returned an HTTP error",
                retryable=error.response.status_code in {500, 502, 503, 504},
            ) from error
        except httpx.RequestError as error:
            raise EmbeddingTransportError(
                "Embedding provider connection failed", retryable=True
            ) from error

        try:
            data: Any = response.json()
            raw_embeddings = data["data"]
        except (KeyError, TypeError, ValueError) as error:
            raise EmbeddingError(
                "Embedding provider returned an invalid response"
            ) from error

        if not isinstance(raw_embeddings, list):
            raise EmbeddingError("Embedding provider returned an invalid response")
        if len(raw_embeddings) != len(request.texts):
            raise EmbeddingError("Embedding response count does not match request")

        embeddings: list[list[float]] = []
        dimension: int | None = None
        for item in raw_embeddings:
            if not isinstance(item, dict):
                raise EmbeddingError("Embedding provider returned an invalid response")
            embedding = item.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise EmbeddingError("Embedding provider returned an invalid response")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in embedding
            ):
                raise EmbeddingError("Embedding provider returned an invalid response")
            if dimension is None:
                dimension = len(embedding)
            elif len(embedding) != dimension:
                raise EmbeddingError("Embedding provider returned an invalid response")
            embeddings.append([float(value) for value in embedding])

        return EmbeddingResponse(embeddings=embeddings)

    async def close(self) -> None:
        """Close the owned HTTP client and release its resources."""
        await self._client.aclose()
