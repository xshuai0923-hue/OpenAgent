"""Native Ollama batch embedding provider."""

import math
from typing import Any

import httpx

from app.embeddings.base import EmbeddingProvider
from app.embeddings.config import OllamaEmbeddingProviderConfig
from app.embeddings.exceptions import EmbeddingError, EmbeddingTransportError
from app.embeddings.models import EmbeddingRequest, EmbeddingResponse


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        config: OllamaEmbeddingProviderConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._client = client if client is not None else httpx.AsyncClient()

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        if len(request.texts) > self._config.max_batch_size:
            raise EmbeddingError("Embedding request exceeds batch limit")
        try:
            response = await self._client.post(
                f"{self._config.base_url.rstrip('/')}/api/embed",
                json={"model": self._config.model, "input": request.texts},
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
            raw_embeddings = data["embeddings"]
        except (KeyError, TypeError, ValueError) as error:
            raise EmbeddingError(
                "Embedding provider returned an invalid response"
            ) from error
        return EmbeddingResponse(
            embeddings=self._validate(raw_embeddings, len(request.texts))
        )

    @staticmethod
    def _validate(raw: Any, count: int) -> list[list[float]]:
        if not isinstance(raw, list) or len(raw) != count:
            raise EmbeddingError("Embedding provider returned an invalid response")
        embeddings: list[list[float]] = []
        dimension: int | None = None
        for embedding in raw:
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
        return embeddings

    async def close(self) -> None:
        await self._client.aclose()
