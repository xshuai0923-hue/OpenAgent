"""Bounded batching, concurrency, normalization, and retry policy."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import Literal

from app.embeddings.base import EmbeddingProvider
from app.embeddings.exceptions import EmbeddingError, EmbeddingTransportError
from app.embeddings.models import EmbeddingRequest, EmbeddingResponse


class BoundedEmbeddingProvider(EmbeddingProvider):
    """Apply one application-scoped safety policy to an embedding transport."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        batch_size: int,
        max_concurrency: int,
        expected_dimension: int,
        normalization: Literal["none", "l2"],
        acquisition_timeout: float = 30.0,
        max_attempts: int = 3,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not 1 <= batch_size <= 2048:
            raise EmbeddingError("Embedding batch size is invalid")
        if not 1 <= max_concurrency <= 16:
            raise EmbeddingError("Embedding concurrency is invalid")
        if not 1 <= expected_dimension <= 8192:
            raise EmbeddingError("Embedding dimension is invalid")
        if normalization not in {"none", "l2"}:
            raise EmbeddingError("Embedding normalization is invalid")
        if not math.isfinite(acquisition_timeout) or acquisition_timeout <= 0:
            raise EmbeddingError("Embedding acquisition timeout is invalid")
        if not 1 <= max_attempts <= 3:
            raise EmbeddingError("Embedding retry count is invalid")
        self._provider = provider
        self._batch_size = batch_size
        self._max_concurrency = max_concurrency
        self._expected_dimension = expected_dimension
        self._normalization = normalization
        self._acquisition_timeout = acquisition_timeout
        self._max_attempts = max_attempts
        self._sleeper = sleeper
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._closed = False
        self._close_lock = asyncio.Lock()

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        if self._closed:
            raise EmbeddingError("Embedding provider is closed")
        batches = [
            request.texts[index : index + self._batch_size]
            for index in range(0, len(request.texts), self._batch_size)
        ]
        embeddings: list[list[float]] = []
        for start in range(0, len(batches), self._max_concurrency):
            window = batches[start : start + self._max_concurrency]
            responses = await asyncio.gather(
                *(self._embed_batch(batch) for batch in window)
            )
            for response in responses:
                embeddings.extend(response)
        if len(embeddings) != len(request.texts):
            raise EmbeddingError("Embedding response count does not match request")
        return EmbeddingResponse(embeddings=embeddings)

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        delay = 0.25
        for attempt in range(1, self._max_attempts + 1):
            try:
                try:
                    await asyncio.wait_for(
                        self._semaphore.acquire(),
                        timeout=self._acquisition_timeout,
                    )
                except TimeoutError as error:
                    raise EmbeddingTransportError(
                        "Embedding concurrency limit timed out", retryable=True
                    ) from error
                try:
                    response = await self._provider.embed(EmbeddingRequest(texts))
                finally:
                    self._semaphore.release()
                return self._validate(response.embeddings, len(texts))
            except EmbeddingTransportError as error:
                if not error.retryable or attempt >= self._max_attempts:
                    raise EmbeddingTransportError(
                        "Embedding request failed", retryable=False
                    ) from error
                await self._sleeper(delay)
                delay = min(delay * 2, 2.0)
            except EmbeddingError:
                raise
        raise AssertionError("Embedding retry loop exhausted unexpectedly")

    def _validate(
        self,
        embeddings: list[list[float]],
        expected_count: int,
    ) -> list[list[float]]:
        if len(embeddings) != expected_count:
            raise EmbeddingError("Embedding response count does not match request")
        normalized: list[list[float]] = []
        for embedding in embeddings:
            if len(embedding) != self._expected_dimension:
                raise EmbeddingError("Embedding dimensions do not match")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in embedding
            ):
                raise EmbeddingError("Embedding vector is invalid")
            vector = [float(value) for value in embedding]
            magnitude = math.sqrt(sum(value * value for value in vector))
            if magnitude == 0:
                raise EmbeddingError("Embedding vector is invalid")
            if self._normalization == "l2":
                vector = [value / magnitude for value in vector]
            normalized.append(vector)
        return normalized

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self._provider, "close", None)
            if close is not None:
                await close()
