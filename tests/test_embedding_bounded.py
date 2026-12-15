"""Batching, concurrency, validation, and retry tests for embeddings."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from app.embeddings import (
    BoundedEmbeddingProvider,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingTransportError,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _Probe(EmbeddingProvider):
    def __init__(
        self,
        behavior: Callable[[EmbeddingRequest], Awaitable[EmbeddingResponse]],
    ) -> None:
        self.behavior = behavior
        self.requests: list[EmbeddingRequest] = []
        self.closed = 0

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.requests.append(request)
        return await self.behavior(request)

    async def close(self) -> None:
        self.closed += 1


@pytest.mark.anyio
async def test_bounded_provider_batches_and_preserves_source_order() -> None:
    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse([[float(int(text)), 1.0] for text in request.texts])

    probe = _Probe(behavior)
    provider = BoundedEmbeddingProvider(
        probe,
        batch_size=2,
        max_concurrency=2,
        expected_dimension=2,
        normalization="none",
    )

    response = await provider.embed(EmbeddingRequest(["1", "2", "3", "4", "5"]))

    assert [request.texts for request in probe.requests] == [
        ["1", "2"],
        ["3", "4"],
        ["5"],
    ]
    assert response.embeddings == [
        [1.0, 1.0],
        [2.0, 1.0],
        [3.0, 1.0],
        [4.0, 1.0],
        [5.0, 1.0],
    ]


@pytest.mark.anyio
async def test_bounded_provider_retries_only_retryable_failures() -> None:
    attempts = 0
    delays: list[float] = []

    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise EmbeddingTransportError("Embedding unavailable", retryable=True)
        return EmbeddingResponse([[1.0, 2.0]])

    async def sleeper(delay: float) -> None:
        delays.append(delay)

    provider = BoundedEmbeddingProvider(
        _Probe(behavior),
        batch_size=1,
        max_concurrency=1,
        expected_dimension=2,
        normalization="none",
        sleeper=sleeper,
    )

    assert (await provider.embed(EmbeddingRequest(["text"]))).embeddings == [[1.0, 2.0]]
    assert attempts == 3
    assert delays == [0.25, 0.5]


@pytest.mark.anyio
async def test_bounded_provider_does_not_retry_deterministic_failure() -> None:
    attempts = 0

    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        nonlocal attempts
        attempts += 1
        raise EmbeddingTransportError("Invalid request", retryable=False)

    provider = BoundedEmbeddingProvider(
        _Probe(behavior),
        batch_size=1,
        max_concurrency=1,
        expected_dimension=2,
        normalization="none",
    )

    with pytest.raises(EmbeddingError):
        await provider.embed(EmbeddingRequest(["text"]))
    assert attempts == 1


@pytest.mark.anyio
async def test_bounded_provider_enforces_global_concurrency() -> None:
    active = 0
    maximum = 0

    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0)
        active -= 1
        return EmbeddingResponse([[1.0, 2.0] for _ in request.texts])

    provider = BoundedEmbeddingProvider(
        _Probe(behavior),
        batch_size=1,
        max_concurrency=2,
        expected_dimension=2,
        normalization="none",
    )
    await asyncio.gather(
        provider.embed(EmbeddingRequest(["a", "b", "c"])),
        provider.embed(EmbeddingRequest(["d", "e", "f"])),
    )

    assert maximum == 2


@pytest.mark.anyio
async def test_bounded_provider_times_out_waiting_for_concurrency_slot() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        entered.set()
        await release.wait()
        return EmbeddingResponse([[1.0, 2.0]])

    provider = BoundedEmbeddingProvider(
        _Probe(behavior),
        batch_size=1,
        max_concurrency=1,
        expected_dimension=2,
        normalization="none",
        acquisition_timeout=0.01,
        max_attempts=1,
    )
    first = asyncio.create_task(provider.embed(EmbeddingRequest(["first"])))
    await entered.wait()
    try:
        with pytest.raises(EmbeddingTransportError, match="request failed"):
            await provider.embed(EmbeddingRequest(["second"]))
    finally:
        release.set()
        await first


@pytest.mark.anyio
@pytest.mark.parametrize(
    "embeddings",
    [
        [],
        [[1.0, 2.0], [2.0, 3.0]],
        [[1.0]],
        [[float("nan"), 1.0]],
        [[0.0, 0.0]],
    ],
)
async def test_bounded_provider_rejects_invalid_output(
    embeddings: list[list[float]],
) -> None:
    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        response = object.__new__(EmbeddingResponse)
        object.__setattr__(response, "embeddings", embeddings)
        return response

    provider = BoundedEmbeddingProvider(
        _Probe(behavior),
        batch_size=1,
        max_concurrency=1,
        expected_dimension=2,
        normalization="none",
    )
    with pytest.raises(EmbeddingError):
        await provider.embed(EmbeddingRequest(["text"]))


@pytest.mark.anyio
async def test_bounded_provider_normalizes_and_closes_once() -> None:
    async def behavior(request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse([[3.0, 4.0]])

    probe = _Probe(behavior)
    provider = BoundedEmbeddingProvider(
        probe,
        batch_size=1,
        max_concurrency=1,
        expected_dimension=2,
        normalization="l2",
    )
    assert (await provider.embed(EmbeddingRequest(["text"]))).embeddings == [[0.6, 0.8]]
    await provider.close()
    await provider.close()
    assert probe.closed == 1
