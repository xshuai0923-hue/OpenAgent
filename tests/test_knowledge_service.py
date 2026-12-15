"""Focused tests for storage-neutral knowledge ingestion."""

import sqlite3
from pathlib import Path

import pytest

from app.embeddings import EmbeddingProvider, EmbeddingRequest, EmbeddingResponse
from app.knowledge import (
    DocumentTooComplexError,
    DuplicateDocumentError,
    EmbeddingFingerprint,
    KnowledgeCapacityError,
    KnowledgeError,
    KnowledgeLimits,
    KnowledgeService,
)
from app.vectorstores import SQLiteVectorStore
from app.vectorstores.exceptions import VectorStoreIndexRebuildRequiredError


class _EmbeddingProbe(EmbeddingProvider):
    def __init__(self) -> None:
        self.requests: list[EmbeddingRequest] = []

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.requests.append(request)
        return EmbeddingResponse(
            embeddings=[
                [float(len(text)), float(sum(map(ord, text)) % 97 + 1)]
                for text in request.texts
            ]
        )


class _FixedEmbedding(EmbeddingProvider):
    def __init__(self, embeddings: list[list[float]]) -> None:
        self._embeddings = embeddings

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse(self._embeddings)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _fingerprint() -> EmbeddingFingerprint:
    return EmbeddingFingerprint(
        provider="test",
        model="test-model",
        dimension=2,
        normalization="none",
        index_version=1,
    )


@pytest.mark.anyio
async def test_ingest_chunks_embeds_and_persists_document(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / "opaque-upload"
    staged.write_text("abcdefghij", encoding="utf-8")
    provider = _EmbeddingProbe()
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    service = KnowledgeService(
        store=store,
        embedding_provider=provider,
        staging_root=staging,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    try:
        result = await service.ingest(
            staged_path=staged,
            source_name="notes.txt",
            chunk_size=4,
            chunk_overlap=1,
        )

        assert result.filename == "notes.txt"
        assert result.chunk_count == 3
        assert result.status == "ready"
        assert [request.texts for request in provider.requests] == [
            ["abcd", "defg", "ghij"]
        ]
        documents = await service.list_documents()
        assert len(documents) == 1
        assert documents[0].document_id == result.document_id
        assert documents[0].status == "ready"
    finally:
        await store.close()


@pytest.mark.anyio
async def test_search_returns_storage_neutral_match_metadata(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / "opaque-upload"
    staged.write_text("knowledge", encoding="utf-8")
    provider = _EmbeddingProbe()
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    service = KnowledgeService(
        store=store,
        embedding_provider=provider,
        staging_root=staging,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    try:
        ingested = await service.ingest(
            staged_path=staged,
            source_name="notes.txt",
        )
        matches = await service.search(query="knowledge", top_k=1)

        assert len(matches) == 1
        assert matches[0].document_id == ingested.document_id
        assert matches[0].content == "knowledge"
        assert matches[0].source_name == "notes.txt"
        assert matches[0].chunk_index == 0
        assert matches[0].score == pytest.approx(1.0)
    finally:
        await store.close()


@pytest.mark.anyio
async def test_document_and_chunk_capacity_boundaries_are_stable(
    tmp_path: Path,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    first = staging / "first"
    second = staging / "second"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    limits = KnowledgeLimits(max_documents=1, max_chunks_per_document=1)
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=limits,
    )
    service = KnowledgeService(
        store=store,
        embedding_provider=_EmbeddingProbe(),
        staging_root=staging,
        fingerprint=_fingerprint(),
        limits=limits,
    )
    try:
        await service.ingest(staged_path=first, source_name="first.txt")
        with pytest.raises(KnowledgeCapacityError):
            await service.ingest(staged_path=second, source_name="second.txt")
        third = staging / "third"
        third.write_text("abcdefgh", encoding="utf-8")
        with pytest.raises(DocumentTooComplexError):
            await service.ingest(
                staged_path=third,
                source_name="third.txt",
                chunk_size=4,
                chunk_overlap=0,
            )
    finally:
        await store.close()


@pytest.mark.anyio
async def test_successful_rebuild_switches_to_new_fingerprint(
    tmp_path: Path,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / "upload"
    staged.write_text("rebuild me", encoding="utf-8")
    database = tmp_path / "knowledge.sqlite3"
    original = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    original_service = KnowledgeService(
        store=original,
        embedding_provider=_EmbeddingProbe(),
        staging_root=staging,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    await original_service.ingest(staged_path=staged, source_name="notes.txt")
    await original.close()

    changed = EmbeddingFingerprint("test", "new-model", 2, "none", 1)
    reopened = await SQLiteVectorStore.open(
        database,
        fingerprint=changed,
        limits=KnowledgeLimits(),
    )
    service = KnowledgeService(
        store=reopened,
        embedding_provider=_EmbeddingProbe(),
        staging_root=staging,
        fingerprint=changed,
        limits=KnowledgeLimits(),
    )
    try:
        result = await service.rebuild_index()
        assert result.status == "pending"
        await service.wait_for_rebuild()
        status = await service.get_index_status()
        assert status.state == "ready"
        assert status.rebuild_required is False
        assert status.active_fingerprint == changed
        assert len(await service.search(query="rebuild me", top_k=1)) == 1
    finally:
        await service.close()
        await reopened.close()
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM index_generations").fetchone()[0]
            == 1
        )
        assert (
            connection.execute("SELECT COUNT(*) FROM vector_entries").fetchone()[0] == 1
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("embeddings", "failure_code"),
    [([], "embedding_invalid_response"), ([[1.0]], "embedding_invalid_response")],
)
async def test_invalid_embedding_response_marks_safe_failed_state(
    tmp_path: Path,
    embeddings: list[list[float]],
    failure_code: str,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / "upload"
    staged.write_text("content", encoding="utf-8")
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    service = KnowledgeService(
        store=store,
        embedding_provider=_FixedEmbedding(embeddings),
        staging_root=staging,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    try:
        with pytest.raises(KnowledgeError):
            await service.ingest(staged_path=staged, source_name="facts.txt")
        documents = await service.list_documents()
        assert documents[0].status == "failed"
        assert documents[0].failure_code == failure_code
    finally:
        await store.close()


@pytest.mark.anyio
async def test_duplicate_content_and_index_failure_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    first = staging / "first"
    duplicate = staging / "duplicate"
    first.write_text("same content", encoding="utf-8")
    duplicate.write_text("same content", encoding="utf-8")
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    service = KnowledgeService(
        store=store,
        embedding_provider=_EmbeddingProbe(),
        staging_root=staging,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    try:
        await service.ingest(staged_path=first, source_name="first.txt")
        with pytest.raises(DuplicateDocumentError):
            await service.ingest(staged_path=duplicate, source_name="duplicate.txt")

        broken = staging / "broken"
        broken.write_text("different content", encoding="utf-8")

        async def fail_write(*args, **kwargs) -> None:
            raise RuntimeError("sensitive database detail")

        monkeypatch.setattr(store, "complete_document", fail_write)
        with pytest.raises(KnowledgeError, match="Knowledge operation failed"):
            await service.ingest(staged_path=broken, source_name="broken.txt")
        documents = await service.list_documents()
        failed = next(item for item in documents if item.filename == "broken.txt")
        assert failed.status == "failed"
        assert failed.failure_code == "index_write_failed"
        assert await store.search([1.0, 1.0], top_k=10) != []
    finally:
        await store.close()


@pytest.mark.anyio
async def test_search_checks_fingerprint_before_calling_embedding(
    tmp_path: Path,
) -> None:
    database = tmp_path / "knowledge.sqlite3"
    initial = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    await initial.close()
    changed = EmbeddingFingerprint("test", "changed", 2, "none", 1)
    reopened = await SQLiteVectorStore.open(
        database,
        fingerprint=changed,
        limits=KnowledgeLimits(),
    )
    provider = _EmbeddingProbe()
    service = KnowledgeService(
        store=reopened,
        embedding_provider=provider,
        staging_root=tmp_path,
        fingerprint=changed,
        limits=KnowledgeLimits(),
    )
    try:
        with pytest.raises(VectorStoreIndexRebuildRequiredError):
            await service.search(query="question", top_k=1)
        assert provider.requests == []
    finally:
        await reopened.close()
