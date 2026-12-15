"""Persistence tests for the bounded SQLite vector-store adapter."""

import sqlite3
from pathlib import Path

import pytest

from app.documents import Chunk
from app.knowledge import (
    EmbeddingFingerprint,
    IndexRebuildInProgressError,
    KnowledgeBusyError,
    KnowledgeDocument,
    KnowledgeLimits,
    StoredKnowledgeChunk,
)
from app.vectorstores import SQLiteVectorStore, VectorStoreError
from app.vectorstores.exceptions import (
    VectorStoreIndexRebuildInProgressError,
    VectorStoreIndexRebuildRequiredError,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _fingerprint() -> EmbeddingFingerprint:
    return EmbeddingFingerprint("test", "model", 2, "none", 1)


@pytest.mark.anyio
async def test_index_survives_close_and_reopen(tmp_path: Path) -> None:
    database = tmp_path / "knowledge.sqlite3"
    limits = KnowledgeLimits()
    store = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=limits,
    )
    document = KnowledgeDocument.pending(
        document_id="doc-1",
        filename="notes.txt",
        content_hash="a" * 64,
        source_size_bytes=7,
    )
    await store.begin_document(document)
    await store.mark_document_indexing("doc-1")
    await store.complete_document(
        "doc-1",
        [
            StoredKnowledgeChunk(
                document_id="doc-1",
                chunk_id="chunk-1",
                chunk=Chunk(content="content", source=Path("notes.txt"), index=0),
                content_hash="a" * 64,
                embedding=[1.0, 0.0],
            )
        ],
        _fingerprint(),
    )
    await store.close()

    reopened = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=limits,
    )
    try:
        results = await reopened.search([1.0, 0.0], top_k=1)
        assert len(results) == 1
        assert results[0].chunk.content == "content"
        assert results[0].score == pytest.approx(1.0)
    finally:
        await reopened.close()


@pytest.mark.anyio
async def test_delete_document_removes_every_chunk(tmp_path: Path) -> None:
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    document = KnowledgeDocument.pending(
        document_id="doc-1",
        filename="notes.txt",
        content_hash="b" * 64,
        source_size_bytes=7,
    )
    await store.begin_document(document)
    await store.mark_document_indexing("doc-1")
    await store.complete_document(
        "doc-1",
        [
            StoredKnowledgeChunk(
                document_id="doc-1",
                chunk_id="chunk-1",
                chunk=Chunk(content="content", source=Path("notes.txt"), index=0),
                content_hash="b" * 64,
                embedding=[1.0, 0.0],
            )
        ],
        _fingerprint(),
    )
    try:
        assert await store.delete_document("doc-1") is True
        assert await store.delete_document("doc-1") is False
        assert await store.search([1.0, 0.0], top_k=1) == []
    finally:
        await store.close()


@pytest.mark.anyio
async def test_fingerprint_mismatch_rejects_search_even_when_dimension_matches(
    tmp_path: Path,
) -> None:
    database = tmp_path / "knowledge.sqlite3"
    original = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    await original.close()
    changed = EmbeddingFingerprint("test", "different-model", 2, "none", 1)
    reopened = await SQLiteVectorStore.open(
        database,
        fingerprint=changed,
        limits=KnowledgeLimits(),
    )
    try:
        status = await reopened.get_index_status()
        assert status.rebuild_required is True
        with pytest.raises(VectorStoreIndexRebuildRequiredError):
            await reopened.search([1.0, 0.0], top_k=1)
    finally:
        await reopened.close()


@pytest.mark.anyio
async def test_schema_is_created_and_reopens_at_supported_version(
    tmp_path: Path,
) -> None:
    database = tmp_path / "knowledge.sqlite3"
    store = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    await store.close()
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='documents_status_idx'"
        ).fetchone() == (1,)


@pytest.mark.anyio
async def test_newer_schema_version_is_rejected_without_reset(tmp_path: Path) -> None:
    database = tmp_path / "knowledge.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA user_version = 999")

    with pytest.raises(VectorStoreError, match="Unsupported"):
        await SQLiteVectorStore.open(
            database,
            fingerprint=_fingerprint(),
            limits=KnowledgeLimits(),
        )
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999


@pytest.mark.anyio
async def test_failed_migration_rolls_back_previous_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "knowledge.sqlite3"
    store = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    await store.close()
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX documents_status_idx")
        connection.execute("PRAGMA user_version = 1")

    original = SQLiteVectorStore._migration_statements

    def broken(source: int, target: int) -> tuple[str, ...]:
        if (source, target) == (1, 2):
            return ("CREATE TABLE migration_probe(value TEXT)", "INVALID SQL")
        return original(source, target)

    monkeypatch.setattr(
        SQLiteVectorStore, "_migration_statements", staticmethod(broken)
    )
    with pytest.raises(VectorStoreError, match="migration failed"):
        await SQLiteVectorStore.open(
            database,
            fingerprint=_fingerprint(),
            limits=KnowledgeLimits(),
        )
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name='migration_probe'"
            ).fetchone()
            is None
        )


@pytest.mark.anyio
async def test_rebuild_keeps_compatible_active_index_and_blocks_mutations(
    tmp_path: Path,
) -> None:
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    generation_id = await store.start_rebuild(_fingerprint())
    await store.mark_rebuild_indexing(generation_id)
    try:
        assert await store.search([1.0, 0.0], top_k=1) == []
        with pytest.raises(IndexRebuildInProgressError):
            await store.begin_document(
                KnowledgeDocument.pending(
                    document_id="blocked",
                    filename="blocked.txt",
                    content_hash="c" * 64,
                    source_size_bytes=1,
                )
            )
        with pytest.raises(IndexRebuildInProgressError):
            await store.start_rebuild(_fingerprint())
        await store.fail_rebuild(generation_id, "rebuild_failed")
        assert await store.search([1.0, 0.0], top_k=1) == []
        status = await store.get_index_status()
        assert status.last_failure_code == "rebuild_failed"
    finally:
        await store.close()


@pytest.mark.anyio
async def test_rebuild_without_compatible_active_index_is_temporarily_unavailable(
    tmp_path: Path,
) -> None:
    database = tmp_path / "knowledge.sqlite3"
    initial = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    await initial.close()
    changed = EmbeddingFingerprint("test", "new-model", 2, "none", 1)
    store = await SQLiteVectorStore.open(
        database,
        fingerprint=changed,
        limits=KnowledgeLimits(),
    )
    generation_id = await store.start_rebuild(changed)
    try:
        with pytest.raises(VectorStoreIndexRebuildInProgressError):
            await store.search([1.0, 0.0], top_k=1)
    finally:
        await store.fail_rebuild(generation_id, "rebuild_failed")
        await store.close()


@pytest.mark.anyio
async def test_interrupted_rebuild_is_recovered_without_replacing_active_index(
    tmp_path: Path,
) -> None:
    database = tmp_path / "knowledge.sqlite3"
    store = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    generation_id = await store.start_rebuild(_fingerprint())
    await store.mark_rebuild_indexing(generation_id)
    await store.close()

    reopened = await SQLiteVectorStore.open(
        database,
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    try:
        status = await reopened.get_index_status()
        assert status.rebuilding_generation is None
        assert status.last_failure_code == "rebuild_interrupted"
        assert await reopened.search([1.0, 0.0], top_k=1) == []
    finally:
        await reopened.close()


@pytest.mark.anyio
async def test_rebuild_start_is_rejected_while_document_ingestion_is_active(
    tmp_path: Path,
) -> None:
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=_fingerprint(),
        limits=KnowledgeLimits(),
    )
    document = KnowledgeDocument.pending(
        document_id="pending",
        filename="pending.txt",
        content_hash="d" * 64,
        source_size_bytes=1,
    )
    await store.begin_document(document)
    try:
        with pytest.raises(KnowledgeBusyError):
            await store.start_rebuild(_fingerprint())
        await store.fail_document("pending", "index_write_failed")
        generation_id = await store.start_rebuild(_fingerprint())
        await store.fail_rebuild(generation_id, "rebuild_failed")
    finally:
        await store.close()
