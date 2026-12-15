"""Bounded single-process SQLite knowledge and vector-store adapter."""

import asyncio
import hashlib
import heapq
import json
import math
import sqlite3
from collections.abc import AsyncIterator, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.documents import Chunk
from app.knowledge import (
    DuplicateDocumentError,
    EmbeddingFingerprint,
    IndexRebuildInProgressError,
    IndexRebuildRequiredError,
    KnowledgeBusyError,
    KnowledgeCapacityError,
    KnowledgeDocument,
    KnowledgeIndexStatus,
    KnowledgeLimits,
    KnowledgeSearchMatch,
    KnowledgeStore,
    RebuildSourceChunk,
    StoredKnowledgeChunk,
)
from app.vectorstores.base import VectorStore
from app.vectorstores.exceptions import (
    VectorStoreError,
    VectorStoreIndexRebuildInProgressError,
    VectorStoreIndexRebuildRequiredError,
    VectorStoreUnavailableError,
)
from app.vectorstores.models import SearchResult, VectorRecord

_SCHEMA_VERSION = 2
_FETCH_PAGE_SIZE = 256


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _fingerprint_values(fingerprint: EmbeddingFingerprint) -> tuple[object, ...]:
    return (
        fingerprint.provider,
        fingerprint.model,
        fingerprint.dimension,
        fingerprint.normalization,
        fingerprint.index_version,
    )


def _row_fingerprint(row: sqlite3.Row) -> EmbeddingFingerprint:
    return EmbeddingFingerprint(
        provider=row["provider"],
        model=row["model"],
        dimension=row["dimension"],
        normalization=row["normalization"],
        index_version=row["index_version"],
    )


class SQLiteVectorStore(VectorStore, KnowledgeStore):
    """Persist a bounded exact vector index in one local SQLite database."""

    def __init__(
        self,
        database_path: Path,
        *,
        fingerprint: EmbeddingFingerprint,
        limits: KnowledgeLimits,
    ) -> None:
        self._database_path = database_path
        self._fingerprint = fingerprint
        self._limits = limits
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def open(
        cls,
        database_path: Path,
        *,
        fingerprint: EmbeddingFingerprint,
        limits: KnowledgeLimits,
    ) -> "SQLiteVectorStore":
        store = cls(database_path, fingerprint=fingerprint, limits=limits)
        await store._run(store._initialize_sync)
        return store

    async def _run(self, operation, *args):
        async with self._lock:
            if self._closed:
                raise VectorStoreError("Vector store is closed")
            return await asyncio.to_thread(operation, *args)

    def _connection_required(self) -> sqlite3.Connection:
        if self._connection is None:
            raise VectorStoreError("Vector store is not initialized")
        return self._connection

    def _initialize_sync(self) -> None:
        try:
            self._database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                self._database_path,
                check_same_thread=False,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            self._connection = connection
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > _SCHEMA_VERSION:
                raise VectorStoreError("Unsupported knowledge database version")
            while version < _SCHEMA_VERSION:
                self._apply_migration_sync(version, version + 1)
                version += 1
            self._validate_schema_sync()
            self._recover_interrupted_rebuild_sync()
            self._ensure_initial_generation_sync()
        except Exception:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            raise

    def _apply_migration_sync(self, source: int, target: int) -> None:
        connection = self._connection_required()
        statements = self._migration_statements(source, target)
        try:
            connection.execute("BEGIN IMMEDIATE")
            for statement in statements:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {target}")
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge database migration failed") from error

    @staticmethod
    def _migration_statements(source: int, target: int) -> tuple[str, ...]:
        if (source, target) == (0, 1):
            return (
                """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                source_size_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                status TEXT NOT NULL
                    CHECK(status IN ('pending','indexing','ready','failed')),
                failure_code TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
                """
            CREATE TABLE document_chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL
                    REFERENCES documents(document_id) ON DELETE CASCADE,
                content TEXT NOT NULL,
                source_name TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(document_id, chunk_index)
            )
            """,
                """
            CREATE TABLE index_generations (
                generation_id TEXT PRIMARY KEY,
                state TEXT NOT NULL
                    CHECK(state IN ('pending','indexing','ready','failed')),
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                normalization TEXT NOT NULL,
                index_version INTEGER NOT NULL,
                active INTEGER NOT NULL CHECK(active IN (0,1)),
                failure_code TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
                """
            CREATE UNIQUE INDEX one_active_generation
            ON index_generations(active) WHERE active = 1
            """,
                """
            CREATE TABLE vector_entries (
                generation_id TEXT NOT NULL
                    REFERENCES index_generations(generation_id) ON DELETE CASCADE,
                chunk_id TEXT NOT NULL
                    REFERENCES document_chunks(chunk_id) ON DELETE CASCADE,
                embedding TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(generation_id, chunk_id)
            )
            """,
                """
            CREATE TABLE store_metadata (
                singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                active_generation_id TEXT,
                rebuilding_generation_id TEXT,
                last_failure_code TEXT
            )
            """,
                "INSERT INTO store_metadata(singleton) VALUES (1)",
            )
        if (source, target) == (1, 2):
            return ("CREATE INDEX documents_status_idx ON documents(status)",)
        raise VectorStoreError("Unsupported knowledge database migration")

    def _validate_schema_sync(self) -> None:
        connection = self._connection_required()
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        required = {
            "documents",
            "document_chunks",
            "index_generations",
            "vector_entries",
            "store_metadata",
        }
        if not required.issubset(names):
            raise VectorStoreError("Knowledge database schema is invalid")

    def _recover_interrupted_rebuild_sync(self) -> None:
        connection = self._connection_required()
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            interrupted = connection.execute(
                """
                SELECT generation_id FROM index_generations
                WHERE active = 0 AND state IN ('pending','indexing')
                """
            ).fetchall()
            for row in interrupted:
                generation_id = row["generation_id"]
                connection.execute(
                    "DELETE FROM vector_entries WHERE generation_id = ?",
                    (generation_id,),
                )
                connection.execute(
                    """
                    UPDATE index_generations
                    SET state='failed', failure_code='rebuild_interrupted', updated_at=?
                    WHERE generation_id=?
                    """,
                    (now, generation_id),
                )
            if interrupted:
                connection.execute(
                    """
                    UPDATE store_metadata
                    SET rebuilding_generation_id=NULL,
                        last_failure_code='rebuild_interrupted'
                    WHERE singleton=1
                    """
                )
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge database recovery failed") from error

    def _ensure_initial_generation_sync(self) -> None:
        connection = self._connection_required()
        active = connection.execute(
            "SELECT generation_id FROM index_generations WHERE active=1"
        ).fetchone()
        if active is not None:
            return
        generation_id = uuid4().hex
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO index_generations(
                    generation_id,state,provider,model,dimension,normalization,
                    index_version,active,failure_code,created_at,updated_at
                ) VALUES (?, 'ready', ?, ?, ?, ?, ?, 1, NULL, ?, ?)
                """,
                (generation_id, *_fingerprint_values(self._fingerprint), now, now),
            )
            connection.execute(
                "UPDATE store_metadata SET active_generation_id=? WHERE singleton=1",
                (generation_id,),
            )
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge index initialization failed") from error

    def _active_generation_sync(self) -> sqlite3.Row:
        connection = self._connection_required()
        row = connection.execute(
            """
            SELECT * FROM index_generations
            WHERE active=1
            """
        ).fetchone()
        rebuilding = connection.execute(
            "SELECT rebuilding_generation_id " "FROM store_metadata WHERE singleton=1"
        ).fetchone()
        if row is None:
            if rebuilding and rebuilding[0]:
                raise VectorStoreIndexRebuildInProgressError(
                    "Knowledge index rebuild in progress"
                )
            raise VectorStoreUnavailableError("Knowledge index is unavailable")
        if _row_fingerprint(row) != self._fingerprint:
            if rebuilding and rebuilding[0]:
                raise VectorStoreIndexRebuildInProgressError(
                    "Knowledge index rebuild in progress"
                )
            raise VectorStoreIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            )
        if row["state"] != "ready":
            raise VectorStoreUnavailableError("Knowledge index is unavailable")
        return row

    async def validate_search(self) -> None:
        await self._run(self._active_generation_sync)

    async def begin_document(self, document: KnowledgeDocument) -> None:
        await self._run(self._begin_document_sync, document)

    def _begin_document_sync(self, document: KnowledgeDocument) -> None:
        connection = self._connection_required()
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM documents WHERE content_hash=?",
                (document.content_hash,),
            ).fetchone():
                raise DuplicateDocumentError("Document already indexed")
            count, total_bytes = connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(source_size_bytes),0) FROM documents"
            ).fetchone()
            if count + 1 > self._limits.max_documents:
                raise KnowledgeCapacityError("Knowledge capacity exceeded")
            if (
                total_bytes + document.source_size_bytes
                > self._limits.max_indexed_bytes
            ):
                raise KnowledgeCapacityError("Knowledge capacity exceeded")
            rebuilding = connection.execute(
                "SELECT rebuilding_generation_id FROM store_metadata WHERE singleton=1"
            ).fetchone()[0]
            if rebuilding is not None:
                raise IndexRebuildInProgressError("Knowledge index rebuild in progress")
            self._active_generation_sync()
            connection.execute(
                """
                INSERT INTO documents(
                    document_id,source_name,content_hash,source_size_bytes,
                    chunk_count,status,failure_code,created_at,updated_at
                ) VALUES (?, ?, ?, ?, 0, 'pending', NULL, ?, ?)
                """,
                (
                    document.document_id,
                    document.filename,
                    document.content_hash,
                    document.source_size_bytes,
                    document.created_at.isoformat(),
                    now,
                ),
            )
            connection.execute("COMMIT")
        except (
            DuplicateDocumentError,
            KnowledgeCapacityError,
            IndexRebuildInProgressError,
        ):
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge document write failed") from error

    async def mark_document_indexing(self, document_id: str) -> None:
        await self._run(self._mark_document_indexing_sync, document_id)

    def _mark_document_indexing_sync(self, document_id: str) -> None:
        connection = self._connection_required()
        cursor = connection.execute(
            """
            UPDATE documents SET status='indexing', updated_at=?
            WHERE document_id=? AND status='pending'
            """,
            (_utc_now(), document_id),
        )
        if cursor.rowcount != 1:
            raise VectorStoreError("Invalid document state transition")

    async def complete_document(
        self,
        document_id: str,
        chunks: list[StoredKnowledgeChunk],
        fingerprint: EmbeddingFingerprint,
    ) -> None:
        await self._run(
            self._complete_document_sync,
            document_id,
            chunks,
            fingerprint,
        )

    def _complete_document_sync(
        self,
        document_id: str,
        chunks: list[StoredKnowledgeChunk],
        fingerprint: EmbeddingFingerprint,
    ) -> None:
        if fingerprint != self._fingerprint:
            raise IndexRebuildRequiredError("Knowledge index rebuild required")
        if len(chunks) > self._limits.max_chunks_per_document:
            raise KnowledgeCapacityError("Knowledge capacity exceeded")
        connection = self._connection_required()
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            generation = self._active_generation_sync()
            existing_chunks = int(
                connection.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            )
            if existing_chunks + len(chunks) > self._limits.max_chunks:
                raise KnowledgeCapacityError("Knowledge capacity exceeded")
            state = connection.execute(
                "SELECT status FROM documents WHERE document_id=?",
                (document_id,),
            ).fetchone()
            if state is None or state[0] != "indexing":
                raise VectorStoreError("Invalid document state transition")
            for stored in chunks:
                if stored.document_id != document_id:
                    raise VectorStoreError("Invalid stored document chunk")
                self._validate_embedding(stored.embedding)
                connection.execute(
                    """
                    INSERT INTO document_chunks(
                        chunk_id,document_id,content,source_name,content_hash,
                        chunk_index,created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stored.chunk_id,
                        document_id,
                        stored.chunk.content,
                        stored.chunk.source.name,
                        stored.content_hash,
                        stored.chunk.index,
                        now,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO vector_entries(
                        generation_id,chunk_id,embedding,created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        generation["generation_id"],
                        stored.chunk_id,
                        json.dumps(stored.embedding, separators=(",", ":")),
                        now,
                    ),
                )
            connection.execute(
                """
                UPDATE documents
                SET chunk_count=?, status='ready', failure_code=NULL, updated_at=?
                WHERE document_id=?
                """,
                (len(chunks), now, document_id),
            )
            connection.execute("COMMIT")
        except (KnowledgeCapacityError, IndexRebuildRequiredError):
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            if isinstance(error, VectorStoreError):
                raise
            raise VectorStoreError("Knowledge index write failed") from error

    async def fail_document(self, document_id: str, failure_code: str) -> None:
        await self._run(self._fail_document_sync, document_id, failure_code)

    def _fail_document_sync(self, document_id: str, failure_code: str) -> None:
        allowed = {
            "document_validation_failed",
            "embedding_unavailable",
            "embedding_invalid_response",
            "index_write_failed",
        }
        safe_code = failure_code if failure_code in allowed else "index_write_failed"
        connection = self._connection_required()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM document_chunks WHERE document_id=?",
                (document_id,),
            )
            connection.execute(
                """
                UPDATE documents
                SET status='failed', chunk_count=0, failure_code=?, updated_at=?
                WHERE document_id=? AND status IN ('pending','indexing')
                """,
                (safe_code, _utc_now(), document_id),
            )
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge failure state write failed") from error

    async def list_documents(self) -> tuple[KnowledgeDocument, ...]:
        return await self._run(self._list_documents_sync)

    def _list_documents_sync(self) -> tuple[KnowledgeDocument, ...]:
        rows = (
            self._connection_required()
            .execute(
                """
            SELECT document_id,source_name,content_hash,source_size_bytes,
                   chunk_count,status,failure_code,created_at
            FROM documents ORDER BY created_at, document_id
            """
            )
            .fetchall()
        )
        return tuple(
            KnowledgeDocument(
                document_id=row["document_id"],
                filename=row["source_name"],
                content_hash=row["content_hash"],
                source_size_bytes=row["source_size_bytes"],
                chunk_count=row["chunk_count"],
                status=row["status"],
                failure_code=row["failure_code"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        )

    async def delete_document(self, document_id: str) -> bool:
        return await self._run(self._delete_document_sync, document_id)

    def _delete_document_sync(self, document_id: str) -> bool:
        connection = self._connection_required()
        try:
            connection.execute("BEGIN IMMEDIATE")
            rebuilding = connection.execute(
                "SELECT rebuilding_generation_id FROM store_metadata WHERE singleton=1"
            ).fetchone()[0]
            if rebuilding is not None:
                raise IndexRebuildInProgressError("Knowledge index rebuild in progress")
            cursor = connection.execute(
                "DELETE FROM documents WHERE document_id=?",
                (document_id,),
            )
            connection.execute("COMMIT")
            return cursor.rowcount == 1
        except IndexRebuildInProgressError:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge document deletion failed") from error

    async def add(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        grouped: dict[str, list[VectorRecord]] = {}
        for record in records:
            grouped.setdefault(str(record.chunk.source), []).append(record)
        for source, source_records in grouped.items():
            content = "".join(record.chunk.content for record in source_records)
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            document_id = uuid4().hex
            document = KnowledgeDocument.pending(
                document_id=document_id,
                filename=Path(source).name or "document.txt",
                content_hash=digest,
                source_size_bytes=len(content.encode("utf-8")),
            )
            await self.begin_document(document)
            await self.mark_document_indexing(document_id)
            await self.complete_document(
                document_id,
                [
                    StoredKnowledgeChunk(
                        document_id=document_id,
                        chunk_id=f"{document_id}:{record.chunk.index}",
                        chunk=Chunk(
                            content=record.chunk.content,
                            source=Path(document.filename),
                            index=record.chunk.index,
                        ),
                        content_hash=digest,
                        embedding=list(record.embedding),
                    )
                    for record in source_records
                ],
                self._fingerprint,
            )

    async def search(
        self,
        embedding: list[float],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        matches = await self.search_matches(embedding, top_k=top_k)
        return [
            SearchResult(
                chunk=Chunk(
                    content=match.content,
                    source=Path(match.source_name),
                    index=match.chunk_index,
                ),
                score=match.score,
            )
            for match in matches
        ]

    async def search_matches(
        self,
        embedding: list[float],
        *,
        top_k: int,
    ) -> tuple[KnowledgeSearchMatch, ...]:
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= self._limits.max_top_k
        ):
            raise VectorStoreError("Invalid top_k")
        self._validate_embedding(embedding)
        return await self._run(self._search_matches_sync, list(embedding), top_k)

    def _search_matches_sync(
        self,
        embedding: list[float],
        top_k: int,
    ) -> tuple[KnowledgeSearchMatch, ...]:
        generation = self._active_generation_sync()
        connection = self._connection_required()
        cursor = connection.execute(
            """
            SELECT d.document_id,c.chunk_id,c.content,c.source_name,c.chunk_index,
                   v.embedding
            FROM vector_entries v
            JOIN document_chunks c ON c.chunk_id=v.chunk_id
            JOIN documents d ON d.document_id=c.document_id
            WHERE v.generation_id=? AND d.status='ready'
            ORDER BY d.document_id,c.chunk_index
            """,
            (generation["generation_id"],),
        )
        query_magnitude = self._magnitude(embedding)
        heap: list[tuple[float, int, KnowledgeSearchMatch]] = []
        ordinal = 0
        while True:
            rows = cursor.fetchmany(_FETCH_PAGE_SIZE)
            if not rows:
                break
            for row in rows:
                try:
                    stored = json.loads(row["embedding"])
                except (TypeError, ValueError) as error:
                    raise VectorStoreError("Stored embedding is invalid") from error
                self._validate_embedding(stored)
                score = float(
                    sum(a * b for a, b in zip(embedding, stored, strict=True))
                    / (query_magnitude * self._magnitude(stored))
                )
                match = KnowledgeSearchMatch(
                    document_id=row["document_id"],
                    chunk_id=row["chunk_id"],
                    content=row["content"],
                    source_name=row["source_name"],
                    chunk_index=row["chunk_index"],
                    score=score,
                )
                entry = (score, -ordinal, match)
                if len(heap) < top_k:
                    heapq.heappush(heap, entry)
                elif entry[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, entry)
                ordinal += 1
        return tuple(
            item[2] for item in sorted(heap, key=lambda item: (-item[0], -item[1]))
        )

    def _validate_embedding(self, embedding: Iterable[Any]) -> None:
        values = list(embedding)
        if len(values) != self._fingerprint.dimension:
            raise VectorStoreError("Embedding dimensions do not match")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise VectorStoreError("Embedding must contain finite numbers")
        if not any(value != 0 for value in values):
            raise VectorStoreError("Embedding must not be a zero vector")

    @staticmethod
    def _magnitude(embedding: Iterable[float]) -> float:
        return math.sqrt(sum(value * value for value in embedding))

    async def get_index_status(self) -> KnowledgeIndexStatus:
        return await self._run(self._get_index_status_sync)

    def _get_index_status_sync(self) -> KnowledgeIndexStatus:
        connection = self._connection_required()
        active = connection.execute(
            "SELECT * FROM index_generations WHERE active=1"
        ).fetchone()
        metadata = connection.execute(
            "SELECT * FROM store_metadata WHERE singleton=1"
        ).fetchone()
        rebuilding = None
        rebuilding_state = None
        if metadata["rebuilding_generation_id"]:
            rebuilding = metadata["rebuilding_generation_id"]
            rebuilding_row = connection.execute(
                "SELECT state FROM index_generations WHERE generation_id=?",
                (rebuilding,),
            ).fetchone()
            rebuilding_state = rebuilding_row[0] if rebuilding_row else None
        document_count, chunk_count, indexed_bytes = connection.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(chunk_count),0),
                   COALESCE(SUM(source_size_bytes),0)
            FROM documents
            """
        ).fetchone()
        active_fingerprint = _row_fingerprint(active) if active else None
        rebuild_required = active_fingerprint != self._fingerprint
        state = rebuilding_state or (
            "failed" if metadata["last_failure_code"] else "ready"
        )
        return KnowledgeIndexStatus(
            state=state,
            active_generation=active["generation_id"] if active else None,
            rebuilding_generation=rebuilding,
            active_fingerprint=active_fingerprint,
            configured_fingerprint=self._fingerprint,
            rebuild_required=rebuild_required,
            document_count=document_count,
            chunk_count=chunk_count,
            indexed_source_bytes=indexed_bytes,
            schema_version=_SCHEMA_VERSION,
            last_failure_code=metadata["last_failure_code"],
        )

    async def start_rebuild(self, fingerprint: EmbeddingFingerprint) -> str:
        return await self._run(self._start_rebuild_sync, fingerprint)

    def _start_rebuild_sync(self, fingerprint: EmbeddingFingerprint) -> str:
        connection = self._connection_required()
        generation_id = uuid4().hex
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            metadata = connection.execute(
                "SELECT rebuilding_generation_id FROM store_metadata WHERE singleton=1"
            ).fetchone()
            if metadata[0] is not None:
                raise IndexRebuildInProgressError("Knowledge index rebuild in progress")
            active_ingestion = connection.execute(
                "SELECT 1 FROM documents "
                "WHERE status IN ('pending','indexing') LIMIT 1"
            ).fetchone()
            if active_ingestion is not None:
                raise KnowledgeBusyError("Knowledge service busy")
            connection.execute(
                """
                INSERT INTO index_generations(
                    generation_id,state,provider,model,dimension,normalization,
                    index_version,active,failure_code,created_at,updated_at
                ) VALUES (?, 'pending', ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (generation_id, *_fingerprint_values(fingerprint), now, now),
            )
            connection.execute(
                """
                UPDATE store_metadata
                SET rebuilding_generation_id=?, last_failure_code=NULL
                WHERE singleton=1
                """,
                (generation_id,),
            )
            connection.execute(
                "DELETE FROM index_generations " "WHERE active=0 AND generation_id<>?",
                (generation_id,),
            )
            connection.execute("COMMIT")
            return generation_id
        except (IndexRebuildInProgressError, KnowledgeBusyError):
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge rebuild start failed") from error

    async def mark_rebuild_indexing(self, generation_id: str) -> None:
        await self._run(self._mark_rebuild_indexing_sync, generation_id)

    def _mark_rebuild_indexing_sync(self, generation_id: str) -> None:
        cursor = self._connection_required().execute(
            """
            UPDATE index_generations SET state='indexing', updated_at=?
            WHERE generation_id=? AND active=0 AND state='pending'
            """,
            (_utc_now(), generation_id),
        )
        if cursor.rowcount != 1:
            raise VectorStoreError("Invalid rebuild state transition")

    async def write_rebuild_batch(
        self,
        generation_id: str,
        chunks: list[StoredKnowledgeChunk],
        fingerprint: EmbeddingFingerprint,
    ) -> None:
        await self._run(
            self._write_rebuild_batch_sync,
            generation_id,
            chunks,
            fingerprint,
        )

    def _write_rebuild_batch_sync(
        self,
        generation_id: str,
        chunks: list[StoredKnowledgeChunk],
        fingerprint: EmbeddingFingerprint,
    ) -> None:
        connection = self._connection_required()
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            generation = connection.execute(
                "SELECT * FROM index_generations WHERE generation_id=?",
                (generation_id,),
            ).fetchone()
            if (
                generation is None
                or generation["state"] != "indexing"
                or generation["active"] != 0
            ):
                raise VectorStoreError("Invalid rebuild state transition")
            if _row_fingerprint(generation) != fingerprint:
                raise IndexRebuildRequiredError("Knowledge index rebuild required")
            for stored in chunks:
                self._validate_embedding(stored.embedding)
                connection.execute(
                    """
                    INSERT INTO vector_entries(
                        generation_id,chunk_id,embedding,created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        generation_id,
                        stored.chunk_id,
                        json.dumps(stored.embedding, separators=(",", ":")),
                        now,
                    ),
                )
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            if isinstance(error, (VectorStoreError, IndexRebuildRequiredError)):
                raise
            raise VectorStoreError("Knowledge rebuild write failed") from error

    async def activate_rebuild(
        self,
        generation_id: str,
        fingerprint: EmbeddingFingerprint,
    ) -> None:
        await self._run(self._activate_rebuild_sync, generation_id, fingerprint)

    def _activate_rebuild_sync(
        self,
        generation_id: str,
        fingerprint: EmbeddingFingerprint,
    ) -> None:
        connection = self._connection_required()
        now = _utc_now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            generation = connection.execute(
                "SELECT * FROM index_generations WHERE generation_id=?",
                (generation_id,),
            ).fetchone()
            if generation is None or generation["state"] != "indexing":
                raise VectorStoreError("Invalid rebuild state transition")
            if _row_fingerprint(generation) != fingerprint:
                raise IndexRebuildRequiredError("Knowledge index rebuild required")
            expected = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM document_chunks c
                    JOIN documents d ON d.document_id=c.document_id
                    WHERE d.status='ready'
                    """
                ).fetchone()[0]
            )
            actual = int(
                connection.execute(
                    "SELECT COUNT(*) FROM vector_entries WHERE generation_id=?",
                    (generation_id,),
                ).fetchone()[0]
            )
            if actual != expected:
                raise VectorStoreError("Knowledge rebuild is incomplete")
            connection.execute(
                "UPDATE index_generations SET active=0, updated_at=? WHERE active=1",
                (now,),
            )
            connection.execute(
                """
                UPDATE index_generations
                SET state='ready', active=1, failure_code=NULL, updated_at=?
                WHERE generation_id=?
                """,
                (now, generation_id),
            )
            connection.execute(
                """
                UPDATE store_metadata
                SET active_generation_id=?, rebuilding_generation_id=NULL,
                    last_failure_code=NULL
                WHERE singleton=1
                """,
                (generation_id,),
            )
            connection.execute("DELETE FROM index_generations WHERE active=0")
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            if isinstance(error, (VectorStoreError, IndexRebuildRequiredError)):
                raise
            raise VectorStoreError("Knowledge rebuild activation failed") from error

    async def fail_rebuild(self, generation_id: str, failure_code: str) -> None:
        await self._run(self._fail_rebuild_sync, generation_id, failure_code)

    def _fail_rebuild_sync(self, generation_id: str, failure_code: str) -> None:
        safe_code = (
            failure_code
            if failure_code in {"rebuild_failed", "rebuild_interrupted"}
            else "rebuild_failed"
        )
        connection = self._connection_required()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM vector_entries WHERE generation_id=?",
                (generation_id,),
            )
            connection.execute(
                """
                UPDATE index_generations
                SET state='failed', active=0, failure_code=?, updated_at=?
                WHERE generation_id=? AND active=0
                """,
                (safe_code, _utc_now(), generation_id),
            )
            connection.execute(
                """
                UPDATE store_metadata
                SET rebuilding_generation_id=NULL, last_failure_code=?
                WHERE singleton=1 AND rebuilding_generation_id=?
                """,
                (safe_code, generation_id),
            )
            connection.execute(
                "DELETE FROM index_generations "
                "WHERE active=0 AND state='failed' AND generation_id<>?",
                (generation_id,),
            )
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise VectorStoreError("Knowledge rebuild failure write failed") from error

    async def iter_rebuild_chunks(
        self, *, page_size: int
    ) -> AsyncIterator[RebuildSourceChunk]:
        if page_size <= 0:
            raise VectorStoreError("Invalid page size")
        offset = 0
        while True:
            rows = await self._run(self._read_chunk_page_sync, page_size, offset)
            if not rows:
                break
            for row in rows:
                yield RebuildSourceChunk(**row)
            offset += len(rows)

    def _read_chunk_page_sync(
        self, page_size: int, offset: int
    ) -> list[dict[str, Any]]:
        rows = (
            self._connection_required()
            .execute(
                """
            SELECT c.chunk_id,c.document_id,c.content,c.source_name,c.content_hash,
                   c.chunk_index
            FROM document_chunks c JOIN documents d ON d.document_id=c.document_id
            WHERE d.status='ready'
            ORDER BY c.document_id,c.chunk_index LIMIT ? OFFSET ?
            """,
                (page_size, offset),
            )
            .fetchall()
        )
        return [dict(row) for row in rows]

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            connection = self._connection
            self._connection = None
            if connection is not None:
                await asyncio.to_thread(connection.close)
