"""Storage-neutral models for knowledge ingestion and indexing."""

import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

from app.documents import Chunk
from app.knowledge.exceptions import KnowledgeInvalidInputError

DocumentStatus = Literal["pending", "indexing", "ready", "failed"]
IndexState = Literal["pending", "indexing", "ready", "failed"]
Normalization = Literal["none", "l2"]


@dataclass(frozen=True)
class EmbeddingFingerprint:
    provider: str
    model: str
    dimension: int
    normalization: Normalization
    index_version: int

    def __post_init__(self) -> None:
        if not self.provider.strip() or not self.model.strip():
            raise KnowledgeInvalidInputError("Invalid embedding fingerprint")
        if isinstance(self.dimension, bool) or not 1 <= self.dimension <= 8192:
            raise KnowledgeInvalidInputError("Invalid embedding fingerprint")
        if self.normalization not in {"none", "l2"}:
            raise KnowledgeInvalidInputError("Invalid embedding fingerprint")
        if isinstance(self.index_version, bool) or self.index_version <= 0:
            raise KnowledgeInvalidInputError("Invalid embedding fingerprint")


@dataclass(frozen=True)
class KnowledgeLimits:
    max_documents: int = 10_000
    max_chunks: int = 100_000
    max_chunks_per_document: int = 2_000
    max_indexed_bytes: int = 1_073_741_824
    max_upload_bytes: int = 10_485_760
    max_top_k: int = 50
    max_concurrent_uploads: int = 2

    def __post_init__(self) -> None:
        maxima = {
            "max_documents": 10_000,
            "max_chunks": 100_000,
            "max_chunks_per_document": 2_000,
            "max_indexed_bytes": 1_073_741_824,
            "max_upload_bytes": 104_857_600,
            "max_top_k": 50,
            "max_concurrent_uploads": 8,
        }
        for name, maximum in maxima.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise KnowledgeInvalidInputError("Invalid knowledge limit")
            if value <= 0 or value > maximum:
                raise KnowledgeInvalidInputError("Invalid knowledge limit")


@dataclass(frozen=True)
class KnowledgeIngestResult:
    document_id: str
    filename: str
    chunk_count: int
    status: Literal["ready"] = "ready"


@dataclass(frozen=True)
class KnowledgeDocument:
    document_id: str
    filename: str
    content_hash: str
    source_size_bytes: int
    chunk_count: int
    status: DocumentStatus
    failure_code: str | None
    created_at: datetime

    @classmethod
    def pending(
        cls,
        *,
        document_id: str,
        filename: str,
        content_hash: str,
        source_size_bytes: int,
    ) -> "KnowledgeDocument":
        return cls(
            document_id=document_id,
            filename=filename,
            content_hash=content_hash,
            source_size_bytes=source_size_bytes,
            chunk_count=0,
            status="pending",
            failure_code=None,
            created_at=datetime.now(UTC),
        )

    def with_status(
        self,
        status: DocumentStatus,
        *,
        chunk_count: int | None = None,
        failure_code: str | None = None,
    ) -> "KnowledgeDocument":
        return replace(
            self,
            status=status,
            chunk_count=self.chunk_count if chunk_count is None else chunk_count,
            failure_code=failure_code,
        )


@dataclass(frozen=True)
class StoredKnowledgeChunk:
    document_id: str
    chunk_id: str
    chunk: Chunk
    content_hash: str
    embedding: list[float]

    def __post_init__(self) -> None:
        if not self.embedding:
            raise KnowledgeInvalidInputError("Invalid embedding")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in self.embedding
        ):
            raise KnowledgeInvalidInputError("Invalid embedding")


@dataclass(frozen=True)
class RebuildSourceChunk:
    document_id: str
    chunk_id: str
    content: str
    source_name: str
    content_hash: str
    chunk_index: int


@dataclass(frozen=True)
class KnowledgeSearchMatch:
    document_id: str
    chunk_id: str
    content: str
    source_name: str
    chunk_index: int
    score: float


@dataclass(frozen=True)
class KnowledgeIndexStatus:
    state: IndexState
    active_generation: str | None
    rebuilding_generation: str | None
    active_fingerprint: EmbeddingFingerprint | None
    configured_fingerprint: EmbeddingFingerprint
    rebuild_required: bool
    document_count: int
    chunk_count: int
    indexed_source_bytes: int
    schema_version: int
    last_failure_code: str | None


@dataclass(frozen=True)
class KnowledgeRebuildResult:
    rebuild_id: str
    status: Literal["pending", "indexing"]
