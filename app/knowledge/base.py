"""Storage-neutral knowledge repository contract."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.knowledge.models import (
    EmbeddingFingerprint,
    KnowledgeDocument,
    KnowledgeIndexStatus,
    KnowledgeSearchMatch,
    RebuildSourceChunk,
    StoredKnowledgeChunk,
)


class KnowledgeStore(ABC):
    @abstractmethod
    async def begin_document(self, document: KnowledgeDocument) -> None: ...

    @abstractmethod
    async def mark_document_indexing(self, document_id: str) -> None: ...

    @abstractmethod
    async def complete_document(
        self,
        document_id: str,
        chunks: list[StoredKnowledgeChunk],
        fingerprint: EmbeddingFingerprint,
    ) -> None: ...

    @abstractmethod
    async def fail_document(self, document_id: str, failure_code: str) -> None: ...

    @abstractmethod
    async def list_documents(self) -> tuple[KnowledgeDocument, ...]: ...

    @abstractmethod
    async def delete_document(self, document_id: str) -> bool: ...

    @abstractmethod
    async def validate_search(self) -> None: ...

    @abstractmethod
    async def search_matches(
        self,
        embedding: list[float],
        *,
        top_k: int,
    ) -> tuple[KnowledgeSearchMatch, ...]: ...

    @abstractmethod
    async def get_index_status(self) -> KnowledgeIndexStatus: ...

    @abstractmethod
    def iter_rebuild_chunks(
        self, *, page_size: int
    ) -> AsyncIterator[RebuildSourceChunk]: ...

    @abstractmethod
    async def start_rebuild(self, fingerprint: EmbeddingFingerprint) -> str: ...

    @abstractmethod
    async def mark_rebuild_indexing(self, generation_id: str) -> None: ...

    @abstractmethod
    async def write_rebuild_batch(
        self,
        generation_id: str,
        chunks: list[StoredKnowledgeChunk],
        fingerprint: EmbeddingFingerprint,
    ) -> None: ...

    @abstractmethod
    async def activate_rebuild(
        self, generation_id: str, fingerprint: EmbeddingFingerprint
    ) -> None: ...

    @abstractmethod
    async def fail_rebuild(self, generation_id: str, failure_code: str) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...
