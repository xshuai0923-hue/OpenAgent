"""Knowledge ingestion, search, and document-management orchestration."""

import asyncio
import hashlib
import math
from pathlib import Path, PurePath
from uuid import uuid4

from app.documents import Chunk, DocumentLoader, DocumentLoaderError, DocumentSplitter
from app.documents.chunker import DocumentSplitterError
from app.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingTransportError,
)
from app.knowledge.base import KnowledgeStore
from app.knowledge.exceptions import (
    DocumentTooComplexError,
    DocumentTooLargeError,
    InvalidDocumentError,
    KnowledgeError,
    KnowledgeInvalidInputError,
    UnsupportedDocumentTypeError,
)
from app.knowledge.models import (
    EmbeddingFingerprint,
    KnowledgeDocument,
    KnowledgeIndexStatus,
    KnowledgeIngestResult,
    KnowledgeLimits,
    KnowledgeRebuildResult,
    KnowledgeSearchMatch,
    RebuildSourceChunk,
    StoredKnowledgeChunk,
)


class KnowledgeService:
    """Coordinate safe ingestion through storage-neutral dependencies."""

    def __init__(
        self,
        *,
        store: KnowledgeStore,
        embedding_provider: EmbeddingProvider,
        staging_root: Path,
        fingerprint: EmbeddingFingerprint,
        limits: KnowledgeLimits,
    ) -> None:
        self._store = store
        self._embedding_provider = embedding_provider
        self._staging_root = staging_root.resolve()
        self._fingerprint = fingerprint
        self._limits = limits
        self._rebuild_task: asyncio.Task[None] | None = None

    async def ingest(
        self,
        *,
        staged_path: Path,
        source_name: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> KnowledgeIngestResult:
        path = self._validate_path(staged_path)
        self._validate_source_name(source_name)
        self._validate_chunk_parameters(chunk_size, chunk_overlap)
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise InvalidDocumentError("Invalid document") from error
        if len(raw) > self._limits.max_upload_bytes:
            raise DocumentTooLargeError("Document too large")
        content_hash = hashlib.sha256(raw).hexdigest()
        try:
            document = DocumentLoader.load(path)
            chunks = DocumentSplitter.split(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except (DocumentLoaderError, DocumentSplitterError) as error:
            raise InvalidDocumentError("Invalid document") from error
        if len(chunks) > self._limits.max_chunks_per_document:
            raise DocumentTooComplexError("Document exceeds chunk limit")

        document_id = uuid4().hex
        metadata = KnowledgeDocument.pending(
            document_id=document_id,
            filename=source_name,
            content_hash=content_hash,
            source_size_bytes=len(raw),
        )
        await self._store.begin_document(metadata)
        failure_code = "index_write_failed"
        try:
            await self._store.mark_document_indexing(document_id)
            failure_code = "embedding_unavailable"
            try:
                response = await self._embedding_provider.embed(
                    EmbeddingRequest(texts=[chunk.content for chunk in chunks])
                )
            except EmbeddingTransportError:
                raise
            except EmbeddingError:
                failure_code = "embedding_invalid_response"
                raise
            failure_code = "embedding_invalid_response"
            self._validate_embeddings(response.embeddings, len(chunks))
            records = [
                StoredKnowledgeChunk(
                    document_id=document_id,
                    chunk_id=f"{document_id}:{chunk.index}",
                    chunk=type(chunk)(
                        content=chunk.content,
                        source=Path(source_name),
                        index=chunk.index,
                    ),
                    content_hash=content_hash,
                    embedding=list(embedding),
                )
                for chunk, embedding in zip(chunks, response.embeddings)
            ]
            failure_code = "index_write_failed"
            await self._store.complete_document(
                document_id,
                records,
                self._fingerprint,
            )
        except Exception as error:
            try:
                await self._store.fail_document(
                    document_id,
                    failure_code,
                )
            except Exception:
                pass
            if isinstance(error, KnowledgeError):
                raise
            raise KnowledgeError("Knowledge operation failed") from error

        return KnowledgeIngestResult(
            document_id=document_id,
            filename=source_name,
            chunk_count=len(chunks),
        )

    async def list_documents(self) -> tuple[KnowledgeDocument, ...]:
        return await self._store.list_documents()

    async def delete_document(self, document_id: str) -> bool:
        if not document_id or len(document_id) > 128:
            raise KnowledgeInvalidInputError("Invalid input")
        return await self._store.delete_document(document_id)

    async def search(
        self,
        *,
        query: str,
        top_k: int = 5,
    ) -> tuple[KnowledgeSearchMatch, ...]:
        if not isinstance(query, str) or not query.strip():
            raise KnowledgeInvalidInputError("Invalid input")
        self._validate_top_k(top_k)
        await self._store.validate_search()
        try:
            response = await self._embedding_provider.embed(
                EmbeddingRequest(texts=[query])
            )
        except Exception as error:
            raise KnowledgeError("Knowledge operation failed") from error
        self._validate_embeddings(response.embeddings, 1)
        return await self._store.search_matches(
            response.embeddings[0],
            top_k=top_k,
        )

    async def get_index_status(self) -> KnowledgeIndexStatus:
        return await self._store.get_index_status()

    async def rebuild_index(self) -> KnowledgeRebuildResult:
        generation_id = await self._store.start_rebuild(self._fingerprint)
        self._rebuild_task = asyncio.create_task(
            self._run_rebuild(generation_id),
            name=f"knowledge-rebuild-{generation_id}",
        )
        return KnowledgeRebuildResult(rebuild_id=generation_id, status="pending")

    async def _run_rebuild(self, generation_id: str) -> None:
        try:
            await self._store.mark_rebuild_indexing(generation_id)
            page: list[RebuildSourceChunk] = []
            async for source in self._store.iter_rebuild_chunks(page_size=256):
                page.append(source)
                if len(page) == 256:
                    await self._write_rebuild_page(generation_id, page)
                    page = []
            if page:
                await self._write_rebuild_page(generation_id, page)
            await self._store.activate_rebuild(generation_id, self._fingerprint)
        except asyncio.CancelledError:
            await asyncio.shield(
                self._store.fail_rebuild(generation_id, "rebuild_interrupted")
            )
            raise
        except Exception:
            try:
                await self._store.fail_rebuild(generation_id, "rebuild_failed")
            except Exception:
                pass

    async def _write_rebuild_page(
        self,
        generation_id: str,
        page: list[RebuildSourceChunk],
    ) -> None:
        response = await self._embedding_provider.embed(
            EmbeddingRequest([item.content for item in page])
        )
        self._validate_embeddings(response.embeddings, len(page))
        records = [
            StoredKnowledgeChunk(
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                chunk=Chunk(
                    content=item.content,
                    source=Path(item.source_name),
                    index=item.chunk_index,
                ),
                content_hash=item.content_hash,
                embedding=list(embedding),
            )
            for item, embedding in zip(page, response.embeddings, strict=True)
        ]
        await self._store.write_rebuild_batch(
            generation_id,
            records,
            self._fingerprint,
        )

    async def wait_for_rebuild(self) -> None:
        task = self._rebuild_task
        if task is not None:
            await task

    async def close(self) -> None:
        task = self._rebuild_task
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    def _validate_path(self, staged_path: Path) -> Path:
        try:
            resolved = staged_path.resolve(strict=True)
            resolved.relative_to(self._staging_root)
        except (OSError, ValueError) as error:
            raise KnowledgeInvalidInputError("Invalid input") from error
        if resolved == self._staging_root or not resolved.is_file():
            raise KnowledgeInvalidInputError("Invalid input")
        return resolved

    @staticmethod
    def _validate_source_name(source_name: str) -> None:
        if not isinstance(source_name, str) or not 1 <= len(source_name) <= 255:
            raise KnowledgeInvalidInputError("Invalid input")
        if source_name in {".", ".."} or any(
            value in source_name for value in ("/", "\\", "\x00", ":")
        ):
            raise KnowledgeInvalidInputError("Invalid input")
        if PurePath(source_name).name != source_name:
            raise KnowledgeInvalidInputError("Invalid input")
        if Path(source_name).suffix.lower() != ".txt":
            raise UnsupportedDocumentTypeError("Unsupported document type")

    @staticmethod
    def _validate_chunk_parameters(chunk_size: int, chunk_overlap: int) -> None:
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or not 1 <= chunk_size <= 100_000
            or isinstance(chunk_overlap, bool)
            or not isinstance(chunk_overlap, int)
            or chunk_overlap < 0
            or chunk_overlap >= chunk_size
        ):
            raise KnowledgeInvalidInputError("Invalid input")

    def _validate_top_k(self, top_k: int) -> None:
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= self._limits.max_top_k
        ):
            raise KnowledgeInvalidInputError("Invalid input")

    def _validate_embeddings(
        self,
        embeddings: list[list[float]],
        expected_count: int,
    ) -> None:
        if len(embeddings) != expected_count:
            raise KnowledgeError("Embedding response count mismatch")
        for embedding in embeddings:
            if len(embedding) != self._fingerprint.dimension:
                raise KnowledgeError("Embedding dimension mismatch")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in embedding
            ):
                raise KnowledgeError("Invalid embedding")
            if not any(value != 0 for value in embedding):
                raise KnowledgeError("Invalid embedding")
