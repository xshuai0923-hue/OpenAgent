"""Public storage-neutral knowledge contracts."""

from app.knowledge.base import KnowledgeStore
from app.knowledge.exceptions import (
    DocumentTooComplexError,
    DocumentTooLargeError,
    DuplicateDocumentError,
    IndexRebuildInProgressError,
    IndexRebuildRequiredError,
    InvalidDocumentError,
    KnowledgeBusyError,
    KnowledgeCapacityError,
    KnowledgeError,
    KnowledgeInvalidInputError,
    RetrievalUnavailableError,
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
from app.knowledge.service import KnowledgeService

__all__ = [
    "DocumentTooComplexError",
    "DocumentTooLargeError",
    "DuplicateDocumentError",
    "EmbeddingFingerprint",
    "IndexRebuildInProgressError",
    "IndexRebuildRequiredError",
    "InvalidDocumentError",
    "KnowledgeBusyError",
    "KnowledgeCapacityError",
    "KnowledgeDocument",
    "KnowledgeError",
    "KnowledgeIndexStatus",
    "KnowledgeIngestResult",
    "KnowledgeInvalidInputError",
    "KnowledgeLimits",
    "KnowledgeRebuildResult",
    "KnowledgeSearchMatch",
    "KnowledgeService",
    "KnowledgeStore",
    "RetrievalUnavailableError",
    "RebuildSourceChunk",
    "StoredKnowledgeChunk",
    "UnsupportedDocumentTypeError",
]
