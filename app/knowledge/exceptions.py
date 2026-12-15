"""Sanitized framework-independent knowledge errors."""

from app.core.exceptions import ApplicationError


class KnowledgeError(ApplicationError):
    """Base error carrying a stable safe category."""

    code = "knowledge_failure"


class KnowledgeInvalidInputError(KnowledgeError):
    code = "invalid_input"


class InvalidDocumentError(KnowledgeError):
    code = "invalid_document"


class UnsupportedDocumentTypeError(KnowledgeError):
    code = "unsupported_document_type"


class DocumentTooLargeError(KnowledgeError):
    code = "document_too_large"


class DocumentTooComplexError(KnowledgeError):
    code = "document_too_complex"


class DuplicateDocumentError(KnowledgeError):
    code = "duplicate_document"


class KnowledgeCapacityError(KnowledgeError):
    code = "knowledge_capacity_exceeded"


class IndexRebuildRequiredError(KnowledgeError):
    code = "index_rebuild_required"


class IndexRebuildInProgressError(KnowledgeError):
    code = "index_rebuild_in_progress"


class RetrievalUnavailableError(KnowledgeError):
    code = "retrieval_unavailable"


class KnowledgeBusyError(KnowledgeError):
    code = "knowledge_busy"
