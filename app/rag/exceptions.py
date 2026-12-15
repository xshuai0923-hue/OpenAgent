"""Framework-independent RAG service exceptions."""

from app.core.exceptions import ApplicationError


class RagServiceError(ApplicationError):
    """Raised when retrieval-augmented context construction fails."""


class RagUnavailableError(RagServiceError):
    """Raised when retrieval is temporarily unavailable."""


class RagIndexRebuildRequiredError(RagServiceError):
    """Raised when the configured embedding fingerprint is incompatible."""


class RagIndexRebuildInProgressError(RagServiceError):
    """Raised when a rebuild has no compatible active generation."""
