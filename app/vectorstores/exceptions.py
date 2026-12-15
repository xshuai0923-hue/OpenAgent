"""Framework-independent vector store exceptions."""

from app.core.exceptions import ApplicationError


class VectorStoreError(ApplicationError):
    """Raised when vector store input or output is invalid."""


class VectorStoreUnavailableError(VectorStoreError):
    """Raised when no compatible ready vector index can serve a query."""


class VectorStoreIndexRebuildRequiredError(VectorStoreError):
    """Raised when the active index fingerprint is incompatible."""


class VectorStoreIndexRebuildInProgressError(VectorStoreError):
    """Raised when a rebuild has no usable active generation."""
