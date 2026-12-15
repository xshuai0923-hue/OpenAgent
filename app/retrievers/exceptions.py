"""Framework-independent retrieval exceptions."""

from app.core.exceptions import ApplicationError


class RetrieverError(ApplicationError):
    """Raised when retrieval input or output is invalid."""


class RetrieverUnavailableError(RetrieverError):
    """Raised when retrieval infrastructure cannot serve the request."""


class RetrieverIndexRebuildRequiredError(RetrieverError):
    """Raised when retrieval requires an explicit index rebuild."""


class RetrieverIndexRebuildInProgressError(RetrieverError):
    """Raised when a rebuild has no compatible active generation."""
