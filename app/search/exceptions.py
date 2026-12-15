"""Framework-independent Web Search exceptions."""

from app.core.exceptions import ApplicationError


class SearchError(ApplicationError):
    """Base exception for bounded Web Search failures."""


class SearchTransportError(SearchError):
    """Classify a sanitized Web Search transport failure."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
