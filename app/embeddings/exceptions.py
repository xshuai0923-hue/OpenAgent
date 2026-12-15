"""Framework-independent embedding exceptions."""

from app.core.exceptions import ApplicationError


class EmbeddingError(ApplicationError):
    """Raised when embedding input or output is invalid."""


class EmbeddingTransportError(EmbeddingError):
    """Sanitized transport failure with an Internal retry classification."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable
