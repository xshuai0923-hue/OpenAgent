"""Framework-independent chat service exceptions."""

from app.core.exceptions import ApplicationError


class ChatServiceError(ApplicationError):
    """Raised when a chat request cannot be completed."""


class ChatRetrievalUnavailableError(ChatServiceError):
    """Raised when explicitly requested retrieval is unavailable."""


class ChatIndexRebuildRequiredError(ChatServiceError):
    """Raised when retrieval requires an explicit index rebuild."""


class ChatIndexRebuildInProgressError(ChatServiceError):
    """Raised when an index rebuild has no usable generation."""


class ChatPromptValidationError(ChatServiceError):
    """Raised when managed-Prompt runtime input cannot be rendered."""


class ChatPromptNotFoundError(ChatServiceError):
    """Raised when the selected Prompt or version does not exist."""


class ChatPromptUnavailableError(ChatServiceError):
    """Raised when explicitly selected Prompt infrastructure is unavailable."""


class ChatPromptFailureError(ChatServiceError):
    """Raised when a managed-Prompt operation fails safely."""
