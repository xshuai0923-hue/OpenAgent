"""Framework-independent runtime exceptions."""

from app.core.exceptions import ApplicationError


class RuntimeError(ApplicationError):
    """Base exception for failures in the runtime layer."""


class RuntimeRetrievalUnavailableError(RuntimeError):
    """Raised when explicitly requested retrieval is unavailable."""


class RuntimeIndexRebuildRequiredError(RuntimeError):
    """Raised when retrieval requires an explicit index rebuild."""


class RuntimeIndexRebuildInProgressError(RuntimeError):
    """Raised when an index rebuild has no usable generation."""


class RuntimePromptValidationError(RuntimeError):
    """Raised for invalid managed-Prompt execution input."""


class RuntimePromptNotFoundError(RuntimeError):
    """Raised when a selected managed Prompt or version is missing."""


class RuntimePromptUnavailableError(RuntimeError):
    """Raised when selected managed-Prompt infrastructure is unavailable."""


class RuntimePromptFailureError(RuntimeError):
    """Raised when a managed-Prompt operation fails safely."""


class RuntimeToolsUnavailableError(RuntimeError):
    """Raised when explicitly requested tools are unavailable."""


class RuntimeWebSearchUnavailableError(RuntimeError):
    """Raised when an Agent-selected Web Search cannot be completed."""
