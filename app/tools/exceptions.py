"""Framework-independent tool exceptions."""

from app.core.exceptions import ApplicationError


class ToolError(ApplicationError):
    """Base exception for failures in the tool layer."""


class WebSearchToolUnavailableError(ToolError):
    """Fail one Agent request closed when Web Search infrastructure fails."""
