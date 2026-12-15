"""Sanitized Prompt management errors."""

from app.core.exceptions import ApplicationError


class PromptServiceError(ApplicationError):
    code = "prompt_failure"


class PromptValidationError(PromptServiceError):
    code = "invalid_input"


class PromptNotFoundError(PromptServiceError):
    code = "prompt_not_found"


class DuplicatePromptError(PromptServiceError):
    code = "duplicate_prompt"


class PromptUnavailableError(PromptServiceError):
    code = "prompt_unavailable"
