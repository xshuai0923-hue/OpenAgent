"""Internal immutable models for context-window selection."""

from dataclasses import dataclass

from app.context.exceptions import _ContextError
from app.providers.models import Message


def _require_int(value: object, *, name: str, minimum: int) -> int:
    """Return a validated integer token value."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _ContextError(
            f"{name} must be an integer greater than or equal to {minimum}"
        )
    return value


@dataclass(frozen=True)
class _ContextPolicy:
    """Contain an explicit total capacity and output reservation."""

    max_tokens: int
    reserved_tokens: int

    def __post_init__(self) -> None:
        """Validate the explicit context budget."""
        _require_int(self.max_tokens, name="max_tokens", minimum=1)
        _require_int(self.reserved_tokens, name="reserved_tokens", minimum=1)
        if self.reserved_tokens >= self.max_tokens:
            raise _ContextError("reserved_tokens must be less than max_tokens")

    @property
    def input_budget(self) -> int:
        """Return the capacity available to messages and tool definitions."""
        return self.max_tokens - self.reserved_tokens


@dataclass(frozen=True)
class _ContextWindow:
    """Contain one immutable bounded model-input view."""

    messages: tuple[Message, ...]
    token_count: int
    max_tokens: int
    omitted_messages: int

    def __post_init__(self) -> None:
        """Validate the selected view without copying its messages."""
        if not isinstance(self.messages, tuple):
            raise _ContextError("messages must be a tuple")
        _require_int(self.token_count, name="token_count", minimum=0)
        _require_int(self.max_tokens, name="max_tokens", minimum=1)
        _require_int(self.omitted_messages, name="omitted_messages", minimum=0)
        if self.token_count > self.max_tokens:
            raise _ContextError("token_count must not exceed max_tokens")
