"""Internal failures raised while selecting a bounded model-input context."""


class _ContextError(Exception):
    """Base failure for internal context-window behavior."""


class _ContextOverflowError(_ContextError):
    """Indicate that required messages cannot fit the input budget."""
