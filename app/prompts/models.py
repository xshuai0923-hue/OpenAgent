"""Frozen domain models for Prompt template management."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType

from app.prompts.exceptions import PromptValidationError

_VARIABLE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_RESERVED_RUNTIME_VARIABLES = frozenset({"question", "context"})


@dataclass(frozen=True)
class RuntimePromptRequest:
    """Select one immutable managed Prompt version for runtime rendering."""

    prompt_id: str
    version: int | None = None
    variables: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if (
            not isinstance(self.prompt_id, str)
            or not self.prompt_id.strip()
            or len(self.prompt_id) > 128
        ):
            raise PromptValidationError("Invalid input")
        if self.version is not None and (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version <= 0
        ):
            raise PromptValidationError("Invalid input")
        if not isinstance(self.variables, Mapping):
            raise PromptValidationError("Invalid input")
        copied = dict(self.variables)
        if len(copied) > 50 or any(
            not isinstance(name, str)
            or not _VARIABLE.fullmatch(name)
            or name in _RESERVED_RUNTIME_VARIABLES
            or not isinstance(value, str)
            or len(value) > 20_000
            for name, value in copied.items()
        ):
            raise PromptValidationError("Invalid input")
        object.__setattr__(self, "variables", MappingProxyType(copied))


@dataclass(frozen=True)
class PromptResolution:
    """Identify the immutable Prompt version used for one execution."""

    prompt_id: str
    version: int


@dataclass(frozen=True)
class PromptVersion:
    prompt_id: str
    version: int
    system_template: str
    user_template: str
    required_variables: tuple[str, ...]
    active: bool
    created_at: datetime


@dataclass(frozen=True)
class ManagedPrompt:
    prompt_id: str
    name: str
    active_version: int
    created_at: datetime
    versions: tuple[PromptVersion, ...]


@dataclass(frozen=True)
class PromptSummary:
    prompt_id: str
    name: str
    active_version: int
    created_at: datetime


@dataclass(frozen=True)
class RenderedPrompt:
    prompt_id: str
    version: int
    system_prompt: str
    user_prompt: str
