"""Implementation-independent runtime data models."""

import math
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Literal
from urllib.parse import urlparse

from app.prompts.models import PromptResolution, RuntimePromptRequest
from app.retrievers.models import RetrievalRequest
from app.runtime.exceptions import RuntimeError


@dataclass(frozen=True)
class RuntimeHistoryMessage:
    """Carry one validated, request-owned conversational history message."""

    role: Literal["user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if (
            self.role not in {"user", "assistant"}
            or not isinstance(self.content, str)
            or not self.content.strip()
            or len(self.content) > 20_000
        ):
            raise RuntimeError("Invalid runtime history message")


@dataclass(frozen=True)
class RetrievalCitation:
    """Expose safe display metadata for one retrieved result."""

    citation_id: int
    source_name: str
    chunk_index: int
    score: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.citation_id, bool)
            or not isinstance(self.citation_id, int)
            or self.citation_id <= 0
            or not isinstance(self.source_name, str)
            or not 1 <= len(self.source_name) <= 255
            or self.source_name in {".", ".."}
            or any(value in self.source_name for value in ("/", "\\", "\x00", ":"))
            or PurePath(self.source_name).name != self.source_name
            or Path(self.source_name).suffix.lower() != ".txt"
            or isinstance(self.chunk_index, bool)
            or not isinstance(self.chunk_index, int)
            or self.chunk_index < 0
            or isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
        ):
            raise RuntimeError("Invalid retrieval citation")


@dataclass(frozen=True)
class RuntimeRetrievalOutcome:
    """Describe a successfully completed retrieval operation."""

    performed: Literal[True]
    outcome: Literal["matches", "no_matches"]
    citations: tuple[RetrievalCitation, ...]

    def __post_init__(self) -> None:
        citations = tuple(self.citations)
        if self.performed is not True:
            raise RuntimeError("Invalid retrieval outcome")
        expected = "matches" if citations else "no_matches"
        if self.outcome != expected:
            raise RuntimeError("Invalid retrieval outcome")
        if any(item.citation_id != index for index, item in enumerate(citations, 1)):
            raise RuntimeError("Invalid retrieval citation order")
        object.__setattr__(self, "citations", citations)


@dataclass(frozen=True)
class RuntimeWebSearchSource:
    """Expose only safe public source metadata from a completed Web Search."""

    title: str
    url: str

    def __post_init__(self) -> None:
        try:
            parsed = urlparse(self.url)
        except (TypeError, ValueError) as error:
            raise RuntimeError("Invalid Web Search source") from error
        if (
            not isinstance(self.title, str)
            or not 1 <= len(self.title) <= 300
            or not isinstance(self.url, str)
            or not 1 <= len(self.url) <= 2_048
            or parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise RuntimeError("Invalid Web Search source")


@dataclass(frozen=True)
class RuntimeWebSearchOutcome:
    """Describe whether a completed Web Search found public sources."""

    performed: Literal[True]
    outcome: Literal["matches", "no_matches"]
    sources: tuple[RuntimeWebSearchSource, ...]

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if (
            self.performed is not True
            or len(sources) > 10
            or self.outcome != ("matches" if sources else "no_matches")
        ):
            raise RuntimeError("Invalid Web Search outcome")
        object.__setattr__(self, "sources", sources)


@dataclass(frozen=True)
class RuntimeRequest:
    """Describe one runtime request and its enabled capabilities."""

    user_prompt: str
    system_prompt: str | None
    enable_rag: bool
    enable_tools: bool
    retrieval_request: RetrievalRequest | None = None
    prompt_request: RuntimePromptRequest | None = None
    history: tuple[RuntimeHistoryMessage, ...] = ()

    def __post_init__(self) -> None:
        history = tuple(self.history)
        if len(history) > 20 or sum(len(item.content) for item in history) > 64_000:
            raise RuntimeError("Invalid runtime history")
        if any(
            item.role != ("user" if index % 2 == 0 else "assistant")
            for index, item in enumerate(history)
        ) or (history and history[-1].role != "assistant"):
            raise RuntimeError("Invalid runtime history")
        object.__setattr__(self, "history", history)


@dataclass(frozen=True)
class RuntimeResponse:
    """Contain the final text produced by a runtime."""

    response: str
    retrieval: RuntimeRetrievalOutcome | None = None
    prompt_resolution: PromptResolution | None = None
    web_search: RuntimeWebSearchOutcome | None = None
