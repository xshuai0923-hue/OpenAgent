"""Immutable provider-independent Web Search models."""

import math
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlparse

from app.search.exceptions import SearchError


@dataclass(frozen=True)
class SearchProviderConfig:
    """Contain fixed-profile Zhipu Web Search construction inputs."""

    api_key: str = field(repr=False)
    timeout: float = 15.0
    max_concurrency: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise SearchError("Web search credential is invalid")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or not 1 <= self.timeout <= 60
        ):
            raise SearchError("Web search timeout is invalid")
        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or not 1 <= self.max_concurrency <= 8
        ):
            raise SearchError("Web search concurrency is invalid")


@dataclass(frozen=True)
class SearchRequest:
    """Describe one bounded public-web query."""

    query: str
    max_results: int = 5

    def __post_init__(self) -> None:
        if (
            not isinstance(self.query, str)
            or not self.query.strip()
            or len(self.query) > 500
            or any(
                ord(character) < 32 or ord(character) == 127 for character in self.query
            )
        ):
            raise SearchError("Web search query is invalid")
        if self.max_results != 5:
            raise SearchError("Web search result count is invalid")


@dataclass(frozen=True)
class SearchResult:
    """Contain one bounded public search result."""

    title: str
    url: str
    snippet: str

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not 1 <= len(self.title) <= 300:
            raise SearchError("Web search result is invalid")
        if not isinstance(self.url, str) or not 1 <= len(self.url) <= 2_048:
            raise SearchError("Web search result is invalid")
        if not isinstance(self.snippet, str) or len(self.snippet) > 2_000:
            raise SearchError("Web search result is invalid")
        try:
            parsed = urlparse(self.url)
            port = parsed.port
        except ValueError as error:
            raise SearchError("Web search result is invalid") from error
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or port is not None
            and not 1 <= port <= 65_535
        ):
            raise SearchError("Web search result is invalid")


@dataclass(frozen=True)
class WebSearchEvidence:
    """Describe a completed search without exposing snippets."""

    performed: Literal[True]
    sources: tuple[SearchResult, ...]
    outcome: Literal["matches", "no_matches"] = field(init=False)

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if self.performed is not True or len(sources) > 10:
            raise SearchError("Web search evidence is invalid")
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "outcome", "matches" if sources else "no_matches")
