"""Provider-independent Web Search interface."""

from abc import ABC, abstractmethod

from app.search.models import SearchRequest, SearchResult


class SearchProvider(ABC):
    """Define bounded Web Search execution and lifecycle."""

    @abstractmethod
    async def search(self, request: SearchRequest) -> tuple[SearchResult, ...]:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError
