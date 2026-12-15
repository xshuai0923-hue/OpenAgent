"""Data models for retrieval-augmented context."""

from dataclasses import dataclass

from app.documents.models import Chunk
from app.vectorstores.models import SearchResult


@dataclass(frozen=True)
class RagContext:
    """Contain document chunks selected as prompt context."""

    chunks: list[Chunk]
    retrieval_performed: bool = True
    results: tuple[SearchResult, ...] | None = None

    def __post_init__(self) -> None:
        if self.results is None:
            return
        results = tuple(self.results)
        if len(results) != len(self.chunks) or any(
            result.chunk != chunk
            for result, chunk in zip(results, self.chunks, strict=True)
        ):
            raise ValueError("RAG context result snapshot is inconsistent")
        object.__setattr__(self, "results", results)
