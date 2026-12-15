"""Tests for retrieval-augmented context models."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from app.documents import Chunk
from app.rag import RagContext
from app.vectorstores import SearchResult


def test_rag_context_preserves_chunk_objects() -> None:
    chunk = Chunk(content="context", source=Path("document.txt"), index=0)

    context = RagContext(chunks=[chunk])

    assert context.chunks == [chunk]
    assert context.chunks[0] is chunk


def test_rag_context_allows_empty_chunks() -> None:
    assert RagContext(chunks=[]).chunks == []


def test_rag_context_distinguishes_legacy_and_completed_empty_results() -> None:
    assert RagContext(chunks=[]).results is None
    assert RagContext(chunks=[], results=()).results == ()


def test_rag_context_preserves_ordered_result_snapshot() -> None:
    first = Chunk(content="first", source=Path("document.txt"), index=0)
    second = Chunk(content="second", source=Path("document.txt"), index=1)
    results = (
        SearchResult(chunk=first, score=0.9),
        SearchResult(chunk=second, score=0.8),
    )

    context = RagContext(chunks=[first, second], results=results)

    assert context.results == results


def test_rag_context_rejects_inconsistent_result_snapshot() -> None:
    chunk = Chunk(content="first", source=Path("document.txt"), index=0)
    other = Chunk(content="other", source=Path("document.txt"), index=1)

    with pytest.raises(ValueError, match="inconsistent"):
        RagContext(
            chunks=[chunk],
            results=(SearchResult(chunk=other, score=0.9),),
        )


def test_rag_context_is_frozen() -> None:
    context = RagContext(chunks=[])

    with pytest.raises(FrozenInstanceError):
        context.chunks = []
