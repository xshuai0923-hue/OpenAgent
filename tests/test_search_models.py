"""Tests for bounded provider-independent Web Search models."""

import pytest

from app.search import SearchError, SearchRequest, SearchResult, WebSearchEvidence


def test_search_models_accept_bounded_public_results_and_evidence() -> None:
    result = SearchResult(
        title="Official page",
        url="https://example.test/path",
        snippet="Public summary",
    )
    evidence = WebSearchEvidence(performed=True, sources=(result,))

    assert SearchRequest(query="public information").max_results == 5
    assert evidence.outcome == "matches"
    assert evidence.sources == (result,)
    assert WebSearchEvidence(performed=True, sources=()).outcome == "no_matches"


@pytest.mark.parametrize(
    "query",
    ["", " ", "x" * 501, "bad\x00query", "bad\nquery"],
)
def test_search_request_rejects_invalid_query(query: str) -> None:
    with pytest.raises(SearchError):
        SearchRequest(query=query)


def test_search_request_rejects_model_controlled_result_count() -> None:
    with pytest.raises(SearchError):
        SearchRequest(query="query", max_results=4)


@pytest.mark.parametrize(
    ("title", "url", "snippet"),
    [
        ("", "https://example.test", "text"),
        ("x" * 301, "https://example.test", "text"),
        ("title", "", "text"),
        ("title", "ftp://example.test", "text"),
        ("title", "https://user:secret@example.test", "text"),
        ("title", "https://example.test/" + "x" * 2048, "text"),
        ("title", "https://example.test", "x" * 2001),
    ],
)
def test_search_result_rejects_unsafe_or_oversized_values(
    title: str,
    url: str,
    snippet: str,
) -> None:
    with pytest.raises(SearchError):
        SearchResult(title=title, url=url, snippet=snippet)


def test_search_evidence_is_immutable_and_requires_performed_true() -> None:
    source = SearchResult("Title", "https://example.test", "")
    original = [source]
    evidence = WebSearchEvidence(performed=True, sources=original)
    original.clear()

    assert evidence.sources == (source,)
    with pytest.raises(SearchError):
        WebSearchEvidence(performed=False, sources=())  # type: ignore[arg-type]
