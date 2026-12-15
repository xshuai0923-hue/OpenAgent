"""Tests for the bounded model-facing public Web Search tool."""

import asyncio

import pytest

from app.search import SearchError, SearchRequest, SearchResult
from app.tools import ToolCall, WebSearchTool, WebSearchToolUnavailableError


class _SearchProviderProbe:
    def __init__(
        self,
        results: tuple[SearchResult, ...] = (),
        failure: BaseException | None = None,
    ) -> None:
        self.results = results
        self.failure = failure
        self.requests: list[SearchRequest] = []

    async def search(self, request: SearchRequest) -> tuple[SearchResult, ...]:
        self.requests.append(request)
        if self.failure is not None:
            raise self.failure
        return self.results


def test_web_search_tool_returns_bounded_content_and_match_evidence() -> None:
    source = SearchResult(
        "Official",
        "https://example.test/official",
        "Public summary",
    )
    provider = _SearchProviderProbe((source,))
    tool = WebSearchTool(provider)  # type: ignore[arg-type]
    call = ToolCall(
        tool_name="search_public_web",
        arguments={"query": "public query"},
        call_id="call-1",
    )

    result = asyncio.run(tool.invoke(call))

    assert provider.requests == [SearchRequest("public query")]
    assert len(result.content.encode("utf-8")) <= 16 * 1024
    assert "Public summary" in result.content
    assert result.web_search is not None
    assert result.web_search.outcome == "matches"
    assert result.web_search.sources == (source,)


def test_web_search_tool_distinguishes_completed_empty_search() -> None:
    tool = WebSearchTool(_SearchProviderProbe())  # type: ignore[arg-type]

    result = asyncio.run(
        tool.invoke(
            ToolCall(
                tool_name="search_public_web",
                arguments={"query": "nothing"},
            )
        )
    )

    assert result.web_search is not None
    assert result.web_search.outcome == "no_matches"
    assert result.web_search.sources == ()


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": 1},
        {"query": ""},
        {"query": "query", "count": 10},
        {"query": "x" * 501},
    ],
)
def test_web_search_tool_rejects_invalid_model_arguments(
    arguments: dict[str, object],
) -> None:
    tool = WebSearchTool(_SearchProviderProbe())  # type: ignore[arg-type]

    with pytest.raises(Exception, match="Web search call is invalid"):
        asyncio.run(
            tool.invoke(ToolCall(tool_name="search_public_web", arguments=arguments))
        )


def test_web_search_tool_converts_provider_failure_to_fatal_tool_error() -> None:
    provider = _SearchProviderProbe(failure=SearchError("sensitive response"))
    tool = WebSearchTool(provider)  # type: ignore[arg-type]

    with pytest.raises(WebSearchToolUnavailableError, match="Web search unavailable"):
        asyncio.run(
            tool.invoke(
                ToolCall(
                    tool_name="search_public_web",
                    arguments={"query": "query"},
                )
            )
        )


def test_web_search_tool_bounds_large_aggregate_without_failing_search() -> None:
    results = tuple(
        SearchResult(
            title="T" * 300,
            url=f"https://example.test/{index}/" + "u" * 1900,
            snippet="s" * 2000,
        )
        for index in range(5)
    )
    tool = WebSearchTool(_SearchProviderProbe(results))  # type: ignore[arg-type]

    result = asyncio.run(
        tool.invoke(
            ToolCall(
                tool_name="search_public_web",
                arguments={"query": "query"},
            )
        )
    )

    assert len(result.content.encode("utf-8")) <= 16 * 1024
    assert result.web_search is not None
    assert result.web_search.outcome == "matches"
    assert len(result.web_search.sources) == 5
