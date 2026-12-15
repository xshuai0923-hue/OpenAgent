"""Bounded model-facing public Web Search tool."""

import json

from app.search import (
    SearchError,
    SearchProvider,
    SearchRequest,
    SearchResult,
    WebSearchEvidence,
)
from app.tools.base import BaseTool
from app.tools.exceptions import ToolError, WebSearchToolUnavailableError
from app.tools.models import ToolCall, ToolDefinition, ToolParameter, ToolResult

_MAX_CONTENT_BYTES = 16 * 1024


class WebSearchTool(BaseTool):
    """Execute one fixed-profile public Web Search request."""

    _DEFINITION = ToolDefinition(
        name="search_public_web",
        description="Search current public web information and return sources.",
        parameters=(
            ToolParameter(
                name="query",
                description="A concise public-web search query.",
            ),
        ),
    )

    def __init__(self, provider: SearchProvider) -> None:
        self._provider = provider

    @property
    def definition(self) -> ToolDefinition:
        return self._DEFINITION

    async def invoke(self, call: ToolCall) -> ToolResult:
        arguments = dict(call.arguments)
        query = arguments.get("query")
        if (
            call.tool_name != self._DEFINITION.name
            or set(arguments) != {"query"}
            or not isinstance(query, str)
        ):
            raise ToolError("Web search call is invalid")
        try:
            request = SearchRequest(query=query)
        except SearchError as error:
            raise ToolError("Web search call is invalid") from error
        try:
            results = await self._provider.search(request)
            content, included_results = self._bounded_content(results)
            evidence = WebSearchEvidence(
                performed=True,
                sources=included_results,
            )
        except SearchError as error:
            raise WebSearchToolUnavailableError("Web search unavailable") from error
        return ToolResult(content=content, web_search=evidence)

    @staticmethod
    def _bounded_content(
        results: tuple[SearchResult, ...],
    ) -> tuple[str, tuple[SearchResult, ...]]:
        records: list[dict[str, str]] = []
        included: list[SearchResult] = []
        for item in results:
            candidate = [
                *records,
                {"title": item.title, "url": item.url, "snippet": ""},
            ]
            if (
                len(WebSearchTool._encode(candidate).encode("utf-8"))
                > _MAX_CONTENT_BYTES
            ):
                break
            records = candidate
            included.append(item)

        for index, item in enumerate(included):
            low = 0
            high = len(item.snippet)
            while low < high:
                midpoint = (low + high + 1) // 2
                records[index]["snippet"] = item.snippet[:midpoint]
                if (
                    len(WebSearchTool._encode(records).encode("utf-8"))
                    <= _MAX_CONTENT_BYTES
                ):
                    low = midpoint
                else:
                    high = midpoint - 1
            records[index]["snippet"] = item.snippet[:low]
        return WebSearchTool._encode(records), tuple(included)

    @staticmethod
    def _encode(records: list[dict[str, str]]) -> str:
        return json.dumps(
            {"results": records},
            ensure_ascii=False,
            separators=(",", ":"),
        )
