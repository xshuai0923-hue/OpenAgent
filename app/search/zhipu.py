"""Fixed-profile Zhipu public Web Search Provider."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app.search.base import SearchProvider
from app.search.exceptions import SearchError, SearchTransportError
from app.search.models import SearchProviderConfig, SearchRequest, SearchResult

_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
_MODEL = "web-search-pro"
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class ZhipuSearchProvider(SearchProvider):
    """Search through the single approved Zhipu endpoint/model profile."""

    def __init__(
        self,
        config: SearchProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._client = httpx.AsyncClient(
            base_url=_BASE_URL,
            timeout=config.timeout,
            headers={"Authorization": f"Bearer {config.api_key}"},
            follow_redirects=False,
            transport=transport,
        )
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._sleeper = sleeper
        self._closed = False
        self._close_lock = asyncio.Lock()

    async def search(self, request: SearchRequest) -> tuple[SearchResult, ...]:
        if self._closed:
            raise SearchError("Web search provider is closed")
        delay = 0.25
        for attempt in range(2):
            try:
                await self._acquire()
                try:
                    response = await self._client.post(
                        "chat/completions",
                        json={
                            "model": _MODEL,
                            "messages": [{"role": "user", "content": request.query}],
                            "stream": False,
                        },
                    )
                    response.raise_for_status()
                finally:
                    self._semaphore.release()
                return self._parse(response)
            except SearchTransportError as error:
                if not error.retryable or attempt == 1:
                    raise SearchTransportError(
                        "Web search request failed",
                        retryable=False,
                    ) from error
                await self._sleeper(error.retry_after or delay)
                delay = min(delay * 2, 2.0)
            except httpx.TimeoutException as error:
                if attempt == 1:
                    raise SearchTransportError(
                        "Web search request failed", retryable=False
                    ) from error
                await self._sleeper(delay)
                delay = min(delay * 2, 2.0)
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                retryable = status in _RETRYABLE_STATUSES
                retry_after = (
                    self._retry_after(error.response) if status == 429 else None
                )
                failure = SearchTransportError(
                    "Web search provider returned an HTTP error",
                    retryable=retryable,
                    retry_after=retry_after,
                )
                if not failure.retryable or attempt == 1:
                    raise SearchTransportError(
                        "Web search request failed", retryable=False
                    ) from error
                await self._sleeper(failure.retry_after or delay)
                delay = min(delay * 2, 2.0)
            except httpx.RequestError as error:
                if attempt == 1:
                    raise SearchTransportError(
                        "Web search request failed", retryable=False
                    ) from error
                await self._sleeper(delay)
                delay = min(delay * 2, 2.0)
        raise AssertionError("Web search retry loop exhausted")

    async def _acquire(self) -> None:
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=self._config.timeout,
            )
        except TimeoutError as error:
            raise SearchTransportError(
                "Web search concurrency limit timed out",
                retryable=True,
            ) from error

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        value = response.headers.get("Retry-After")
        if value is None:
            return None
        try:
            delay = float(value)
        except ValueError:
            return None
        return delay if 0 < delay <= 2 else None

    @staticmethod
    def _parse(response: httpx.Response) -> tuple[SearchResult, ...]:
        try:
            data: Any = response.json()
            calls = data["choices"][0]["message"]["tool_calls"]
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise SearchError(
                "Web search provider returned an invalid response"
            ) from error
        if not isinstance(calls, list):
            raise SearchError("Web search provider returned an invalid response")
        result_calls = [
            call for call in calls if isinstance(call, dict) and "search_result" in call
        ]
        if len(result_calls) != 1:
            raise SearchError("Web search provider returned an invalid response")
        raw_results = result_calls[0]["search_result"]
        if not isinstance(raw_results, list):
            raise SearchError("Web search provider returned an invalid response")
        results: list[SearchResult] = []
        invalid_items = 0
        for item in raw_results:
            if not isinstance(item, dict):
                invalid_items += 1
                continue
            try:
                result = SearchResult(
                    title=item["title"],
                    url=item["link"],
                    snippet=item["content"],
                )
            except (KeyError, TypeError, SearchError):
                invalid_items += 1
                continue
            results.append(result)
            if len(results) == 5:
                break
        if raw_results and not results and invalid_items:
            raise SearchError("Web search provider returned an invalid response")
        return tuple(results)

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            await self._client.aclose()
