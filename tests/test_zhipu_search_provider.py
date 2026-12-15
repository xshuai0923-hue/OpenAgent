"""MockTransport tests for the fixed Zhipu Web Search Provider."""

import asyncio
import json

import httpx
import pytest

from app.search import (
    SearchError,
    SearchProviderConfig,
    SearchRequest,
    SearchTransportError,
    ZhipuSearchProvider,
)


def _response(results: list[dict[str, object]]) -> dict[str, object]:
    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "intent", "type": "search_intent"},
                        {
                            "id": "results",
                            "type": "search_result",
                            "search_result": results,
                        },
                    ],
                },
                "finish_reason": "stop",
            }
        ]
    }


def _config(**values: object) -> SearchProviderConfig:
    return SearchProviderConfig(
        api_key="search-secret",
        timeout=float(values.get("timeout", 15.0)),
        max_concurrency=int(values.get("max_concurrency", 2)),
    )


def test_zhipu_search_provider_maps_fixed_request_and_bounded_results() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_response(
                [
                    {
                        "title": "Official",
                        "link": "https://example.test/official",
                        "content": "Summary",
                        "index": 0,
                        "refer": "ref",
                    }
                ]
            ),
        )

    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(provider.search(SearchRequest("public query")))
    asyncio.run(provider.close())

    assert captured == {
        "url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        "authorization": "Bearer search-secret",
        "body": {
            "model": "web-search-pro",
            "messages": [{"role": "user", "content": "public query"}],
            "stream": False,
        },
    }
    assert len(result) == 1
    assert result[0].title == "Official"
    assert result[0].url == "https://example.test/official"
    assert result[0].snippet == "Summary"


def test_zhipu_search_provider_accepts_empty_results() -> None:
    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=_response([]))
        ),
    )

    assert asyncio.run(provider.search(SearchRequest("query"))) == ()
    asyncio.run(provider.close())


def test_zhipu_search_provider_skips_unreferenceable_items() -> None:
    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json=_response(
                    [
                        {"title": "No URL", "content": "Summary"},
                        {
                            "title": "Usable",
                            "link": "https://example.test/usable",
                            "content": "Summary",
                        },
                    ]
                ),
            )
        ),
    )

    results = asyncio.run(provider.search(SearchRequest("query")))

    assert [item.title for item in results] == ["Usable"]
    asyncio.run(provider.close())


@pytest.mark.parametrize(
    "payload",
    [
        b"not-json",
        json.dumps({}).encode(),
        json.dumps(_response([{"title": "missing fields"}])).encode(),
        json.dumps(_response("not-a-list")).encode(),
    ],
)
def test_zhipu_search_provider_rejects_invalid_responses(payload: bytes) -> None:
    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=payload)
        ),
    )

    with pytest.raises(SearchError, match="invalid"):
        asyncio.run(provider.search(SearchRequest("query")))
    asyncio.run(provider.close())


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_zhipu_search_provider_does_not_retry_deterministic_4xx(status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"sensitive": "provider-body"})

    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(handler),
        sleeper=lambda delay: asyncio.sleep(0),
    )

    with pytest.raises(SearchTransportError, match="failed"):
        asyncio.run(provider.search(SearchRequest("query")))
    assert calls == 1
    asyncio.run(provider.close())


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_zhipu_search_provider_retries_approved_statuses_once(status: int) -> None:
    calls = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status, headers={"Retry-After": "1"})
        return httpx.Response(200, json=_response([]))

    async def sleeper(delay: float) -> None:
        delays.append(delay)

    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(handler),
        sleeper=sleeper,
    )

    assert asyncio.run(provider.search(SearchRequest("query"))) == ()
    assert calls == 2
    assert delays == [1.0 if status == 429 else 0.25]
    asyncio.run(provider.close())


@pytest.mark.parametrize("failure", ["timeout", "network"])
def test_zhipu_search_provider_retries_transient_request_failure(failure: str) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if failure == "timeout":
            raise httpx.ReadTimeout("sensitive", request=request)
        raise httpx.ConnectError("sensitive", request=request)

    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(handler),
        sleeper=lambda delay: asyncio.sleep(0),
    )

    with pytest.raises(SearchTransportError, match="failed"):
        asyncio.run(provider.search(SearchRequest("query")))
    assert calls == 2
    asyncio.run(provider.close())


def test_zhipu_search_provider_enforces_shared_concurrency_limit() -> None:
    active = 0
    maximum = 0
    both_started = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        if active == 1:
            both_started.set()
        await release.wait()
        active -= 1
        return httpx.Response(200, json=_response([]))

    async def exercise() -> None:
        provider = ZhipuSearchProvider(
            _config(max_concurrency=1),
            transport=httpx.MockTransport(handler),
        )
        first = asyncio.create_task(provider.search(SearchRequest("first")))
        await both_started.wait()
        second = asyncio.create_task(provider.search(SearchRequest("second")))
        await asyncio.sleep(0)
        assert maximum == 1
        release.set()
        await asyncio.gather(first, second)
        await provider.close()

    asyncio.run(exercise())
    assert maximum == 1


def test_zhipu_search_provider_close_is_idempotent_and_blocks_new_calls() -> None:
    provider = ZhipuSearchProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=_response([]))
        ),
    )

    asyncio.run(provider.close())
    asyncio.run(provider.close())
    with pytest.raises(SearchError, match="closed"):
        asyncio.run(provider.search(SearchRequest("query")))
