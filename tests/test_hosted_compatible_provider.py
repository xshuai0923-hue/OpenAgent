"""Tests for bounded credential-required hosted compatible providers."""

import httpx
import pytest

from app.providers import BaseProvider, GenerationRequest, ProviderConfig, ProviderError
from app.providers.compatible import _HostedCompatibleProvider
from app.providers.models import Message
from app.tools import ToolDefinition


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_hosted_provider_uses_authenticated_chat_completions_subset() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "world"}}]},
        )

    provider = _HostedCompatibleProvider(
        ProviderConfig(
            api_key="hosted-secret",
            base_url="https://provider.example/v1",
            model="hosted-model",
            timeout=30,
        ),
        transport=httpx.MockTransport(handler),
    )
    try:
        response = await provider.generate(
            GenerationRequest(
                messages=[Message(role="user", content="hello")],
                temperature=0.2,
                max_tokens=64,
            )
        )
    finally:
        await provider.close()

    assert isinstance(provider, BaseProvider)
    assert response.text == "world"
    assert len(requests) == 1
    request = requests[0]
    assert request.url == "https://provider.example/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer hosted-secret"
    assert request.read() == (
        b'{"model":"hosted-model","messages":[{"role":"user",'
        b'"content":"hello"}],"temperature":0.2,"max_tokens":64}'
    )


@pytest.mark.anyio
async def test_hosted_provider_rejects_tools_before_network_dispatch() -> None:
    dispatched = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal dispatched
        dispatched = True
        return httpx.Response(500, request=request)

    provider = _HostedCompatibleProvider(
        ProviderConfig(
            api_key="hosted-secret",
            base_url="https://provider.example/v1",
            model="hosted-model",
            timeout=30,
        ),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(ProviderError, match="does not support tools"):
            await provider.generate(
                GenerationRequest(
                    messages=[Message(role="user", content="hello")],
                    tools=(
                        ToolDefinition(
                            name="search",
                            description="Search documents",
                        ),
                    ),
                )
            )
    finally:
        await provider.close()

    assert dispatched is False


@pytest.mark.anyio
async def test_supported_hosted_provider_executes_two_round_tool_contract() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-time",
                                        "type": "function",
                                        "function": {
                                            "name": "get_current_datetime",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "It is now 08:00."}}]},
        )

    provider = _HostedCompatibleProvider(
        ProviderConfig(
            api_key="hosted-secret",
            base_url="https://provider.example/v1",
            model="glm-5.3",
            timeout=30,
        ),
        tool_capability="supported",
        transport=httpx.MockTransport(handler),
    )
    definition = ToolDefinition(
        name="get_current_datetime",
        description="Return the configured local current date and time.",
    )
    try:
        first = await provider.generate(
            GenerationRequest(
                messages=[Message(role="user", content="What time is it?")],
                tools=(definition,),
            )
        )
        second = await provider.generate(
            GenerationRequest(
                messages=[
                    Message(
                        role="assistant",
                        content="",
                        tool_calls=first.tool_calls,
                    ),
                    Message(
                        role="tool",
                        content='{"current_datetime":"2026-10-12T08:00:00+08:00",'
                        '"utc_offset_minutes":480}',
                        tool_call_id="call-time",
                    ),
                ],
                tools=(definition,),
            )
        )
    finally:
        await provider.close()

    assert first.tool_calls[0].call_id == "call-time"
    assert second.text == "It is now 08:00."
    first_payload = __import__("json").loads(requests[0].read())
    assert first_payload["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
