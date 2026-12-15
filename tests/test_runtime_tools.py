"""Tests for bounded production tool routing in the default runtime."""

import asyncio
from pathlib import Path

import pytest

from app.agents import AgentExecutionState, AgentPhase, AgentResult
from app.agents.exceptions import AgentWebSearchUnavailableError
from app.chat import ChatRequest, ChatService
from app.documents import Chunk
from app.prompts import PromptResolution, RuntimePromptRequest
from app.providers.models import Message
from app.rag import RagContext
from app.retrievers import RetrievalRequest
from app.retrievers.models import SearchResult
from app.runtime import (
    DefaultAgentRuntime,
    RuntimeRequest,
    RuntimeResponse,
    RuntimeToolsUnavailableError,
    RuntimeWebSearchUnavailableError,
)
from app.search import SearchResult as WebSearchResult
from app.search import WebSearchEvidence


class ChatProbe(ChatService):
    def __init__(self) -> None:
        self.calls: list[ChatRequest] = []


class AgentProbe:
    def __init__(self, result: AgentResult) -> None:
        self.result = result
        self.calls: list[ChatRequest] = []

    async def run(self, request: ChatRequest) -> AgentResult:
        self.calls.append(request)
        return self.result


class FailingAgentProbe(AgentProbe):
    async def run(self, request: ChatRequest) -> AgentResult:
        self.calls.append(request)
        raise AgentWebSearchUnavailableError("sensitive provider detail")


def request(*, enabled: bool) -> RuntimeRequest:
    return RuntimeRequest(
        user_prompt="What time is it?",
        system_prompt=None,
        enable_rag=False,
        enable_tools=enabled,
    )


def result() -> AgentResult:
    messages = (
        Message(role="user", content="What time is it?"),
        Message(role="assistant", content="It is 08:00."),
    )
    return AgentResult(
        response="It is 08:00.",
        messages=messages,
        final_state=AgentExecutionState(AgentPhase.FINISHED, messages, 2),
    )


def test_explicit_tools_are_rejected_before_agent_when_unavailable() -> None:
    agent = AgentProbe(result())
    runtime = DefaultAgentRuntime(
        ChatProbe(),
        agent_loop=agent,  # type: ignore[arg-type]
        tools_available=False,
    )

    with pytest.raises(RuntimeToolsUnavailableError):
        asyncio.run(runtime.run(request(enabled=True)))

    assert agent.calls == []


def test_explicit_tools_use_bounded_agent_loop() -> None:
    agent = AgentProbe(result())
    runtime = DefaultAgentRuntime(
        ChatProbe(),
        agent_loop=agent,  # type: ignore[arg-type]
        tools_available=True,
    )

    response = asyncio.run(runtime.run(request(enabled=True)))

    assert response == RuntimeResponse(response="It is 08:00.")
    assert len(agent.calls) == 1
    assert agent.calls[0].user_prompt == "What time is it?"


def test_tools_false_preserves_legacy_agent_path() -> None:
    agent = AgentProbe(result())
    runtime = DefaultAgentRuntime(
        ChatProbe(),
        agent_loop=agent,  # type: ignore[arg-type]
        tools_available=False,
    )

    response = asyncio.run(runtime.run(request(enabled=False)))

    assert response.response == "It is 08:00."
    assert len(agent.calls) == 1


def test_tool_path_preserves_retrieval_and_prompt_evidence() -> None:
    base = result()
    chunk = Chunk(content="fact", source=Path("facts.txt"), index=3)
    agent = AgentProbe(
        AgentResult(
            response=base.response,
            messages=base.messages,
            final_state=base.final_state,
            rag_context=RagContext(
                chunks=(chunk,),
                results=(SearchResult(chunk=chunk, score=0.9),),
            ),
            prompt_resolution=PromptResolution("prompt-id", 2),
        )
    )
    runtime = DefaultAgentRuntime(
        ChatProbe(),
        agent_loop=agent,  # type: ignore[arg-type]
        tools_available=True,
    )
    runtime_request = RuntimeRequest(
        user_prompt="What time is it?",
        system_prompt=None,
        enable_rag=True,
        enable_tools=True,
        retrieval_request=RetrievalRequest(query="time", top_k=1),
        prompt_request=RuntimePromptRequest(prompt_id="prompt-id"),
    )

    response = asyncio.run(runtime.run(runtime_request))

    assert response.retrieval is not None
    assert response.retrieval.citations[0].source_name == "facts.txt"
    assert response.prompt_resolution == PromptResolution("prompt-id", 2)


def test_tool_path_preserves_safe_web_search_evidence() -> None:
    base = result()
    evidence = WebSearchEvidence(
        performed=True,
        sources=(
            WebSearchResult(
                title="Example source",
                url="https://example.test/article",
                snippet="not exposed by runtime",
            ),
        ),
    )
    agent = AgentProbe(
        AgentResult(
            response=base.response,
            messages=base.messages,
            final_state=base.final_state,
            web_search=evidence,
        )
    )
    runtime = DefaultAgentRuntime(
        ChatProbe(),
        agent_loop=agent,  # type: ignore[arg-type]
        tools_available=True,
    )

    response = asyncio.run(runtime.run(request(enabled=True)))

    assert response.web_search is not None
    assert response.web_search.outcome == "matches"
    assert response.web_search.sources[0].title == "Example source"
    assert response.web_search.sources[0].url == "https://example.test/article"
    assert not hasattr(response.web_search.sources[0], "snippet")


def test_web_search_failure_is_classified_and_preserves_cause() -> None:
    agent = FailingAgentProbe(result())
    runtime = DefaultAgentRuntime(
        ChatProbe(),
        agent_loop=agent,  # type: ignore[arg-type]
        tools_available=True,
    )

    with pytest.raises(RuntimeWebSearchUnavailableError) as captured:
        asyncio.run(runtime.run(request(enabled=True)))

    assert isinstance(captured.value.__cause__, AgentWebSearchUnavailableError)
    assert len(agent.calls) == 1
