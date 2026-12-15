"""Tests for the default agent runtime."""

import asyncio
from pathlib import Path

import pytest

from app.agents import AgentExecutionState, AgentLoop, AgentPhase, AgentResult
from app.chat import ChatOutcome, ChatRequest, ChatService, ChatServiceError
from app.chat.models import PreparedChat
from app.documents import Chunk
from app.prompts import PromptResolution, RuntimePromptRequest
from app.providers import GenerationResponse
from app.providers.models import Message
from app.rag import RagContext
from app.retrievers import RetrievalRequest
from app.runtime import (
    BaseRuntime,
    DefaultAgentRuntime,
    RetrievalCitation,
    RuntimeError,
    RuntimeHistoryMessage,
    RuntimeRequest,
    RuntimeResponse,
    RuntimeRetrievalOutcome,
)
from app.tools import ToolCall, ToolDefinition, ToolExecutor, ToolResult
from app.vectorstores import SearchResult


class RecordingChatService(ChatService):
    """Return a configured generation while recording chat requests."""

    def __init__(self, response: GenerationResponse) -> None:
        self.response = response
        self.requests: list[ChatRequest] = []

    async def chat(self, request: ChatRequest) -> GenerationResponse:
        self.requests.append(request)
        return self.response

    async def chat_with_outcome(self, request: ChatRequest) -> ChatOutcome:
        self.requests.append(request)
        return ChatOutcome(
            generation=self.response,
            rag_context=RagContext(chunks=[], results=()),
            prompt_resolution=(
                PromptResolution(request.prompt_request.prompt_id, 3)
                if request.prompt_request is not None
                else None
            ),
        )


class FailingChatService(ChatService):
    """Raise a configured chat service error."""

    def __init__(self, error: ChatServiceError) -> None:
        self.error = error
        self.call_count = 0

    async def chat(self, request: ChatRequest) -> GenerationResponse:
        self.call_count += 1
        raise self.error


class RecordingAgentLoop(AgentLoop):
    """Return a configured result while recording requests."""

    def __init__(self, result: AgentResult) -> None:
        self.result = result
        self.requests: list[ChatRequest] = []

    async def run(self, request: ChatRequest) -> AgentResult:
        self.requests.append(request)
        return self.result


class UnusedToolExecutor(ToolExecutor):
    """Fail if a direct-answer runtime regression unexpectedly invokes a tool."""

    def __init__(self) -> None:
        pass

    async def execute(self, call: ToolCall) -> ToolResult:
        raise AssertionError(f"unexpected tool execution: {call.tool_name}")


def test_run_without_rag_maps_request_and_returns_response() -> None:
    generation = GenerationResponse(text="answer")
    chat_service = RecordingChatService(generation)
    runtime = DefaultAgentRuntime(chat_service)
    request = RuntimeRequest(
        user_prompt="  question  ",
        system_prompt="system",
        enable_rag=False,
        enable_tools=False,
    )

    response = asyncio.run(runtime.run(request))

    assert isinstance(runtime, BaseRuntime)
    assert runtime._chat_service is chat_service
    assert runtime._tool_executor is None
    assert runtime._agent_loop is None
    assert chat_service.requests == [
        ChatRequest(
            user_prompt="  question  ",
            system_prompt="system",
            retrieval_request=None,
        )
    ]
    assert len(chat_service.requests) == 1
    assert response == RuntimeResponse(response="answer")
    assert generation.text == "answer"
    assert request == RuntimeRequest(
        user_prompt="  question  ",
        system_prompt="system",
        enable_rag=False,
        enable_tools=False,
    )


def test_run_with_request_history_bypasses_shared_agent_loop() -> None:
    chat_service = RecordingChatService(GenerationResponse(text="answer"))
    agent_loop = RecordingAgentLoop(
        AgentResult(
            response="unused",
            messages=(Message(role="assistant", content="unused"),),
            final_state=AgentExecutionState(
                phase=AgentPhase.FINISHED,
                messages=(Message(role="assistant", content="unused"),),
                iteration=1,
            ),
        )
    )
    history = (
        RuntimeHistoryMessage("user", "previous question"),
        RuntimeHistoryMessage("assistant", "previous answer"),
    )

    response = asyncio.run(
        DefaultAgentRuntime(chat_service, agent_loop=agent_loop).run(
            RuntimeRequest(
                user_prompt="follow up",
                system_prompt=None,
                enable_rag=False,
                enable_tools=False,
                history=history,
            )
        )
    )

    assert response == RuntimeResponse(response="answer")
    assert agent_loop.requests == []
    assert chat_service.requests == [
        ChatRequest(
            user_prompt="follow up",
            history=(
                Message(role="user", content="previous question"),
                Message(role="assistant", content="previous answer"),
            ),
        )
    ]


def test_run_with_rag_uses_original_prompt_and_default_top_k() -> None:
    chat_service = RecordingChatService(GenerationResponse(text="answer"))
    request = RuntimeRequest(
        user_prompt="  original query  ",
        system_prompt=None,
        enable_rag=True,
        enable_tools=False,
    )

    response = asyncio.run(DefaultAgentRuntime(chat_service).run(request))

    assert chat_service.requests == [
        ChatRequest(
            user_prompt="  original query  ",
            system_prompt=None,
            retrieval_request=RetrievalRequest(query="  original query  "),
        )
    ]
    retrieval_request = chat_service.requests[0].retrieval_request
    assert retrieval_request is not None
    assert retrieval_request.query == request.user_prompt
    assert retrieval_request.top_k == 5
    assert response.retrieval == RuntimeRetrievalOutcome(
        performed=True,
        outcome="no_matches",
        citations=(),
    )


def test_run_with_prompt_bypasses_agent_loop_and_returns_resolution() -> None:
    chat_service = RecordingChatService(GenerationResponse(text="answer"))
    agent_loop = RecordingAgentLoop(
        AgentResult(
            response="unused",
            messages=(Message(role="assistant", content="unused"),),
            final_state=AgentExecutionState(
                phase=AgentPhase.FINISHED,
                messages=(Message(role="assistant", content="unused"),),
                iteration=1,
            ),
        )
    )
    prompt_request = RuntimePromptRequest(prompt_id="prompt-id")

    response = asyncio.run(
        DefaultAgentRuntime(chat_service, agent_loop=agent_loop).run(
            RuntimeRequest(
                user_prompt="question",
                system_prompt=None,
                enable_rag=False,
                enable_tools=False,
                prompt_request=prompt_request,
            )
        )
    )

    assert agent_loop.requests == []
    assert chat_service.requests == [
        ChatRequest(user_prompt="question", prompt_request=prompt_request)
    ]
    assert response.prompt_resolution == PromptResolution("prompt-id", 3)


def test_run_maps_ordered_retrieval_citations() -> None:
    class ResultChatService(RecordingChatService):
        async def chat_with_outcome(self, request: ChatRequest) -> ChatOutcome:
            chunk = Chunk(content="facts", source=Path("guide.txt"), index=4)
            return ChatOutcome(
                generation=self.response,
                rag_context=RagContext(
                    chunks=[chunk],
                    results=(SearchResult(chunk=chunk, score=0.75),),
                ),
            )

    response = asyncio.run(
        DefaultAgentRuntime(ResultChatService(GenerationResponse(text="answer"))).run(
            RuntimeRequest(
                user_prompt="question",
                system_prompt=None,
                enable_rag=True,
                enable_tools=False,
            )
        )
    )

    assert response.retrieval == RuntimeRetrievalOutcome(
        performed=True,
        outcome="matches",
        citations=(RetrievalCitation(1, "guide.txt", 4, 0.75),),
    )


def test_run_does_not_cache_generation_response() -> None:
    chat_service = RecordingChatService(GenerationResponse(text="first"))
    runtime = DefaultAgentRuntime(chat_service)
    request = RuntimeRequest(
        user_prompt="question",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
    )

    assert asyncio.run(runtime.run(request)) == RuntimeResponse(response="first")
    chat_service.response = GenerationResponse(text="second")
    assert asyncio.run(runtime.run(request)) == RuntimeResponse(response="second")
    assert len(chat_service.requests) == 2


def test_run_converts_chat_service_error_and_preserves_cause() -> None:
    expected = ChatServiceError("chat failure")
    chat_service = FailingChatService(expected)
    runtime = DefaultAgentRuntime(chat_service)
    request = RuntimeRequest(
        user_prompt="question",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
    )

    with pytest.raises(RuntimeError, match="Chat runtime failed") as captured:
        asyncio.run(runtime.run(request))

    assert captured.value.__cause__ is expected
    assert chat_service.call_count == 1


def test_run_prioritizes_injected_agent_loop() -> None:
    chat_service = RecordingChatService(GenerationResponse(text="unused"))
    agent_loop = RecordingAgentLoop(
        AgentResult(
            response="agent answer",
            messages=(Message(role="assistant", content="agent answer"),),
            final_state=AgentExecutionState(
                phase=AgentPhase.FINISHED,
                messages=(Message(role="assistant", content="agent answer"),),
                iteration=1,
            ),
        )
    )
    runtime = DefaultAgentRuntime(
        chat_service,
        agent_loop=agent_loop,
        tools_available=True,
    )
    request = RuntimeRequest(
        user_prompt="question",
        system_prompt=None,
        enable_rag=False,
        enable_tools=True,
    )

    response = asyncio.run(runtime.run(request))

    assert response == RuntimeResponse(response="agent answer")
    assert agent_loop.requests == [ChatRequest(user_prompt="question")]
    assert chat_service.requests == []


def test_shared_runtime_keeps_overlapping_agent_executions_isolated() -> None:
    class OverlappingChatService(ChatService):
        """Pause both AgentLoop provider calls for deterministic interleaving."""

        def __init__(self) -> None:
            self.started = 0
            self.both_started = asyncio.Event()
            self.release = {
                "question-a": asyncio.Event(),
                "question-b": asyncio.Event(),
            }

        async def prepare(self, request: ChatRequest) -> PreparedChat:
            return PreparedChat(
                messages=(Message(role="user", content=request.user_prompt),)
            )

        async def chat_messages(
            self,
            messages: list[Message],
            *,
            tools: tuple[ToolDefinition, ...] = (),
        ) -> GenerationResponse:
            question = messages[0].content
            self.started += 1
            if self.started == 2:
                self.both_started.set()
            await self.release[question].wait()
            return GenerationResponse(text=f"answer-{question[-1]}")

    async def exercise() -> tuple[RuntimeResponse, RuntimeResponse, bool]:
        service = OverlappingChatService()
        agent = AgentLoop(service, UnusedToolExecutor(), ())
        runtime = DefaultAgentRuntime(
            service,
            agent_loop=agent,
            tools_available=True,
        )
        first = asyncio.create_task(
            runtime.run(
                RuntimeRequest(
                    user_prompt="question-a",
                    system_prompt=None,
                    enable_rag=False,
                    enable_tools=True,
                )
            )
        )
        second = asyncio.create_task(
            runtime.run(
                RuntimeRequest(
                    user_prompt="question-b",
                    system_prompt=None,
                    enable_rag=False,
                    enable_tools=True,
                )
            )
        )
        await service.both_started.wait()
        service.release["question-b"].set()
        second_response = await second
        service.release["question-a"].set()
        first_response = await first
        return first_response, second_response, runtime._agent_loop is agent

    first, second, shared_agent_retained = asyncio.run(exercise())

    assert first == RuntimeResponse(response="answer-a")
    assert second == RuntimeResponse(response="answer-b")
    assert shared_agent_retained
