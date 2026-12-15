"""Integration tests for internal Context selection in AgentLoop."""

import asyncio
import inspect

import pytest

from app.agents import AgentLoop, AgentLoopError
from app.chat import ChatRequest, ChatService
from app.chat.models import PreparedChat
from app.context.exceptions import _ContextError
from app.context.manager import _ContextManager
from app.context.models import _ContextPolicy
from app.context.token_counter import _TokenCounter
from app.providers import GenerationResponse
from app.providers.models import Message
from app.session import InMemorySessionStore, Session, SessionService
from app.tools import (
    ToolCall,
    ToolDefinition,
    ToolExecutor,
    ToolResult,
)


class _ContentCounter(_TokenCounter):
    """Count message content for exact integration-test budgets."""

    def count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        return sum(len(message.content) for message in messages)


class _TrackingContextManager(_ContextManager):
    """Record complete inputs while retaining real Context selection."""

    def __init__(self, *, input_budget: int) -> None:
        super().__init__(
            _ContextPolicy(
                max_tokens=input_budget + 1,
                reserved_tokens=1,
            ),
            _ContentCounter(),
        )
        self.calls: list[tuple[tuple[Message, ...], tuple[ToolDefinition, ...]]] = []
        self.close_count = 0

    def select(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...] = (),
    ):
        self.calls.append((messages, tools))
        return super().select(messages, tools=tools)

    def close(self) -> None:
        """Record unexpected lifecycle management."""
        self.close_count += 1


class _FailingContextManager(_TrackingContextManager):
    """Raise an internal Context failure for boundary testing."""

    def select(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...] = (),
    ):
        self.calls.append((messages, tools))
        raise _ContextError("selection failed")


class _RecordingChatService(ChatService):
    """Return queued generations and record provider-call inputs."""

    def __init__(
        self,
        responses: list[GenerationResponse],
        built_messages: tuple[Message, ...],
    ) -> None:
        self.responses = list(responses)
        self.built_messages = built_messages
        self.message_calls: list[tuple[list[Message], tuple[ToolDefinition, ...]]] = []

    async def prepare(self, request: ChatRequest) -> PreparedChat:
        return PreparedChat(messages=self.built_messages)

    async def chat_messages(
        self,
        messages: list[Message],
        *,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> GenerationResponse:
        self.message_calls.append((list(messages), tools))
        return self.responses.pop(0)


class _RecordingToolExecutor(ToolExecutor):
    """Return successful tool results while recording calls."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return ToolResult(content=f"result-{call.tool_name}")


class _RecordingSessionStore(InMemorySessionStore):
    """Record complete replacement saves."""

    def __init__(self) -> None:
        super().__init__()
        self.saved: list[Session] = []

    async def save(self, session: Session) -> None:
        self.saved.append(session)
        await super().save(session)


def _request() -> ChatRequest:
    return ChatRequest(user_prompt="current")


def _tool() -> ToolDefinition:
    return ToolDefinition(name="search", description="Search documents")


def test_internal_context_dependency_is_keyword_only_and_optional() -> None:
    parameter = inspect.signature(AgentLoop).parameters["_context_manager"]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None

    agent = AgentLoop(
        _RecordingChatService(
            [GenerationResponse(text="answer")],
            (Message(role="user", content="current"),),
        ),
        _RecordingToolExecutor(),
        (),
    )

    assert agent._context_manager is None


def test_disabled_context_preserves_complete_provider_input() -> None:
    system = Message(role="system", content="system")
    old = Message(role="user", content="old history")
    current = Message(role="user", content="current")
    built = (system, old, current)
    chat = _RecordingChatService([GenerationResponse(text="answer")], built)

    result = asyncio.run(AgentLoop(chat, _RecordingToolExecutor(), ()).run(_request()))

    assert chat.message_calls == [(list(built), ())]
    assert result.messages == built + (Message(role="assistant", content="answer"),)


def test_enabled_context_sends_selection_but_retains_complete_history() -> None:
    system = Message(role="system", content="sys")
    old = Message(role="user", content="old history")
    current = Message(role="user", content="new")
    built = (system, old, current)
    chat = _RecordingChatService([GenerationResponse(text="answer")], built)
    manager = _TrackingContextManager(input_budget=6)

    result = asyncio.run(
        AgentLoop(
            chat,
            _RecordingToolExecutor(),
            (),
            _context_manager=manager,
        ).run(_request())
    )

    assert manager.calls == [(built, ())]
    assert chat.message_calls == [([system, current], ())]
    assert result.messages == built + (Message(role="assistant", content="answer"),)
    assert result.final_state.messages == result.messages
    assert manager.calls[0][0][0] is system
    assert built == (system, old, current)
    assert manager.close_count == 0


def test_context_error_becomes_agent_error_with_preserved_cause() -> None:
    current = Message(role="user", content="current")
    chat = _RecordingChatService([GenerationResponse(text="unused")], (current,))
    manager = _FailingContextManager(input_budget=10)
    agent = AgentLoop(
        chat,
        _RecordingToolExecutor(),
        (),
        _context_manager=manager,
    )

    with pytest.raises(AgentLoopError, match="context selection") as captured:
        asyncio.run(agent.run(_request()))

    assert isinstance(captured.value.__cause__, _ContextError)
    assert not hasattr(agent, "_state_machine")
    assert chat.message_calls == []


def test_tool_loop_runs_context_before_every_provider_call() -> None:
    system = Message(role="system", content="system")
    user = Message(role="user", content="question")
    call = ToolCall(tool_name="search", arguments={}, call_id="call-1")
    tool = _tool()
    chat = _RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=(call,)),
            GenerationResponse(text="answer"),
        ],
        (system, user),
    )
    executor = _RecordingToolExecutor()
    manager = _TrackingContextManager(input_budget=100)

    result = asyncio.run(
        AgentLoop(
            chat,
            executor,
            (tool,),
            _context_manager=manager,
        ).run(_request())
    )

    assert len(manager.calls) == 2
    assert len(chat.message_calls) == 2
    assert executor.calls == [call]
    assert manager.calls[0][0] == (system, user)
    second_input = manager.calls[1][0]
    assert second_input[-2] == Message(
        role="assistant",
        content="",
        tool_calls=(call,),
    )
    assert second_input[-1] == Message(
        role="tool",
        content="result-search",
        tool_call_id="call-1",
    )
    assert chat.message_calls[1][0] == list(second_input)
    assert result.final_state.iteration == 2
    assert manager.close_count == 0


def test_enabled_context_saves_complete_session_history_without_duplication() -> None:
    system = Message(role="system", content="system")
    previous = Message(role="user", content="previous history")
    current = Message(role="user", content="new")
    store = _RecordingSessionStore()
    existing = Session(
        session_id="session-1",
        messages=(system, previous),
    )
    asyncio.run(store.save(existing))
    store.saved.clear()
    service = SessionService(store)
    chat = _RecordingChatService([GenerationResponse(text="answer")], (current,))
    manager = _TrackingContextManager(input_budget=9)

    result = asyncio.run(
        AgentLoop(
            chat,
            _RecordingToolExecutor(),
            (),
            session_service=service,
            session_id="session-1",
            _context_manager=manager,
        ).run(_request())
    )

    assert chat.message_calls == [([system, current], ())]
    assert result.messages == (
        system,
        previous,
        current,
        Message(role="assistant", content="answer"),
    )
    assert store.saved == [Session(session_id="session-1", messages=result.messages)]
    assert store.saved[0].messages.count(previous) == 1
