"""Tests for the bounded tool-calling agent loop."""

import asyncio

import pytest

from app.agents import (
    AgentExecutionState,
    AgentLoop,
    AgentLoopError,
    AgentPhase,
    AgentResult,
    AgentStateMachine,
)
from app.agents.exceptions import AgentWebSearchUnavailableError
from app.chat import ChatRequest, ChatService, ChatServiceError
from app.chat.models import PreparedChat
from app.providers import GenerationResponse
from app.providers.models import Message
from app.search import SearchResult as WebSearchResult
from app.search import WebSearchEvidence
from app.session import (
    InMemorySessionStore,
    Session,
    SessionError,
    SessionService,
)
from app.tools import (
    ToolCall,
    ToolDefinition,
    ToolError,
    ToolExecutor,
    ToolResult,
    WebSearchToolUnavailableError,
)


class RecordingChatService(ChatService):
    """Return queued generations while recording message histories."""

    def __init__(self, responses: list[GenerationResponse]) -> None:
        self.responses = list(responses)
        self.build_requests: list[ChatRequest] = []
        self.message_calls: list[tuple[list[Message], tuple[ToolDefinition, ...]]] = []
        self.close_count = 0

    async def prepare(self, request: ChatRequest) -> PreparedChat:
        self.build_requests.append(request)
        messages: list[Message] = []
        if request.system_prompt is not None:
            messages.append(Message(role="system", content=request.system_prompt))
        messages.append(Message(role="user", content=request.user_prompt))
        return PreparedChat(messages=tuple(messages))

    async def chat_messages(
        self,
        messages: list[Message],
        *,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> GenerationResponse:
        self.message_calls.append((list(messages), tools))
        return self.responses.pop(0)

    def close(self) -> None:
        """Record unexpected lifecycle management."""
        self.close_count += 1


class RecordingToolExecutor(ToolExecutor):
    """Return successful results while recording call order."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self.close_count = 0

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return ToolResult(content=f"result-{call.tool_name}")

    def close(self) -> None:
        """Record unexpected lifecycle management."""
        self.close_count += 1


class FailingToolExecutor(RecordingToolExecutor):
    """Raise a configured tool error."""

    def __init__(self, error: ToolError) -> None:
        super().__init__()
        self.error = error

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        raise self.error


class SearchEvidenceToolExecutor(RecordingToolExecutor):
    """Return Web Search evidence while recording calls."""

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        source = WebSearchResult(
            title=f"Source {len(self.calls)}",
            url=f"https://example.test/{len(self.calls)}",
            snippet="Public summary",
        )
        return ToolResult(
            content='{"results":[]}',
            web_search=WebSearchEvidence(performed=True, sources=(source,)),
        )


class CountingSessionStore(InMemorySessionStore):
    """Record replacement saves while retaining in-memory behavior."""

    def __init__(self) -> None:
        super().__init__()
        self.saved: list[Session] = []

    async def save(self, session: Session) -> None:
        self.saved.append(session)
        await super().save(session)


class FailingSessionService(SessionService):
    """Raise a configured session error from load or save."""

    def __init__(self, *, fail_on: str) -> None:
        super().__init__(InMemorySessionStore())
        self.fail_on = fail_on
        self.close_count = 0

    async def get_or_create(self, session_id: str) -> Session:
        if self.fail_on == "load":
            raise SessionError("load failed")
        return await super().get_or_create(session_id)

    async def save_session(self, session: Session) -> None:
        if self.fail_on == "save":
            raise SessionError("save failed")
        await super().save_session(session)

    def close(self) -> None:
        """Record unexpected lifecycle management."""
        self.close_count += 1


def definition() -> ToolDefinition:
    """Create the advertised tool definition."""
    return ToolDefinition(name="search", description="Search documents")


def request() -> ChatRequest:
    """Create an input request for loop tests."""
    return ChatRequest(user_prompt="question", system_prompt="system")


def test_loop_returns_direct_answer_without_executing_tools() -> None:
    chat_service = RecordingChatService([GenerationResponse(text="answer")])
    executor = RecordingToolExecutor()
    agent = AgentLoop(chat_service, executor, (definition(),))
    original = request()

    result = asyncio.run(agent.run(original))

    assert result == AgentResult(
        response="answer",
        messages=(
            Message(role="system", content="system"),
            Message(role="user", content="question"),
            Message(role="assistant", content="answer"),
        ),
        final_state=AgentExecutionState(
            phase=AgentPhase.FINISHED,
            messages=(
                Message(role="system", content="system"),
                Message(role="user", content="question"),
                Message(role="assistant", content="answer"),
            ),
            iteration=1,
        ),
    )
    assert chat_service.build_requests == [original]
    assert chat_service.build_requests[0] is original
    assert len(chat_service.message_calls) == 1
    assert executor.calls == []
    assert chat_service.close_count == 0
    assert executor.close_count == 0


def test_loop_returns_tool_result_to_second_chat_call() -> None:
    call = ToolCall(tool_name="search", arguments={}, call_id="call_1")
    chat_service = RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=(call,)),
            GenerationResponse(text="final answer"),
        ]
    )
    executor = RecordingToolExecutor()
    tool = definition()

    result = asyncio.run(AgentLoop(chat_service, executor, (tool,)).run(request()))

    assert executor.calls == [call]
    assert len(chat_service.message_calls) == 2
    assert chat_service.message_calls[0][1] == (tool,)
    second_messages = chat_service.message_calls[1][0]
    assert second_messages[-2] == Message(
        role="assistant",
        content="",
        tool_calls=(call,),
    )
    assert second_messages[-1] == Message(
        role="tool",
        content="result-search",
        tool_call_id="call_1",
    )
    assert result.response == "final answer"
    assert result.messages[-1] == Message(
        role="assistant",
        content="final answer",
    )
    assert result.final_state.phase is AgentPhase.FINISHED
    assert result.final_state.messages == result.messages
    assert result.final_state.iteration == 2


def test_loop_executes_multiple_tools_in_provider_order() -> None:
    first = ToolCall(tool_name="first", arguments={}, call_id="call_1")
    second = ToolCall(tool_name="second", arguments={}, call_id="call_2")
    chat_service = RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=(first, second)),
            GenerationResponse(text="done"),
        ]
    )
    executor = RecordingToolExecutor()

    asyncio.run(AgentLoop(chat_service, executor, ()).run(request()))

    assert executor.calls == [first, second]
    second_messages = chat_service.message_calls[1][0]
    assert [message.tool_call_id for message in second_messages[-2:]] == [
        "call_1",
        "call_2",
    ]


def test_loop_uses_explicit_tool_flow_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phases: list[AgentPhase] = []

    class RecordingStateMachine(AgentStateMachine):
        """Record phase transitions while retaining state-machine behavior."""

        def transition(
            self,
            next_phase: AgentPhase,
            *,
            messages: tuple[Message, ...] | None = None,
            iteration: int | None = None,
        ) -> None:
            super().transition(
                next_phase,
                messages=messages,
                iteration=iteration,
            )
            phases.append(next_phase)

    monkeypatch.setattr(
        "app.agents.loop.AgentStateMachine",
        RecordingStateMachine,
    )
    call = ToolCall(tool_name="search", arguments={}, call_id="call_1")
    chat_service = RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=(call,)),
            GenerationResponse(text="done"),
        ]
    )

    result = asyncio.run(
        AgentLoop(chat_service, RecordingToolExecutor(), ()).run(request())
    )

    assert phases == [
        AgentPhase.THINKING,
        AgentPhase.TOOL_EXECUTION,
        AgentPhase.OBSERVATION,
        AgentPhase.THINKING,
        AgentPhase.FINISHED,
    ]
    assert result.final_state.iteration == 2


def test_loop_converts_tool_error_to_tool_message_and_continues() -> None:
    call = ToolCall(tool_name="search", arguments={}, call_id="call_1")
    chat_service = RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=(call,)),
            GenerationResponse(text="recovered"),
        ]
    )
    executor = FailingToolExecutor(ToolError(""))

    result = asyncio.run(AgentLoop(chat_service, executor, ()).run(request()))

    assert result.response == "recovered"
    assert chat_service.message_calls[1][0][-1] == Message(
        role="tool",
        content="Tool execution failed",
        tool_call_id="call_1",
    )


def test_loop_enforces_request_local_calculator_call_budget() -> None:
    calls = tuple(
        ToolCall(
            tool_name="calculate",
            arguments={"expression": "1+1"},
            call_id=f"call_{index}",
        )
        for index in range(4)
    )
    chat_service = RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=calls),
            GenerationResponse(text="done"),
        ]
    )
    executor = RecordingToolExecutor()

    result = asyncio.run(AgentLoop(chat_service, executor, ()).run(request()))

    assert executor.calls == list(calls[:3])
    tool_messages = chat_service.message_calls[1][0][-4:]
    assert [message.tool_call_id for message in tool_messages] == [
        "call_0",
        "call_1",
        "call_2",
        "call_3",
    ]
    assert tool_messages[-1].content == "Calculator call limit exceeded"
    assert result.response == "done"


def test_loop_enforces_request_local_web_search_budget_and_collects_evidence() -> None:
    calls = tuple(
        ToolCall(
            tool_name="search_public_web",
            arguments={"query": f"query {index}"},
            call_id=f"search_{index}",
        )
        for index in range(3)
    )
    chat_service = RecordingChatService(
        [
            GenerationResponse(text="", tool_calls=calls),
            GenerationResponse(text="done"),
        ]
    )
    executor = SearchEvidenceToolExecutor()

    search_definition = ToolDefinition(
        name="search_public_web",
        description="Search public information",
    )
    result = asyncio.run(
        AgentLoop(chat_service, executor, (search_definition,)).run(request())
    )

    assert executor.calls == list(calls[:2])
    assert chat_service.message_calls[1][0][-1].content == (
        "Web search call limit exceeded"
    )
    assert result.web_search is not None
    assert result.web_search.outcome == "matches"
    assert [source.title for source in result.web_search.sources] == [
        "Source 1",
        "Source 2",
    ]
    assert chat_service.message_calls[0][1] == (search_definition,)
    assert chat_service.message_calls[1][1] == ()


def test_loop_fails_closed_on_web_search_infrastructure_failure() -> None:
    call = ToolCall(
        tool_name="search_public_web",
        arguments={"query": "current fact"},
        call_id="search_1",
    )
    chat_service = RecordingChatService(
        [GenerationResponse(text="", tool_calls=(call,))]
    )
    executor = FailingToolExecutor(
        WebSearchToolUnavailableError("sensitive provider detail")
    )

    with pytest.raises(
        AgentWebSearchUnavailableError,
        match="Web search unavailable",
    ) as captured:
        asyncio.run(AgentLoop(chat_service, executor, ()).run(request()))

    assert isinstance(captured.value.__cause__, WebSearchToolUnavailableError)
    assert len(chat_service.message_calls) == 1
    assert executor.calls == [call]


def test_loop_rejects_missing_call_id_without_execution() -> None:
    call = ToolCall(tool_name="search", arguments={})
    chat_service = RecordingChatService(
        [GenerationResponse(text="", tool_calls=(call,))]
    )
    executor = RecordingToolExecutor()

    agent = AgentLoop(chat_service, executor, ())

    with pytest.raises(AgentLoopError, match="ID"):
        asyncio.run(agent.run(request()))

    assert executor.calls == []
    assert not hasattr(agent, "_state_machine")


def test_loop_enforces_maximum_provider_calls() -> None:
    call = ToolCall(tool_name="search", arguments={}, call_id="call_1")
    chat_service = RecordingChatService(
        [GenerationResponse(text="", tool_calls=(call,))]
    )

    agent = AgentLoop(
        chat_service,
        RecordingToolExecutor(),
        (),
        max_iterations=1,
    )

    with pytest.raises(AgentLoopError, match="maximum provider calls"):
        asyncio.run(agent.run(request()))

    assert len(chat_service.message_calls) == 1
    assert not hasattr(agent, "_state_machine")


def test_loop_rejects_non_positive_max_iterations() -> None:
    with pytest.raises(AgentLoopError, match="max_iterations"):
        AgentLoop(
            RecordingChatService([]),
            RecordingToolExecutor(),
            (),
            max_iterations=0,
        )


def test_loop_preserves_positional_max_iterations_compatibility() -> None:
    agent = AgentLoop(
        RecordingChatService([]),
        RecordingToolExecutor(),
        (),
        2,
    )

    assert agent._max_iterations == 2


def test_loop_requires_session_dependencies_to_be_keyword_only() -> None:
    service = SessionService(InMemorySessionStore())

    with pytest.raises(TypeError):
        AgentLoop(
            RecordingChatService([]),
            RecordingToolExecutor(),
            (),
            5,
            service,
            "session-1",
        )


def test_loop_rejects_session_service_without_session_id() -> None:
    with pytest.raises(AgentLoopError, match="Session ID"):
        AgentLoop(
            RecordingChatService([]),
            RecordingToolExecutor(),
            (),
            session_service=SessionService(InMemorySessionStore()),
        )


def test_loop_loads_history_and_replaces_final_session_once() -> None:
    store = CountingSessionStore()
    history = Message(role="user", content="previous question")
    existing = Session(session_id="session-1", messages=(history,))
    asyncio.run(store.save(existing))
    store.saved.clear()
    service = SessionService(store)
    chat_service = RecordingChatService([GenerationResponse(text="answer")])

    result = asyncio.run(
        AgentLoop(
            chat_service,
            RecordingToolExecutor(),
            (),
            session_service=service,
            session_id="session-1",
        ).run(request())
    )

    assert chat_service.message_calls[0][0][0] is history
    assert result.messages == (
        history,
        Message(role="system", content="system"),
        Message(role="user", content="question"),
        Message(role="assistant", content="answer"),
    )
    assert store.saved == [Session(session_id="session-1", messages=result.messages)]
    assert store.saved[0].messages.count(history) == 1


@pytest.mark.parametrize(
    ("fail_on", "message"),
    [
        ("load", "loading"),
        ("save", "saving"),
    ],
)
def test_loop_converts_session_errors_and_preserves_cause(
    fail_on: str,
    message: str,
) -> None:
    service = FailingSessionService(fail_on=fail_on)
    agent = AgentLoop(
        RecordingChatService([GenerationResponse(text="answer")]),
        RecordingToolExecutor(),
        (),
        session_service=service,
        session_id="session-1",
    )

    with pytest.raises(AgentLoopError, match=message) as captured:
        asyncio.run(agent.run(request()))

    assert isinstance(captured.value.__cause__, SessionError)
    assert not hasattr(agent, "_state_machine")
    assert service.close_count == 0


def test_overlapping_tool_runs_keep_execution_state_and_results_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    machines: list[AgentStateMachine] = []

    class RecordingStateMachine(AgentStateMachine):
        """Retain created machines for deterministic isolation assertions."""

        def __init__(self, initial_state: AgentExecutionState) -> None:
            super().__init__(initial_state)
            machines.append(self)

    class OverlappingChatService(ChatService):
        """Pause both first provider calls until the test releases each one."""

        def __init__(self) -> None:
            self.started = 0
            self.both_started = asyncio.Event()
            self.release = {
                "question-a": asyncio.Event(),
                "question-b": asyncio.Event(),
            }
            self.call_count = {"question-a": 0, "question-b": 0}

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
            self.call_count[question] += 1
            if self.call_count[question] == 1:
                self.started += 1
                if self.started == 2:
                    self.both_started.set()
                await self.release[question].wait()
                return GenerationResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            tool_name=question,
                            arguments={},
                            call_id=f"call-{question[-1]}",
                        ),
                    ),
                )
            return GenerationResponse(text=f"answer-{question[-1]}")

    async def exercise() -> tuple[AgentResult, AgentResult]:
        service = OverlappingChatService()
        agent = AgentLoop(service, RecordingToolExecutor(), ())
        first = asyncio.create_task(agent.run(ChatRequest(user_prompt="question-a")))
        second = asyncio.create_task(agent.run(ChatRequest(user_prompt="question-b")))
        await service.both_started.wait()
        service.release["question-b"].set()
        second_result = await second
        service.release["question-a"].set()
        first_result = await first
        return first_result, second_result

    monkeypatch.setattr("app.agents.loop.AgentStateMachine", RecordingStateMachine)
    first_result, second_result = asyncio.run(exercise())

    assert len(machines) == 2
    assert machines[0] is not machines[1]
    assert first_result.response == "answer-a"
    assert second_result.response == "answer-b"
    assert first_result.final_state.iteration == 2
    assert second_result.final_state.iteration == 2
    assert first_result.final_state.phase is AgentPhase.FINISHED
    assert second_result.final_state.phase is AgentPhase.FINISHED
    assert (
        Message(
            role="tool",
            content="result-question-a",
            tool_call_id="call-a",
        )
        in first_result.messages
    )
    assert (
        Message(
            role="tool",
            content="result-question-b",
            tool_call_id="call-b",
        )
        in second_result.messages
    )
    assert all(
        message.content != "result-question-b" for message in first_result.messages
    )
    assert all(
        message.content != "result-question-a" for message in second_result.messages
    )


def test_overlapping_failure_cannot_fail_or_finish_another_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    machines: list[AgentStateMachine] = []

    class RecordingStateMachine(AgentStateMachine):
        """Retain created machines for terminal-state isolation assertions."""

        def __init__(self, initial_state: AgentExecutionState) -> None:
            super().__init__(initial_state)
            machines.append(self)

    class OverlappingChatService(ChatService):
        """Fail one provider call while a second call remains suspended."""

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
            if question == "question-a":
                raise ChatServiceError("expected failure")
            return GenerationResponse(text="answer-b")

    async def exercise() -> tuple[AgentLoopError, AgentResult]:
        service = OverlappingChatService()
        agent = AgentLoop(service, RecordingToolExecutor(), ())
        first = asyncio.create_task(agent.run(ChatRequest(user_prompt="question-a")))
        second = asyncio.create_task(agent.run(ChatRequest(user_prompt="question-b")))
        await service.both_started.wait()
        service.release["question-a"].set()
        try:
            await first
        except AgentLoopError as error:
            first_error = error
        else:
            raise AssertionError("the first execution must fail")
        assert not second.done()
        service.release["question-b"].set()
        return first_error, await second

    monkeypatch.setattr("app.agents.loop.AgentStateMachine", RecordingStateMachine)
    first_error, second_result = asyncio.run(exercise())

    assert str(first_error) == "Agent chat failed"
    assert len(machines) == 2
    states = {machine.state.messages[0].content: machine.state for machine in machines}
    assert states["question-a"].phase is AgentPhase.FAILED
    assert states["question-a"].iteration == 0
    assert states["question-b"].phase is AgentPhase.FINISHED
    assert states["question-b"].iteration == 1
    assert second_result.response == "answer-b"
    assert second_result.final_state is states["question-b"]
