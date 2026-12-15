"""Bounded tool-calling agent loop."""

from app.agents.exceptions import AgentLoopError, AgentWebSearchUnavailableError
from app.agents.models import AgentExecutionState, AgentResult
from app.agents.state import AgentPhase
from app.agents.state_machine import AgentStateMachine
from app.chat.exceptions import (
    ChatIndexRebuildInProgressError,
    ChatIndexRebuildRequiredError,
    ChatPromptFailureError,
    ChatPromptNotFoundError,
    ChatPromptUnavailableError,
    ChatPromptValidationError,
    ChatRetrievalUnavailableError,
    ChatServiceError,
)
from app.chat.models import ChatRequest
from app.chat.service import ChatService
from app.context.exceptions import _ContextError
from app.context.manager import _ContextManager
from app.conversation import Conversation, ToolMessage
from app.providers.exceptions import ProviderError
from app.providers.models import Message
from app.session.exceptions import SessionError
from app.session.models import Session
from app.session.service import SessionService
from app.search.models import SearchResult, WebSearchEvidence
from app.tools.exceptions import ToolError, WebSearchToolUnavailableError
from app.tools.executor import ToolExecutor
from app.tools.models import ToolDefinition


class AgentLoop:
    """Coordinate bounded chat and sequential tool execution."""

    def __init__(
        self,
        chat_service: ChatService,
        tool_executor: ToolExecutor,
        tools: tuple[ToolDefinition, ...],
        max_iterations: int = 5,
        *,
        session_service: SessionService | None = None,
        session_id: str | None = None,
        _context_manager: _ContextManager | None = None,
    ) -> None:
        """Store external dependencies and validate the provider call limit."""
        if max_iterations <= 0:
            raise AgentLoopError("max_iterations must be greater than zero")
        if session_id == "":
            raise AgentLoopError("Session ID must not be empty")
        if session_service is not None and session_id is None:
            raise AgentLoopError(
                "Session ID is required when session service is configured"
            )
        self._chat_service = chat_service
        self._tool_executor = tool_executor
        self._tools = tuple(tools)
        self._max_iterations = max_iterations
        self._session_service = session_service
        self._session_id = session_id
        self._context_manager = _context_manager

    async def run(self, request: ChatRequest) -> AgentResult:
        """Run chat and tools until a final answer or the call limit."""
        state_machine = AgentStateMachine(
            AgentExecutionState(
                phase=AgentPhase.INIT,
                messages=(),
                iteration=0,
            )
        )
        try:
            session_messages: tuple[Message, ...] = ()
            if self._session_service is not None:
                try:
                    session = await self._session_service.get_or_create(
                        self._session_id
                    )
                except SessionError as error:
                    raise AgentLoopError("Agent session loading failed") from error
                session_messages = session.messages

            try:
                prepared = await self._chat_service.prepare(request)
            except (
                ChatIndexRebuildInProgressError,
                ChatIndexRebuildRequiredError,
                ChatPromptFailureError,
                ChatPromptNotFoundError,
                ChatPromptUnavailableError,
                ChatPromptValidationError,
                ChatRetrievalUnavailableError,
            ):
                raise
            except ChatServiceError as error:
                raise AgentLoopError("Agent message construction failed") from error

            conversation = Conversation(messages=session_messages + prepared.messages)
            state_machine.transition(
                AgentPhase.THINKING,
                messages=tuple(conversation.to_provider_messages()),
            )
            calculator_calls = 0
            web_search_calls = 0
            web_search_performed = False
            web_search_sources: list[SearchResult] = []
            web_search_source_urls: set[str] = set()
            for _ in range(self._max_iterations):
                tools_for_iteration = tuple(
                    definition
                    for definition in self._tools
                    if not (definition.name == "calculate" and calculator_calls >= 3)
                    and not (
                        definition.name == "search_public_web"
                        and web_search_calls >= 2
                    )
                )
                provider_input = conversation.to_provider_messages()
                if self._context_manager is not None:
                    try:
                        context_window = self._context_manager.select(
                            tuple(provider_input),
                            tools=tools_for_iteration,
                        )
                    except _ContextError as error:
                        raise AgentLoopError(
                            "Agent context selection failed"
                        ) from error
                    provider_input = list(context_window.messages)
                try:
                    generation = await self._chat_service.chat_messages(
                        provider_input,
                        tools=tools_for_iteration,
                    )
                except ChatServiceError as error:
                    raise AgentLoopError("Agent chat failed") from error

                iteration = state_machine.state.iteration + 1
                try:
                    assistant_message = Message(
                        role="assistant",
                        content=generation.text,
                        tool_calls=generation.tool_calls,
                    )
                except ProviderError as error:
                    raise AgentLoopError(
                        "Agent received an invalid response"
                    ) from error

                conversation = Conversation(
                    messages=conversation.messages + (assistant_message,)
                )
                provider_messages = tuple(conversation.to_provider_messages())
                if not generation.tool_calls:
                    if self._session_service is not None:
                        try:
                            await self._session_service.save_session(
                                Session(
                                    session_id=self._session_id,
                                    messages=provider_messages,
                                )
                            )
                        except SessionError as error:
                            raise AgentLoopError(
                                "Agent session saving failed"
                            ) from error
                    state_machine.transition(
                        AgentPhase.FINISHED,
                        messages=provider_messages,
                        iteration=iteration,
                    )
                    return AgentResult(
                        response=generation.text,
                        messages=provider_messages,
                        final_state=state_machine.state,
                        rag_context=prepared.rag_context,
                        prompt_resolution=prepared.prompt_resolution,
                        web_search=(
                            WebSearchEvidence(
                                performed=True,
                                sources=tuple(web_search_sources),
                            )
                            if web_search_performed
                            else None
                        ),
                    )

                state_machine.transition(
                    AgentPhase.TOOL_EXECUTION,
                    messages=provider_messages,
                    iteration=iteration,
                )
                tool_messages: list[ToolMessage] = []
                for tool_call in generation.tool_calls:
                    if not tool_call.call_id.strip():
                        raise AgentLoopError("Tool call ID must not be empty")
                    if tool_call.tool_name == "calculate":
                        calculator_calls += 1
                    if tool_call.tool_name == "search_public_web":
                        web_search_calls += 1
                    if tool_call.tool_name == "calculate" and calculator_calls > 3:
                        content = "Calculator call limit exceeded"
                    elif (
                        tool_call.tool_name == "search_public_web"
                        and web_search_calls > 2
                    ):
                        content = "Web search call limit exceeded"
                    else:
                        try:
                            result = await self._tool_executor.execute(tool_call)
                            content = result.content
                            if result.web_search is not None:
                                web_search_performed = True
                                for source in result.web_search.sources:
                                    if source.url not in web_search_source_urls:
                                        web_search_source_urls.add(source.url)
                                        web_search_sources.append(source)
                        except WebSearchToolUnavailableError as error:
                            raise AgentWebSearchUnavailableError(
                                "Web search unavailable"
                            ) from error
                        except ToolError as error:
                            content = str(error).strip() or "Tool execution failed"
                    tool_messages.append(
                        ToolMessage(
                            content=content,
                            tool_call_id=tool_call.call_id,
                        )
                    )

                conversation = Conversation(
                    messages=conversation.messages + tuple(tool_messages)
                )
                state_machine.transition(
                    AgentPhase.OBSERVATION,
                    messages=tuple(conversation.to_provider_messages()),
                )
                state_machine.transition(AgentPhase.THINKING)

            raise AgentLoopError("Agent exceeded maximum provider calls")
        except Exception:
            if state_machine.state.phase not in {
                AgentPhase.FINISHED,
                AgentPhase.FAILED,
            }:
                state_machine.transition(AgentPhase.FAILED)
            raise
