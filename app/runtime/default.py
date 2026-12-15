"""Default application runtime implementation."""

from app.agents.exceptions import AgentLoopError, AgentWebSearchUnavailableError
from app.agents.loop import AgentLoop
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
from app.providers.models import Message
from app.retrievers.models import RetrievalRequest
from app.runtime.base import BaseRuntime
from app.runtime.exceptions import (
    RuntimeError,
    RuntimeIndexRebuildInProgressError,
    RuntimeIndexRebuildRequiredError,
    RuntimePromptFailureError,
    RuntimePromptNotFoundError,
    RuntimePromptUnavailableError,
    RuntimePromptValidationError,
    RuntimeRetrievalUnavailableError,
    RuntimeToolsUnavailableError,
    RuntimeWebSearchUnavailableError,
)
from app.runtime.models import (
    RetrievalCitation,
    RuntimeRequest,
    RuntimeResponse,
    RuntimeRetrievalOutcome,
    RuntimeWebSearchOutcome,
    RuntimeWebSearchSource,
)
from app.tools.executor import ToolExecutor


class DefaultAgentRuntime(BaseRuntime):
    """Run one chat request through an externally managed chat service."""

    def __init__(
        self,
        chat_service: ChatService,
        tool_executor: ToolExecutor | None = None,
        agent_loop: AgentLoop | None = None,
        tools_available: bool = False,
    ) -> None:
        """Store externally managed chat, tool, and agent dependencies."""
        self._chat_service = chat_service
        self._tool_executor = tool_executor
        self._agent_loop = agent_loop
        self._tools_available = tools_available

    async def run(self, request: RuntimeRequest) -> RuntimeResponse:
        """Map a runtime request to chat and return its generated text."""
        if request.retrieval_request is not None and not request.enable_rag:
            raise RuntimeError("Invalid retrieval request state")
        retrieval_request = request.retrieval_request
        if retrieval_request is None and request.enable_rag:
            retrieval_request = RetrievalRequest(query=request.user_prompt)
        chat_request = ChatRequest(
            user_prompt=request.user_prompt,
            system_prompt=request.system_prompt,
            retrieval_request=retrieval_request,
            prompt_request=request.prompt_request,
            history=tuple(
                Message(role=item.role, content=item.content)
                for item in request.history
            ),
        )

        if request.enable_tools and (
            not self._tools_available or self._agent_loop is None
        ):
            raise RuntimeToolsUnavailableError("Tools unavailable")

        use_agent_loop = self._agent_loop is not None and (
            request.enable_tools
            or (
                retrieval_request is None
                and request.prompt_request is None
                and not request.history
            )
        )
        try:
            if use_agent_loop:
                assert self._agent_loop is not None
                result = await self._agent_loop.run(chat_request)
                response_text = result.response
                rag_context = result.rag_context
                prompt_resolution = result.prompt_resolution
                web_search_evidence = result.web_search
            elif retrieval_request is not None or request.prompt_request is not None:
                outcome = await self._chat_service.chat_with_outcome(chat_request)
                generation = outcome.generation
                response_text = generation.text
                rag_context = outcome.rag_context
                prompt_resolution = outcome.prompt_resolution
                web_search_evidence = None
            else:
                generation = await self._chat_service.chat(chat_request)
                response_text = generation.text
                rag_context = None
                prompt_resolution = None
                web_search_evidence = None
        except ChatIndexRebuildRequiredError as error:
            raise RuntimeIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            ) from error
        except ChatIndexRebuildInProgressError as error:
            raise RuntimeIndexRebuildInProgressError(
                "Knowledge index rebuild in progress"
            ) from error
        except ChatRetrievalUnavailableError as error:
            raise RuntimeRetrievalUnavailableError("Retrieval unavailable") from error
        except ChatPromptValidationError as error:
            raise RuntimePromptValidationError("Invalid input") from error
        except ChatPromptNotFoundError as error:
            raise RuntimePromptNotFoundError("Prompt not found") from error
        except ChatPromptUnavailableError as error:
            raise RuntimePromptUnavailableError("Prompt service unavailable") from error
        except ChatPromptFailureError as error:
            raise RuntimePromptFailureError("Prompt operation failed") from error
        except ChatServiceError as error:
            raise RuntimeError("Chat runtime failed") from error
        except AgentWebSearchUnavailableError as error:
            raise RuntimeWebSearchUnavailableError("Web search unavailable") from error
        except AgentLoopError as error:
            raise RuntimeError("Agent runtime failed") from error

        retrieval = None
        if retrieval_request is not None:
            results = () if rag_context is None else rag_context.results
            if results is None:
                raise RuntimeError("RAG result snapshot is unavailable")
            citations = tuple(
                RetrievalCitation(
                    citation_id=index,
                    source_name=str(result.chunk.source),
                    chunk_index=result.chunk.index,
                    score=result.score,
                )
                for index, result in enumerate(results, 1)
            )
            retrieval = RuntimeRetrievalOutcome(
                performed=True,
                outcome="matches" if citations else "no_matches",
                citations=citations,
            )

        web_search = None
        if web_search_evidence is not None:
            sources = tuple(
                RuntimeWebSearchSource(title=item.title, url=item.url)
                for item in web_search_evidence.sources
            )
            web_search = RuntimeWebSearchOutcome(
                performed=True,
                outcome="matches" if sources else "no_matches",
                sources=sources,
            )

        return RuntimeResponse(
            response=response_text,
            retrieval=retrieval,
            prompt_resolution=prompt_resolution,
            web_search=web_search,
        )
