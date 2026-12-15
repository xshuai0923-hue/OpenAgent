"""Application service for orchestrating one chat turn."""

from pathlib import Path, PurePath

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
from app.chat.formatter import ChatPromptFormatter
from app.chat.models import ChatOutcome, ChatRequest, PreparedChat
from app.prompts import (
    PromptNotFoundError,
    PromptResolution,
    PromptService,
    PromptServiceError,
    PromptUnavailableError,
    PromptValidationError,
)
from app.prompts.builder import PromptBuilder, PromptBuilderError
from app.providers.base import BaseProvider
from app.providers.exceptions import ProviderError
from app.providers.models import (
    GenerationRequest,
    GenerationResponse,
    Message,
)
from app.rag.context import RagContext
from app.rag.exceptions import (
    RagIndexRebuildInProgressError,
    RagIndexRebuildRequiredError,
    RagServiceError,
    RagUnavailableError,
)
from app.rag.service import RagService
from app.tools.models import ToolDefinition


class ChatService:
    """Coordinate optional retrieval, prompt construction, and generation."""

    def __init__(
        self,
        provider: BaseProvider,
        prompt_builder: PromptBuilder,
        rag_service: RagService | None = None,
        *,
        prompt_service: PromptService | None = None,
    ) -> None:
        """Store externally managed chat dependencies."""
        self._provider = provider
        self._prompt_builder = prompt_builder
        self._rag_service = rag_service
        self._prompt_service = prompt_service

    async def build_messages(self, request: ChatRequest) -> list[Message]:
        """Build provider messages while preserving prompt and RAG behavior."""
        return list((await self.prepare(request)).messages)

    async def prepare(self, request: ChatRequest) -> PreparedChat:
        """Prepare request-local messages and safe execution evidence."""
        messages, context, resolution = await self._prepare_messages(request)
        return PreparedChat(
            messages=tuple(messages),
            rag_context=context,
            prompt_resolution=resolution,
        )

    async def _prepare_messages(
        self, request: ChatRequest
    ) -> tuple[list[Message], RagContext | None, PromptResolution | None]:
        context: RagContext | None = None
        if request.retrieval_request is not None and self._rag_service is None:
            raise ChatRetrievalUnavailableError("Retrieval unavailable")
        if request.retrieval_request is not None:
            assert self._rag_service is not None
            try:
                context = await self._rag_service.retrieve_context(
                    request.retrieval_request
                )
            except RagIndexRebuildRequiredError as error:
                raise ChatIndexRebuildRequiredError(
                    "Knowledge index rebuild required"
                ) from error
            except RagIndexRebuildInProgressError as error:
                raise ChatIndexRebuildInProgressError(
                    "Knowledge index rebuild in progress"
                ) from error
            except RagUnavailableError as error:
                raise ChatRetrievalUnavailableError("Retrieval unavailable") from error
            except RagServiceError as error:
                raise ChatServiceError("RAG context retrieval failed") from error
            self._validate_retrieval_evidence(context)

        resolution: PromptResolution | None = None
        if request.prompt_request is not None:
            if self._prompt_service is None:
                raise ChatPromptUnavailableError("Prompt service unavailable")
            context_value = ""
            if context is not None and context.chunks:
                context_value = "\n\n".join(chunk.content for chunk in context.chunks)
            try:
                rendered = await self._prompt_service.render_runtime(
                    request.prompt_request.prompt_id,
                    question=request.user_prompt,
                    context=context_value,
                    variables=request.prompt_request.variables,
                    version=request.prompt_request.version,
                )
            except PromptNotFoundError as error:
                raise ChatPromptNotFoundError("Prompt not found") from error
            except PromptUnavailableError as error:
                raise ChatPromptUnavailableError(
                    "Prompt service unavailable"
                ) from error
            except PromptValidationError as error:
                raise ChatPromptValidationError("Invalid input") from error
            except PromptServiceError as error:
                raise ChatPromptFailureError("Prompt operation failed") from error
            user_prompt = rendered.user_prompt
            system_prompt = rendered.system_prompt or None
            resolution = PromptResolution(
                prompt_id=rendered.prompt_id,
                version=rendered.version,
            )
        else:
            user_prompt = ChatPromptFormatter.format(
                user_prompt=request.user_prompt,
                context=context,
            )
            system_prompt = request.system_prompt

        try:
            messages = self._prompt_builder.build(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
            )
        except PromptBuilderError as error:
            raise ChatServiceError("Prompt construction failed") from error
        if request.history:
            if messages[0].role == "system":
                messages = [messages[0], *request.history, *messages[1:]]
            else:
                messages = [*request.history, *messages]
        return messages, context, resolution

    @staticmethod
    def _validate_retrieval_evidence(context: RagContext) -> None:
        if context.results is None:
            return
        for result in context.results:
            source_name = str(result.chunk.source)
            if (
                not 1 <= len(source_name) <= 255
                or source_name in {".", ".."}
                or any(value in source_name for value in ("/", "\\", "\x00", ":"))
                or PurePath(source_name).name != source_name
                or Path(source_name).suffix.lower() != ".txt"
            ):
                raise ChatServiceError("RAG context retrieval failed")

    async def chat_messages(
        self,
        messages: list[Message],
        *,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> GenerationResponse:
        """Generate from an existing ordered provider message history."""
        try:
            return await self._provider.generate(
                GenerationRequest(messages=messages, tools=tools)
            )
        except ProviderError as error:
            raise ChatServiceError("Chat provider failed") from error

    async def chat(self, request: ChatRequest) -> GenerationResponse:
        """Complete one chat turn and return the provider response unchanged."""
        return (await self.chat_with_outcome(request)).generation

    async def chat_with_outcome(self, request: ChatRequest) -> ChatOutcome:
        """Complete one chat turn and retain safe execution metadata."""
        prepared = await self.prepare(request)
        generation = await self.chat_messages(
            list(prepared.messages), tools=request.tools
        )
        return ChatOutcome(
            generation=generation,
            rag_context=prepared.rag_context,
            prompt_resolution=prepared.prompt_resolution,
        )
