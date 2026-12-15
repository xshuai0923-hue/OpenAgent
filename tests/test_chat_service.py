"""Tests for application-level chat orchestration."""

import asyncio
from pathlib import Path

import pytest

from app.chat import (
    ChatPromptUnavailableError,
    ChatRequest,
    ChatService,
    ChatServiceError,
)
from app.documents import Chunk
from app.prompts import (
    PromptBuilder,
    PromptBuilderError,
    PromptResolution,
    RenderedPrompt,
    RuntimePromptRequest,
)
from app.providers import (
    BaseProvider,
    GenerationRequest,
    GenerationResponse,
    ProviderError,
)
from app.providers.models import Message
from app.rag import RagContext, RagService, RagServiceError
from app.retrievers import RetrievalRequest
from app.vectorstores import SearchResult


class RecordingPromptBuilder(PromptBuilder):
    """Build messages while recording prompt inputs."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def build(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
    ) -> list[Message]:
        self.calls.append((user_prompt, system_prompt))
        return super().build(user_prompt=user_prompt, system_prompt=system_prompt)


class FailingPromptBuilder(PromptBuilder):
    """Raise a prompt-builder error for conversion tests."""

    @staticmethod
    def build(user_prompt: str, system_prompt: str | None = None) -> list[Message]:
        raise PromptBuilderError("prompt failure")


class RecordingProvider(BaseProvider):
    """Return a configured response while recording generation requests."""

    def __init__(self, response: GenerationResponse) -> None:
        self.response = response
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return self.response


class FailingProvider(BaseProvider):
    """Raise a provider error for conversion tests."""

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        raise ProviderError("provider failure")


class RecordingRagService(RagService):
    """Return configured context while recording retrieval requests."""

    def __init__(self, context: RagContext) -> None:
        self.context = context
        self.requests: list[RetrievalRequest] = []

    async def retrieve_context(self, request: RetrievalRequest) -> RagContext:
        self.requests.append(request)
        return self.context


class FailingRagService(RagService):
    """Raise a RAG service error for conversion tests."""

    def __init__(self) -> None:
        pass

    async def retrieve_context(self, request: RetrievalRequest) -> RagContext:
        raise RagServiceError("rag failure")


class RecordingManagedPromptService:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def render_runtime(self, prompt_id: str, **values: object) -> RenderedPrompt:
        self.calls.append({"prompt_id": prompt_id, **values})
        return RenderedPrompt(
            prompt_id=prompt_id,
            version=2,
            system_prompt="managed system",
            user_prompt="managed user",
        )


def test_chat_without_retrieval_calls_builder_and_provider_once() -> None:
    response = GenerationResponse(text="answer")
    provider = RecordingProvider(response)
    builder = RecordingPromptBuilder()
    service = ChatService(provider, builder)
    request = ChatRequest(user_prompt="question", system_prompt="system")

    result = asyncio.run(service.chat(request))

    assert result is response
    assert builder.calls == [("question", "system")]
    assert provider.requests == [
        GenerationRequest(
            messages=[
                Message(role="system", content="system"),
                Message(role="user", content="question"),
            ]
        )
    ]
    assert request == ChatRequest(user_prompt="question", system_prompt="system")


def test_chat_orders_system_history_and_current_user_message() -> None:
    provider = RecordingProvider(GenerationResponse(text="answer"))
    service = ChatService(provider, PromptBuilder())
    history = (
        Message(role="user", content="prior question"),
        Message(role="assistant", content="prior answer"),
    )

    asyncio.run(
        service.chat(
            ChatRequest(
                user_prompt="current question",
                system_prompt="system",
                history=history,
            )
        )
    )

    assert provider.requests == [
        GenerationRequest(
            messages=[
                Message(role="system", content="system"),
                *history,
                Message(role="user", content="current question"),
            ]
        )
    ]


def test_chat_places_history_before_current_rag_message() -> None:
    chunk = Chunk(content="private fact", source=Path("facts.txt"), index=0)
    provider = RecordingProvider(GenerationResponse(text="answer"))
    history = (
        Message(role="user", content="prior question"),
        Message(role="assistant", content="prior answer"),
    )
    service = ChatService(
        provider,
        PromptBuilder(),
        RecordingRagService(RagContext(chunks=[chunk])),
    )

    asyncio.run(
        service.chat(
            ChatRequest(
                user_prompt="current question",
                history=history,
                retrieval_request=RetrievalRequest(query="current question"),
            )
        )
    )

    assert provider.requests[0].messages == [
        *history,
        Message(
            role="user",
            content="Context:\nprivate fact\n\nQuestion:\ncurrent question",
        ),
    ]


def test_chat_with_retrieval_uses_context_template_and_original_query() -> None:
    context_chunk = Chunk(content="context", source=Path("document.txt"), index=0)
    retrieval_request = RetrievalRequest(query="  original query  ", top_k=2)
    rag_service = RecordingRagService(RagContext(chunks=[context_chunk]))
    provider = RecordingProvider(GenerationResponse(text="answer"))
    builder = RecordingPromptBuilder()
    request = ChatRequest(
        user_prompt="question",
        retrieval_request=retrieval_request,
    )

    asyncio.run(ChatService(provider, builder, rag_service).chat(request))

    assert rag_service.requests == [retrieval_request]
    assert rag_service.requests[0] is retrieval_request
    assert builder.calls == [("Context:\ncontext\n\nQuestion:\nquestion", None)]
    assert len(provider.requests) == 1
    assert request.retrieval_request is retrieval_request


def test_chat_with_empty_context_uses_original_prompt() -> None:
    rag_service = RecordingRagService(RagContext(chunks=[]))
    builder = RecordingPromptBuilder()
    provider = RecordingProvider(GenerationResponse(text="answer"))

    asyncio.run(
        ChatService(provider, builder, rag_service).chat(
            ChatRequest(
                user_prompt="question",
                retrieval_request=RetrievalRequest(query="query"),
            )
        )
    )

    assert builder.calls == [("question", None)]


def test_chat_rejects_retrieval_when_rag_service_is_absent() -> None:
    builder = RecordingPromptBuilder()
    provider = RecordingProvider(GenerationResponse(text="answer"))

    with pytest.raises(ChatServiceError, match="Retrieval unavailable"):
        asyncio.run(
            ChatService(provider, builder).chat(
                ChatRequest(
                    user_prompt="question",
                    retrieval_request=RetrievalRequest(query="query"),
                )
            )
        )

    assert builder.calls == []
    assert provider.requests == []


def test_chat_converts_rag_service_error() -> None:
    service = ChatService(
        RecordingProvider(GenerationResponse(text="answer")),
        RecordingPromptBuilder(),
        FailingRagService(),
    )

    with pytest.raises(ChatServiceError, match="RAG context") as captured:
        asyncio.run(
            service.chat(
                ChatRequest(
                    user_prompt="question",
                    retrieval_request=RetrievalRequest(query="query"),
                )
            )
        )

    assert isinstance(captured.value.__cause__, RagServiceError)


def test_chat_converts_prompt_builder_error() -> None:
    service = ChatService(
        RecordingProvider(GenerationResponse(text="answer")),
        FailingPromptBuilder(),
    )

    with pytest.raises(ChatServiceError, match="Prompt construction") as captured:
        asyncio.run(service.chat(ChatRequest(user_prompt="question")))

    assert isinstance(captured.value.__cause__, PromptBuilderError)


def test_chat_converts_provider_error() -> None:
    service = ChatService(FailingProvider(), RecordingPromptBuilder())

    with pytest.raises(ChatServiceError, match="Chat provider") as captured:
        asyncio.run(service.chat(ChatRequest(user_prompt="question")))

    assert isinstance(captured.value.__cause__, ProviderError)


def test_chat_with_outcome_renders_managed_prompt_without_double_context() -> None:
    chunk = Chunk(content="retrieved facts", source=Path("document.txt"), index=0)
    result = SearchResult(chunk=chunk, score=0.9)
    rag_service = RecordingRagService(RagContext(chunks=[chunk], results=(result,)))
    prompt_service = RecordingManagedPromptService()
    builder = RecordingPromptBuilder()
    provider = RecordingProvider(GenerationResponse(text="answer"))
    request = ChatRequest(
        user_prompt="question",
        retrieval_request=RetrievalRequest(query="query"),
        prompt_request=RuntimePromptRequest(
            prompt_id="prompt-id",
            variables={"audience": "operator"},
        ),
    )

    outcome = asyncio.run(
        ChatService(
            provider,
            builder,
            rag_service,
            prompt_service=prompt_service,  # type: ignore[arg-type]
        ).chat_with_outcome(request)
    )

    assert prompt_service.calls == [
        {
            "prompt_id": "prompt-id",
            "question": "question",
            "context": "retrieved facts",
            "variables": request.prompt_request.variables,
            "version": None,
        }
    ]
    assert builder.calls == [("managed user", "managed system")]
    assert outcome.generation.text == "answer"
    assert outcome.rag_context is not None
    assert outcome.rag_context.results == (result,)
    assert outcome.prompt_resolution == PromptResolution(
        prompt_id="prompt-id", version=2
    )


def test_chat_places_history_before_current_managed_prompt() -> None:
    provider = RecordingProvider(GenerationResponse(text="answer"))
    history = (
        Message(role="user", content="prior question"),
        Message(role="assistant", content="prior answer"),
    )
    service = ChatService(
        provider,
        PromptBuilder(),
        prompt_service=RecordingManagedPromptService(),  # type: ignore[arg-type]
    )

    asyncio.run(
        service.chat(
            ChatRequest(
                user_prompt="current question",
                history=history,
                prompt_request=RuntimePromptRequest(
                    prompt_id="prompt-id",
                    variables={"audience": "operator"},
                ),
            )
        )
    )

    assert provider.requests[0].messages == [
        Message(role="system", content="managed system"),
        *history,
        Message(role="user", content="managed user"),
    ]


def test_chat_rejects_selected_prompt_when_service_is_absent() -> None:
    provider = RecordingProvider(GenerationResponse(text="unused"))
    builder = RecordingPromptBuilder()

    with pytest.raises(ChatPromptUnavailableError):
        asyncio.run(
            ChatService(provider, builder).chat(
                ChatRequest(
                    user_prompt="question",
                    prompt_request=RuntimePromptRequest(prompt_id="prompt-id"),
                )
            )
        )

    assert provider.requests == []
    assert builder.calls == []


def test_chat_rejects_unsafe_retrieval_source_before_generation() -> None:
    chunk = Chunk(content="secret", source=Path("C:/private/secret.txt"), index=0)
    rag_service = RecordingRagService(
        RagContext(
            chunks=[chunk],
            results=(SearchResult(chunk=chunk, score=0.9),),
        )
    )
    provider = RecordingProvider(GenerationResponse(text="unused"))

    with pytest.raises(ChatServiceError, match="RAG context"):
        asyncio.run(
            ChatService(provider, RecordingPromptBuilder(), rag_service).chat(
                ChatRequest(
                    user_prompt="question",
                    retrieval_request=RetrievalRequest(query="query"),
                )
            )
        )

    assert provider.requests == []
