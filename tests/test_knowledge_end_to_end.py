"""Offline minimum knowledge-to-RAG generation chain."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.adapters.runtime import _RuntimeAdapter
from app.chat import ChatRequest, ChatService
from app.embeddings import EmbeddingProvider, EmbeddingRequest, EmbeddingResponse
from app.knowledge import EmbeddingFingerprint, KnowledgeLimits, KnowledgeService
from app.prompts import (
    PromptBuilder,
    PromptService,
    RuntimePromptRequest,
    SQLitePromptRepository,
)
from app.providers import BaseProvider, GenerationRequest, GenerationResponse
from app.rag import RagService
from app.retrievers import DefaultRetriever, RetrievalRequest
from app.runtime import DefaultAgentRuntime, RuntimeRequest
from app.transport.http.adapter import (
    _HttpTransportAdapter,
    _KnowledgeHttpAdapter,
    _PromptHttpAdapter,
)
from app.transport.http.router import _router
from app.vectorstores import SQLiteVectorStore


class _ConstantEmbedding(EmbeddingProvider):
    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse(embeddings=[[1.0, 0.0] for _ in request.texts])


class _RecordingLlm(BaseProvider):
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return GenerationResponse(text="grounded answer")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_upload_search_rag_prompt_and_mock_llm(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / "opaque-upload"
    staged.write_text("The launch code is blue.", encoding="utf-8")
    fingerprint = EmbeddingFingerprint("test", "model", 2, "none", 1)
    embedding = _ConstantEmbedding()
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=fingerprint,
        limits=KnowledgeLimits(),
    )
    knowledge = KnowledgeService(
        store=store,
        embedding_provider=embedding,
        staging_root=staging,
        fingerprint=fingerprint,
        limits=KnowledgeLimits(),
    )
    llm = _RecordingLlm()
    chat = ChatService(
        llm,
        PromptBuilder(),
        RagService(DefaultRetriever(embedding, store)),
    )
    try:
        await knowledge.ingest(staged_path=staged, source_name="facts.txt")
        response = await chat.chat(
            ChatRequest(
                user_prompt="What is the launch code?",
                retrieval_request=RetrievalRequest(query="launch code", top_k=1),
            )
        )

        assert response.text == "grounded answer"
        assert len(llm.requests) == 1
        assert llm.requests[0].messages[-1].content == (
            "Context:\nThe launch code is blue.\n\n"
            "Question:\nWhat is the launch code?"
        )
    finally:
        await store.close()


@pytest.mark.anyio
async def test_http_upload_to_rag_agent_answer_uses_indexed_context(
    tmp_path: Path,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    limits = KnowledgeLimits()
    fingerprint = EmbeddingFingerprint("test", "model", 2, "none", 1)
    embedding = _ConstantEmbedding()
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=fingerprint,
        limits=limits,
    )
    knowledge = KnowledgeService(
        store=store,
        embedding_provider=embedding,
        staging_root=staging,
        fingerprint=fingerprint,
        limits=limits,
    )
    llm = _RecordingLlm()
    chat = ChatService(
        llm,
        PromptBuilder(),
        RagService(DefaultRetriever(embedding, store)),
    )
    application = FastAPI()
    application.state._knowledge_adapter = _KnowledgeHttpAdapter(
        knowledge,
        staging_root=staging,
        limits=limits,
    )
    application.state._http_adapter = _HttpTransportAdapter(
        _RuntimeAdapter(DefaultAgentRuntime(chat))
    )
    application.include_router(_router)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            uploaded = await client.post(
                "/knowledge/documents",
                files={"file": ("facts.txt", "The code is blue.", "image/png")},
            )
            answer = await client.post(
                "/agent/run",
                json={
                    "input": "What is the code?",
                    "retrieval": {"enabled": True, "top_k": 1},
                },
            )

        assert uploaded.status_code == 201
        assert answer.status_code == 200
        assert answer.json() == {
            "output": "grounded answer",
            "retrieval": {
                "performed": True,
                "outcome": "matches",
                "citations": [
                    {
                        "citation_id": 1,
                        "source_name": "facts.txt",
                        "chunk_index": 0,
                        "score": 1.0,
                    }
                ],
            },
        }
        assert "The code is blue." in llm.requests[0].messages[-1].content
        assert list(staging.iterdir()) == []
    finally:
        await store.close()


@pytest.mark.anyio
async def test_http_upload_retrieval_managed_prompt_and_citations(
    tmp_path: Path,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    limits = KnowledgeLimits()
    fingerprint = EmbeddingFingerprint("test", "model", 2, "none", 1)
    embedding = _ConstantEmbedding()
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=fingerprint,
        limits=limits,
    )
    prompt_repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    prompt_service = PromptService(prompt_repository)
    knowledge = KnowledgeService(
        store=store,
        embedding_provider=embedding,
        staging_root=staging,
        fingerprint=fingerprint,
        limits=limits,
    )
    llm = _RecordingLlm()
    chat = ChatService(
        llm,
        PromptBuilder(),
        RagService(DefaultRetriever(embedding, store)),
        prompt_service=prompt_service,
    )
    application = FastAPI()
    application.state._knowledge_adapter = _KnowledgeHttpAdapter(
        knowledge,
        staging_root=staging,
        limits=limits,
    )
    application.state._prompt_adapter = _PromptHttpAdapter(prompt_service)
    application.state._http_adapter = _HttpTransportAdapter(
        _RuntimeAdapter(DefaultAgentRuntime(chat))
    )
    application.include_router(_router)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            prompt = await client.post(
                "/prompts",
                json={
                    "name": "Grounded answer",
                    "system_template": "Evidence:\n{context}",
                    "user_template": "Question: {question}",
                    "required_variables": ["context", "question"],
                },
            )
            uploaded = await client.post(
                "/knowledge/documents",
                files={"file": ("facts.txt", "The code is blue.", "text/plain")},
            )
            answer = await client.post(
                "/agent/run",
                json={
                    "input": "What is the code?",
                    "retrieval": {"enabled": True, "top_k": 1},
                    "prompt": {"prompt_id": prompt.json()["prompt_id"]},
                },
            )

        assert prompt.status_code == 201
        assert uploaded.status_code == 201
        assert answer.status_code == 200
        payload = answer.json()
        assert payload["output"] == "grounded answer"
        assert payload["retrieval"]["outcome"] == "matches"
        assert payload["retrieval"]["citations"][0]["source_name"] == "facts.txt"
        assert payload["prompt"] == {
            "prompt_id": prompt.json()["prompt_id"],
            "version": 1,
        }
        assert [message.content for message in llm.requests[0].messages] == [
            "Evidence:\nThe code is blue.",
            "Question: What is the code?",
        ]
        assert list(staging.iterdir()) == []
    finally:
        await prompt_repository.close()
        await store.close()


@pytest.mark.anyio
async def test_reopened_index_and_prompt_support_pinned_managed_execution(
    tmp_path: Path,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / "opaque"
    staged.write_text("Persistent facts.", encoding="utf-8")
    limits = KnowledgeLimits()
    fingerprint = EmbeddingFingerprint("test", "model", 2, "none", 1)
    embedding = _ConstantEmbedding()
    knowledge_path = tmp_path / "knowledge.sqlite3"
    prompt_path = tmp_path / "prompts.sqlite3"
    store = await SQLiteVectorStore.open(
        knowledge_path, fingerprint=fingerprint, limits=limits
    )
    repository = await SQLitePromptRepository.open(prompt_path)
    prompt_service = PromptService(repository)
    created = await prompt_service.create_prompt(
        name="Persistent",
        system_template="{context}",
        user_template="v1 {question}",
        required_variables=("context", "question"),
    )
    await prompt_service.add_version(
        created.prompt_id,
        system_template="{context}",
        user_template="v2 {question}",
        required_variables=("context", "question"),
    )
    await prompt_service.activate(created.prompt_id, 2)
    await KnowledgeService(
        store=store,
        embedding_provider=embedding,
        staging_root=staging,
        fingerprint=fingerprint,
        limits=limits,
    ).ingest(staged_path=staged, source_name="facts.txt")
    await repository.close()
    await store.close()

    reopened_store = await SQLiteVectorStore.open(
        knowledge_path, fingerprint=fingerprint, limits=limits
    )
    reopened_repository = await SQLitePromptRepository.open(prompt_path)
    llm = _RecordingLlm()
    try:
        runtime = DefaultAgentRuntime(
            ChatService(
                llm,
                PromptBuilder(),
                RagService(DefaultRetriever(embedding, reopened_store)),
                prompt_service=PromptService(reopened_repository),
            )
        )
        response = await runtime.run(
            RuntimeRequest(
                user_prompt="Question",
                system_prompt=None,
                enable_rag=True,
                enable_tools=False,
                retrieval_request=RetrievalRequest(query="facts", top_k=1),
                prompt_request=RuntimePromptRequest(
                    prompt_id=created.prompt_id,
                    version=1,
                ),
            )
        )

        assert response.prompt_resolution is not None
        assert response.prompt_resolution.version == 1
        assert response.retrieval is not None
        assert response.retrieval.outcome == "matches"
        assert llm.requests[0].messages[-1].content == "v1 Question"
    finally:
        await reopened_repository.close()
        await reopened_store.close()
