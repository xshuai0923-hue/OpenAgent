"""Tests for the agent runtime contract."""

import asyncio
from dataclasses import FrozenInstanceError

import pytest

from app.core.exceptions import ApplicationError
from app.prompts import PromptResolution, RuntimePromptRequest
from app.runtime import (
    BaseRuntime,
    RetrievalCitation,
    RuntimeError,
    RuntimeHistoryMessage,
    RuntimeRequest,
    RuntimeResponse,
    RuntimeRetrievalOutcome,
)


class DummyRuntime(BaseRuntime):
    """Minimal implementation used to verify the runtime protocol."""

    async def run(self, request: RuntimeRequest) -> RuntimeResponse:
        return RuntimeResponse(response=request.user_prompt)


def test_runtime_request_preserves_fields_and_is_frozen() -> None:
    request = RuntimeRequest(
        user_prompt="prompt",
        system_prompt="system",
        enable_rag=True,
        enable_tools=False,
    )

    assert request.user_prompt == "prompt"
    assert request.system_prompt == "system"
    assert request.enable_rag is True
    assert request.enable_tools is False
    with pytest.raises(FrozenInstanceError):
        request.user_prompt = "changed"


def test_runtime_request_accepts_absent_system_prompt() -> None:
    request = RuntimeRequest(
        user_prompt="prompt",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
    )

    assert request.system_prompt is None
    assert request.history == ()


def test_runtime_history_message_is_validated_and_frozen() -> None:
    message = RuntimeHistoryMessage(role="user", content="prior question")

    assert message.role == "user"
    assert message.content == "prior question"
    with pytest.raises(FrozenInstanceError):
        message.content = "changed"

    with pytest.raises(RuntimeError, match="history"):
        RuntimeHistoryMessage(role="system", content="not allowed")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="history"):
        RuntimeHistoryMessage(role="assistant", content=" ")


def test_runtime_request_preserves_immutable_history() -> None:
    history = (
        RuntimeHistoryMessage("user", "prior question"),
        RuntimeHistoryMessage("assistant", "prior answer"),
    )

    request = RuntimeRequest(
        user_prompt="current question",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
        history=history,
    )

    assert request.history == history


def test_runtime_response_preserves_text_and_is_frozen() -> None:
    response = RuntimeResponse(response="answer")

    assert response.response == "answer"
    with pytest.raises(FrozenInstanceError):
        response.response = "changed"


def test_runtime_models_preserve_optional_execution_metadata() -> None:
    prompt_request = RuntimePromptRequest(prompt_id="prompt-id")
    request = RuntimeRequest(
        user_prompt="prompt",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
        prompt_request=prompt_request,
    )
    retrieval = RuntimeRetrievalOutcome(
        performed=True,
        outcome="matches",
        citations=(RetrievalCitation(1, "guide.txt", 0, 0.9),),
    )
    response = RuntimeResponse(
        response="answer",
        retrieval=retrieval,
        prompt_resolution=PromptResolution("prompt-id", 2),
    )

    assert request.prompt_request is prompt_request
    assert response.retrieval is retrieval
    assert response.prompt_resolution == PromptResolution("prompt-id", 2)


@pytest.mark.parametrize("source_name", ["C:\\secret.txt", "../secret.txt", "x.pdf"])
def test_retrieval_citation_rejects_unsafe_source_name(source_name: str) -> None:
    with pytest.raises(RuntimeError, match="citation"):
        RetrievalCitation(1, source_name, 0, 0.9)


def test_base_runtime_and_run_are_abstract() -> None:
    with pytest.raises(TypeError):
        BaseRuntime()

    assert BaseRuntime.__abstractmethods__ == frozenset({"run"})


def test_base_runtime_can_be_implemented() -> None:
    request = RuntimeRequest(
        user_prompt="answer",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
    )

    response = asyncio.run(DummyRuntime().run(request))

    assert response == RuntimeResponse(response="answer")


def test_runtime_error_inherits_application_error() -> None:
    error = RuntimeError("runtime failure")

    assert isinstance(error, ApplicationError)
