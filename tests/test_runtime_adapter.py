"""Tests for the transport-neutral internal Runtime adapter."""

import asyncio
import inspect

import pytest

import app.adapters.runtime as runtime_adapter_module
from app.adapters.runtime import (
    _RuntimeAdapter,
    _RuntimeAdapterError,
    _RuntimeAdapterInput,
    _RuntimeAdapterResult,
)
from app.prompts import PromptResolution, RuntimePromptRequest
from app.runtime import (
    BaseRuntime,
    RetrievalCitation,
    RuntimeError,
    RuntimeRequest,
    RuntimeResponse,
    RuntimeRetrievalOutcome,
)


class RecordingRuntime(BaseRuntime):
    """Record requests and return a configured Runtime response."""

    def __init__(self, response: RuntimeResponse) -> None:
        self.response = response
        self.requests: list[RuntimeRequest] = []

    async def run(self, request: RuntimeRequest) -> RuntimeResponse:
        self.requests.append(request)
        return self.response


class FailingRuntime(BaseRuntime):
    """Raise a Runtime error containing details that must remain hidden."""

    def __init__(self) -> None:
        self.requests: list[RuntimeRequest] = []

    async def run(self, request: RuntimeRequest) -> RuntimeResponse:
        self.requests.append(request)
        try:
            raise ValueError("provider detail: secret-value")
        except ValueError as error:
            raise RuntimeError("runtime detail: secret-value") from error


def test_adapter_maps_private_input_through_injected_runtime() -> None:
    prompt_request = RuntimePromptRequest(prompt_id="prompt-id")
    retrieval = RuntimeRetrievalOutcome(
        performed=True,
        outcome="matches",
        citations=(RetrievalCitation(1, "guide.txt", 0, 0.9),),
    )
    runtime = RecordingRuntime(
        RuntimeResponse(
            response="answer",
            retrieval=retrieval,
            prompt_resolution=PromptResolution("prompt-id", 2),
        )
    )
    adapter = _RuntimeAdapter(runtime)
    adapter_input = _RuntimeAdapterInput(
        user_prompt="question",
        system_prompt="system",
        enable_rag=True,
        enable_tools=False,
        prompt_request=prompt_request,
    )

    result = asyncio.run(adapter.run(adapter_input))

    assert adapter._runtime is runtime
    assert runtime.requests == [
        RuntimeRequest(
            user_prompt="question",
            system_prompt="system",
            enable_rag=True,
            enable_tools=False,
            prompt_request=prompt_request,
        )
    ]
    assert result == _RuntimeAdapterResult(
        response="answer",
        retrieval=retrieval,
        prompt_resolution=PromptResolution("prompt-id", 2),
    )


def test_adapter_sanitizes_runtime_failure_without_exception_chain() -> None:
    runtime = FailingRuntime()
    adapter_input = _RuntimeAdapterInput(
        user_prompt="question",
        system_prompt=None,
        enable_rag=False,
        enable_tools=False,
    )

    with pytest.raises(
        _RuntimeAdapterError,
        match="^Runtime adapter failed$",
    ) as captured:
        asyncio.run(_RuntimeAdapter(runtime).run(adapter_input))

    assert runtime.requests == [
        RuntimeRequest(
            user_prompt="question",
            system_prompt=None,
            enable_rag=False,
            enable_tools=False,
        )
    ]
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None
    assert "secret-value" not in str(captured.value)
    assert "provider" not in str(captured.value).lower()


def test_adapter_module_keeps_contracts_private_and_has_no_forbidden_access() -> None:
    source = inspect.getsource(runtime_adapter_module)

    assert runtime_adapter_module.__all__ == ()
    assert "app.state" not in source
    assert "app.providers" not in source
    assert "app.agents" not in source
    assert "app.core.config" not in source
    assert "os.environ" not in source
    assert "os.getenv" not in source
