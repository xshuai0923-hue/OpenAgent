"""Compatible `/agent/run` retrieval extension tests."""

from dataclasses import dataclass, field

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.adapters.runtime import (
    _RuntimeAdapterIndexRebuildRequiredError,
    _RuntimeAdapterInput,
    _RuntimeAdapterPromptNotFoundError,
    _RuntimeAdapterPromptUnavailableError,
    _RuntimeAdapterPromptValidationError,
    _RuntimeAdapterResult,
    _RuntimeAdapterRetrievalUnavailableError,
)
from app.prompts import PromptResolution, RuntimePromptRequest
from app.retrievers import RetrievalRequest
from app.runtime import RetrievalCitation, RuntimeRetrievalOutcome
from app.transport.http.adapter import _HttpTransportAdapter
from app.transport.http.router import _router


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class _RuntimeProbe:
    calls: list[_RuntimeAdapterInput] = field(default_factory=list)
    failure: Exception | None = None
    result: _RuntimeAdapterResult = field(
        default_factory=lambda: _RuntimeAdapterResult("answer")
    )

    async def run(self, request: _RuntimeAdapterInput) -> _RuntimeAdapterResult:
        self.calls.append(request)
        if self.failure:
            raise self.failure
        return self.result


def _app(probe: _RuntimeProbe) -> FastAPI:
    application = FastAPI()
    application.state._http_adapter = _HttpTransportAdapter(probe)  # type: ignore[arg-type]
    application.include_router(_router)
    return application


@pytest.mark.anyio
async def test_agent_retrieval_maps_explicit_and_default_query() -> None:
    probe = _RuntimeProbe(
        result=_RuntimeAdapterResult(
            "answer",
            retrieval=RuntimeRetrievalOutcome(
                performed=True,
                outcome="matches",
                citations=(RetrievalCitation(1, "guide.txt", 0, 0.9),),
            ),
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/agent/run",
            json={"input": "question", "retrieval": {"enabled": True, "top_k": 3}},
        )
    assert response.status_code == 200
    assert response.json() == {
        "output": "answer",
        "retrieval": {
            "performed": True,
            "outcome": "matches",
            "citations": [
                {
                    "citation_id": 1,
                    "source_name": "guide.txt",
                    "chunk_index": 0,
                    "score": 0.9,
                }
            ],
        },
    }
    assert probe.calls == [
        _RuntimeAdapterInput(
            user_prompt="question",
            system_prompt=None,
            enable_rag=True,
            enable_tools=False,
            retrieval_request=RetrievalRequest(query="question", top_k=3),
        )
    ]


@pytest.mark.anyio
async def test_legacy_agent_request_remains_unchanged() -> None:
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post("/agent/run", json={"input": "hello"})
    assert response.status_code == 200
    assert probe.calls[0].enable_rag is False
    assert probe.calls[0].retrieval_request is None
    assert response.json() == {"output": "answer"}


@pytest.mark.anyio
async def test_agent_prompt_maps_selector_and_resolved_version() -> None:
    probe = _RuntimeProbe(
        result=_RuntimeAdapterResult(
            "answer",
            prompt_resolution=PromptResolution("prompt-id", 3),
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/agent/run",
            json={
                "input": "question",
                "prompt": {
                    "prompt_id": "prompt-id",
                    "variables": {"audience": "operator"},
                },
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "output": "answer",
        "prompt": {"prompt_id": "prompt-id", "version": 3},
    }
    assert probe.calls[0].prompt_request == RuntimePromptRequest(
        prompt_id="prompt-id",
        variables={"audience": "operator"},
    )


@pytest.mark.anyio
async def test_agent_prompt_rejects_reserved_variable_without_runtime_call() -> None:
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/agent/run",
            json={
                "input": "question",
                "prompt": {
                    "prompt_id": "prompt-id",
                    "variables": {"context": "override"},
                },
            },
        )

    assert response.status_code == 400
    assert probe.calls == []


@pytest.mark.anyio
async def test_missing_runtime_reports_selected_capability_unavailable() -> None:
    application = FastAPI()
    application.include_router(_router)
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        prompt_only = await client.post(
            "/agent/run",
            json={"input": "question", "prompt": {"prompt_id": "prompt-id"}},
        )
        combined = await client.post(
            "/agent/run",
            json={
                "input": "question",
                "retrieval": {"enabled": True},
                "prompt": {"prompt_id": "prompt-id"},
            },
        )

    assert prompt_only.status_code == 503
    assert prompt_only.json()["error"]["code"] == "prompt_unavailable"
    assert combined.status_code == 503
    assert combined.json()["error"]["code"] == "retrieval_unavailable"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (
            _RuntimeAdapterIndexRebuildRequiredError("hidden"),
            409,
            "index_rebuild_required",
        ),
        (
            _RuntimeAdapterRetrievalUnavailableError("hidden"),
            503,
            "retrieval_unavailable",
        ),
    ],
)
async def test_agent_retrieval_maps_safe_typed_errors(
    failure: Exception, status: int, code: str
) -> None:
    probe = _RuntimeProbe(failure=failure)
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/agent/run",
            json={"input": "question", "retrieval": {"enabled": True}},
        )
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "hidden" not in response.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (_RuntimeAdapterPromptValidationError("hidden"), 400, "invalid_input"),
        (_RuntimeAdapterPromptNotFoundError("hidden"), 404, "prompt_not_found"),
        (
            _RuntimeAdapterPromptUnavailableError("hidden"),
            503,
            "prompt_unavailable",
        ),
    ],
)
async def test_agent_prompt_maps_safe_typed_errors(
    failure: Exception, status: int, code: str
) -> None:
    probe = _RuntimeProbe(failure=failure)
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/agent/run",
            json={"input": "question", "prompt": {"prompt_id": "prompt-id"}},
        )

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "hidden" not in response.text


@pytest.mark.anyio
async def test_agent_retrieval_dto_rejects_unknown_fields() -> None:
    probe = _RuntimeProbe()
    async with AsyncClient(
        transport=ASGITransport(app=_app(probe)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/agent/run",
            json={
                "input": "question",
                "retrieval": {"enabled": True, "unknown": 1},
            },
        )
    assert response.status_code == 400
    assert probe.calls == []
