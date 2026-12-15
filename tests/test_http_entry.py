"""Contract tests for the provisional HTTP agent entry."""

import asyncio
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.adapters.runtime import (
    _RuntimeAdapterError,
    _RuntimeAdapterInput,
    _RuntimeAdapterResult,
    _RuntimeAdapterToolsUnavailableError,
    _RuntimeAdapterWebSearchUnavailableError,
)
from app.core.logging import LOGGER_NAME
from app.runtime import (
    RuntimeHistoryMessage,
    RuntimeRequest,
    RuntimeWebSearchOutcome,
    RuntimeWebSearchSource,
)
from app.transport.http.adapter import _HttpTransportAdapter
from app.transport.http.models import _AgentRunRequest
from app.transport.http.router import _router


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _RecordHandler(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.DEBUG)
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


@pytest.fixture
def application_log_records() -> Iterator[list[logging.LogRecord]]:
    logger = logging.getLogger(LOGGER_NAME)
    original_handlers = logger.handlers[:]
    original_level = logger.level
    original_propagate = logger.propagate
    original_disabled = logger.disabled
    records: list[logging.LogRecord] = []

    logger.handlers.clear()
    logger.addHandler(_RecordHandler(records))
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.disabled = False
    try:
        yield records
    finally:
        logger.handlers.clear()
        logger.handlers.extend(original_handlers)
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        logger.disabled = original_disabled


def _assert_single_event(
    records: list[logging.LogRecord],
    level: int,
    message: str,
) -> None:
    assert [(record.levelno, record.getMessage()) for record in records] == [
        (level, message)
    ]
    assert records[0].args == ()
    assert records[0].exc_info is None
    assert records[0].stack_info is None


def _formatted_logs(records: list[logging.LogRecord]) -> str:
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    return "\n".join(formatter.format(record) for record in records)


@dataclass
class _RuntimeAdapterProbe:
    result: str = "agent output"
    web_search: RuntimeWebSearchOutcome | None = None
    failure: BaseException | None = None
    calls: list[_RuntimeAdapterInput] = field(default_factory=list)

    async def run(self, adapter_input: _RuntimeAdapterInput) -> _RuntimeAdapterResult:
        self.calls.append(adapter_input)
        if self.failure is not None:
            raise self.failure
        return _RuntimeAdapterResult(
            response=self.result,
            web_search=self.web_search,
        )


def _create_app(probe: _RuntimeAdapterProbe) -> FastAPI:
    test_app = FastAPI()
    test_app.state._http_adapter = _HttpTransportAdapter(probe)  # type: ignore[arg-type]
    test_app.include_router(_router)
    return test_app


async def _post(
    test_app: FastAPI,
    *,
    content: bytes | None = None,
    json: object | None = None,
    headers: dict[str, str] | None = None,
):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        return await client.post(
            "/agent/run",
            content=content,
            json=json,
            headers=headers,
        )


@pytest.mark.anyio
async def test_agent_run_maps_http_contract_to_internal_adapter(
    application_log_records: list[logging.LogRecord],
) -> None:
    request_sentinel = "request-body-sentinel"
    response_sentinel = "generated-output-sentinel"
    probe = _RuntimeAdapterProbe(result=response_sentinel)

    response = await _post(_create_app(probe), json={"input": request_sentinel})

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"output": response_sentinel}
    assert probe.calls == [
        _RuntimeAdapterInput(
            user_prompt=request_sentinel,
            system_prompt=None,
            enable_rag=False,
            enable_tools=False,
        )
    ]
    _assert_single_event(
        application_log_records,
        logging.INFO,
        "HTTP request completed",
    )
    formatted_logs = _formatted_logs(application_log_records)
    assert request_sentinel not in formatted_logs
    assert response_sentinel not in formatted_logs


@pytest.mark.anyio
async def test_agent_run_maps_explicit_tools_to_internal_adapter() -> None:
    probe = _RuntimeAdapterProbe()

    response = await _post(
        _create_app(probe),
        json={"input": "What time is it?", "tools": {"enabled": True}},
    )

    assert response.status_code == 200
    assert probe.calls[0].enable_tools is True


@pytest.mark.anyio
async def test_capabilities_reports_sorted_composed_tool_names() -> None:
    test_app = FastAPI()
    test_app.state._http_adapter = _HttpTransportAdapter(
        _RuntimeAdapterProbe(),  # type: ignore[arg-type]
        tool_names=("zeta", "get_current_datetime"),
    )
    test_app.include_router(_router)
    async with AsyncClient(
        transport=ASGITransport(app=test_app), base_url="http://test"
    ) as client:
        response = await client.get("/capabilities")

    assert response.status_code == 200
    assert response.json() == {
        "tools": {
            "enabled": True,
            "names": ["get_current_datetime", "zeta"],
        }
    }


@pytest.mark.anyio
async def test_explicit_unavailable_tools_return_stable_503() -> None:
    probe = _RuntimeAdapterProbe(
        failure=_RuntimeAdapterToolsUnavailableError("sensitive detail")
    )

    response = await _post(
        _create_app(probe),
        json={"input": "What time is it?", "tools": {"enabled": True}},
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": {"code": "tools_unavailable", "message": "Tools unavailable"}
    }
    assert "sensitive detail" not in response.text


@pytest.mark.anyio
async def test_web_search_failure_returns_stable_503() -> None:
    probe = _RuntimeAdapterProbe(
        failure=_RuntimeAdapterWebSearchUnavailableError("sensitive detail")
    )

    response = await _post(
        _create_app(probe),
        json={"input": "latest fact", "tools": {"enabled": True}},
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "web_search_unavailable",
            "message": "Web search unavailable",
        }
    }
    assert "sensitive detail" not in response.text


@pytest.mark.anyio
async def test_web_search_evidence_is_exposed_without_snippets() -> None:
    probe = _RuntimeAdapterProbe(
        web_search=RuntimeWebSearchOutcome(
            performed=True,
            outcome="matches",
            sources=(
                RuntimeWebSearchSource(
                    title="Example source",
                    url="https://example.test/article",
                ),
            ),
        )
    )

    response = await _post(
        _create_app(probe),
        json={"input": "latest fact", "tools": {"enabled": True}},
    )

    assert response.status_code == 200
    assert response.json()["web_search"] == {
        "performed": True,
        "outcome": "matches",
        "sources": [
            {
                "title": "Example source",
                "url": "https://example.test/article",
            }
        ],
    }


@pytest.mark.anyio
async def test_agent_run_maps_bounded_history_to_internal_adapter(
    application_log_records: list[logging.LogRecord],
) -> None:
    probe = _RuntimeAdapterProbe()
    history = [
        {"role": "user", "content": "My project is Atlas."},
        {"role": "assistant", "content": "Understood."},
    ]

    response = await _post(
        _create_app(probe),
        json={"input": "What is its name?", "history": history},
    )

    assert response.status_code == 200
    assert probe.calls == [
        _RuntimeAdapterInput(
            user_prompt="What is its name?",
            system_prompt=None,
            enable_rag=False,
            enable_tools=False,
            history=(
                RuntimeHistoryMessage("user", "My project is Atlas."),
                RuntimeHistoryMessage("assistant", "Understood."),
            ),
        )
    ]
    formatted_logs = _formatted_logs(application_log_records)
    assert "My project is Atlas." not in formatted_logs
    assert "Understood." not in formatted_logs


@pytest.mark.anyio
async def test_concurrent_agent_requests_keep_history_isolated() -> None:
    probe = _RuntimeAdapterProbe()
    test_app = _create_app(probe)

    first, second = await asyncio.gather(
        _post(
            test_app,
            json={
                "input": "first follow up",
                "history": [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "first answer"},
                ],
            },
        ),
        _post(
            test_app,
            json={
                "input": "second follow up",
                "history": [
                    {"role": "user", "content": "second question"},
                    {"role": "assistant", "content": "second answer"},
                ],
            },
        ),
    )

    assert first.status_code == second.status_code == 200
    calls = {call.user_prompt: call.history for call in probe.calls}
    assert calls == {
        "first follow up": (
            RuntimeHistoryMessage("user", "first question"),
            RuntimeHistoryMessage("assistant", "first answer"),
        ),
        "second follow up": (
            RuntimeHistoryMessage("user", "second question"),
            RuntimeHistoryMessage("assistant", "second answer"),
        ),
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "history",
    [
        None,
        "not-a-list",
        [{"role": "assistant", "content": "wrong start"}],
        [{"role": "user", "content": "missing assistant"}],
        [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
        ],
        [
            {"role": "user", "content": "one", "extra": True},
            {"role": "assistant", "content": "two"},
        ],
        [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "two"},
        ],
        [
            {"role": "user", "content": "x" * 20_001},
            {"role": "assistant", "content": "two"},
        ],
        [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": str(index),
            }
            for index in range(21)
        ],
        [
            {"role": "user", "content": "u" * 17_000},
            {"role": "assistant", "content": "a" * 17_000},
            {"role": "user", "content": "u" * 17_000},
            {"role": "assistant", "content": "a" * 17_000},
        ],
    ],
)
async def test_agent_run_rejects_invalid_history_without_runtime_call(
    history: object,
    application_log_records: list[logging.LogRecord],
) -> None:
    probe = _RuntimeAdapterProbe()

    response = await _post(
        _create_app(probe),
        json={"input": "question", "history": history},
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_input", "message": "Invalid input"}
    }
    assert probe.calls == []
    _assert_single_event(
        application_log_records,
        logging.WARNING,
        "HTTP invalid input rejected",
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload",),
    [
        ({},),
        ({"input": None},),
        ({"input": 1},),
        ({"input": ""},),
        ({"input": "valid", "extra": True},),
        ({"input": "valid", "tools": {}},),
        ({"input": "valid", "tools": {"enabled": 1}},),
        ({"input": "valid", "tools": {"enabled": "true"}},),
        ({"input": "valid", "tools": {"enabled": True, "extra": True}},),
        ([],),
        ("input",),
        (None,),
    ],
)
async def test_invalid_agent_input_returns_exact_400_without_runtime_call(
    payload: object,
    application_log_records: list[logging.LogRecord],
) -> None:
    probe = _RuntimeAdapterProbe()

    response = await _post(_create_app(probe), json=payload)

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_input", "message": "Invalid input"}
    }
    assert probe.calls == []
    _assert_single_event(
        application_log_records,
        logging.WARNING,
        "HTTP invalid input rejected",
    )


@pytest.mark.anyio
async def test_malformed_json_returns_exact_400_without_runtime_call(
    application_log_records: list[logging.LogRecord],
) -> None:
    request_sentinel = "request-body-sentinel"
    probe = _RuntimeAdapterProbe()

    response = await _post(
        _create_app(probe),
        content=f'{{"input":"{request_sentinel}"'.encode(),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_input", "message": "Invalid input"}
    }
    assert probe.calls == []
    _assert_single_event(
        application_log_records,
        logging.WARNING,
        "HTTP invalid input rejected",
    )
    assert request_sentinel not in _formatted_logs(application_log_records)


@pytest.mark.anyio
async def test_non_json_content_type_returns_exact_400_without_runtime_call(
    application_log_records: list[logging.LogRecord],
) -> None:
    probe = _RuntimeAdapterProbe()

    response = await _post(
        _create_app(probe),
        content=b'{"input":"hello"}',
        headers={"content-type": "text/plain"},
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_input", "message": "Invalid input"}
    }
    assert probe.calls == []
    _assert_single_event(
        application_log_records,
        logging.WARNING,
        "HTTP invalid input rejected",
    )


@pytest.mark.anyio
async def test_runtime_failure_returns_sanitized_exact_500(
    application_log_records: list[logging.LogRecord],
) -> None:
    exception_sentinel = "provider API key leaked"
    probe = _RuntimeAdapterProbe(failure=_RuntimeAdapterError(exception_sentinel))

    response = await _post(_create_app(probe), json={"input": "hello"})

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "runtime_failure",
            "message": "Runtime execution failed",
        }
    }
    assert "provider" not in response.text.lower()
    assert "api key" not in response.text.lower()
    assert "traceback" not in response.text.lower()
    assert len(probe.calls) == 1
    _assert_single_event(
        application_log_records,
        logging.ERROR,
        "Runtime failure",
    )
    assert exception_sentinel not in _formatted_logs(application_log_records)


@pytest.mark.anyio
async def test_missing_composed_http_adapter_returns_exact_500(
    application_log_records: list[logging.LogRecord],
) -> None:
    test_app = FastAPI()
    test_app.include_router(_router)

    response = await _post(test_app, json={"input": "hello"})

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "runtime_failure",
            "message": "Runtime execution failed",
        }
    }
    _assert_single_event(
        application_log_records,
        logging.ERROR,
        "Runtime failure",
    )


@pytest.mark.anyio
async def test_unexpected_failure_logs_no_exception_detail(
    application_log_records: list[logging.LogRecord],
) -> None:
    exception_sentinel = "unexpected-exception-detail-sentinel"
    probe = _RuntimeAdapterProbe(failure=ValueError(exception_sentinel))

    response = await _post(_create_app(probe), json={"input": "hello"})

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "runtime_failure",
            "message": "Runtime execution failed",
        }
    }
    _assert_single_event(
        application_log_records,
        logging.ERROR,
        "Runtime failure",
    )
    assert exception_sentinel not in _formatted_logs(application_log_records)


def test_http_contract_models_are_not_runtime_models() -> None:
    assert _AgentRunRequest is not RuntimeRequest


def test_provisional_agent_endpoint_is_published_in_openapi() -> None:
    probe = _RuntimeAdapterProbe()
    schema = _create_app(probe).openapi()

    assert "/agent/run" in schema["paths"]
    assert "422" not in schema["paths"]["/agent/run"]["post"]["responses"]
