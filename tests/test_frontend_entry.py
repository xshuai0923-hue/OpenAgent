"""Tests for the same-origin Frontend MVP entry."""

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests with the asyncio backend."""
    return "asyncio"


async def _get(path: str, *, headers: dict[str, str] | None = None):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.get(path, headers=headers, follow_redirects=False)


@pytest.mark.anyio
async def test_frontend_entry_serves_same_origin_resources() -> None:
    page = await _get("/ui/")
    stylesheet = await _get("/ui/styles.css")
    script = await _get("/ui/app.js")
    login_component = await _get("/ui/components/login.js")
    chat_component = await _get("/ui/components/chat.js")
    knowledge_component = await _get("/ui/components/knowledge.js")

    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "./styles.css" in page.text
    assert "./app.js" in page.text

    assert stylesheet.status_code == 200
    assert stylesheet.headers["content-type"].startswith("text/css")

    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert 'fetch("/agent/run"' in script.text
    assert 'fetch("/auth/session"' in login_component.text
    assert 'credential = ""' in login_component.text
    assert 'credentialInput.value = ""' in login_component.text
    assert "navigator.clipboard.writeText(code)" in chat_component.text
    assert "textContent = code" in chat_component.text
    assert 'fetch("/knowledge/index/status"' in knowledge_component.text
    assert 'fetch("/knowledge/documents"' in knowledge_component.text

    for response in (
        page,
        stylesheet,
        script,
        login_component,
        chat_component,
        knowledge_component,
    ):
        assert response.status_code == 200
        assert "access-control-allow-origin" not in response.headers


@pytest.mark.anyio
async def test_missing_frontend_resource_returns_not_found() -> None:
    response = await _get("/ui/missing-resource")

    assert response.status_code == 404


def test_frontend_resources_keep_internal_boundaries() -> None:
    frontend_directory = Path(__file__).parents[1] / "app" / "frontend"
    contents = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(frontend_directory.rglob("*"))
        if path.is_file()
    ).lower()

    forbidden_values = (
        "openai_api_key",
        "app.state",
        "agentloop",
        "localstorage",
        "sessionstorage",
        "indexeddb",
        "websocket",
        "eventsource",
        "http://",
        "https://",
        "document.cookie",
        "openagent_session",
        "innerhtml",
    )

    for forbidden_value in forbidden_values:
        assert forbidden_value not in contents


def test_frontend_remains_transient_and_uses_conversation_contracts() -> None:
    frontend_directory = Path(__file__).parents[1] / "app" / "frontend"
    script = (frontend_directory / "app.js").read_text(encoding="utf-8")
    sidebar = (frontend_directory / "components" / "sidebar.js").read_text(
        encoding="utf-8"
    )
    settings = (frontend_directory / "components" / "settings.js").read_text(
        encoding="utf-8"
    )
    diagnostics = (frontend_directory / "components" / "diagnostics.js").read_text(
        encoding="utf-8"
    )

    assert 'fetch("/agent/run"' in script
    assert 'fetch("/capabilities"' in script
    assert "payload.tools = {enabled: true}" in script
    assert "get_current_datetime" in script
    assert "boundedHistory(draft.messages)" in script
    assert "const payload = {input, history}" in script
    assert "retrieval:" in script
    assert "const drafts = []" in sidebar
    assert "Unavailable to the frontend" in settings
    assert "Provider" not in diagnostics
    assert "Runtime" not in diagnostics
    assert "authentication_failed" in script
    assert "authentication_required" in script
    assert "request_rejected" in script
    assert "runtime_failure" in script


def test_frontend_exposes_accessible_chat_and_knowledge_controls() -> None:
    frontend_directory = Path(__file__).parents[1] / "app" / "frontend"
    page = (frontend_directory / "index.html").read_text(encoding="utf-8")
    chat = (frontend_directory / "components" / "chat.js").read_text(encoding="utf-8")

    assert 'id="sidebar-toggle"' in page
    assert 'id="knowledge-toggle"' in page
    assert 'id="knowledge-panel"' in page
    assert 'id="knowledge-file"' in page
    assert 'aria-label="Conversation"' in page
    assert "retrieval.citations" in chat
    assert "citation.textContent = " in chat


def test_frontend_renders_truthful_compact_pending_and_failure_states() -> None:
    frontend_directory = Path(__file__).parents[1] / "app" / "frontend"
    script = (frontend_directory / "app.js").read_text(encoding="utf-8")
    chat = (frontend_directory / "components" / "chat.js").read_text(encoding="utf-8")
    styles = (frontend_directory / "styles.css").read_text(encoding="utf-8")

    assert "chat.renderPending(draft.messages, input)" in script
    assert "chat.renderFailure(draft.messages, input," in script
    assert "performance.now() - startedAt" in script
    assert 'messageList.setAttribute("aria-busy", "true")' in chat
    assert 'messageList.setAttribute("aria-busy", "false")' in chat
    assert 'indicator.className = "thinking-indicator"' in chat
    assert 'article.className = "message message-assistant message-failure"' in chat
    assert ".message-pending" in styles
    assert ".thinking-indicator" in styles


def test_frontend_renders_web_search_sources_with_safe_external_links() -> None:
    frontend_directory = Path(__file__).parents[1] / "app" / "frontend"
    script = (frontend_directory / "app.js").read_text(encoding="utf-8")
    chat = (frontend_directory / "components" / "chat.js").read_text(
        encoding="utf-8"
    )
    styles = (frontend_directory / "styles.css").read_text(encoding="utf-8")

    assert "webSearch: result.web_search" in script
    assert "web_search_unavailable" in script
    assert "webSearch?.performed === true" in chat
    assert "new URL(source.url)" in chat
    assert 'parsed.protocol === "http:"' in chat
    assert 'parsed.protocol === "https:"' in chat
    assert 'link.rel = "noopener noreferrer"' in chat
    assert 'link.target = "_blank"' in chat
    assert "link.textContent = parsed.hostname" in chat
    assert ".web-search-evidence" in styles


def test_frontend_excludes_unapproved_later_capabilities() -> None:
    frontend_directory = Path(__file__).parents[1] / "app" / "frontend"
    contents = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(frontend_directory.rglob("*"))
        if path.is_file()
    )

    assert not (frontend_directory / "sse.mjs").exists()
    assert "/agent/run/stream" not in contents


@pytest.mark.anyio
async def test_api_root_remains_unchanged() -> None:
    response = await _get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "AOS API"}


@pytest.mark.anyio
async def test_browser_root_redirects_to_same_origin_frontend() -> None:
    response = await _get(
        "/",
        headers={"accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
    )

    assert response.status_code == 307
    assert response.headers["location"] == "/ui/"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "accept",
    [None, "*/*", "application/json", "text/html,application/json;q=0.5"],
)
async def test_api_root_keeps_json_for_non_browser_clients(
    accept: str | None,
) -> None:
    headers = {} if accept is None else {"accept": accept}

    response = await _get("/", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"message": "AOS API"}
