"""HTTP contracts for controlled knowledge management."""

import asyncio
import base64
import hashlib
import io
from pathlib import Path

import pytest
import starlette.formparsers as starlette_formparsers
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from starlette.datastructures import UploadFile

from app.authentication import (
    _AuthenticationService,
    _CredentialVerifier,
    _OriginPolicy,
    _ProofThrottle,
    _SessionStore,
)
from app.embeddings import EmbeddingProvider, EmbeddingRequest, EmbeddingResponse
from app.knowledge import (
    EmbeddingFingerprint,
    KnowledgeBusyError,
    KnowledgeIngestResult,
    KnowledgeLimits,
    KnowledgeService,
)
from app.transport.http.adapter import _KnowledgeHttpAdapter
from app.transport.http.authentication import _HttpAuthenticationBoundary
from app.transport.http.router import _router
from app.vectorstores import SQLiteVectorStore
from app.vectorstores.exceptions import VectorStoreIndexRebuildInProgressError


class _Embedding(EmbeddingProvider):
    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse([[1.0, 0.0] for _ in request.texts])


def _credential() -> str:
    return base64.urlsafe_b64encode(b"k" * 32).rstrip(b"=").decode()


def _authentication() -> _HttpAuthenticationBoundary:
    digest = hashlib.sha256(_credential().encode()).digest()
    verifier = "v1$sha256$" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return _HttpAuthenticationBoundary(
        _AuthenticationService(
            _CredentialVerifier.from_encoded(verifier),
            _ProofThrottle(minimum_failure_seconds=0),
            _SessionStore(),
        ),
        _OriginPolicy.from_value("http://127.0.0.1:8000"),
    )


def _multipart_body(
    *,
    boundary: str,
    files: list[tuple[str, str, bytes]],
    fields: list[tuple[str, str]] | None = None,
) -> bytes:
    parts: list[bytes] = []
    for name, filename, content in files:
        parts.extend(
            (
                f"--{boundary}\r\n".encode(),
                (
                    f'Content-Disposition: form-data; name="{name}"; '
                    f'filename="{filename}"\r\n'
                ).encode(),
                b"Content-Type: text/plain\r\n\r\n",
                content,
                b"\r\n",
            )
        )
    for name, value in fields or []:
        parts.extend(
            (
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode(),
                b"\r\n",
            )
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def knowledge_app(tmp_path: Path):
    staging = tmp_path / "staging"
    staging.mkdir()
    limits = KnowledgeLimits(max_upload_bytes=64)
    fingerprint = EmbeddingFingerprint("test", "model", 2, "none", 1)
    store = await SQLiteVectorStore.open(
        tmp_path / "knowledge.sqlite3",
        fingerprint=fingerprint,
        limits=limits,
    )
    service = KnowledgeService(
        store=store,
        embedding_provider=_Embedding(),
        staging_root=staging,
        fingerprint=fingerprint,
        limits=limits,
    )
    application = FastAPI()
    application.state._knowledge_adapter = _KnowledgeHttpAdapter(
        service,
        staging_root=staging,
        limits=limits,
    )
    application.include_router(_router)
    try:
        yield application, staging
    finally:
        await store.close()


@pytest.mark.anyio
async def test_upload_list_search_delete_chain(knowledge_app) -> None:
    application, staging = knowledge_app
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        upload = await client.post(
            "/knowledge/documents",
            files={"file": ("facts.txt", "blue launch code", "text/plain")},
            data={"chunk_size": "1000", "chunk_overlap": "200"},
        )
        assert upload.status_code == 201
        payload = upload.json()
        assert payload["filename"] == "facts.txt"
        assert payload["chunk_count"] == 1
        assert payload["status"] == "ready"
        assert str(staging) not in upload.text
        assert list(staging.iterdir()) == []

        listed = await client.get("/knowledge/documents")
        assert listed.status_code == 200
        assert listed.json()["documents"][0]["document_id"] == payload["document_id"]
        assert "embedding" not in listed.text

        search = await client.post(
            "/knowledge/search", json={"query": "launch", "top_k": 1}
        )
        assert search.status_code == 200
        assert search.json()["matches"][0]["content"] == "blue launch code"

        deleted = await client.delete(f"/knowledge/documents/{payload['document_id']}")
        repeated = await client.delete(f"/knowledge/documents/{payload['document_id']}")
        assert deleted.status_code == repeated.status_code == 204


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filename", "content", "expected_status", "expected_code"),
    [
        ("facts.pdf", b"content", 415, "unsupported_document_type"),
        ("facts.txt", b"\xff\xfe", 400, "invalid_document"),
        ("facts.txt", b"x" * 65, 413, "document_too_large"),
        ("../facts.txt", b"content", 400, "invalid_input"),
    ],
)
async def test_upload_rejects_unsafe_input_and_cleans_staging(
    knowledge_app,
    filename: str,
    content: bytes,
    expected_status: int,
    expected_code: str,
) -> None:
    application, staging = knowledge_app
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/knowledge/documents",
            files={"file": (filename, content, "application/octet-stream")},
        )
    assert response.status_code == expected_status
    assert response.json()["error"]["code"] == expected_code
    assert list(staging.iterdir()) == []
    assert str(staging) not in response.text


@pytest.mark.anyio
async def test_search_rejects_extra_fields(knowledge_app) -> None:
    application, _ = knowledge_app
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/knowledge/search",
            json={"query": "q", "top_k": 1, "extra": True},
        )
    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_input", "message": "Invalid input"}
    }


@pytest.mark.anyio
async def test_index_status_and_rebuild_contract(knowledge_app) -> None:
    application, _ = knowledge_app
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        status = await client.get("/knowledge/index/status")
        assert status.status_code == 200
        assert status.json()["state"] == "ready"
        assert status.json()["configured_fingerprint"] == {
            "provider": "test",
            "model": "model",
            "dimension": 2,
            "normalization": "none",
            "index_version": 1,
        }
        assert "database" not in status.text.lower()

        rebuild = await client.post("/knowledge/index/rebuild", json={})
        assert rebuild.status_code == 202
        assert rebuild.json()["status"] == "pending"
        assert rebuild.json()["rebuild_id"]
        await application.state._knowledge_adapter.wait_for_rebuild()

        completed = await client.get("/knowledge/index/status")
        assert completed.status_code == 200
        assert completed.json()["state"] == "ready"


@pytest.mark.anyio
async def test_rebuild_rejects_nonempty_body(knowledge_app) -> None:
    application, _ = knowledge_app
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/knowledge/index/rebuild", json={"unexpected": True}
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_input"


@pytest.mark.anyio
async def test_knowledge_routes_use_session_and_csrf_boundaries(knowledge_app) -> None:
    application, _ = knowledge_app
    authentication = _authentication()
    application.state._http_authentication = authentication
    origin = "http://127.0.0.1:8000"
    same_origin = {"origin": origin, "sec-fetch-site": "same-origin"}
    try:
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url=origin
        ) as client:
            read_denied = await client.get("/knowledge/documents")
            write_denied = await client.post("/knowledge/search", json={"query": "q"})
            established = await client.post(
                "/auth/session",
                json={"credential": _credential()},
                headers=same_origin,
            )
            read_allowed = await client.get("/knowledge/documents")
            write_allowed = await client.post(
                "/knowledge/search",
                json={"query": "q"},
                headers=same_origin,
            )

        assert read_denied.status_code == 403
        assert read_denied.json()["error"]["code"] == "authentication_required"
        assert write_denied.status_code == 403
        assert write_denied.json()["error"]["code"] == "request_rejected"
        assert established.status_code == 204
        assert read_allowed.status_code == write_allowed.status_code == 200
    finally:
        await authentication.close()


@pytest.mark.anyio
async def test_upload_admission_limit_rejects_concurrent_request_and_cleans_files(
    tmp_path: Path,
) -> None:
    class _BlockingService:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def ingest(self, **kwargs) -> KnowledgeIngestResult:
            self.started.set()
            await self.release.wait()
            return KnowledgeIngestResult("doc", kwargs["source_name"], 1)

    staging = tmp_path / "staging"
    staging.mkdir()
    service = _BlockingService()
    adapter = _KnowledgeHttpAdapter(  # type: ignore[arg-type]
        service,
        staging_root=staging,
        limits=KnowledgeLimits(max_concurrent_uploads=1),
    )
    first = asyncio.create_task(
        adapter.ingest_upload(
            UploadFile(io.BytesIO(b"first"), filename="first.txt"),
            source_name="first.txt",
            chunk_size=1000,
            chunk_overlap=200,
        )
    )
    await service.started.wait()
    try:
        with pytest.raises(KnowledgeBusyError):
            await adapter.ingest_upload(
                UploadFile(io.BytesIO(b"second"), filename="second.txt"),
                source_name="second.txt",
                chunk_size=1000,
                chunk_overlap=200,
            )
    finally:
        service.release.set()
        await first
    assert list(staging.iterdir()) == []


@pytest.mark.anyio
async def test_upload_admission_rejects_before_request_body_is_consumed(
    knowledge_app,
) -> None:
    application, _ = knowledge_app
    adapter = application.state._knowledge_adapter
    adapter._active_uploads = adapter._limits.max_concurrent_uploads
    boundary = "openagent-admission"
    body = _multipart_body(
        boundary=boundary,
        files=[("file", "facts.txt", b"content")],
    )
    consumed = 0

    async def content():
        nonlocal consumed
        for offset in range(0, len(body), 16):
            block = body[offset : offset + 16]
            consumed += len(block)
            yield block

    try:
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            response = await client.post(
                "/knowledge/documents",
                content=content(),
                headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            )
    finally:
        adapter._active_uploads = 0

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "knowledge_busy"
    assert consumed == 0


@pytest.mark.anyio
async def test_upload_total_body_limit_stops_consumption_before_full_spooling(
    knowledge_app,
) -> None:
    application, staging = knowledge_app
    boundary = "openagent-body-limit"
    body = _multipart_body(
        boundary=boundary,
        files=[("file", "large.txt", b"x" * 200_000)],
    )
    consumed = 0

    async def content():
        nonlocal consumed
        for offset in range(0, len(body), 4096):
            block = body[offset : offset + 4096]
            consumed += len(block)
            yield block

    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/knowledge/documents",
            content=content(),
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "document_too_large"
    assert 0 < consumed < len(body)
    assert list(staging.iterdir()) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        _multipart_body(
            boundary="openagent-part-count",
            files=[
                ("file", "first.txt", b"first"),
                ("file", "second.txt", b"x" * 100_000),
            ],
        ),
        _multipart_body(
            boundary="openagent-part-count",
            files=[("file", "first.txt", b"first")],
            fields=[
                ("chunk_size", "10"),
                ("chunk_overlap", "1"),
                ("unexpected", "x" * 100_000),
            ],
        ),
    ],
    ids=("second-file", "third-field"),
)
async def test_upload_parser_stops_before_excess_part_body(
    knowledge_app,
    body: bytes,
) -> None:
    application, staging = knowledge_app
    consumed = 0

    async def content():
        nonlocal consumed
        for offset in range(0, len(body), 256):
            block = body[offset : offset + 256]
            consumed += len(block)
            yield block

    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/knowledge/documents",
            content=content(),
            headers={
                "content-type": "multipart/form-data; boundary=openagent-part-count"
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_input"
    assert 0 < consumed < len(body)
    assert list(staging.iterdir()) == []


@pytest.mark.anyio
async def test_upload_validation_failure_closes_parsed_file(
    knowledge_app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application, _ = knowledge_app
    closed: list[str | None] = []
    original_close = UploadFile.close

    async def tracked_close(upload: UploadFile) -> None:
        closed.append(upload.filename)
        await original_close(upload)

    monkeypatch.setattr(UploadFile, "close", tracked_close)
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/knowledge/documents",
            files={"file": ("facts.txt", b"content", "text/plain")},
            data={"unexpected": "value"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_input"
    assert "facts.txt" in closed


@pytest.mark.anyio
async def test_upload_parser_cancellation_closes_partial_file_and_releases_admission(
    knowledge_app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application, staging = knowledge_app
    adapter = application.state._knowledge_adapter
    created_files = []
    original_temporary_file = starlette_formparsers.SpooledTemporaryFile

    def tracked_temporary_file(*args, **kwargs):
        temporary_file = original_temporary_file(*args, **kwargs)
        created_files.append(temporary_file)
        return temporary_file

    monkeypatch.setattr(
        starlette_formparsers,
        "SpooledTemporaryFile",
        tracked_temporary_file,
    )
    boundary = "openagent-cancel"
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="facts.txt"\r\n'
        "Content-Type: text/plain\r\n\r\n"
        "partial content"
    ).encode()

    async def cancelled_content():
        yield prefix
        raise asyncio.CancelledError

    try:
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            with pytest.raises(asyncio.CancelledError):
                await client.post(
                    "/knowledge/documents",
                    content=cancelled_content(),
                    headers={
                        "content-type": (f"multipart/form-data; boundary={boundary}")
                    },
                )
        closed_states = [temporary_file.closed for temporary_file in created_files]
    finally:
        for temporary_file in created_files:
            temporary_file.close()

    assert created_files
    assert all(closed_states)
    assert adapter._active_uploads == 0
    assert list(staging.iterdir()) == []


@pytest.mark.anyio
async def test_search_rebuild_is_503_while_mutation_conflicts_are_409() -> None:
    class _RebuildingAdapter:
        async def search(self, **kwargs):
            raise VectorStoreIndexRebuildInProgressError("hidden")

        async def delete_document(self, document_id: str) -> bool:
            raise VectorStoreIndexRebuildInProgressError("hidden")

        async def rebuild_index(self):
            raise VectorStoreIndexRebuildInProgressError("hidden")

    application = FastAPI()
    application.state._knowledge_adapter = _RebuildingAdapter()
    application.include_router(_router)
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        search = await client.post("/knowledge/search", json={"query": "q"})
        deleted = await client.delete("/knowledge/documents/document-id")
        rebuilt = await client.post("/knowledge/index/rebuild", json={})

    expected = {
        "error": {
            "code": "index_rebuild_in_progress",
            "message": "Knowledge index rebuild in progress",
        }
    }
    assert search.status_code == 503
    assert deleted.status_code == rebuilt.status_code == 409
    assert search.json() == deleted.json() == rebuilt.json() == expected
