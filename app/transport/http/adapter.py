"""HTTP mapping over the transport-neutral runtime adapter."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from starlette.datastructures import UploadFile

from app.adapters.runtime import (
    _RuntimeAdapter,
    _RuntimeAdapterError,
    _RuntimeAdapterIndexRebuildInProgressError,
    _RuntimeAdapterIndexRebuildRequiredError,
    _RuntimeAdapterInput,
    _RuntimeAdapterPromptFailureError,
    _RuntimeAdapterPromptNotFoundError,
    _RuntimeAdapterPromptUnavailableError,
    _RuntimeAdapterPromptValidationError,
    _RuntimeAdapterRetrievalUnavailableError,
    _RuntimeAdapterToolsUnavailableError,
    _RuntimeAdapterWebSearchUnavailableError,
)
from app.knowledge import (
    DocumentTooLargeError,
    KnowledgeBusyError,
    KnowledgeIngestResult,
    KnowledgeLimits,
    KnowledgeService,
)
from app.prompts import PromptService, RuntimePromptRequest
from app.retrievers.models import RetrievalRequest
from app.runtime import RuntimeHistoryMessage

from .models import (
    _AgentRunResponse,
    _CapabilitiesResponse,
    _PromptResolutionDto,
    _RetrievalCitationDto,
    _RuntimeRetrievalOutcomeDto,
    _ToolCapabilitiesDto,
    _WebSearchOutcomeDto,
    _WebSearchSourceDto,
)

__all__: tuple[str, ...] = ()


class _HttpTransportError(Exception):
    """Sanitized failure at the HTTP transport boundary."""


class _HttpRetrievalUnavailableError(_HttpTransportError):
    pass


class _HttpIndexRebuildRequiredError(_HttpTransportError):
    pass


class _HttpIndexRebuildInProgressError(_HttpTransportError):
    pass


class _HttpPromptValidationError(_HttpTransportError):
    pass


class _HttpPromptNotFoundError(_HttpTransportError):
    pass


class _HttpPromptUnavailableError(_HttpTransportError):
    pass


class _HttpPromptFailureError(_HttpTransportError):
    pass


class _HttpToolsUnavailableError(_HttpTransportError):
    pass


class _HttpWebSearchUnavailableError(_HttpTransportError):
    pass


class _HttpTransportAdapter:
    """Map the provisional HTTP contract to the internal runtime adapter."""

    def __init__(
        self,
        runtime_adapter: _RuntimeAdapter,
        *,
        tool_names: tuple[str, ...] = (),
    ) -> None:
        self._runtime_adapter = runtime_adapter
        self._tool_names = tuple(sorted(tool_names))

    def capabilities(self) -> _CapabilitiesResponse:
        return _CapabilitiesResponse(
            tools=_ToolCapabilitiesDto(
                enabled=bool(self._tool_names),
                names=list(self._tool_names),
            )
        )

    async def run(
        self,
        input_value: str,
        *,
        retrieval_request: RetrievalRequest | None = None,
        prompt_request: RuntimePromptRequest | None = None,
        history: tuple[RuntimeHistoryMessage, ...] = (),
        enable_tools: bool = False,
    ) -> _AgentRunResponse:
        try:
            result = await self._runtime_adapter.run(
                _RuntimeAdapterInput(
                    user_prompt=input_value,
                    system_prompt=None,
                    enable_rag=retrieval_request is not None,
                    enable_tools=enable_tools,
                    retrieval_request=retrieval_request,
                    prompt_request=prompt_request,
                    history=history,
                )
            )
        except _RuntimeAdapterIndexRebuildRequiredError:
            raise _HttpIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            ) from None
        except _RuntimeAdapterIndexRebuildInProgressError:
            raise _HttpIndexRebuildInProgressError(
                "Knowledge index rebuild in progress"
            ) from None
        except _RuntimeAdapterRetrievalUnavailableError:
            raise _HttpRetrievalUnavailableError("Retrieval unavailable") from None
        except _RuntimeAdapterPromptValidationError:
            raise _HttpPromptValidationError("Invalid input") from None
        except _RuntimeAdapterPromptNotFoundError:
            raise _HttpPromptNotFoundError("Prompt not found") from None
        except _RuntimeAdapterPromptUnavailableError:
            raise _HttpPromptUnavailableError("Prompt service unavailable") from None
        except _RuntimeAdapterPromptFailureError:
            raise _HttpPromptFailureError("Prompt operation failed") from None
        except _RuntimeAdapterToolsUnavailableError:
            raise _HttpToolsUnavailableError("Tools unavailable") from None
        except _RuntimeAdapterWebSearchUnavailableError:
            raise _HttpWebSearchUnavailableError("Web search unavailable") from None
        except _RuntimeAdapterError:
            raise _HttpTransportError("HTTP transport failed") from None

        retrieval = None
        if result.retrieval is not None:
            retrieval = _RuntimeRetrievalOutcomeDto(
                performed=True,
                outcome=result.retrieval.outcome,
                citations=[
                    _RetrievalCitationDto.model_validate(item, from_attributes=True)
                    for item in result.retrieval.citations
                ],
            )
        prompt = None
        if result.prompt_resolution is not None:
            prompt = _PromptResolutionDto.model_validate(
                result.prompt_resolution,
                from_attributes=True,
            )
        web_search = None
        if result.web_search is not None:
            web_search = _WebSearchOutcomeDto(
                performed=True,
                outcome=result.web_search.outcome,
                sources=[
                    _WebSearchSourceDto.model_validate(item, from_attributes=True)
                    for item in result.web_search.sources
                ],
            )
        return _AgentRunResponse(
            output=result.response,
            retrieval=retrieval,
            prompt=prompt,
            web_search=web_search,
        )


class _KnowledgeHttpAdapter:
    """Own controlled staging without exposing paths to the knowledge domain."""

    def __init__(
        self,
        service: KnowledgeService,
        *,
        staging_root: Path,
        limits: KnowledgeLimits,
    ) -> None:
        self._service = service
        self._staging_root = staging_root.resolve()
        self._limits = limits
        self._admission_lock = asyncio.Lock()
        self._active_uploads = 0

    @property
    def maximum_upload_bytes(self) -> int:
        return self._limits.max_upload_bytes

    @asynccontextmanager
    async def admit_upload(self) -> AsyncIterator[None]:
        """Reject excess uploads before their request bodies are consumed."""
        async with self._admission_lock:
            if self._active_uploads >= self._limits.max_concurrent_uploads:
                raise KnowledgeBusyError("Knowledge service busy")
            self._active_uploads += 1
        try:
            yield
        finally:
            async with self._admission_lock:
                self._active_uploads -= 1

    async def ingest_upload(
        self,
        upload: UploadFile,
        *,
        source_name: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> KnowledgeIngestResult:
        try:
            async with self.admit_upload():
                return await self.ingest_admitted_upload(
                    upload,
                    source_name=source_name,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
        except KnowledgeBusyError:
            await upload.close()
            raise

    async def ingest_admitted_upload(
        self,
        upload: UploadFile,
        *,
        source_name: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> KnowledgeIngestResult:
        """Stage and ingest an upload whose admission is already held."""
        staged = self._staging_root / uuid4().hex
        try:
            total = 0
            with staged.open("xb") as destination:
                while True:
                    block = await upload.read(65_536)
                    if not block:
                        break
                    total += len(block)
                    if total > self._limits.max_upload_bytes:
                        raise DocumentTooLargeError("Document too large")
                    destination.write(block)
            return await self._service.ingest(
                staged_path=staged,
                source_name=source_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        finally:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass
            await upload.close()

    async def list_documents(self):
        return await self._service.list_documents()

    async def delete_document(self, document_id: str) -> bool:
        return await self._service.delete_document(document_id)

    async def search(self, *, query: str, top_k: int):
        return await self._service.search(query=query, top_k=top_k)

    async def get_index_status(self):
        return await self._service.get_index_status()

    async def rebuild_index(self):
        return await self._service.rebuild_index()

    async def wait_for_rebuild(self) -> None:
        await self._service.wait_for_rebuild()


class _PromptHttpAdapter:
    """Thin HTTP-facing adapter over the framework-independent Prompt service."""

    def __init__(self, service: PromptService) -> None:
        self._service = service

    async def create(self, **values):
        return await self._service.create_prompt(**values)

    async def list(self):
        return await self._service.list_prompts()

    async def get(self, prompt_id: str):
        return await self._service.get_prompt(prompt_id)

    async def add_version(self, prompt_id: str, **values):
        return await self._service.add_version(prompt_id, **values)

    async def activate(self, prompt_id: str, version: int) -> None:
        await self._service.activate(prompt_id, version)

    async def render(self, prompt_id: str, **values):
        return await self._service.render(prompt_id, **values)
