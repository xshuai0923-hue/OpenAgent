"""FastAPI router for the provisional HTTP entry contract."""

import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import JSONResponse, Response

from app.core.logging import LOGGER_NAME
from app.knowledge import (
    DocumentTooComplexError,
    DocumentTooLargeError,
    DuplicateDocumentError,
    IndexRebuildInProgressError,
    IndexRebuildRequiredError,
    InvalidDocumentError,
    KnowledgeBusyError,
    KnowledgeCapacityError,
    KnowledgeInvalidInputError,
    UnsupportedDocumentTypeError,
)
from app.prompts import (
    DuplicatePromptError,
    PromptNotFoundError,
    PromptValidationError,
    RuntimePromptRequest,
)
from app.retrievers import RetrievalRequest, RetrieverError
from app.runtime import RuntimeHistoryMessage
from app.vectorstores.exceptions import (
    VectorStoreIndexRebuildInProgressError,
    VectorStoreIndexRebuildRequiredError,
    VectorStoreUnavailableError,
)

from .adapter import (
    _HttpIndexRebuildInProgressError,
    _HttpIndexRebuildRequiredError,
    _HttpPromptFailureError,
    _HttpPromptNotFoundError,
    _HttpPromptUnavailableError,
    _HttpPromptValidationError,
    _HttpRetrievalUnavailableError,
    _HttpToolsUnavailableError,
    _HttpTransportAdapter,
    _HttpTransportError,
    _HttpWebSearchUnavailableError,
    _KnowledgeHttpAdapter,
    _PromptHttpAdapter,
)
from .authentication import (
    _authentication_error,
    _HttpAuthenticationBoundary,
)
from .authentication_models import _AuthenticationSessionRequest
from .models import (
    _AgentRunError,
    _AgentRunRequest,
    _AgentRunResponse,
    _CapabilitiesResponse,
    _ErrorDetail,
    _KnowledgeDocumentDto,
    _KnowledgeDocumentListResponse,
    _KnowledgeIndexStatusResponse,
    _KnowledgeIngestResponse,
    _KnowledgeRebuildRequest,
    _KnowledgeRebuildResponse,
    _KnowledgeSearchMatchDto,
    _KnowledgeSearchRequest,
    _KnowledgeSearchResponse,
    _PromptActivateRequest,
    _PromptActivationResponse,
    _PromptCreateRequest,
    _PromptDetailDto,
    _PromptListResponse,
    _PromptRenderRequest,
    _PromptRenderResponse,
    _PromptSummaryDto,
    _PromptVersionCreateRequest,
    _PromptVersionDto,
)

__all__: tuple[str, ...] = ()

logger = logging.getLogger(LOGGER_NAME)
_router = APIRouter()
_MULTIPART_OVERHEAD_BYTES = 65_536
_MAX_FORM_FIELD_BYTES = 4_096


class _MultipartBodyTooLargeError(OSError):
    """Internal signal that also makes Starlette close partial upload files."""


async def _bounded_multipart_stream(
    request: Request,
    *,
    maximum_bytes: int,
) -> AsyncIterator[bytes]:
    consumed = 0
    async for block in request.stream():
        consumed += len(block)
        if consumed > maximum_bytes:
            raise _MultipartBodyTooLargeError
        yield block


async def _parse_bounded_multipart(
    request: Request,
    *,
    maximum_file_bytes: int,
) -> FormData:
    parser = MultiPartParser(
        request.headers,
        _bounded_multipart_stream(
            request,
            maximum_bytes=maximum_file_bytes + _MULTIPART_OVERHEAD_BYTES,
        ),
        max_files=1,
        max_fields=2,
        max_part_size=_MAX_FORM_FIELD_BYTES,
    )
    try:
        return await parser.parse()
    except _MultipartBodyTooLargeError as error:
        raise DocumentTooLargeError("Document too large") from error
    except MultiPartException as error:
        raise KnowledgeInvalidInputError("Invalid input") from error
    except BaseException:
        for temporary_file in parser._files_to_close_on_error:
            temporary_file.close()
        raise


def _json_request_openapi(model: type) -> dict[str, object]:
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(value: object) -> object:
        if isinstance(value, list):
            return [inline(item) for item in value]
        if not isinstance(value, dict):
            return value
        reference = value.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/$defs/"):
            name = reference.removeprefix("#/$defs/")
            resolved = definitions.get(name)
            if isinstance(resolved, dict):
                siblings = {key: item for key, item in value.items() if key != "$ref"}
                return {
                    **inline(resolved),
                    **inline(siblings),
                }
        return {key: inline(item) for key, item in value.items()}

    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": inline(schema)}},
        }
    }


def _path_parameter_openapi(name: str) -> dict[str, object]:
    return {
        "name": name,
        "in": "path",
        "required": True,
        "schema": {"type": "string"},
    }


def _knowledge_upload_openapi() -> dict[str, object]:
    return {
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["file"],
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "chunk_size": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 100000,
                                "default": 1000,
                            },
                            "chunk_overlap": {
                                "type": "integer",
                                "minimum": 0,
                                "default": 200,
                            },
                        },
                    }
                }
            },
        }
    }


def _error_responses(*status_codes: int) -> dict[int, dict[str, object]]:
    return {
        status: {
            "model": _AgentRunError,
            "description": "Sanitized application error",
        }
        for status in status_codes
    }


def _resolve_http_adapter(request: Request) -> _HttpTransportAdapter | None:
    """Resolve the composed HTTP adapter without exposing the runtime holder."""
    return getattr(request.app.state, "_http_adapter", None)


def _resolve_http_authentication(
    request: Request,
) -> _HttpAuthenticationBoundary | None:
    return getattr(request.app.state, "_http_authentication", None)


def _resolve_knowledge_adapter(request: Request) -> _KnowledgeHttpAdapter | None:
    return getattr(request.app.state, "_knowledge_adapter", None)


def _resolve_prompt_adapter(request: Request) -> _PromptHttpAdapter | None:
    return getattr(request.app.state, "_prompt_adapter", None)


async def _protect_agent_route(
    request: Request,
    authentication: Annotated[
        _HttpAuthenticationBoundary | None,
        Depends(_resolve_http_authentication),
    ],
) -> JSONResponse | None:
    if authentication is None:
        return None
    return await authentication.enforce(request)


async def _protect_read_route(
    request: Request,
    authentication: Annotated[
        _HttpAuthenticationBoundary | None,
        Depends(_resolve_http_authentication),
    ],
) -> JSONResponse | None:
    if authentication is None:
        return None
    return await authentication.enforce_read(request)


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    error = _AgentRunError(error=_ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=error.model_dump())


def _is_json_request(request: Request) -> bool:
    media_type = request.headers.get("content-type", "").partition(";")[0].strip()
    return media_type.lower() == "application/json"


@_router.get(
    "/capabilities",
    response_model=_CapabilitiesResponse,
    responses=_error_responses(401, 403, 500),
)
async def _get_capabilities(
    authentication_error: Annotated[
        JSONResponse | None,
        Depends(_protect_read_route),
    ],
    adapter: Annotated[
        _HttpTransportAdapter | None,
        Depends(_resolve_http_adapter),
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(500, "runtime_failure", "Runtime execution failed")
    return JSONResponse(content=adapter.capabilities().model_dump())


@_router.post(
    "/agent/run",
    response_model=_AgentRunResponse,
    responses=_error_responses(400, 401, 403, 404, 409, 500, 503),
    openapi_extra=_json_request_openapi(_AgentRunRequest),
)
async def _run_agent(
    request: Request,
    authentication_error: Annotated[
        JSONResponse | None,
        Depends(_protect_agent_route),
    ],
    adapter: Annotated[
        _HttpTransportAdapter | None,
        Depends(_resolve_http_adapter),
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error

    if not _is_json_request(request):
        logger.warning("HTTP invalid input rejected")
        return _error_response(400, "invalid_input", "Invalid input")

    try:
        payload = await request.json()
        request_dto = _AgentRunRequest.model_validate(payload)
    except (ValueError, UnicodeDecodeError, ValidationError):
        logger.warning("HTTP invalid input rejected")
        return _error_response(400, "invalid_input", "Invalid input")

    if adapter is None:
        if request_dto.retrieval is not None and request_dto.retrieval.enabled:
            return _error_response(
                503, "retrieval_unavailable", "Retrieval unavailable"
            )
        if request_dto.prompt is not None:
            return _error_response(
                503,
                "prompt_unavailable",
                "Prompt service unavailable",
            )
        if request_dto.tools is not None and request_dto.tools.enabled:
            return _error_response(503, "tools_unavailable", "Tools unavailable")
        logger.error("Runtime failure")
        return _error_response(500, "runtime_failure", "Runtime execution failed")

    retrieval_request = None
    if request_dto.retrieval is not None and request_dto.retrieval.enabled:
        try:
            retrieval_request = RetrievalRequest(
                query=request_dto.retrieval.query or request_dto.input,
                top_k=request_dto.retrieval.top_k,
            )
        except RetrieverError:
            return _error_response(400, "invalid_input", "Invalid input")
    prompt_request = None
    if request_dto.prompt is not None:
        try:
            prompt_request = RuntimePromptRequest(
                prompt_id=request_dto.prompt.prompt_id,
                version=request_dto.prompt.version,
                variables=request_dto.prompt.variables,
            )
        except PromptValidationError:
            return _error_response(400, "invalid_input", "Invalid input")
    try:
        response = await adapter.run(
            request_dto.input,
            retrieval_request=retrieval_request,
            prompt_request=prompt_request,
            history=tuple(
                RuntimeHistoryMessage(item.role, item.content)
                for item in request_dto.history
            ),
            enable_tools=(request_dto.tools is not None and request_dto.tools.enabled),
        )
    except _HttpIndexRebuildRequiredError:
        return _error_response(
            409,
            "index_rebuild_required",
            "Knowledge index rebuild required",
        )
    except _HttpIndexRebuildInProgressError:
        return _error_response(
            503,
            "index_rebuild_in_progress",
            "Knowledge index rebuild in progress",
        )
    except _HttpRetrievalUnavailableError:
        return _error_response(503, "retrieval_unavailable", "Retrieval unavailable")
    except _HttpPromptValidationError:
        return _error_response(400, "invalid_input", "Invalid input")
    except _HttpPromptNotFoundError:
        return _error_response(404, "prompt_not_found", "Prompt not found")
    except _HttpPromptUnavailableError:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    except _HttpPromptFailureError:
        return _error_response(500, "prompt_failure", "Prompt operation failed")
    except _HttpToolsUnavailableError:
        return _error_response(503, "tools_unavailable", "Tools unavailable")
    except _HttpWebSearchUnavailableError:
        return _error_response(
            503,
            "web_search_unavailable",
            "Web search unavailable",
        )
    except _HttpTransportError:
        if retrieval_request is not None:
            logger.error("RAG failure")
            return _error_response(500, "rag_failure", "RAG execution failed")
        logger.error("Runtime failure")
        return _error_response(500, "runtime_failure", "Runtime execution failed")
    except Exception:
        if retrieval_request is not None:
            logger.error("RAG failure")
            return _error_response(500, "rag_failure", "RAG execution failed")
        logger.error("Runtime failure")
        return _error_response(500, "runtime_failure", "Runtime execution failed")

    logger.info("HTTP request completed")
    return JSONResponse(
        status_code=200,
        content=response.model_dump(exclude_none=True),
    )


def _knowledge_error_response(error: Exception) -> JSONResponse:
    mappings: tuple[tuple[type[Exception], int, str, str], ...] = (
        (DocumentTooLargeError, 413, "document_too_large", "Document too large"),
        (
            DocumentTooComplexError,
            413,
            "document_too_complex",
            "Document exceeds chunk limit",
        ),
        (
            UnsupportedDocumentTypeError,
            415,
            "unsupported_document_type",
            "Unsupported document type",
        ),
        (InvalidDocumentError, 400, "invalid_document", "Invalid document"),
        (KnowledgeInvalidInputError, 400, "invalid_input", "Invalid input"),
        (DuplicateDocumentError, 409, "duplicate_document", "Document already indexed"),
        (
            KnowledgeCapacityError,
            409,
            "knowledge_capacity_exceeded",
            "Knowledge capacity exceeded",
        ),
        (
            (IndexRebuildRequiredError, VectorStoreIndexRebuildRequiredError),
            409,
            "index_rebuild_required",
            "Knowledge index rebuild required",
        ),
        (
            (IndexRebuildInProgressError, VectorStoreIndexRebuildInProgressError),
            409,
            "index_rebuild_in_progress",
            "Knowledge index rebuild in progress",
        ),
        (KnowledgeBusyError, 429, "knowledge_busy", "Knowledge service busy"),
        (
            VectorStoreUnavailableError,
            503,
            "knowledge_unavailable",
            "Knowledge service unavailable",
        ),
    )
    for error_type, status, code, message in mappings:
        if isinstance(error, error_type):
            return _error_response(status, code, message)
    return _error_response(500, "knowledge_failure", "Knowledge operation failed")


def _strict_form_integer(value: object, default: int) -> int:
    if value is None:
        return default
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        raise KnowledgeInvalidInputError("Invalid input")
    return int(value)


@_router.post(
    "/knowledge/documents",
    status_code=201,
    response_model=_KnowledgeIngestResponse,
    responses=_error_responses(400, 401, 403, 409, 413, 415, 429, 500, 503),
    openapi_extra=_knowledge_upload_openapi(),
)
async def _upload_knowledge_document(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[
        _KnowledgeHttpAdapter | None, Depends(_resolve_knowledge_adapter)
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(
            503, "knowledge_unavailable", "Knowledge service unavailable"
        )
    media_type = request.headers.get("content-type", "").partition(";")[0].strip()
    if media_type.lower() != "multipart/form-data":
        return _error_response(400, "invalid_input", "Invalid input")
    form: FormData | None = None
    try:
        async with adapter.admit_upload():
            content_length = request.headers.get("content-length")
            if (
                content_length is not None
                and content_length.isascii()
                and content_length.isdigit()
                and int(content_length)
                > adapter.maximum_upload_bytes + _MULTIPART_OVERHEAD_BYTES
            ):
                raise DocumentTooLargeError("Document too large")
            form = await _parse_bounded_multipart(
                request,
                maximum_file_bytes=adapter.maximum_upload_bytes,
            )
            names = [name for name, _ in form.multi_items()]
            if any(
                name not in {"file", "chunk_size", "chunk_overlap"} for name in names
            ):
                raise KnowledgeInvalidInputError("Invalid input")
            if (
                names.count("file") != 1
                or names.count("chunk_size") > 1
                or names.count("chunk_overlap") > 1
            ):
                raise KnowledgeInvalidInputError("Invalid input")
            upload = form.get("file")
            if not isinstance(upload, UploadFile) or upload.filename is None:
                raise KnowledgeInvalidInputError("Invalid input")
            chunk_size = _strict_form_integer(form.get("chunk_size"), 1000)
            chunk_overlap = _strict_form_integer(form.get("chunk_overlap"), 200)
            result = await adapter.ingest_admitted_upload(
                upload,
                source_name=upload.filename,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
    except Exception as error:
        return _knowledge_error_response(error)
    finally:
        if form is not None:
            try:
                await form.close()
            except Exception:
                pass
    response = _KnowledgeIngestResponse(
        document_id=result.document_id,
        filename=result.filename,
        chunk_count=result.chunk_count,
        status=result.status,
    )
    return JSONResponse(status_code=201, content=response.model_dump())


@_router.get(
    "/knowledge/documents",
    response_model=_KnowledgeDocumentListResponse,
    responses=_error_responses(401, 403, 500, 503),
)
async def _list_knowledge_documents(
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_read_route)],
    adapter: Annotated[
        _KnowledgeHttpAdapter | None, Depends(_resolve_knowledge_adapter)
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(
            503, "knowledge_unavailable", "Knowledge service unavailable"
        )
    try:
        documents = await adapter.list_documents()
    except Exception as error:
        return _knowledge_error_response(error)
    response = _KnowledgeDocumentListResponse(
        documents=[
            _KnowledgeDocumentDto(
                document_id=item.document_id,
                filename=item.filename,
                content_hash=item.content_hash,
                source_size_bytes=item.source_size_bytes,
                chunk_count=item.chunk_count,
                status=item.status,
                failure_code=item.failure_code,
                created_at=item.created_at,
            )
            for item in documents
        ]
    )
    return JSONResponse(status_code=200, content=response.model_dump(mode="json"))


@_router.delete(
    "/knowledge/documents/{document_id}",
    status_code=204,
    responses=_error_responses(400, 401, 403, 409, 500, 503),
    openapi_extra={"parameters": [_path_parameter_openapi("document_id")]},
)
async def _delete_knowledge_document(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[
        _KnowledgeHttpAdapter | None, Depends(_resolve_knowledge_adapter)
    ],
) -> Response:
    document_id = request.path_params.get("document_id", "")
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(
            503, "knowledge_unavailable", "Knowledge service unavailable"
        )
    try:
        await adapter.delete_document(document_id)
    except Exception as error:
        return _knowledge_error_response(error)
    return Response(status_code=204)


@_router.post(
    "/knowledge/search",
    response_model=_KnowledgeSearchResponse,
    responses=_error_responses(400, 401, 403, 409, 500, 503),
    openapi_extra=_json_request_openapi(_KnowledgeSearchRequest),
)
async def _search_knowledge(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[
        _KnowledgeHttpAdapter | None, Depends(_resolve_knowledge_adapter)
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(
            503, "knowledge_unavailable", "Knowledge service unavailable"
        )
    if (
        request.headers.get("content-type", "").partition(";")[0].lower()
        != "application/json"
    ):
        return _error_response(400, "invalid_input", "Invalid input")
    try:
        dto = _KnowledgeSearchRequest.model_validate(await request.json())
        matches = await adapter.search(query=dto.query, top_k=dto.top_k)
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    except (IndexRebuildInProgressError, VectorStoreIndexRebuildInProgressError):
        return _error_response(
            503,
            "index_rebuild_in_progress",
            "Knowledge index rebuild in progress",
        )
    except Exception as error:
        return _knowledge_error_response(error)
    response = _KnowledgeSearchResponse(
        matches=[
            _KnowledgeSearchMatchDto(
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                content=item.content,
                source_name=item.source_name,
                chunk_index=item.chunk_index,
                score=item.score,
            )
            for item in matches
        ]
    )
    return JSONResponse(status_code=200, content=response.model_dump())


@_router.get(
    "/knowledge/index/status",
    response_model=_KnowledgeIndexStatusResponse,
    responses=_error_responses(401, 403, 500, 503),
)
async def _knowledge_index_status(
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_read_route)],
    adapter: Annotated[
        _KnowledgeHttpAdapter | None, Depends(_resolve_knowledge_adapter)
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(
            503, "knowledge_unavailable", "Knowledge service unavailable"
        )
    try:
        status = await adapter.get_index_status()
        response = _KnowledgeIndexStatusResponse.model_validate(
            status, from_attributes=True
        )
    except Exception as error:
        return _knowledge_error_response(error)
    return JSONResponse(status_code=200, content=response.model_dump(mode="json"))


@_router.post(
    "/knowledge/index/rebuild",
    status_code=202,
    response_model=_KnowledgeRebuildResponse,
    responses=_error_responses(400, 401, 403, 409, 500, 503),
    openapi_extra=_json_request_openapi(_KnowledgeRebuildRequest),
)
async def _knowledge_index_rebuild(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[
        _KnowledgeHttpAdapter | None, Depends(_resolve_knowledge_adapter)
    ],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(
            503, "knowledge_unavailable", "Knowledge service unavailable"
        )
    if (
        request.headers.get("content-type", "").partition(";")[0].lower()
        != "application/json"
    ):
        return _error_response(400, "invalid_input", "Invalid input")
    try:
        _KnowledgeRebuildRequest.model_validate(await request.json())
        result = await adapter.rebuild_index()
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    except Exception as error:
        return _knowledge_error_response(error)
    response = _KnowledgeRebuildResponse(
        rebuild_id=result.rebuild_id,
        status=result.status,
    )
    return JSONResponse(status_code=202, content=response.model_dump())


def _prompt_error_response(error: Exception) -> JSONResponse:
    if isinstance(error, PromptValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    if isinstance(error, PromptNotFoundError):
        return _error_response(404, "prompt_not_found", "Prompt not found")
    if isinstance(error, DuplicatePromptError):
        return _error_response(409, "duplicate_prompt", "Prompt already exists")
    return _error_response(500, "prompt_failure", "Prompt operation failed")


def _prompt_version_dto(version) -> _PromptVersionDto:
    return _PromptVersionDto(
        prompt_id=version.prompt_id,
        version=version.version,
        system_template=version.system_template,
        user_template=version.user_template,
        required_variables=list(version.required_variables),
        active=version.active,
        created_at=version.created_at,
    )


@_router.post(
    "/prompts",
    status_code=201,
    response_model=_PromptVersionDto,
    responses=_error_responses(400, 401, 403, 409, 500, 503),
    openapi_extra=_json_request_openapi(_PromptCreateRequest),
)
async def _create_prompt(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[_PromptHttpAdapter | None, Depends(_resolve_prompt_adapter)],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    if (
        request.headers.get("content-type", "").partition(";")[0].lower()
        != "application/json"
    ):
        return _error_response(400, "invalid_input", "Invalid input")
    try:
        dto = _PromptCreateRequest.model_validate(await request.json())
        version = await adapter.create(
            name=dto.name,
            system_template=dto.system_template,
            user_template=dto.user_template,
            required_variables=tuple(dto.required_variables),
        )
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    except Exception as error:
        return _prompt_error_response(error)
    return JSONResponse(
        status_code=201,
        content=_prompt_version_dto(version).model_dump(mode="json"),
    )


@_router.get(
    "/prompts",
    response_model=_PromptListResponse,
    responses=_error_responses(401, 403, 500, 503),
)
async def _list_prompts(
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_read_route)],
    adapter: Annotated[_PromptHttpAdapter | None, Depends(_resolve_prompt_adapter)],
) -> JSONResponse:
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    try:
        prompts = await adapter.list()
    except Exception as error:
        return _prompt_error_response(error)
    response = _PromptListResponse(
        prompts=[
            _PromptSummaryDto(
                prompt_id=prompt.prompt_id,
                name=prompt.name,
                active_version=prompt.active_version,
                created_at=prompt.created_at,
            )
            for prompt in prompts
        ]
    )
    return JSONResponse(status_code=200, content=response.model_dump(mode="json"))


@_router.get(
    "/prompts/{prompt_id}",
    response_model=_PromptDetailDto,
    responses=_error_responses(401, 403, 404, 500, 503),
    openapi_extra={"parameters": [_path_parameter_openapi("prompt_id")]},
)
async def _get_prompt(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_read_route)],
    adapter: Annotated[_PromptHttpAdapter | None, Depends(_resolve_prompt_adapter)],
) -> JSONResponse:
    prompt_id = request.path_params.get("prompt_id", "")
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    try:
        prompt = await adapter.get(prompt_id)
    except Exception as error:
        return _prompt_error_response(error)
    response = _PromptDetailDto(
        prompt_id=prompt.prompt_id,
        name=prompt.name,
        active_version=prompt.active_version,
        created_at=prompt.created_at,
        versions=[_prompt_version_dto(version) for version in prompt.versions],
    )
    return JSONResponse(status_code=200, content=response.model_dump(mode="json"))


@_router.post(
    "/prompts/{prompt_id}/versions",
    status_code=201,
    response_model=_PromptVersionDto,
    responses=_error_responses(400, 401, 403, 404, 500, 503),
    openapi_extra={
        **_json_request_openapi(_PromptVersionCreateRequest),
        "parameters": [_path_parameter_openapi("prompt_id")],
    },
)
async def _add_prompt_version(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[_PromptHttpAdapter | None, Depends(_resolve_prompt_adapter)],
) -> JSONResponse:
    prompt_id = request.path_params.get("prompt_id", "")
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    if not _is_json_request(request):
        return _error_response(400, "invalid_input", "Invalid input")
    try:
        dto = _PromptVersionCreateRequest.model_validate(await request.json())
        version = await adapter.add_version(
            prompt_id,
            system_template=dto.system_template,
            user_template=dto.user_template,
            required_variables=tuple(dto.required_variables),
        )
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    except Exception as error:
        return _prompt_error_response(error)
    return JSONResponse(
        status_code=201,
        content=_prompt_version_dto(version).model_dump(mode="json"),
    )


@_router.post(
    "/prompts/{prompt_id}/activate",
    response_model=_PromptActivationResponse,
    responses=_error_responses(400, 401, 403, 404, 500, 503),
    openapi_extra={
        **_json_request_openapi(_PromptActivateRequest),
        "parameters": [_path_parameter_openapi("prompt_id")],
    },
)
async def _activate_prompt_version(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[_PromptHttpAdapter | None, Depends(_resolve_prompt_adapter)],
) -> JSONResponse:
    prompt_id = request.path_params.get("prompt_id", "")
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    if not _is_json_request(request):
        return _error_response(400, "invalid_input", "Invalid input")
    try:
        dto = _PromptActivateRequest.model_validate(await request.json())
        await adapter.activate(prompt_id, dto.version)
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    except Exception as error:
        return _prompt_error_response(error)
    response = _PromptActivationResponse(
        prompt_id=prompt_id,
        active_version=dto.version,
    )
    return JSONResponse(status_code=200, content=response.model_dump())


@_router.post(
    "/prompts/{prompt_id}/render",
    response_model=_PromptRenderResponse,
    responses=_error_responses(400, 401, 403, 404, 500, 503),
    openapi_extra={
        **_json_request_openapi(_PromptRenderRequest),
        "parameters": [_path_parameter_openapi("prompt_id")],
    },
)
async def _render_prompt(
    request: Request,
    authentication_error: Annotated[JSONResponse | None, Depends(_protect_agent_route)],
    adapter: Annotated[_PromptHttpAdapter | None, Depends(_resolve_prompt_adapter)],
) -> JSONResponse:
    prompt_id = request.path_params.get("prompt_id", "")
    if authentication_error is not None:
        return authentication_error
    if adapter is None:
        return _error_response(503, "prompt_unavailable", "Prompt service unavailable")
    if not _is_json_request(request):
        return _error_response(400, "invalid_input", "Invalid input")
    try:
        dto = _PromptRenderRequest.model_validate(await request.json())
        rendered = await adapter.render(
            prompt_id,
            variables=dict(dto.variables),
            version=dto.version,
        )
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _error_response(400, "invalid_input", "Invalid input")
    except Exception as error:
        return _prompt_error_response(error)
    response = _PromptRenderResponse(
        prompt_id=rendered.prompt_id,
        version=rendered.version,
        system_prompt=rendered.system_prompt,
        user_prompt=rendered.user_prompt,
    )
    return JSONResponse(status_code=200, content=response.model_dump())


@_router.post("/auth/session", include_in_schema=False)
async def _create_authentication_session(
    request: Request,
    authentication: Annotated[
        _HttpAuthenticationBoundary | None,
        Depends(_resolve_http_authentication),
    ],
) -> Response:
    if authentication is None:
        return _authentication_error(
            500,
            "authentication_service_failure",
            "Authentication service failure",
        )

    csrf_error = authentication.validate_csrf(request)
    if csrf_error is not None:
        return csrf_error

    media_type = request.headers.get("content-type", "").partition(";")[0].strip()
    if media_type.lower() != "application/json":
        return _authentication_error(
            400,
            "invalid_authentication_request",
            "Invalid authentication request",
        )
    try:
        payload = await request.json()
        request_dto = _AuthenticationSessionRequest.model_validate(payload)
    except (ValueError, UnicodeDecodeError, ValidationError):
        return _authentication_error(
            400,
            "invalid_authentication_request",
            "Invalid authentication request",
        )
    return await authentication.establish(request, request_dto.credential)
