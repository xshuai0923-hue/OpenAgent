"""Generated OpenAPI coverage for approved Provisional operational routes."""

from fastapi import FastAPI

from app.transport.http.router import _router


def _resolve_local_reference(document: dict, reference: str) -> object:
    assert reference.startswith("#/")
    current: object = document
    for raw_part in reference[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        assert isinstance(current, dict)
        assert part in current, f"Unresolved OpenAPI reference: {reference}"
        current = current[part]
    return current


def _local_references(value: object):
    if isinstance(value, dict):
        reference = value.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/"):
            yield reference
        for nested in value.values():
            yield from _local_references(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _local_references(nested)


def test_openapi_publishes_only_approved_operational_routes_without_422() -> None:
    application = FastAPI()
    application.include_router(_router)

    schema = application.openapi()
    approved = {
        ("/agent/run", "post"),
        ("/capabilities", "get"),
        ("/knowledge/documents", "post"),
        ("/knowledge/documents", "get"),
        ("/knowledge/documents/{document_id}", "delete"),
        ("/knowledge/search", "post"),
        ("/knowledge/index/status", "get"),
        ("/knowledge/index/rebuild", "post"),
        ("/prompts", "post"),
        ("/prompts", "get"),
        ("/prompts/{prompt_id}", "get"),
        ("/prompts/{prompt_id}/versions", "post"),
        ("/prompts/{prompt_id}/activate", "post"),
        ("/prompts/{prompt_id}/render", "post"),
    }

    for path, method in approved:
        assert method in schema["paths"][path]
        assert "422" not in schema["paths"][path][method]["responses"]
    assert "/auth/session" not in schema["paths"]


def test_openapi_documents_request_and_success_schemas() -> None:
    application = FastAPI()
    application.include_router(_router)
    schema = application.openapi()

    request_operations = (
        ("/agent/run", "post"),
        ("/knowledge/documents", "post"),
        ("/knowledge/search", "post"),
        ("/knowledge/index/rebuild", "post"),
        ("/prompts", "post"),
        ("/prompts/{prompt_id}/versions", "post"),
        ("/prompts/{prompt_id}/activate", "post"),
        ("/prompts/{prompt_id}/render", "post"),
    )
    for path, method in request_operations:
        assert "requestBody" in schema["paths"][path][method]

    success_operations = (
        ("/agent/run", "post", "200"),
        ("/capabilities", "get", "200"),
        ("/knowledge/documents", "post", "201"),
        ("/knowledge/documents", "get", "200"),
        ("/knowledge/search", "post", "200"),
        ("/knowledge/index/status", "get", "200"),
        ("/knowledge/index/rebuild", "post", "202"),
        ("/prompts", "post", "201"),
        ("/prompts", "get", "200"),
        ("/prompts/{prompt_id}", "get", "200"),
        ("/prompts/{prompt_id}/versions", "post", "201"),
        ("/prompts/{prompt_id}/activate", "post", "200"),
        ("/prompts/{prompt_id}/render", "post", "200"),
    )
    for path, method, status in success_operations:
        success = schema["paths"][path][method]["responses"][status]
        assert success["content"]["application/json"]["schema"]

    for path, method in {(path, method) for path, method, _ in success_operations} | {
        ("/knowledge/documents/{document_id}", "delete")
    }:
        responses = schema["paths"][path][method]["responses"]
        documented_errors = [
            response for status, response in responses.items() if int(status) >= 400
        ]
        assert documented_errors
        assert all(
            response["content"]["application/json"]["schema"]
            for response in documented_errors
        )


def test_every_openapi_local_reference_resolves_from_document_root() -> None:
    application = FastAPI()
    application.include_router(_router)
    schema = application.openapi()

    references = tuple(_local_references(schema))

    assert references
    for reference in references:
        _resolve_local_reference(schema, reference)
