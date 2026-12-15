"""Persistent safe Prompt template and version management tests."""

import asyncio
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.prompts import (
    PromptService,
    PromptServiceError,
    PromptValidationError,
    SQLitePromptRepository,
)
from app.transport.http.adapter import _PromptHttpAdapter
from app.transport.http.router import _router


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_prompt_versions_are_immutable_activated_and_rendered(
    tmp_path: Path,
) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    service = PromptService(repository)
    try:
        created = await service.create_prompt(
            name="Answer",
            system_template="Use {context}",
            user_template="Question: {question}",
            required_variables=("context", "question"),
        )
        second = await service.add_version(
            created.prompt_id,
            system_template="New {context}",
            user_template="Ask {question}",
            required_variables=("context", "question"),
        )
        assert created.version == 1
        assert created.active is True
        assert second.version == 2
        assert second.active is False

        await service.activate(created.prompt_id, 2)
        prompt = await service.get_prompt(created.prompt_id)
        assert prompt.active_version == 2
        assert [version.active for version in prompt.versions] == [False, True]
        rendered = await service.render(
            created.prompt_id,
            variables={"context": "facts", "question": "why"},
        )
        assert rendered.version == 2
        assert rendered.system_prompt == "New facts"
        assert rendered.user_prompt == "Ask why"
    finally:
        await repository.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "template",
    ["{value.__class__}", "{value[0]}", "{value!r}", "{value:>20}", "{}"],
)
async def test_prompt_rejects_executable_or_complex_fields(
    tmp_path: Path, template: str
) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    try:
        with pytest.raises(PromptValidationError):
            await PromptService(repository).create_prompt(
                name="Unsafe",
                system_template="",
                user_template=template,
                required_variables=("value",),
            )
    finally:
        await repository.close()


@pytest.mark.anyio
async def test_prompt_render_requires_exact_variables_and_single_pass(
    tmp_path: Path,
) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    service = PromptService(repository)
    try:
        created = await service.create_prompt(
            name="Safe",
            system_template="",
            user_template="Hello {name}",
            required_variables=("name",),
        )
        with pytest.raises(PromptValidationError):
            await service.render(created.prompt_id, variables={})
        with pytest.raises(PromptValidationError):
            await service.render(
                created.prompt_id,
                variables={"name": "Ada", "unknown": "x"},
            )
        rendered = await service.render(
            created.prompt_id,
            variables={"name": "{danger.__class__}"},
        )
        assert rendered.user_prompt == "Hello {danger.__class__}"
    finally:
        await repository.close()


@pytest.mark.anyio
async def test_prompt_persists_across_reopen_and_has_one_active_version(
    tmp_path: Path,
) -> None:
    database = tmp_path / "prompts.sqlite3"
    repository = await SQLitePromptRepository.open(database)
    service = PromptService(repository)
    created = await service.create_prompt(
        name="Persisted",
        system_template="",
        user_template="v1 {x}",
        required_variables=("x",),
    )
    await service.add_version(
        created.prompt_id,
        system_template="",
        user_template="v2 {x}",
        required_variables=("x",),
    )
    await asyncio.gather(
        service.activate(created.prompt_id, 1),
        service.activate(created.prompt_id, 2),
    )
    await repository.close()

    reopened = await SQLitePromptRepository.open(database)
    try:
        prompt = await PromptService(reopened).get_prompt(created.prompt_id)
        assert sum(version.active for version in prompt.versions) == 1
        assert prompt.active_version in {1, 2}
    finally:
        await reopened.close()


@pytest.mark.anyio
async def test_prompt_http_crud_activation_and_render(tmp_path: Path) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    application = FastAPI()
    application.state._prompt_adapter = _PromptHttpAdapter(PromptService(repository))
    application.include_router(_router)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            created = await client.post(
                "/prompts",
                json={
                    "name": "HTTP prompt",
                    "system_template": "Use {context}",
                    "user_template": "Ask {question}",
                    "required_variables": ["context", "question"],
                },
            )
            assert created.status_code == 201
            prompt_id = created.json()["prompt_id"]

            version = await client.post(
                f"/prompts/{prompt_id}/versions",
                json={
                    "system_template": "New {context}",
                    "user_template": "Question {question}",
                    "required_variables": ["context", "question"],
                },
            )
            assert version.status_code == 201
            assert version.json()["version"] == 2

            activated = await client.post(
                f"/prompts/{prompt_id}/activate", json={"version": 2}
            )
            assert activated.status_code == 200

            rendered = await client.post(
                f"/prompts/{prompt_id}/render",
                json={"variables": {"context": "facts", "question": "why"}},
            )
            assert rendered.status_code == 200
            assert rendered.json()["system_prompt"] == "New facts"
            assert rendered.json()["user_prompt"] == "Question why"

            listed = await client.get("/prompts")
            detail = await client.get(f"/prompts/{prompt_id}")
            assert listed.status_code == detail.status_code == 200
            assert "system_template" not in listed.text

            invalid = await client.post(
                f"/prompts/{prompt_id}/render",
                json={"variables": {"context": "facts"}, "extra": True},
            )
            assert invalid.status_code == 400

            wrong_media_type = await client.post(
                f"/prompts/{prompt_id}/render",
                content=b'{"variables":{"context":"facts","question":"why"}}',
                headers={"content-type": "text/plain"},
            )
            assert wrong_media_type.status_code == 400
    finally:
        await repository.close()


@pytest.mark.anyio
async def test_prompt_schema_upgrade_and_future_version_rejection(
    tmp_path: Path,
) -> None:
    database = tmp_path / "prompts.sqlite3"
    repository = await SQLitePromptRepository.open(database)
    await repository.close()
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX prompts_name_idx")
        connection.execute("PRAGMA user_version=1")

    upgraded = await SQLitePromptRepository.open(database)
    await upgraded.close()
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        connection.execute("PRAGMA user_version=999")

    with pytest.raises(PromptServiceError, match="Unsupported"):
        await SQLitePromptRepository.open(database)


@pytest.mark.anyio
async def test_prompt_failed_migration_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "prompts.sqlite3"
    repository = await SQLitePromptRepository.open(database)
    await repository.close()
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX prompts_name_idx")
        connection.execute("PRAGMA user_version=1")

    original = SQLitePromptRepository._migration_statements

    def broken(source: int, target: int) -> tuple[str, ...]:
        if (source, target) == (1, 2):
            return ("CREATE TABLE prompt_migration_probe(value TEXT)", "INVALID SQL")
        return original(source, target)

    monkeypatch.setattr(
        SQLitePromptRepository,
        "_migration_statements",
        staticmethod(broken),
    )
    with pytest.raises(PromptServiceError, match="migration failed"):
        await SQLitePromptRepository.open(database)
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name='prompt_migration_probe'"
            ).fetchone()
            is None
        )
