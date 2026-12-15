"""Runtime managed-Prompt contract tests."""

from pathlib import Path

import pytest

from app.prompts import (
    PromptService,
    PromptValidationError,
    RuntimePromptRequest,
    SQLitePromptRepository,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_runtime_prompt_request_defensively_copies_variables() -> None:
    variables = {"audience": "operator"}

    request = RuntimePromptRequest(prompt_id="prompt-id", variables=variables)
    variables["audience"] = "changed"

    assert dict(request.variables) == {"audience": "operator"}
    with pytest.raises(TypeError):
        request.variables["audience"] = "changed"  # type: ignore[index]


@pytest.mark.parametrize(
    ("prompt_id", "version", "variables"),
    [
        ("", None, {}),
        (" " * 2, None, {}),
        ("x" * 129, None, {}),
        ("id", True, {}),
        ("id", 0, {}),
        ("id", None, {"question": "override"}),
        ("id", None, {"context": "override"}),
        ("id", None, {"bad-name": "value"}),
        ("id", None, {f"v{index}": "x" for index in range(51)}),
        ("id", None, {"value": "x" * 20_001}),
    ],
)
def test_runtime_prompt_request_rejects_invalid_values(
    prompt_id: str,
    version: int | None,
    variables: dict[str, str],
) -> None:
    with pytest.raises(PromptValidationError, match="Invalid input"):
        RuntimePromptRequest(
            prompt_id=prompt_id,
            version=version,
            variables=variables,
        )


@pytest.mark.anyio
async def test_render_runtime_uses_reserved_and_custom_variables(
    tmp_path: Path,
) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    service = PromptService(repository)
    try:
        created = await service.create_prompt(
            name="Runtime",
            system_template="Audience: {audience}\nContext: {context}",
            user_template="Question: {question}",
            required_variables=("audience", "context", "question"),
        )

        rendered = await service.render_runtime(
            created.prompt_id,
            question="Why?",
            context="Facts",
            variables={"audience": "operator"},
        )

        assert rendered.version == 1
        assert rendered.system_prompt == "Audience: operator\nContext: Facts"
        assert rendered.user_prompt == "Question: Why?"
    finally:
        await repository.close()


@pytest.mark.anyio
async def test_render_runtime_supports_pinning_and_empty_context(
    tmp_path: Path,
) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    service = PromptService(repository)
    try:
        created = await service.create_prompt(
            name="Versions",
            system_template="{context}",
            user_template="v1 {question}",
            required_variables=("context", "question"),
        )
        await service.add_version(
            created.prompt_id,
            system_template="{context}",
            user_template="v2 {question}",
            required_variables=("context", "question"),
        )
        await service.activate(created.prompt_id, 2)

        active = await service.render_runtime(
            created.prompt_id,
            question="Q",
            context="",
            variables={},
        )
        pinned = await service.render_runtime(
            created.prompt_id,
            question="Q",
            context="",
            variables={},
            version=1,
        )

        assert (active.version, active.system_prompt, active.user_prompt) == (
            2,
            "",
            "v2 Q",
        )
        assert (pinned.version, pinned.user_prompt) == (1, "v1 Q")
    finally:
        await repository.close()


@pytest.mark.anyio
async def test_render_runtime_rejects_unknown_or_oversized_values(
    tmp_path: Path,
) -> None:
    repository = await SQLitePromptRepository.open(tmp_path / "prompts.sqlite3")
    service = PromptService(repository)
    try:
        created = await service.create_prompt(
            name="Limits",
            system_template="{context}",
            user_template="{question}",
            required_variables=("context", "question"),
        )
        with pytest.raises(PromptValidationError, match="Invalid input"):
            await service.render_runtime(
                created.prompt_id,
                question="Q",
                context="facts",
                variables={"unknown": "value"},
            )
        with pytest.raises(PromptValidationError, match="Invalid input"):
            await service.render_runtime(
                created.prompt_id,
                question="Q",
                context="x" * 20_001,
                variables={},
            )
    finally:
        await repository.close()
