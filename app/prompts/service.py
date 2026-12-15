"""Safe template validation, immutable versions, activation, and rendering."""

import re
from collections.abc import Mapping
from string import Formatter
from uuid import uuid4

from app.prompts.exceptions import PromptNotFoundError, PromptValidationError
from app.prompts.models import (
    ManagedPrompt,
    PromptSummary,
    PromptVersion,
    RenderedPrompt,
)
from app.prompts.repository import PromptRepository

_VARIABLE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


class PromptService:
    def __init__(self, repository: PromptRepository) -> None:
        self._repository = repository

    async def create_prompt(
        self,
        *,
        name: str,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion:
        variables = self._validate(
            name=name,
            system_template=system_template,
            user_template=user_template,
            required_variables=required_variables,
        )
        return await self._repository.create(
            prompt_id=uuid4().hex,
            name=name,
            system_template=system_template,
            user_template=user_template,
            required_variables=variables,
        )

    async def add_version(
        self,
        prompt_id: str,
        *,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion:
        variables = self._validate(
            name="version",
            system_template=system_template,
            user_template=user_template,
            required_variables=required_variables,
        )
        return await self._repository.add_version(
            prompt_id,
            system_template=system_template,
            user_template=user_template,
            required_variables=variables,
        )

    async def activate(self, prompt_id: str, version: int) -> None:
        if isinstance(version, bool) or not isinstance(version, int) or version <= 0:
            raise PromptValidationError("Invalid input")
        await self._repository.activate(prompt_id, version)

    async def get_prompt(self, prompt_id: str) -> ManagedPrompt:
        return await self._repository.get(prompt_id)

    async def list_prompts(self) -> tuple[PromptSummary, ...]:
        return await self._repository.list()

    async def render(
        self,
        prompt_id: str,
        *,
        variables: dict[str, str],
        version: int | None = None,
    ) -> RenderedPrompt:
        selected = await self._select_version(prompt_id, version)
        if not isinstance(variables, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in variables.items()
        ):
            raise PromptValidationError("Invalid input")
        if set(variables) != set(selected.required_variables):
            raise PromptValidationError("Invalid input")
        if any(len(value) > 20_000 for value in variables.values()):
            raise PromptValidationError("Invalid input")
        return self._render_selected(selected, variables)

    async def render_runtime(
        self,
        prompt_id: str,
        *,
        question: str,
        context: str,
        variables: Mapping[str, str],
        version: int | None = None,
    ) -> RenderedPrompt:
        """Render one selected version with protected runtime variables."""
        if (
            not isinstance(prompt_id, str)
            or not prompt_id.strip()
            or len(prompt_id) > 128
            or not isinstance(question, str)
            or not isinstance(context, str)
            or len(question) > 20_000
            or len(context) > 20_000
            or not isinstance(variables, Mapping)
        ):
            raise PromptValidationError("Invalid input")
        if version is not None and (
            isinstance(version, bool) or not isinstance(version, int) or version <= 0
        ):
            raise PromptValidationError("Invalid input")
        custom = dict(variables)
        if len(custom) > 50 or any(
            not isinstance(key, str)
            or not _VARIABLE.fullmatch(key)
            or key in {"question", "context"}
            or not isinstance(value, str)
            or len(value) > 20_000
            for key, value in custom.items()
        ):
            raise PromptValidationError("Invalid input")

        selected = await self._select_version(prompt_id, version)
        effective = dict(custom)
        required = set(selected.required_variables)
        if "question" in required:
            effective["question"] = question
        if "context" in required:
            effective["context"] = context
        if set(effective) != required:
            raise PromptValidationError("Invalid input")
        return self._render_selected(selected, effective)

    async def _select_version(
        self, prompt_id: str, version: int | None
    ) -> PromptVersion:
        prompt = await self._repository.get(prompt_id)
        selected_version = prompt.active_version if version is None else version
        selected = next(
            (item for item in prompt.versions if item.version == selected_version),
            None,
        )
        if selected is None:
            raise PromptNotFoundError("Prompt not found")
        return selected

    @staticmethod
    def _render_selected(
        selected: PromptVersion, variables: Mapping[str, str]
    ) -> RenderedPrompt:
        system = selected.system_template.format_map(variables)
        user = selected.user_template.format_map(variables)
        if len(system) + len(user) > 64_000:
            raise PromptValidationError("Invalid input")
        return RenderedPrompt(
            prompt_id=selected.prompt_id,
            version=selected.version,
            system_prompt=system,
            user_prompt=user,
        )

    @staticmethod
    def _validate(
        *,
        name: str,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> tuple[str, ...]:
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise PromptValidationError("Invalid input")
        if not isinstance(system_template, str) or not isinstance(user_template, str):
            raise PromptValidationError("Invalid input")
        if not user_template.strip():
            raise PromptValidationError("Invalid input")
        if (
            len(system_template) > 20_000
            or len(user_template) > 20_000
            or len(system_template) + len(user_template) > 32_000
        ):
            raise PromptValidationError("Invalid input")
        if not isinstance(required_variables, tuple):
            required_variables = tuple(required_variables)
        if len(required_variables) > 50:
            raise PromptValidationError("Invalid input")
        if tuple(sorted(set(required_variables))) != required_variables:
            raise PromptValidationError("Invalid input")
        if any(not _VARIABLE.fullmatch(variable) for variable in required_variables):
            raise PromptValidationError("Invalid input")
        placeholders: set[str] = set()
        try:
            for template in (system_template, user_template):
                for _, field, format_spec, conversion in Formatter().parse(template):
                    if field is None:
                        continue
                    if (
                        not field
                        or not _VARIABLE.fullmatch(field)
                        or format_spec
                        or conversion is not None
                    ):
                        raise PromptValidationError("Invalid input")
                    placeholders.add(field)
        except ValueError as error:
            raise PromptValidationError("Invalid input") from error
        if placeholders != set(required_variables):
            raise PromptValidationError("Invalid input")
        return required_variables
