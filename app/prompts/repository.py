"""Transactional SQLite repository for immutable Prompt versions."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from app.prompts.exceptions import (
    DuplicatePromptError,
    PromptNotFoundError,
    PromptServiceError,
)
from app.prompts.models import ManagedPrompt, PromptSummary, PromptVersion

_PROMPT_SCHEMA_VERSION = 2


def _now() -> str:
    return datetime.now(UTC).isoformat()


class PromptRepository(Protocol):
    """Storage-neutral contract used by prompt application services."""

    async def create(
        self,
        *,
        prompt_id: str,
        name: str,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion: ...

    async def add_version(
        self,
        prompt_id: str,
        *,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion: ...

    async def activate(self, prompt_id: str, version: int) -> None: ...

    async def get(self, prompt_id: str) -> ManagedPrompt: ...

    async def list(self) -> tuple[PromptSummary, ...]: ...

    async def close(self) -> None: ...


class SQLitePromptRepository(PromptRepository):
    """Persist Prompt history in a separate application-owned database."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def open(cls, path: Path) -> "SQLitePromptRepository":
        repository = cls(path)
        await repository._run(repository._initialize_sync)
        return repository

    async def _run(self, operation, *args):
        async with self._lock:
            if self._closed:
                raise PromptServiceError("Prompt repository is closed")
            return await asyncio.to_thread(operation, *args)

    def _required(self) -> sqlite3.Connection:
        if self._connection is None:
            raise PromptServiceError("Prompt repository is unavailable")
        return self._connection

    def _initialize_sync(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                self._path,
                isolation_level=None,
                check_same_thread=False,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA journal_mode=WAL")
            self._connection = connection
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > _PROMPT_SCHEMA_VERSION:
                raise PromptServiceError("Unsupported Prompt database version")
            while version < _PROMPT_SCHEMA_VERSION:
                self._migrate_sync(version, version + 1)
                version += 1
        except Exception:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            raise

    @staticmethod
    def _migration_statements(source: int, target: int) -> tuple[str, ...]:
        if (source, target) == (0, 1):
            return (
                """
                CREATE TABLE prompts(
                    prompt_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    active_version INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE prompt_versions(
                    prompt_id TEXT NOT NULL
                        REFERENCES prompts(prompt_id) ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    system_template TEXT NOT NULL,
                    user_template TEXT NOT NULL,
                    required_variables TEXT NOT NULL,
                    active INTEGER NOT NULL CHECK(active IN (0,1)),
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(prompt_id,version)
                )
                """,
                """
                CREATE UNIQUE INDEX one_active_prompt_version
                ON prompt_versions(prompt_id) WHERE active=1
                """,
            )
        if (source, target) == (1, 2):
            return ("CREATE INDEX prompts_name_idx ON prompts(name_key)",)
        raise PromptServiceError("Unsupported Prompt database migration")

    def _migrate_sync(self, source: int, target: int) -> None:
        connection = self._required()
        try:
            connection.execute("BEGIN IMMEDIATE")
            for statement in self._migration_statements(source, target):
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version={target}")
            connection.execute("COMMIT")
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise PromptServiceError("Prompt database migration failed") from error

    async def create(
        self,
        *,
        prompt_id: str,
        name: str,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion:
        return await self._run(
            self._create_sync,
            prompt_id,
            name,
            system_template,
            user_template,
            required_variables,
        )

    def _create_sync(
        self,
        prompt_id: str,
        name: str,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion:
        connection = self._required()
        created_at = _now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO prompts(prompt_id,name,name_key,active_version,created_at)
                VALUES(?,?,?,1,?)
                """,
                (prompt_id, name, name.casefold(), created_at),
            )
            connection.execute(
                """
                INSERT INTO prompt_versions(
                    prompt_id,version,system_template,user_template,
                    required_variables,active,created_at
                ) VALUES(?,1,?,?,?,?,?)
                """,
                (
                    prompt_id,
                    system_template,
                    user_template,
                    json.dumps(required_variables),
                    1,
                    created_at,
                ),
            )
            connection.execute("COMMIT")
        except sqlite3.IntegrityError as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise DuplicatePromptError("Prompt already exists") from error
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise PromptServiceError("Prompt write failed") from error
        return PromptVersion(
            prompt_id=prompt_id,
            version=1,
            system_template=system_template,
            user_template=user_template,
            required_variables=required_variables,
            active=True,
            created_at=datetime.fromisoformat(created_at),
        )

    async def add_version(
        self,
        prompt_id: str,
        *,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion:
        return await self._run(
            self._add_version_sync,
            prompt_id,
            system_template,
            user_template,
            required_variables,
        )

    def _add_version_sync(
        self,
        prompt_id: str,
        system_template: str,
        user_template: str,
        required_variables: tuple[str, ...],
    ) -> PromptVersion:
        connection = self._required()
        created_at = _now()
        try:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM prompts WHERE prompt_id=?", (prompt_id,)
                ).fetchone()
                is None
            ):
                raise PromptNotFoundError("Prompt not found")
            version = int(
                connection.execute(
                    "SELECT COALESCE(MAX(version),0)+1 "
                    "FROM prompt_versions WHERE prompt_id=?",
                    (prompt_id,),
                ).fetchone()[0]
            )
            connection.execute(
                """
                INSERT INTO prompt_versions(
                    prompt_id,version,system_template,user_template,
                    required_variables,active,created_at
                ) VALUES(?,?,?,?,?,0,?)
                """,
                (
                    prompt_id,
                    version,
                    system_template,
                    user_template,
                    json.dumps(required_variables),
                    created_at,
                ),
            )
            connection.execute("COMMIT")
        except PromptNotFoundError:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise PromptServiceError("Prompt version write failed") from error
        return PromptVersion(
            prompt_id=prompt_id,
            version=version,
            system_template=system_template,
            user_template=user_template,
            required_variables=required_variables,
            active=False,
            created_at=datetime.fromisoformat(created_at),
        )

    async def activate(self, prompt_id: str, version: int) -> None:
        await self._run(self._activate_sync, prompt_id, version)

    def _activate_sync(self, prompt_id: str, version: int) -> None:
        connection = self._required()
        try:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM prompt_versions WHERE prompt_id=? AND version=?",
                (prompt_id, version),
            ).fetchone()
            if exists is None:
                raise PromptNotFoundError("Prompt not found")
            connection.execute(
                "UPDATE prompt_versions SET active=0 WHERE prompt_id=? AND active=1",
                (prompt_id,),
            )
            connection.execute(
                "UPDATE prompt_versions SET active=1 WHERE prompt_id=? AND version=?",
                (prompt_id, version),
            )
            connection.execute(
                "UPDATE prompts SET active_version=? WHERE prompt_id=?",
                (version, prompt_id),
            )
            connection.execute("COMMIT")
        except PromptNotFoundError:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise PromptServiceError("Prompt activation failed") from error

    async def get(self, prompt_id: str) -> ManagedPrompt:
        return await self._run(self._get_sync, prompt_id)

    def _get_sync(self, prompt_id: str) -> ManagedPrompt:
        connection = self._required()
        prompt = connection.execute(
            "SELECT * FROM prompts WHERE prompt_id=?", (prompt_id,)
        ).fetchone()
        if prompt is None:
            raise PromptNotFoundError("Prompt not found")
        rows = connection.execute(
            "SELECT * FROM prompt_versions WHERE prompt_id=? ORDER BY version",
            (prompt_id,),
        ).fetchall()
        versions = tuple(self._version_from_row(row) for row in rows)
        if sum(version.active for version in versions) != 1:
            raise PromptServiceError("Prompt activation state is invalid")
        return ManagedPrompt(
            prompt_id=prompt["prompt_id"],
            name=prompt["name"],
            active_version=prompt["active_version"],
            created_at=datetime.fromisoformat(prompt["created_at"]),
            versions=versions,
        )

    async def list(self) -> tuple[PromptSummary, ...]:
        return await self._run(self._list_sync)

    def _list_sync(self) -> tuple[PromptSummary, ...]:
        rows = (
            self._required()
            .execute("SELECT * FROM prompts ORDER BY created_at,prompt_id")
            .fetchall()
        )
        return tuple(
            PromptSummary(
                prompt_id=row["prompt_id"],
                name=row["name"],
                active_version=row["active_version"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        )

    @staticmethod
    def _version_from_row(row: sqlite3.Row) -> PromptVersion:
        variables = json.loads(row["required_variables"])
        if not isinstance(variables, list) or not all(
            isinstance(item, str) for item in variables
        ):
            raise PromptServiceError("Prompt variables are invalid")
        return PromptVersion(
            prompt_id=row["prompt_id"],
            version=row["version"],
            system_template=row["system_template"],
            user_template=row["user_template"],
            required_variables=tuple(variables),
            active=bool(row["active"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            connection = self._connection
            self._connection = None
            if connection is not None:
                await asyncio.to_thread(connection.close)
