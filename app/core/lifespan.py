"""FastAPI application lifespan management."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI

from app.adapters.runtime import _RuntimeAdapter
from app.agents import AgentLoop
from app.authentication import (
    _AuthenticationService,
    _CredentialVerifier,
    _OriginPolicy,
    _ProofThrottle,
    _SessionStore,
)
from app.chat import ChatService
from app.core.config import (
    _HostedCompatibleProviderDeploymentInput,
    _load_authentication_deployment_input,
    _load_knowledge_deployment_input,
    _load_provider_deployment_input,
    _load_tools_deployment_input,
    _load_web_search_deployment_input,
    _OllamaProviderDeploymentInput,
    _OpenAIProviderDeploymentInput,
    _provider_capability_profile,
    _ProviderDeploymentInput,
    load_settings,
)
from app.core.exceptions import ConfigurationError
from app.core.logging import LOGGER_NAME, configure_logging
from app.embeddings import (
    BoundedEmbeddingProvider,
    EmbeddingProviderConfig,
    OllamaEmbeddingProvider,
    OllamaEmbeddingProviderConfig,
    OpenAIEmbeddingProvider,
)
from app.knowledge import EmbeddingFingerprint, KnowledgeService
from app.prompts import PromptBuilder, PromptService, SQLitePromptRepository
from app.providers import OpenAIProvider, ProviderConfig
from app.providers.compatible import _HostedCompatibleProvider
from app.providers.models import _NoCredentialProviderConfig
from app.providers.ollama import OllamaProvider
from app.rag import RagService
from app.retrievers import DefaultRetriever
from app.runtime import DefaultAgentRuntime
from app.search import SearchProviderConfig, ZhipuSearchProvider
from app.tools import (
    CalculatorTool,
    CurrentDateTimeTool,
    ToolExecutor,
    ToolRegistry,
    WebSearchTool,
)
from app.transport.http.adapter import (
    _HttpTransportAdapter,
    _KnowledgeHttpAdapter,
    _PromptHttpAdapter,
)
from app.transport.http.authentication import _HttpAuthenticationBoundary
from app.vectorstores import SQLiteVectorStore

logger = logging.getLogger(LOGGER_NAME)


def _compose_generation_provider(
    provider_input: _ProviderDeploymentInput,
    *,
    tools_enabled: bool,
) -> OpenAIProvider | _HostedCompatibleProvider | OllamaProvider:
    """Construct the selected Provider from validated deployment input."""
    if isinstance(provider_input, _OpenAIProviderDeploymentInput):
        return OpenAIProvider(
            ProviderConfig(
                api_key=provider_input.api_key,
                base_url=provider_input.base_url,
                model=provider_input.model,
                timeout=provider_input.timeout,
            )
        )
    if isinstance(provider_input, _HostedCompatibleProviderDeploymentInput):
        hosted_config = ProviderConfig(
            api_key=provider_input.api_key,
            base_url=provider_input.base_url,
            model=provider_input.model,
            timeout=provider_input.timeout,
        )
        if tools_enabled:
            return _HostedCompatibleProvider(
                hosted_config,
                tool_capability="supported",
            )
        return _HostedCompatibleProvider(hosted_config)
    if isinstance(provider_input, _OllamaProviderDeploymentInput):
        return OllamaProvider(
            _NoCredentialProviderConfig(
                base_url=provider_input.base_url,
                model=provider_input.model,
                timeout=provider_input.timeout,
                tool_capability="unsupported",
            )
        )
    raise RuntimeError("Validated Provider selection is unsupported")


async def _close_resources(
    *resources: object | None,
    suppress_errors: bool,
) -> None:
    """Close every resource once and preserve the first cleanup failure."""
    first_error: BaseException | None = None
    for resource in resources:
        if resource is None:
            continue
        try:
            await resource.close()  # type: ignore[attr-defined]
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None and not suppress_errors:
        raise first_error


def _prepare_data_root(configured: Path) -> tuple[Path, Path]:
    """Create and probe the controlled data root without exposing its path."""
    try:
        root = configured.resolve()
        if root == Path(root.anchor):
            raise OSError("filesystem root is forbidden")
        root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise OSError("data root is not a directory")
        staging = (root / "staging").resolve()
        staging.relative_to(root)
        staging.mkdir(exist_ok=True)
        first = root / f".{uuid4().hex}.probe"
        second = root / f".{uuid4().hex}.probe"
        try:
            first.write_bytes(b"openagent")
            first.read_bytes()
            os.replace(first, second)
        finally:
            first.unlink(missing_ok=True)
            second.unlink(missing_ok=True)
        for child in staging.iterdir():
            if (
                child.is_file()
                and len(child.name) == 32
                and all(character in "0123456789abcdef" for character in child.name)
            ):
                child.unlink(missing_ok=True)
        return root, staging
    except (OSError, ValueError) as error:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_DATA_DIR"
        ) from error


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and stop application foundation components."""
    if hasattr(app.state, "_http_adapter"):
        del app.state._http_adapter
    if hasattr(app.state, "_runtime"):
        del app.state._runtime
    if hasattr(app.state, "_http_authentication"):
        del app.state._http_authentication
    if hasattr(app.state, "_knowledge_adapter"):
        del app.state._knowledge_adapter
    if hasattr(app.state, "_prompt_adapter"):
        del app.state._prompt_adapter

    settings = load_settings()
    configure_logging(settings)
    app.state.settings = settings

    authentication_input = _load_authentication_deployment_input()
    provider_input = _load_provider_deployment_input()
    provider_capabilities = _provider_capability_profile(provider_input)
    tools_input = _load_tools_deployment_input()
    web_search_input = _load_web_search_deployment_input()
    if tools_input.enabled and provider_capabilities.tools != "supported":
        raise ConfigurationError("Invalid deployment tool profile")
    if web_search_input.enabled and not (
        tools_input.enabled
        and isinstance(provider_input, _HostedCompatibleProviderDeploymentInput)
        and provider_input.provider == "zhipu"
        and provider_input.model == "glm-5.3"
    ):
        raise ConfigurationError("Invalid deployment Web Search profile")
    knowledge_input = _load_knowledge_deployment_input()
    data_root: Path | None = None
    staging_root: Path | None = None
    if knowledge_input.enabled or knowledge_input.prompts_enabled:
        data_root, staging_root = _prepare_data_root(knowledge_input.data_dir)
    authentication: _HttpAuthenticationBoundary | None = None
    if authentication_input.enabled:
        if (
            authentication_input.verifier is None
            or authentication_input.public_origin is None
        ):
            raise RuntimeError("Validated Authentication input is incomplete")
        verifier = _CredentialVerifier.from_encoded(authentication_input.verifier)
        origin_policy = _OriginPolicy.from_value(authentication_input.public_origin)
        authentication = _HttpAuthenticationBoundary(
            _AuthenticationService(
                verifier,
                _ProofThrottle(),
                _SessionStore(),
            ),
            origin_policy,
        )

    provider = None
    raw_embedding_provider = None
    embedding_provider: BoundedEmbeddingProvider | None = None
    vector_store: SQLiteVectorStore | None = None
    knowledge_service: KnowledgeService | None = None
    prompt_repository: SQLitePromptRepository | None = None
    prompt_service: PromptService | None = None
    search_provider: ZhipuSearchProvider | None = None
    try:
        provider = _compose_generation_provider(
            provider_input,
            tools_enabled=tools_input.enabled,
        )
        rag_service = None
        if knowledge_input.enabled:
            if (
                data_root is None
                or staging_root is None
                or knowledge_input.embedding_provider is None
                or knowledge_input.embedding_base_url is None
                or knowledge_input.embedding_model is None
            ):
                raise RuntimeError("Validated knowledge input is incomplete")
            if knowledge_input.embedding_provider == "openai":
                if knowledge_input.embedding_api_key is None:
                    raise RuntimeError("Validated embedding input is incomplete")
                raw_embedding_provider = OpenAIEmbeddingProvider(
                    EmbeddingProviderConfig(
                        api_key=knowledge_input.embedding_api_key,
                        base_url=knowledge_input.embedding_base_url,
                        model=knowledge_input.embedding_model,
                        timeout=knowledge_input.embedding_timeout,
                        max_batch_size=knowledge_input.embedding_batch_size,
                    )
                )
            else:
                raw_embedding_provider = OllamaEmbeddingProvider(
                    OllamaEmbeddingProviderConfig(
                        base_url=knowledge_input.embedding_base_url,
                        model=knowledge_input.embedding_model,
                        timeout=knowledge_input.embedding_timeout,
                        max_batch_size=knowledge_input.embedding_batch_size,
                    )
                )
            embedding_provider = BoundedEmbeddingProvider(
                raw_embedding_provider,
                batch_size=knowledge_input.embedding_batch_size,
                max_concurrency=knowledge_input.embedding_max_concurrency,
                expected_dimension=knowledge_input.embedding_dimension,
                normalization=knowledge_input.embedding_normalization,
                acquisition_timeout=knowledge_input.embedding_timeout,
            )
            fingerprint = EmbeddingFingerprint(
                provider=knowledge_input.embedding_provider,
                model=knowledge_input.embedding_model,
                dimension=knowledge_input.embedding_dimension,
                normalization=knowledge_input.embedding_normalization,
                index_version=1,
            )
            vector_store = await SQLiteVectorStore.open(
                data_root / "knowledge.sqlite3",
                fingerprint=fingerprint,
                limits=knowledge_input.limits,
            )
            retriever = DefaultRetriever(embedding_provider, vector_store)
            rag_service = RagService(retriever)
            knowledge_service = KnowledgeService(
                store=vector_store,
                embedding_provider=embedding_provider,
                staging_root=staging_root,
                fingerprint=fingerprint,
                limits=knowledge_input.limits,
            )
            app.state._knowledge_adapter = _KnowledgeHttpAdapter(
                knowledge_service,
                staging_root=staging_root,
                limits=knowledge_input.limits,
            )
        if knowledge_input.prompts_enabled:
            if data_root is None:
                raise RuntimeError("Validated Prompt input is incomplete")
            prompt_repository = await SQLitePromptRepository.open(
                data_root / "prompts.sqlite3"
            )
            prompt_service = PromptService(prompt_repository)
            app.state._prompt_adapter = _PromptHttpAdapter(prompt_service)
        prompt_builder = PromptBuilder()
        chat_service = ChatService(
            provider,
            prompt_builder,
            rag_service,
            prompt_service=prompt_service,
        )
        tool_registry = ToolRegistry()
        if tools_input.enabled:
            tool_registry.register(
                CurrentDateTimeTool(
                    clock=lambda: datetime.now(UTC),
                    utc_offset_minutes=tools_input.utc_offset_minutes,
                )
            )
            if tools_input.calculator_enabled:
                tool_registry.register(CalculatorTool())
            if web_search_input.enabled:
                if web_search_input.api_key is None:
                    raise RuntimeError("Validated Web Search input is incomplete")
                search_provider = ZhipuSearchProvider(
                    SearchProviderConfig(
                        api_key=web_search_input.api_key,
                        timeout=web_search_input.timeout,
                        max_concurrency=web_search_input.max_concurrency,
                    )
                )
                tool_registry.register(WebSearchTool(search_provider))
        tool_executor = ToolExecutor(tool_registry)
        agent_loop = AgentLoop(
            chat_service,
            tool_executor,
            tool_registry.list_tools(),
            _context_manager=None,
        )
        runtime = DefaultAgentRuntime(
            chat_service,
            tool_executor,
            agent_loop,
            tools_available=tools_input.enabled,
        )
        runtime_adapter = _RuntimeAdapter(runtime)
        http_adapter = _HttpTransportAdapter(
            runtime_adapter,
            tool_names=tuple(
                definition.name for definition in tool_registry.list_tools()
            ),
        )
        app.state._runtime = runtime
        app.state._http_adapter = http_adapter
        if authentication is not None:
            app.state._http_authentication = authentication
        logger.info("Application started")
        yield
    except BaseException:
        if hasattr(app.state, "_http_authentication"):
            del app.state._http_authentication
        if hasattr(app.state, "_http_adapter"):
            del app.state._http_adapter
        if hasattr(app.state, "_runtime"):
            del app.state._runtime
        if hasattr(app.state, "_knowledge_adapter"):
            del app.state._knowledge_adapter
        if hasattr(app.state, "_prompt_adapter"):
            del app.state._prompt_adapter
        await _close_resources(
            prompt_repository,
            knowledge_service,
            vector_store,
            (
                embedding_provider
                if embedding_provider is not None
                else raw_embedding_provider
            ),
            search_provider,
            provider,
            authentication,
            suppress_errors=True,
        )
        raise
    else:
        if hasattr(app.state, "_http_authentication"):
            del app.state._http_authentication
        del app.state._http_adapter
        del app.state._runtime
        if hasattr(app.state, "_knowledge_adapter"):
            del app.state._knowledge_adapter
        if hasattr(app.state, "_prompt_adapter"):
            del app.state._prompt_adapter
        await _close_resources(
            prompt_repository,
            knowledge_service,
            vector_store,
            (
                embedding_provider
                if embedding_provider is not None
                else raw_embedding_provider
            ),
            search_provider,
            provider,
            authentication,
            suppress_errors=False,
        )
    finally:
        logger.info("Application stopped")
