"""Tests for application lifespan management."""

import base64
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pytest

import app.core.lifespan as lifespan_module
from app.core.config import (
    Settings,
    _AuthenticationDeploymentInput,
    _HostedCompatibleProviderDeploymentInput,
    _KnowledgeDeploymentInput,
    _OllamaProviderDeploymentInput,
    _OpenAIProviderDeploymentInput,
    _ProviderDeploymentInput,
    _ToolsDeploymentInput,
    _WebSearchDeploymentInput,
)
from app.core.exceptions import ConfigurationError
from app.core.logging import LOGGER_NAME
from app.embeddings import EmbeddingRequest, EmbeddingResponse
from app.knowledge import KnowledgeLimits
from app.main import app
from app.providers import ProviderConfig
from app.providers.models import _NoCredentialProviderConfig
from app.runtime import DefaultAgentRuntime
from app.transport.http.adapter import _HttpTransportAdapter


@pytest.fixture(autouse=True)
def _isolate_application_logger() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    yield
    logger.handlers.clear()


@dataclass
class _ProviderProbe:
    close_calls: int = 0
    close_error: BaseException | None = None

    async def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


@dataclass
class _EmbeddingProbe:
    close_calls: int = 0

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse([[1.0, 0.0] for _ in request.texts])

    async def close(self) -> None:
        self.close_calls += 1


@dataclass
class _SearchProviderProbe:
    close_calls: int = 0

    async def search(self, request):
        return ()

    async def close(self) -> None:
        self.close_calls += 1


def _provider_input() -> _OpenAIProviderDeploymentInput:
    return _OpenAIProviderDeploymentInput(
        provider="openai",
        api_key="credential-value",
        base_url="https://api.openai.com/v1",
        model="gpt-5-mini",
        timeout=30.0,
    )


def _ollama_provider_input() -> _OllamaProviderDeploymentInput:
    return _OllamaProviderDeploymentInput(
        provider="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="local-model",
        timeout=30.0,
    )


def _hosted_provider_input(
    provider: str = "deepseek",
) -> _HostedCompatibleProviderDeploymentInput:
    return _HostedCompatibleProviderDeploymentInput(
        provider=provider,  # type: ignore[arg-type]
        api_key="hosted-secret",
        base_url="https://hosted.example/v1",
        model="hosted-model",
        timeout=30.0,
    )


def _authentication_input() -> _AuthenticationDeploymentInput:
    credential = base64.urlsafe_b64encode(b"c" * 32).rstrip(b"=").decode()
    digest = hashlib.sha256(credential.encode()).digest()
    encoded_digest = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return _AuthenticationDeploymentInput(
        enabled=True,
        verifier=f"v1$sha256${encoded_digest}",
        public_origin="http://127.0.0.1:8000",
    )


def _patch_provider_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_ProviderProbe, list[ProviderConfig]]:
    provider = _ProviderProbe()
    configs: list[ProviderConfig] = []

    def create_provider(config: ProviderConfig) -> _ProviderProbe:
        configs.append(config)
        return provider

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_provider)
    return provider, configs


@pytest.mark.anyio
async def test_lifespan_sets_settings_and_logs_startup_and_shutdown(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, configs = _patch_provider_composition(monkeypatch)
    try:
        async with app.router.lifespan_context(app):
            assert isinstance(app.state.settings, Settings)
            runtime = app.state._runtime
            assert isinstance(runtime, DefaultAgentRuntime)
            assert isinstance(app.state._http_adapter, _HttpTransportAdapter)
            assert not hasattr(app.state, "provider")
            assert not hasattr(app.state, "chat_service")
            assert not hasattr(app.state, "agent_loop")
            assert not hasattr(app.state, "tool_executor")

            chat_service = runtime._chat_service
            tool_executor = runtime._tool_executor
            agent_loop = runtime._agent_loop
            assert chat_service._provider is provider
            assert runtime._tool_executor is tool_executor
            assert agent_loop is not None
            assert agent_loop._chat_service is chat_service
            assert agent_loop._tool_executor is tool_executor
            assert agent_loop._context_manager is None
            assert agent_loop._tools == ()
            assert tool_executor is not None
            assert tool_executor._registry.list_tools() == ()

        captured = capsys.readouterr()
        assert captured.err.count("Application started") == 1
        assert captured.err.count("Application stopped") == 1
        assert len(configs) == 1
        assert configs[0].base_url == "https://api.openai.com/v1"
        assert configs[0].model == "gpt-5-mini"
        assert configs[0].timeout == 30.0
        assert provider.close_calls == 1
        assert not hasattr(app.state, "_http_adapter")
        assert not hasattr(app.state, "_runtime")
    finally:
        logging.getLogger(LOGGER_NAME).handlers.clear()


@pytest.mark.anyio
async def test_lifespan_uses_model_from_deployment_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ProviderProbe()
    configs: list[ProviderConfig] = []

    def create_provider(config: ProviderConfig) -> _ProviderProbe:
        configs.append(config)
        return provider

    for key in (
        "OPENAGENT_AUTH_ENABLED",
        "OPENAGENT_TOOLS_ENABLED",
        "OPENAGENT_WEB_SEARCH_ENABLED",
        "OPENAGENT_KNOWLEDGE_ENABLED",
        "OPENAGENT_PROMPTS_ENABLED",
    ):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("OPENAGENT_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-lifespan-credential")
    monkeypatch.setenv("OPENAGENT_OPENAI_MODEL", " selected-model-snapshot ")
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_provider)

    async with app.router.lifespan_context(app):
        assert len(configs) == 1
        assert configs[0].model == "selected-model-snapshot"
        assert configs[0].base_url == "https://api.openai.com/v1"
        assert app.state._runtime._chat_service._provider is provider

    assert provider.close_calls == 1
    assert not hasattr(app.state, "_runtime")


@pytest.mark.anyio
async def test_lifespan_composes_no_credential_ollama_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ProviderProbe()
    configs: list[_NoCredentialProviderConfig] = []
    openai_constructed = False

    def create_ollama_provider(
        config: _NoCredentialProviderConfig,
    ) -> _ProviderProbe:
        configs.append(config)
        return provider

    def create_openai_provider(config: ProviderConfig) -> _ProviderProbe:
        nonlocal openai_constructed
        openai_constructed = True
        return _ProviderProbe()

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _ollama_provider_input,
    )
    monkeypatch.setattr(lifespan_module, "OllamaProvider", create_ollama_provider)
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_openai_provider)

    async with app.router.lifespan_context(app):
        runtime = app.state._runtime
        assert runtime._chat_service._provider is provider
        assert not hasattr(app.state, "provider")

    assert openai_constructed is False
    assert len(configs) == 1
    assert configs[0].base_url == "http://127.0.0.1:11434/v1"
    assert configs[0].model == "local-model"
    assert configs[0].timeout == 30.0
    assert configs[0].tool_capability == "unsupported"
    assert not hasattr(configs[0], "api_key")
    assert provider.close_calls == 1
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")


@pytest.mark.anyio
@pytest.mark.parametrize("selection", ["deepseek", "doubao", "qwen", "zhipu"])
async def test_lifespan_composes_hosted_compatible_provider(
    selection: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ProviderProbe()
    configs: list[ProviderConfig] = []
    openai_constructed = False

    def create_hosted_provider(config: ProviderConfig) -> _ProviderProbe:
        configs.append(config)
        return provider

    def create_openai_provider(config: ProviderConfig) -> _ProviderProbe:
        nonlocal openai_constructed
        openai_constructed = True
        return _ProviderProbe()

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        lambda: _hosted_provider_input(selection),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_HostedCompatibleProvider",
        create_hosted_provider,
    )
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_openai_provider)

    async with app.router.lifespan_context(app):
        assert app.state._runtime._chat_service._provider is provider

    assert openai_constructed is False
    assert len(configs) == 1
    assert configs[0].api_key == "hosted-secret"
    assert configs[0].base_url == "https://hosted.example/v1"
    assert configs[0].model == "hosted-model"
    assert configs[0].timeout == 30.0
    assert provider.close_calls == 1


@pytest.mark.anyio
async def test_lifespan_composes_approved_tool_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ProviderProbe()
    capabilities: list[str] = []

    def create_hosted_provider(
        config: ProviderConfig, *, tool_capability: str
    ) -> _ProviderProbe:
        capabilities.append(tool_capability)
        return provider

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        lambda: _HostedCompatibleProviderDeploymentInput(
            provider="zhipu",
            api_key="secret",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            model="glm-5.3",
            timeout=30.0,
        ),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_tools_deployment_input",
        lambda: _ToolsDeploymentInput(
            enabled=True,
            utc_offset_minutes=480,
            calculator_enabled=True,
        ),
    )
    monkeypatch.setattr(
        lifespan_module, "_HostedCompatibleProvider", create_hosted_provider
    )

    async with app.router.lifespan_context(app):
        runtime = app.state._runtime
        assert runtime._tools_available is True
        assert [tool.name for tool in runtime._agent_loop._tools] == [
            "calculate",
            "get_current_datetime",
        ]
        assert app.state._http_adapter.capabilities().tools.names == [
            "calculate",
            "get_current_datetime",
        ]

    assert capabilities == ["supported"]


@pytest.mark.anyio
async def test_lifespan_composes_and_closes_approved_web_search_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ProviderProbe()
    search_provider = _SearchProviderProbe()
    search_configs = []

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        lambda: _HostedCompatibleProviderDeploymentInput(
            provider="zhipu",
            api_key="generation-secret",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            model="glm-5.3",
            timeout=30.0,
        ),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_tools_deployment_input",
        lambda: _ToolsDeploymentInput(enabled=True),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_web_search_deployment_input",
        lambda: _WebSearchDeploymentInput(
            enabled=True,
            provider="zhipu",
            api_key="search-secret",
            timeout=12.0,
            max_concurrency=3,
        ),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_HostedCompatibleProvider",
        lambda config, *, tool_capability: provider,
    )

    def create_search_provider(config):
        search_configs.append(config)
        return search_provider

    monkeypatch.setattr(
        lifespan_module,
        "ZhipuSearchProvider",
        create_search_provider,
    )

    async with app.router.lifespan_context(app):
        assert app.state._http_adapter.capabilities().tools.names == [
            "get_current_datetime",
            "search_public_web",
        ]

    assert len(search_configs) == 1
    assert search_configs[0].api_key == "search-secret"
    assert search_configs[0].timeout == 12.0
    assert search_configs[0].max_concurrency == 3
    assert "search-secret" not in repr(search_configs[0])
    assert search_provider.close_calls == 1
    assert provider.close_calls == 1


@pytest.mark.anyio
async def test_lifespan_rejects_web_search_without_approved_tool_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_tools_deployment_input",
        lambda: _ToolsDeploymentInput(enabled=False),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_web_search_deployment_input",
        lambda: _WebSearchDeploymentInput(
            enabled=True,
            provider="zhipu",
            api_key="search-secret",
        ),
    )

    with pytest.raises(ConfigurationError, match="Web Search profile"):
        async with app.router.lifespan_context(app):
            pass


@pytest.mark.anyio
async def test_lifespan_rejects_tools_for_unapproved_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_tools_deployment_input",
        lambda: _ToolsDeploymentInput(enabled=True, utc_offset_minutes=0),
    )

    with pytest.raises(ConfigurationError, match="tool profile"):
        async with app.router.lifespan_context(app):
            pass


@pytest.mark.anyio
async def test_lifespan_startup_failure_propagates_before_yield(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_load_settings() -> Settings:
        raise RuntimeError("startup failed")

    monkeypatch.setattr(lifespan_module, "load_settings", fail_to_load_settings)
    entered = False

    with pytest.raises(RuntimeError, match="startup failed"):
        async with app.router.lifespan_context(app):
            entered = True

    assert entered is False
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")


@pytest.mark.anyio
async def test_lifespan_missing_credential_fails_before_provider_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_constructed = False

    def fail_to_load_provider_input() -> _ProviderDeploymentInput:
        raise ConfigurationError(
            "Missing required provider credential input: OPENAI_API_KEY"
        )

    def create_provider(config: ProviderConfig) -> _ProviderProbe:
        nonlocal provider_constructed
        provider_constructed = True
        return _ProviderProbe()

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        fail_to_load_provider_input,
    )
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_provider)

    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan yielded after invalid provider input")

    assert provider_constructed is False
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")
    assert not hasattr(app.state, "provider")


@pytest.mark.anyio
async def test_invalid_authentication_input_fails_before_provider_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_constructed = False

    def fail_to_load_authentication_input() -> _AuthenticationDeploymentInput:
        raise ConfigurationError(
            "Missing required authentication input: OPENAGENT_AUTH_VERIFIER"
        )

    def create_provider(config: ProviderConfig) -> _ProviderProbe:
        nonlocal provider_constructed
        provider_constructed = True
        return _ProviderProbe()

    monkeypatch.setattr(
        lifespan_module,
        "_load_authentication_deployment_input",
        fail_to_load_authentication_input,
    )
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_provider)

    with pytest.raises(ConfigurationError, match="OPENAGENT_AUTH_VERIFIER"):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan yielded after invalid authentication input")

    assert provider_constructed is False
    assert not hasattr(app.state, "_http_authentication")
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")


@pytest.mark.anyio
async def test_lifespan_owns_authentication_resource_and_clears_it_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, _ = _patch_provider_composition(monkeypatch)
    monkeypatch.setattr(
        lifespan_module,
        "_load_authentication_deployment_input",
        _authentication_input,
    )

    async with app.router.lifespan_context(app):
        authentication = app.state._http_authentication
        reference = await authentication._service.establish(
            base64.urlsafe_b64encode(b"c" * 32).rstrip(b"=").decode()
        )
        assert reference is not None
        assert await authentication._service.is_active(reference)

    assert provider.close_calls == 1
    assert not hasattr(app.state, "_http_authentication")
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")
    assert not await authentication._service.is_active(reference)


@pytest.mark.anyio
async def test_lifespan_provider_construction_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )

    def fail_to_create_provider(config: ProviderConfig) -> _ProviderProbe:
        raise RuntimeError("provider construction failed")

    monkeypatch.setattr(lifespan_module, "OpenAIProvider", fail_to_create_provider)

    with pytest.raises(RuntimeError, match="provider construction failed"):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan yielded after provider construction failure")

    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")
    assert not hasattr(app.state, "provider")


@pytest.mark.anyio
async def test_lifespan_runtime_construction_failure_closes_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, _ = _patch_provider_composition(monkeypatch)

    def fail_to_create_runtime(*args: object, **kwargs: object) -> DefaultAgentRuntime:
        raise RuntimeError("runtime construction failed")

    monkeypatch.setattr(
        lifespan_module,
        "DefaultAgentRuntime",
        fail_to_create_runtime,
    )

    with pytest.raises(RuntimeError, match="runtime construction failed"):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan yielded after runtime construction failure")

    assert provider.close_calls == 1
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")
    assert not hasattr(app.state, "provider")


@pytest.mark.anyio
async def test_lifespan_closes_provider_when_later_startup_step_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, _ = _patch_provider_composition(monkeypatch)

    def fail_to_log_startup(message: str) -> None:
        if message == "Application started":
            raise RuntimeError("later startup step failed")

    monkeypatch.setattr(lifespan_module.logger, "info", fail_to_log_startup)

    with pytest.raises(RuntimeError, match="later startup step failed"):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan yielded after a later startup failure")

    assert provider.close_calls == 1
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")


@pytest.mark.anyio
async def test_lifespan_cleanup_failure_does_not_replace_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ProviderProbe(close_error=RuntimeError("cleanup failed"))

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )
    monkeypatch.setattr(
        lifespan_module,
        "OpenAIProvider",
        lambda config: provider,
    )

    def fail_to_log_startup(message: str) -> None:
        if message == "Application started":
            raise RuntimeError("original startup failure")

    monkeypatch.setattr(lifespan_module.logger, "info", fail_to_log_startup)

    with pytest.raises(RuntimeError, match="original startup failure"):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan yielded after a later startup failure")

    assert provider.close_calls == 1
    assert not hasattr(app.state, "_http_adapter")
    assert not hasattr(app.state, "_runtime")


@pytest.mark.anyio
async def test_repeated_lifespan_contexts_shutdown_once_each(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers: list[_ProviderProbe] = []

    def create_provider(config: ProviderConfig) -> _ProviderProbe:
        provider = _ProviderProbe()
        providers.append(provider)
        return provider

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", create_provider)

    try:
        for _ in range(2):
            async with app.router.lifespan_context(app):
                assert isinstance(app.state._runtime, DefaultAgentRuntime)
                assert isinstance(app.state._http_adapter, _HttpTransportAdapter)
                assert not hasattr(app.state, "provider")
            assert not hasattr(app.state, "_http_adapter")
            assert not hasattr(app.state, "_runtime")

        captured = capsys.readouterr()
        assert captured.err.count("Application started") == 2
        assert captured.err.count("Application stopped") == 2
        assert len(providers) == 2
        assert [provider.close_calls for provider in providers] == [1, 1]
    finally:
        logging.getLogger(LOGGER_NAME).handlers.clear()


@pytest.mark.anyio
async def test_lifespan_composes_one_shared_knowledge_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generation, _ = _patch_provider_composition(monkeypatch)
    embedding = _EmbeddingProbe()
    deployment = _KnowledgeDeploymentInput(
        enabled=True,
        prompts_enabled=False,
        data_dir=tmp_path / "data folder" / "knowledge",
        embedding_provider="openai",
        embedding_base_url="https://embeddings.example/v1",
        embedding_model="embed-model",
        embedding_api_key="embedding-secret",
        embedding_dimension=2,
        limits=KnowledgeLimits(),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_knowledge_deployment_input",
        lambda: deployment,
    )
    monkeypatch.setattr(
        lifespan_module,
        "OpenAIEmbeddingProvider",
        lambda config: embedding,
    )

    async with app.router.lifespan_context(app):
        assert app.state._knowledge_adapter is not None
        service = app.state._knowledge_adapter._service
        runtime = app.state._runtime
        rag = runtime._chat_service._rag_service
        assert rag is not None
        assert rag._retriever._vector_store is service._store
        assert rag._retriever._embedding_provider is service._embedding_provider
        assert (deployment.data_dir / "knowledge.sqlite3").exists()

    assert generation.close_calls == 1
    assert embedding.close_calls == 1
    assert not hasattr(app.state, "_knowledge_adapter")


@pytest.mark.anyio
async def test_lifespan_composes_prompt_repository_without_knowledge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_provider_composition(monkeypatch)
    deployment = _KnowledgeDeploymentInput(
        enabled=False,
        prompts_enabled=True,
        data_dir=tmp_path / "prompt data",
        limits=KnowledgeLimits(),
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_knowledge_deployment_input",
        lambda: deployment,
    )

    async with app.router.lifespan_context(app):
        assert app.state._prompt_adapter is not None
        assert (
            app.state._runtime._chat_service._prompt_service
            is app.state._prompt_adapter._service
        )
        assert (deployment.data_dir / "prompts.sqlite3").exists()
        assert not hasattr(app.state, "_knowledge_adapter")

    assert not hasattr(app.state, "_prompt_adapter")


@pytest.mark.anyio
async def test_normal_shutdown_closes_later_resources_after_cleanup_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_order: list[str] = []

    class _CloseProbe:
        def __init__(self, name: str, error: BaseException | None = None) -> None:
            self.name = name
            self.error = error
            self.close_calls = 0

        async def close(self) -> None:
            self.close_calls += 1
            close_order.append(self.name)
            if self.error is not None:
                raise self.error

    class _EmbeddingCloseProbe(_CloseProbe):
        async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            return EmbeddingResponse([[1.0, 0.0] for _ in request.texts])

    prompt_repository = _CloseProbe("prompt", RuntimeError("first cleanup failure"))
    vector_store = _CloseProbe("store", RuntimeError("second cleanup failure"))
    embedding = _EmbeddingCloseProbe("embedding")
    provider = _CloseProbe("provider")
    deployment = _KnowledgeDeploymentInput(
        enabled=True,
        prompts_enabled=True,
        data_dir=tmp_path / "shutdown data",
        embedding_provider="openai",
        embedding_base_url="https://embeddings.example/v1",
        embedding_model="embed-model",
        embedding_api_key="embedding-secret",
        embedding_dimension=2,
        limits=KnowledgeLimits(),
    )

    class _VectorStoreFactory:
        @classmethod
        async def open(cls, *args, **kwargs):
            return vector_store

    class _PromptRepositoryFactory:
        @classmethod
        async def open(cls, *args, **kwargs):
            return prompt_repository

    monkeypatch.setattr(
        lifespan_module,
        "_load_provider_deployment_input",
        _provider_input,
    )
    monkeypatch.setattr(
        lifespan_module,
        "_load_knowledge_deployment_input",
        lambda: deployment,
    )
    monkeypatch.setattr(lifespan_module, "OpenAIProvider", lambda config: provider)
    monkeypatch.setattr(
        lifespan_module, "OpenAIEmbeddingProvider", lambda config: embedding
    )
    monkeypatch.setattr(lifespan_module, "SQLiteVectorStore", _VectorStoreFactory)
    monkeypatch.setattr(
        lifespan_module, "SQLitePromptRepository", _PromptRepositoryFactory
    )

    with pytest.raises(RuntimeError, match="first cleanup failure"):
        async with app.router.lifespan_context(app):
            assert app.state._knowledge_adapter is not None
            assert app.state._prompt_adapter is not None

    assert prompt_repository.close_calls == 1
    assert vector_store.close_calls == 1
    assert embedding.close_calls == 1
    assert provider.close_calls == 1
    assert close_order == ["prompt", "store", "embedding", "provider"]
    assert not hasattr(app.state, "_knowledge_adapter")
    assert not hasattr(app.state, "_prompt_adapter")
