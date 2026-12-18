"""Tests for application configuration."""

import base64
import hashlib
from pathlib import Path

import pytest

from app.core.config import (
    APP_NAME,
    ENVIRONMENT,
    LOG_LEVEL,
    Settings,
    _HostedCompatibleProviderDeploymentInput,
    _load_authentication_deployment_input,
    _load_knowledge_deployment_input,
    _load_provider_deployment_input,
    _load_tools_deployment_input,
    _load_web_search_deployment_input,
    _OllamaProviderDeploymentInput,
    _OpenAIProviderDeploymentInput,
    load_settings,
)
from app.core.exceptions import ConfigurationError


def test_load_settings_uses_defaults() -> None:
    assert load_settings({}) == Settings(
        app_name=APP_NAME,
        environment=ENVIRONMENT,
        log_level=LOG_LEVEL,
    )


def test_load_settings_reads_environment() -> None:
    settings = load_settings({"AOS_ENVIRONMENT": "test", "AOS_LOG_LEVEL": "debug"})

    assert settings.environment == "test"
    assert settings.log_level == "DEBUG"


def test_load_settings_rejects_invalid_log_level() -> None:
    with pytest.raises(ConfigurationError, match="Invalid LOG_LEVEL"):
        load_settings({"AOS_LOG_LEVEL": "verbose"})


def test_tools_deployment_defaults_disabled_without_reading_offset() -> None:
    assert (
        _load_tools_deployment_input(
            {"OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES": "invalid"}
        ).enabled
        is False
    )


@pytest.mark.parametrize("offset", [-840, 0, 480, 840])
def test_tools_deployment_accepts_bounded_offset(offset: int) -> None:
    value = _load_tools_deployment_input(
        {
            "OPENAGENT_TOOLS_ENABLED": "true",
            "OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES": str(offset),
        }
    )

    assert value.enabled is True
    assert value.utc_offset_minutes == offset
    assert value.calculator_enabled is False


def test_tools_deployment_accepts_explicit_calculator_enablement() -> None:
    value = _load_tools_deployment_input(
        {
            "OPENAGENT_TOOLS_ENABLED": "true",
            "OPENAGENT_CALCULATOR_ENABLED": "true",
        }
    )

    assert value.enabled is True
    assert value.calculator_enabled is True


def test_disabled_tools_ignore_calculator_input() -> None:
    value = _load_tools_deployment_input({"OPENAGENT_CALCULATOR_ENABLED": "invalid"})

    assert value.enabled is False
    assert value.calculator_enabled is False


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OPENAGENT_TOOLS_ENABLED", "TRUE"),
        ("OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES", "841"),
        ("OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES", "-841"),
        ("OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES", "+480"),
        ("OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES", "1.5"),
        ("OPENAGENT_CALCULATOR_ENABLED", "TRUE"),
    ],
)
def test_tools_deployment_rejects_invalid_values(name: str, value: str) -> None:
    source = {
        "OPENAGENT_TOOLS_ENABLED": "true",
        "OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES": "0",
        name: value,
    }
    with pytest.raises(ConfigurationError, match="OPENAGENT"):
        _load_tools_deployment_input(source)


def test_web_search_deployment_defaults_disabled_and_ignores_optional_inputs() -> None:
    value = _load_web_search_deployment_input(
        {
            "OPENAGENT_WEB_SEARCH_PROVIDER": "invalid",
            "OPENAGENT_WEB_SEARCH_TIMEOUT": "invalid",
            "OPENAGENT_WEB_SEARCH_MAX_CONCURRENCY": "invalid",
        }
    )

    assert value.enabled is False
    assert value.api_key is None


def test_web_search_deployment_accepts_exact_bounded_profile() -> None:
    secret = "search-secret"
    value = _load_web_search_deployment_input(
        {
            "OPENAGENT_WEB_SEARCH_ENABLED": "true",
            "OPENAGENT_WEB_SEARCH_PROVIDER": "zhipu",
            "OPENAGENT_WEB_SEARCH_API_KEY": secret,
            "OPENAGENT_WEB_SEARCH_TIMEOUT": "12.5",
            "OPENAGENT_WEB_SEARCH_MAX_CONCURRENCY": "3",
        }
    )

    assert value.enabled is True
    assert value.provider == "zhipu"
    assert value.api_key == secret
    assert value.timeout == 12.5
    assert value.max_concurrency == 3
    assert secret not in repr(value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OPENAGENT_WEB_SEARCH_ENABLED", "TRUE"),
        ("OPENAGENT_WEB_SEARCH_PROVIDER", "openai"),
        ("OPENAGENT_WEB_SEARCH_API_KEY", ""),
        ("OPENAGENT_WEB_SEARCH_TIMEOUT", "0"),
        ("OPENAGENT_WEB_SEARCH_TIMEOUT", "61"),
        ("OPENAGENT_WEB_SEARCH_MAX_CONCURRENCY", "0"),
        ("OPENAGENT_WEB_SEARCH_MAX_CONCURRENCY", "9"),
    ],
)
def test_web_search_deployment_rejects_invalid_enabled_values(
    name: str,
    value: str,
) -> None:
    source = {
        "OPENAGENT_WEB_SEARCH_ENABLED": "true",
        "OPENAGENT_WEB_SEARCH_PROVIDER": "zhipu",
        "OPENAGENT_WEB_SEARCH_API_KEY": "secret",
        name: value,
    }

    with pytest.raises(ConfigurationError, match="OPENAGENT_WEB_SEARCH"):
        _load_web_search_deployment_input(source)


def test_load_provider_deployment_input_uses_mvp_profile() -> None:
    credential = "credential-value"

    provider_input = _load_provider_deployment_input(
        {"OPENAGENT_PROVIDER": "openai", "OPENAI_API_KEY": credential}
    )

    assert isinstance(provider_input, _OpenAIProviderDeploymentInput)
    assert provider_input.provider == "openai"
    assert provider_input.api_key == credential
    assert provider_input.base_url == "https://api.openai.com/v1"
    assert provider_input.model == "gpt-5-mini"
    assert provider_input.timeout == 30.0
    assert credential not in repr(provider_input)


def test_openai_profile_ignores_ollama_only_inputs() -> None:
    provider_input = _load_provider_deployment_input(
        {
            "OPENAGENT_PROVIDER": "openai",
            "OPENAI_API_KEY": "credential-value",
            "OPENAGENT_OLLAMA_BASE_URL": "not-a-url",
            "OPENAGENT_OLLAMA_MODEL": "",
            "OPENAGENT_OLLAMA_TIMEOUT": "invalid",
        }
    )

    assert isinstance(provider_input, _OpenAIProviderDeploymentInput)
    assert provider_input.provider == "openai"


def test_openai_profile_uses_configured_model() -> None:
    provider_input = _load_provider_deployment_input(
        {
            "OPENAGENT_PROVIDER": "openai",
            "OPENAI_API_KEY": "credential-value",
            "OPENAGENT_OPENAI_MODEL": "  selected-model-snapshot  ",
        }
    )

    assert isinstance(provider_input, _OpenAIProviderDeploymentInput)
    assert provider_input.model == "selected-model-snapshot"
    assert provider_input.base_url == "https://api.openai.com/v1"
    assert provider_input.timeout == 30.0


@pytest.mark.parametrize(
    "model",
    [
        "",
        "   ",
        "model value",
        "model\x00value",
        "model\nvalue",
        "model\tvalue",
        "model\x7fvalue",
        "model\n",
        "\tmodel",
    ],
)
def test_openai_profile_rejects_invalid_model_without_echoing_input(
    model: str,
) -> None:
    credential = "do-not-include-this-credential"
    with pytest.raises(ConfigurationError, match="OPENAGENT_OPENAI_MODEL") as failure:
        _load_provider_deployment_input(
            {
                "OPENAGENT_PROVIDER": "openai",
                "OPENAI_API_KEY": credential,
                "OPENAGENT_OPENAI_MODEL": model,
            }
        )

    assert credential not in str(failure.value)
    if model.strip():
        assert model not in str(failure.value)


@pytest.mark.parametrize("openai_model", ["", "model\nvalue", "ignored-openai-model"])
def test_other_provider_ignores_openai_model(openai_model: str) -> None:
    provider_input = _load_provider_deployment_input(
        {
            "OPENAGENT_PROVIDER": "deepseek",
            "DEEPSEEK_API_KEY": "deepseek-secret",
            "OPENAGENT_DEEPSEEK_MODEL": "selected-deepseek-model",
            "OPENAGENT_OPENAI_MODEL": openai_model,
        }
    )

    assert provider_input.provider == "deepseek"
    assert provider_input.model == "selected-deepseek-model"


@pytest.mark.parametrize(
    ("selection", "environ", "expected_base_url", "expected_model"),
    [
        (
            "deepseek",
            {
                "DEEPSEEK_API_KEY": "deepseek-secret",
                "OPENAGENT_DEEPSEEK_MODEL": "deepseek-model",
            },
            "https://api.deepseek.com",
            "deepseek-model",
        ),
        (
            "doubao",
            {
                "ARK_API_KEY": "doubao-secret",
                "OPENAGENT_DOUBAO_MODEL": "doubao-model",
            },
            "https://ark.cn-beijing.volces.com/api/v3",
            "doubao-model",
        ),
        (
            "qwen",
            {
                "DASHSCOPE_API_KEY": "qwen-secret",
                "OPENAGENT_QWEN_BASE_URL": (
                    "https://workspace.cn-beijing.maas.aliyuncs.com/"
                    "compatible-mode/v1/"
                ),
                "OPENAGENT_QWEN_MODEL": "qwen-model",
            },
            ("https://workspace.cn-beijing.maas.aliyuncs.com/" "compatible-mode/v1"),
            "qwen-model",
        ),
        (
            "zhipu",
            {
                "ZHIPUAI_API_KEY": "zhipu-secret",
                "OPENAGENT_ZHIPU_MODEL": "glm-model",
            },
            "https://open.bigmodel.cn/api/paas/v4",
            "glm-model",
        ),
    ],
)
def test_load_hosted_compatible_provider_profiles(
    selection: str,
    environ: dict[str, str],
    expected_base_url: str,
    expected_model: str,
) -> None:
    source = {"OPENAGENT_PROVIDER": selection, **environ}

    provider_input = _load_provider_deployment_input(source)

    assert isinstance(provider_input, _HostedCompatibleProviderDeploymentInput)
    assert provider_input.provider == selection
    assert provider_input.base_url == expected_base_url
    assert provider_input.model == expected_model
    assert provider_input.timeout == 30.0
    assert provider_input.api_key.endswith("-secret")
    assert provider_input.api_key not in repr(provider_input)


@pytest.mark.parametrize(
    ("selection", "credential_name", "model_name", "extra"),
    [
        ("deepseek", "DEEPSEEK_API_KEY", "OPENAGENT_DEEPSEEK_MODEL", {}),
        ("doubao", "ARK_API_KEY", "OPENAGENT_DOUBAO_MODEL", {}),
        (
            "qwen",
            "DASHSCOPE_API_KEY",
            "OPENAGENT_QWEN_MODEL",
            {
                "OPENAGENT_QWEN_BASE_URL": (
                    "https://workspace.cn-beijing.maas.aliyuncs.com/"
                    "compatible-mode/v1"
                )
            },
        ),
        ("zhipu", "ZHIPUAI_API_KEY", "OPENAGENT_ZHIPU_MODEL", {}),
    ],
)
def test_hosted_profiles_require_their_own_credential_and_model(
    selection: str,
    credential_name: str,
    model_name: str,
    extra: dict[str, str],
) -> None:
    base = {"OPENAGENT_PROVIDER": selection, model_name: "model", **extra}
    with pytest.raises(ConfigurationError, match=credential_name):
        _load_provider_deployment_input(base)

    base[credential_name] = "secret"
    base[model_name] = "   "
    with pytest.raises(ConfigurationError, match=model_name):
        _load_provider_deployment_input(base)


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "http://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "https://example.com/compatible-mode/v1",
        "https://workspace.cn-beijing.maas.aliyuncs.com/v1",
        ("https://user@workspace.cn-beijing.maas.aliyuncs.com/" "compatible-mode/v1"),
        (
            "https://workspace.cn-beijing.maas.aliyuncs.com/"
            "compatible-mode/v1?mode=unsafe"
        ),
    ],
)
def test_qwen_profile_rejects_unapproved_base_url(base_url: str) -> None:
    with pytest.raises(ConfigurationError, match="OPENAGENT_QWEN_BASE_URL"):
        _load_provider_deployment_input(
            {
                "OPENAGENT_PROVIDER": "qwen",
                "DASHSCOPE_API_KEY": "secret",
                "OPENAGENT_QWEN_BASE_URL": base_url,
                "OPENAGENT_QWEN_MODEL": "qwen-model",
            }
        )


def test_selected_hosted_profile_ignores_other_provider_secrets() -> None:
    provider_input = _load_provider_deployment_input(
        {
            "OPENAGENT_PROVIDER": "deepseek",
            "DEEPSEEK_API_KEY": "selected-secret",
            "OPENAGENT_DEEPSEEK_MODEL": "deepseek-model",
            "ARK_API_KEY": "must-not-be-used",
            "DASHSCOPE_API_KEY": "must-not-be-used",
            "OPENAGENT_QWEN_BASE_URL": "not-a-url",
        }
    )

    assert provider_input.api_key == "selected-secret"
    assert "must-not-be-used" not in repr(provider_input)


@pytest.mark.parametrize("credential", [None, "", "   "])
def test_load_provider_deployment_input_rejects_missing_or_blank_credential(
    credential: str | None,
) -> None:
    environ = {"OPENAGENT_PROVIDER": "openai"}
    if credential is not None:
        environ["OPENAI_API_KEY"] = credential

    with pytest.raises(
        ConfigurationError,
        match="Missing required provider credential input: OPENAI_API_KEY",
    ) as exc_info:
        _load_provider_deployment_input(environ)

    if credential:
        assert credential not in str(exc_info.value)


def test_provider_deployment_input_does_not_change_settings_contract() -> None:
    settings = load_settings({"OPENAI_API_KEY": "credential-value"})

    assert settings == Settings(
        app_name=APP_NAME,
        environment=ENVIRONMENT,
        log_level=LOG_LEVEL,
    )
    assert not hasattr(settings, "api_key")


@pytest.mark.parametrize(
    "selection",
    [
        None,
        "",
        "OPENAI",
        "OLLAMA",
        "DEEPSEEK",
        "DOUBAO",
        "QWEN",
        "ZHIPU",
        " openai",
        "openai ",
        "unknown",
    ],
)
def test_provider_selection_is_required_and_exact(selection: str | None) -> None:
    environ = {} if selection is None else {"OPENAGENT_PROVIDER": selection}

    with pytest.raises(ConfigurationError, match="OPENAGENT_PROVIDER"):
        _load_provider_deployment_input(environ)


def test_load_ollama_provider_deployment_input_has_no_credential() -> None:
    provider_input = _load_provider_deployment_input(
        {
            "OPENAGENT_PROVIDER": "ollama",
            "OPENAGENT_OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
            "OPENAGENT_OLLAMA_MODEL": "local-model",
            "OPENAGENT_OLLAMA_TIMEOUT": "45",
            "OPENAI_API_KEY": "must-not-be-consumed",
        }
    )

    assert isinstance(provider_input, _OllamaProviderDeploymentInput)
    assert provider_input.provider == "ollama"
    assert provider_input.base_url == "http://127.0.0.1:11434/v1"
    assert provider_input.model == "local-model"
    assert provider_input.timeout == 45.0
    assert not hasattr(provider_input, "api_key")
    assert "must-not-be-consumed" not in repr(provider_input)


@pytest.mark.parametrize(
    ("overrides", "input_name"),
    [
        ({"OPENAGENT_OLLAMA_BASE_URL": ""}, "OPENAGENT_OLLAMA_BASE_URL"),
        (
            {"OPENAGENT_OLLAMA_BASE_URL": "not-a-url"},
            "OPENAGENT_OLLAMA_BASE_URL",
        ),
        (
            {"OPENAGENT_OLLAMA_BASE_URL": "http://[::1"},
            "OPENAGENT_OLLAMA_BASE_URL",
        ),
        ({"OPENAGENT_OLLAMA_MODEL": ""}, "OPENAGENT_OLLAMA_MODEL"),
        ({"OPENAGENT_OLLAMA_MODEL": "   "}, "OPENAGENT_OLLAMA_MODEL"),
        ({"OPENAGENT_OLLAMA_TIMEOUT": ""}, "OPENAGENT_OLLAMA_TIMEOUT"),
        ({"OPENAGENT_OLLAMA_TIMEOUT": "zero"}, "OPENAGENT_OLLAMA_TIMEOUT"),
        ({"OPENAGENT_OLLAMA_TIMEOUT": "0"}, "OPENAGENT_OLLAMA_TIMEOUT"),
        ({"OPENAGENT_OLLAMA_TIMEOUT": "-1"}, "OPENAGENT_OLLAMA_TIMEOUT"),
        ({"OPENAGENT_OLLAMA_TIMEOUT": "nan"}, "OPENAGENT_OLLAMA_TIMEOUT"),
        ({"OPENAGENT_OLLAMA_TIMEOUT": "inf"}, "OPENAGENT_OLLAMA_TIMEOUT"),
    ],
)
def test_invalid_ollama_provider_input_fails_startup_validation(
    overrides: dict[str, str],
    input_name: str,
) -> None:
    environ = {
        "OPENAGENT_PROVIDER": "ollama",
        "OPENAGENT_OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
        "OPENAGENT_OLLAMA_MODEL": "local-model",
        "OPENAGENT_OLLAMA_TIMEOUT": "30",
    }
    environ.update(overrides)

    with pytest.raises(ConfigurationError, match=input_name):
        _load_provider_deployment_input(environ)


def _encoded_verifier() -> str:
    credential = base64.urlsafe_b64encode(b"c" * 32).rstrip(b"=").decode()
    digest = hashlib.sha256(credential.encode()).digest()
    return "v1$sha256$" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def test_authentication_is_disabled_by_default() -> None:
    authentication_input = _load_authentication_deployment_input({})

    assert authentication_input.enabled is False
    assert authentication_input.verifier is None
    assert authentication_input.public_origin is None


def test_authentication_enabled_profile_is_validated_and_secret_is_redacted() -> None:
    verifier = _encoded_verifier()
    authentication_input = _load_authentication_deployment_input(
        {
            "OPENAGENT_AUTH_ENABLED": "true",
            "OPENAGENT_AUTH_VERIFIER": verifier,
            "OPENAGENT_PUBLIC_ORIGIN": "http://127.0.0.1:8000",
        }
    )

    assert authentication_input.enabled is True
    assert authentication_input.verifier == verifier
    assert authentication_input.public_origin == "http://127.0.0.1:8000"
    assert verifier not in repr(authentication_input)


@pytest.mark.parametrize(
    ("environ", "input_name"),
    [
        ({"OPENAGENT_AUTH_ENABLED": "TRUE"}, "OPENAGENT_AUTH_ENABLED"),
        ({"OPENAGENT_AUTH_ENABLED": "true"}, "OPENAGENT_AUTH_VERIFIER"),
        (
            {
                "OPENAGENT_AUTH_ENABLED": "true",
                "OPENAGENT_AUTH_VERIFIER": "invalid-secret-sentinel",
            },
            "OPENAGENT_AUTH_VERIFIER",
        ),
        (
            {
                "OPENAGENT_AUTH_ENABLED": "true",
                "OPENAGENT_AUTH_VERIFIER": _encoded_verifier(),
            },
            "OPENAGENT_PUBLIC_ORIGIN",
        ),
    ],
)
def test_invalid_enabled_authentication_input_fails_without_secret_disclosure(
    environ: dict[str, str],
    input_name: str,
) -> None:
    with pytest.raises(ConfigurationError, match=input_name) as exc_info:
        _load_authentication_deployment_input(environ)

    assert "invalid-secret-sentinel" not in str(exc_info.value)


def test_knowledge_profile_is_disabled_without_embedding_inputs() -> None:
    deployment = _load_knowledge_deployment_input({})

    assert deployment.enabled is False
    assert deployment.prompts_enabled is False
    assert deployment.data_dir == Path("./data")
    assert deployment.embedding_provider is None


def test_openai_knowledge_profile_loads_independent_bounded_inputs() -> None:
    secret = "embedding-secret"
    deployment = _load_knowledge_deployment_input(
        {
            "OPENAGENT_KNOWLEDGE_ENABLED": "true",
            "OPENAGENT_DATA_DIR": "data folder/知识库",
            "OPENAGENT_EMBEDDING_PROVIDER": "openai",
            "OPENAGENT_EMBEDDING_BASE_URL": "https://embeddings.example/v1",
            "OPENAGENT_EMBEDDING_MODEL": "embed-model",
            "OPENAGENT_EMBEDDING_API_KEY": secret,
            "OPENAGENT_EMBEDDING_DIMENSION": "3",
            "OPENAGENT_EMBEDDING_NORMALIZATION": "l2",
            "OPENAGENT_MAX_DOCUMENTS": "7",
            "OPENAGENT_MAX_TOP_K": "4",
        }
    )

    assert deployment.enabled is True
    assert deployment.data_dir == Path("data folder/知识库")
    assert deployment.embedding_provider == "openai"
    assert deployment.embedding_dimension == 3
    assert deployment.embedding_normalization == "l2"
    assert deployment.limits.max_documents == 7
    assert deployment.limits.max_top_k == 4
    assert deployment.embedding_api_key == secret
    assert secret not in repr(deployment)


def test_ollama_embedding_profile_does_not_consume_api_key() -> None:
    deployment = _load_knowledge_deployment_input(
        {
            "OPENAGENT_KNOWLEDGE_ENABLED": "true",
            "OPENAGENT_EMBEDDING_PROVIDER": "ollama",
            "OPENAGENT_EMBEDDING_BASE_URL": "http://127.0.0.1:11434",
            "OPENAGENT_EMBEDDING_MODEL": "nomic-embed-text",
            "OPENAGENT_EMBEDDING_DIMENSION": "768",
            "OPENAGENT_EMBEDDING_API_KEY": "must-not-be-used",
        }
    )

    assert deployment.embedding_provider == "ollama"
    assert deployment.embedding_api_key is None
    assert "must-not-be-used" not in repr(deployment)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OPENAGENT_KNOWLEDGE_ENABLED", "TRUE"),
        ("OPENAGENT_EMBEDDING_PROVIDER", "unknown"),
        ("OPENAGENT_EMBEDDING_BASE_URL", "not-a-url"),
        ("OPENAGENT_EMBEDDING_DIMENSION", "0"),
        ("OPENAGENT_EMBEDDING_DIMENSION", "8193"),
        ("OPENAGENT_EMBEDDING_BATCH_SIZE", "0"),
        ("OPENAGENT_EMBEDDING_MAX_CONCURRENCY", "17"),
        ("OPENAGENT_MAX_DOCUMENTS", "10001"),
        ("OPENAGENT_MAX_TOP_K", "51"),
        ("OPENAGENT_MAX_UPLOAD_BYTES", "104857601"),
    ],
)
def test_invalid_knowledge_inputs_fail_with_safe_name(name: str, value: str) -> None:
    environ = {
        "OPENAGENT_KNOWLEDGE_ENABLED": "true",
        "OPENAGENT_EMBEDDING_PROVIDER": "openai",
        "OPENAGENT_EMBEDDING_BASE_URL": "https://example.com/v1",
        "OPENAGENT_EMBEDDING_MODEL": "model",
        "OPENAGENT_EMBEDDING_API_KEY": "secret",
        "OPENAGENT_EMBEDDING_DIMENSION": "2",
    }
    environ[name] = value
    with pytest.raises(ConfigurationError, match=name):
        _load_knowledge_deployment_input(environ)
