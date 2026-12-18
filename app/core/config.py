"""Application configuration loaded from environment variables."""

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from app.authentication import _OriginPolicy, _validate_verifier_format
from app.core.exceptions import ConfigurationError
from app.knowledge import KnowledgeLimits

APP_NAME = "AOS API"
ENVIRONMENT = "development"
LOG_LEVEL = "INFO"

_OPENAI_API_KEY = "OPENAI_API_KEY"
_OPENAI_BASE_URL = "https://api.openai.com/v1"
_OPENAI_MODEL = "gpt-5-mini"
_OPENAI_MODEL_INPUT = "OPENAGENT_OPENAI_MODEL"
_OPENAI_TIMEOUT = 30.0
_HOSTED_PROVIDER_TIMEOUT = 30.0
_DEEPSEEK_API_KEY = "DEEPSEEK_API_KEY"
_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_DEEPSEEK_MODEL = "OPENAGENT_DEEPSEEK_MODEL"
_DOUBAO_API_KEY = "ARK_API_KEY"
_DOUBAO_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
_DOUBAO_MODEL = "OPENAGENT_DOUBAO_MODEL"
_QWEN_API_KEY = "DASHSCOPE_API_KEY"
_QWEN_BASE_URL = "OPENAGENT_QWEN_BASE_URL"
_QWEN_MODEL = "OPENAGENT_QWEN_MODEL"
_ZHIPU_API_KEY = "ZHIPUAI_API_KEY"
_ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
_ZHIPU_MODEL = "OPENAGENT_ZHIPU_MODEL"
_PROVIDER_SELECTION = "OPENAGENT_PROVIDER"
_OLLAMA_BASE_URL = "OPENAGENT_OLLAMA_BASE_URL"
_OLLAMA_MODEL = "OPENAGENT_OLLAMA_MODEL"
_OLLAMA_TIMEOUT = "OPENAGENT_OLLAMA_TIMEOUT"
_AUTH_ENABLED = "OPENAGENT_AUTH_ENABLED"
_AUTH_VERIFIER = "OPENAGENT_AUTH_VERIFIER"
_PUBLIC_ORIGIN = "OPENAGENT_PUBLIC_ORIGIN"
_KNOWLEDGE_ENABLED = "OPENAGENT_KNOWLEDGE_ENABLED"
_PROMPTS_ENABLED = "OPENAGENT_PROMPTS_ENABLED"
_TOOLS_ENABLED = "OPENAGENT_TOOLS_ENABLED"
_TOOL_TIME_UTC_OFFSET_MINUTES = "OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES"
_CALCULATOR_ENABLED = "OPENAGENT_CALCULATOR_ENABLED"
_WEB_SEARCH_ENABLED = "OPENAGENT_WEB_SEARCH_ENABLED"
_WEB_SEARCH_PROVIDER = "OPENAGENT_WEB_SEARCH_PROVIDER"
_WEB_SEARCH_API_KEY = "OPENAGENT_WEB_SEARCH_API_KEY"
_WEB_SEARCH_TIMEOUT = "OPENAGENT_WEB_SEARCH_TIMEOUT"
_WEB_SEARCH_MAX_CONCURRENCY = "OPENAGENT_WEB_SEARCH_MAX_CONCURRENCY"


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    app_name: str
    environment: str
    log_level: str


@dataclass(frozen=True)
class _OpenAIProviderDeploymentInput:
    """Contain validated Internal inputs for the hosted OpenAI profile."""

    provider: Literal["openai"]
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout: float


@dataclass(frozen=True)
class _OllamaProviderDeploymentInput:
    """Contain validated Internal inputs for the no-credential Ollama profile."""

    provider: Literal["ollama"]
    base_url: str
    model: str
    timeout: float


_HostedProviderName = Literal["deepseek", "doubao", "qwen", "zhipu"]
_ProviderName = Literal[
    "openai",
    "ollama",
    "deepseek",
    "doubao",
    "qwen",
    "zhipu",
]


@dataclass(frozen=True)
class _HostedCompatibleProviderDeploymentInput:
    """Contain validated inputs for a credential-required hosted profile."""

    provider: _HostedProviderName
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout: float


_ProviderDeploymentInput = (
    _OpenAIProviderDeploymentInput
    | _HostedCompatibleProviderDeploymentInput
    | _OllamaProviderDeploymentInput
)


@dataclass(frozen=True)
class _ProviderCapabilityProfile:
    """Describe declared capabilities of one validated deployment selection."""

    provider: _ProviderName
    protocol: Literal["chat_completions"]
    generation: Literal["supported"]
    tools: Literal["supported", "unsupported"]
    streaming: Literal["unsupported"]
    embeddings: Literal["separate_profile"]
    credential: Literal["required", "none"]


@dataclass(frozen=True)
class _AuthenticationDeploymentInput:
    """Validated private Authentication deployment inputs."""

    enabled: bool
    verifier: str | None = field(default=None, repr=False)
    public_origin: str | None = None


@dataclass(frozen=True)
class _KnowledgeDeploymentInput:
    """Validated bounded inputs for knowledge and Prompt persistence."""

    enabled: bool
    prompts_enabled: bool
    data_dir: Path
    embedding_provider: Literal["openai", "ollama"] | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None
    embedding_api_key: str | None = field(default=None, repr=False)
    embedding_timeout: float = 30.0
    embedding_batch_size: int = 64
    embedding_max_concurrency: int = 4
    embedding_dimension: int = 1
    embedding_normalization: Literal["none", "l2"] = "none"
    limits: KnowledgeLimits = field(default_factory=KnowledgeLimits)


@dataclass(frozen=True)
class _ToolsDeploymentInput:
    """Validated deployment inputs for the bounded production tool profile."""

    enabled: bool
    utc_offset_minutes: int = 0
    calculator_enabled: bool = False


@dataclass(frozen=True)
class _WebSearchDeploymentInput:
    """Validated inputs for the single approved public Web Search profile."""

    enabled: bool
    provider: Literal["zhipu"] | None = None
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 15.0
    max_concurrency: int = 2


def _load_web_search_deployment_input(
    environ: Mapping[str, str] | None = None,
) -> _WebSearchDeploymentInput:
    """Load Web Search only when the complete fixed profile is enabled."""
    source = os.environ if environ is None else environ
    enabled = _strict_bool(source, _WEB_SEARCH_ENABLED, default="false")
    if not enabled:
        return _WebSearchDeploymentInput(enabled=False)
    if source.get(_WEB_SEARCH_PROVIDER, "zhipu") != "zhipu":
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_WEB_SEARCH_PROVIDER"
        )
    api_key = source.get(_WEB_SEARCH_API_KEY, "").strip()
    if not api_key:
        raise ConfigurationError(
            "Missing required deployment input: OPENAGENT_WEB_SEARCH_API_KEY"
        )
    timeout = _strict_float(source, _WEB_SEARCH_TIMEOUT, default="15")
    if timeout > 60:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_WEB_SEARCH_TIMEOUT"
        )
    concurrency = _strict_int(
        source,
        _WEB_SEARCH_MAX_CONCURRENCY,
        default=2,
        maximum=8,
    )
    return _WebSearchDeploymentInput(
        enabled=True,
        provider="zhipu",
        api_key=api_key,
        timeout=timeout,
        max_concurrency=concurrency,
    )


def _load_tools_deployment_input(
    environ: Mapping[str, str] | None = None,
) -> _ToolsDeploymentInput:
    """Load strict tool enablement and the fixed time offset."""
    source = os.environ if environ is None else environ
    enabled_value = source.get(_TOOLS_ENABLED, "false")
    if enabled_value not in {"true", "false"}:
        raise ConfigurationError("Invalid deployment input: OPENAGENT_TOOLS_ENABLED")
    if enabled_value == "false":
        return _ToolsDeploymentInput(enabled=False)
    calculator_enabled = _strict_bool(
        source,
        _CALCULATOR_ENABLED,
        default="false",
    )
    raw_offset = source.get(_TOOL_TIME_UTC_OFFSET_MINUTES, "0")
    if (
        not raw_offset
        or (
            raw_offset.startswith("-")
            and (len(raw_offset) == 1 or not raw_offset[1:].isdigit())
        )
        or (not raw_offset.startswith("-") and not raw_offset.isdigit())
    ):
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES"
        )
    try:
        offset = int(raw_offset, 10)
    except ValueError as error:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES"
        ) from error
    if not -840 <= offset <= 840:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES"
        )
    return _ToolsDeploymentInput(
        enabled=True,
        utc_offset_minutes=offset,
        calculator_enabled=calculator_enabled,
    )


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Load and validate application settings."""
    source = os.environ if environ is None else environ
    environment = source.get("AOS_ENVIRONMENT", ENVIRONMENT).strip()
    log_level = source.get("AOS_LOG_LEVEL", LOG_LEVEL).strip().upper()

    if log_level not in logging.getLevelNamesMapping():
        raise ConfigurationError(f"Invalid LOG_LEVEL: {log_level!r}")

    return Settings(
        app_name=APP_NAME,
        environment=environment,
        log_level=log_level,
    )


def _load_provider_deployment_input(
    environ: Mapping[str, str] | None = None,
) -> _ProviderDeploymentInput:
    """Load the explicitly selected bounded Provider deployment profile."""
    source = os.environ if environ is None else environ
    provider = source.get(_PROVIDER_SELECTION)
    if provider not in {
        "openai",
        "ollama",
        "deepseek",
        "doubao",
        "qwen",
        "zhipu",
    }:
        raise ConfigurationError("Invalid provider selection: OPENAGENT_PROVIDER")

    if provider == "ollama":
        return _load_ollama_provider_deployment_input(source)
    if provider == "deepseek":
        return _load_hosted_compatible_provider_deployment_input(
            source,
            provider="deepseek",
            credential_name=_DEEPSEEK_API_KEY,
            base_url=_DEEPSEEK_BASE_URL,
            model_name=_DEEPSEEK_MODEL,
        )
    if provider == "doubao":
        return _load_hosted_compatible_provider_deployment_input(
            source,
            provider="doubao",
            credential_name=_DOUBAO_API_KEY,
            base_url=_DOUBAO_BASE_URL,
            model_name=_DOUBAO_MODEL,
        )
    if provider == "qwen":
        return _load_hosted_compatible_provider_deployment_input(
            source,
            provider="qwen",
            credential_name=_QWEN_API_KEY,
            base_url=_load_qwen_base_url(source),
            model_name=_QWEN_MODEL,
        )
    if provider == "zhipu":
        return _load_hosted_compatible_provider_deployment_input(
            source,
            provider="zhipu",
            credential_name=_ZHIPU_API_KEY,
            base_url=_ZHIPU_BASE_URL,
            model_name=_ZHIPU_MODEL,
        )

    api_key = source.get(_OPENAI_API_KEY, "").strip()
    if not api_key:
        raise ConfigurationError(
            "Missing required provider credential input: OPENAI_API_KEY"
        )

    raw_model = source.get(_OPENAI_MODEL_INPUT, _OPENAI_MODEL)
    model = raw_model.strip()
    if (
        not model
        or any(character.isspace() for character in model)
        or any(ord(character) < 32 or ord(character) == 127 for character in raw_model)
    ):
        raise ConfigurationError("Invalid provider input: OPENAGENT_OPENAI_MODEL")

    return _OpenAIProviderDeploymentInput(
        provider="openai",
        api_key=api_key,
        base_url=_OPENAI_BASE_URL,
        model=model,
        timeout=_OPENAI_TIMEOUT,
    )


def _provider_capability_profile(
    deployment: _ProviderDeploymentInput,
) -> _ProviderCapabilityProfile:
    """Return accepted declarations without probing or changing deployment."""
    tools = (
        "supported"
        if isinstance(deployment, _HostedCompatibleProviderDeploymentInput)
        and deployment.provider == "zhipu"
        and deployment.model == "glm-5.3"
        else "unsupported"
    )
    credential = (
        "none" if isinstance(deployment, _OllamaProviderDeploymentInput) else "required"
    )
    return _ProviderCapabilityProfile(
        provider=deployment.provider,
        protocol="chat_completions",
        generation="supported",
        tools=tools,
        streaming="unsupported",
        embeddings="separate_profile",
        credential=credential,
    )


def _load_hosted_compatible_provider_deployment_input(
    source: Mapping[str, str],
    *,
    provider: _HostedProviderName,
    credential_name: str,
    base_url: str,
    model_name: str,
) -> _HostedCompatibleProviderDeploymentInput:
    """Validate one bounded credential-required hosted provider profile."""
    api_key = source.get(credential_name, "").strip()
    if not api_key:
        raise ConfigurationError(
            f"Missing required provider credential input: {credential_name}"
        )
    model = source.get(model_name, "").strip()
    if not model:
        raise ConfigurationError(f"Missing required provider input: {model_name}")
    return _HostedCompatibleProviderDeploymentInput(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=_HOSTED_PROVIDER_TIMEOUT,
    )


def _load_qwen_base_url(source: Mapping[str, str]) -> str:
    """Validate an Alibaba Model Studio OpenAI-compatible API root."""
    base_url = source.get(_QWEN_BASE_URL, "").strip()
    if not base_url:
        raise ConfigurationError(
            "Missing required provider input: OPENAGENT_QWEN_BASE_URL"
        )
    try:
        parsed = urlparse(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ConfigurationError(
            "Invalid provider input: OPENAGENT_QWEN_BASE_URL"
        ) from error
    allowed_host = hostname is not None and (
        hostname == "dashscope.aliyuncs.com"
        or hostname.endswith(".dashscope.aliyuncs.com")
        or hostname.endswith(".maas.aliyuncs.com")
    )
    if (
        parsed.scheme != "https"
        or not allowed_host
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, 443}
        or parsed.path.rstrip("/") != "/compatible-mode/v1"
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigurationError("Invalid provider input: OPENAGENT_QWEN_BASE_URL")
    return base_url.rstrip("/")


def _load_ollama_provider_deployment_input(
    source: Mapping[str, str],
) -> _OllamaProviderDeploymentInput:
    """Validate the explicit no-credential host-local Ollama profile."""
    base_url = source.get(_OLLAMA_BASE_URL, "").strip()
    try:
        parsed_base_url = urlparse(base_url)
    except ValueError as error:
        raise ConfigurationError(
            "Invalid provider input: OPENAGENT_OLLAMA_BASE_URL"
        ) from error
    if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
        raise ConfigurationError("Invalid provider input: OPENAGENT_OLLAMA_BASE_URL")

    model = source.get(_OLLAMA_MODEL, "").strip()
    if not model:
        raise ConfigurationError("Invalid provider input: OPENAGENT_OLLAMA_MODEL")

    raw_timeout = source.get(_OLLAMA_TIMEOUT)
    try:
        timeout = float(raw_timeout) if raw_timeout is not None else math.nan
    except ValueError as error:
        raise ConfigurationError(
            "Invalid provider input: OPENAGENT_OLLAMA_TIMEOUT"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigurationError("Invalid provider input: OPENAGENT_OLLAMA_TIMEOUT")

    return _OllamaProviderDeploymentInput(
        provider="ollama",
        base_url=base_url,
        model=model,
        timeout=timeout,
    )


def _load_authentication_deployment_input(
    environ: Mapping[str, str] | None = None,
) -> _AuthenticationDeploymentInput:
    """Load the bounded Local Operator Authentication deployment profile."""
    source = os.environ if environ is None else environ
    enabled_value = source.get(_AUTH_ENABLED, "false")
    if enabled_value not in {"true", "false"}:
        raise ConfigurationError("Invalid deployment input: OPENAGENT_AUTH_ENABLED")
    if enabled_value == "false":
        return _AuthenticationDeploymentInput(enabled=False)

    verifier = source.get(_AUTH_VERIFIER)
    if verifier is None or verifier == "":
        raise ConfigurationError(
            "Missing required authentication input: OPENAGENT_AUTH_VERIFIER"
        )
    try:
        _validate_verifier_format(verifier)
    except ValueError as exc:
        raise ConfigurationError(
            "Invalid authentication input: OPENAGENT_AUTH_VERIFIER"
        ) from exc

    public_origin = source.get(_PUBLIC_ORIGIN)
    if public_origin is None or public_origin == "":
        raise ConfigurationError(
            "Missing required authentication input: OPENAGENT_PUBLIC_ORIGIN"
        )
    try:
        canonical_origin = _OriginPolicy.from_value(public_origin).canonical_origin
    except ValueError as exc:
        raise ConfigurationError(
            "Invalid authentication input: OPENAGENT_PUBLIC_ORIGIN"
        ) from exc
    if canonical_origin != public_origin:
        raise ConfigurationError(
            "Invalid authentication input: OPENAGENT_PUBLIC_ORIGIN"
        )

    return _AuthenticationDeploymentInput(
        enabled=True,
        verifier=verifier,
        public_origin=public_origin,
    )


def _load_knowledge_deployment_input(
    environ: Mapping[str, str] | None = None,
) -> _KnowledgeDeploymentInput:
    """Load independent knowledge, embedding, and Prompt deployment inputs."""
    source = os.environ if environ is None else environ
    enabled = _strict_bool(source, _KNOWLEDGE_ENABLED, default="false")
    prompts_enabled = _strict_bool(source, _PROMPTS_ENABLED, default="false")
    data_value = source.get("OPENAGENT_DATA_DIR", "./data")
    if (enabled or prompts_enabled) and not data_value.strip():
        raise ConfigurationError("Invalid deployment input: OPENAGENT_DATA_DIR")
    data_dir = Path(data_value)

    limits = _load_knowledge_limits(source)
    if not enabled:
        return _KnowledgeDeploymentInput(
            enabled=False,
            prompts_enabled=prompts_enabled,
            data_dir=data_dir,
            limits=limits,
        )

    provider = source.get("OPENAGENT_EMBEDDING_PROVIDER")
    if provider not in {"openai", "ollama"}:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_EMBEDDING_PROVIDER"
        )
    base_url = source.get("OPENAGENT_EMBEDDING_BASE_URL", "").strip()
    try:
        parsed_url = urlparse(base_url)
    except ValueError as error:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_EMBEDDING_BASE_URL"
        ) from error
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_EMBEDDING_BASE_URL"
        )
    model = source.get("OPENAGENT_EMBEDDING_MODEL", "").strip()
    if not model:
        raise ConfigurationError("Invalid deployment input: OPENAGENT_EMBEDDING_MODEL")
    api_key = None
    if provider == "openai":
        api_key = source.get("OPENAGENT_EMBEDDING_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "Missing required embedding credential input: "
                "OPENAGENT_EMBEDDING_API_KEY"
            )
    timeout = _strict_float(
        source,
        "OPENAGENT_EMBEDDING_TIMEOUT",
        default="30",
    )
    batch_size = _strict_int(
        source,
        "OPENAGENT_EMBEDDING_BATCH_SIZE",
        default=64,
        maximum=2048,
    )
    concurrency = _strict_int(
        source,
        "OPENAGENT_EMBEDDING_MAX_CONCURRENCY",
        default=4,
        maximum=16,
    )
    dimension = _strict_int(
        source,
        "OPENAGENT_EMBEDDING_DIMENSION",
        default=None,
        maximum=8192,
    )
    normalization = source.get("OPENAGENT_EMBEDDING_NORMALIZATION", "none")
    if normalization not in {"none", "l2"}:
        raise ConfigurationError(
            "Invalid deployment input: OPENAGENT_EMBEDDING_NORMALIZATION"
        )
    return _KnowledgeDeploymentInput(
        enabled=True,
        prompts_enabled=prompts_enabled,
        data_dir=data_dir,
        embedding_provider=provider,
        embedding_base_url=base_url,
        embedding_model=model,
        embedding_api_key=api_key,
        embedding_timeout=timeout,
        embedding_batch_size=batch_size,
        embedding_max_concurrency=concurrency,
        embedding_dimension=dimension,
        embedding_normalization=normalization,
        limits=limits,
    )


def _strict_bool(source: Mapping[str, str], name: str, *, default: str) -> bool:
    value = source.get(name, default)
    if value not in {"true", "false"}:
        raise ConfigurationError(f"Invalid deployment input: {name}")
    return value == "true"


def _strict_int(
    source: Mapping[str, str],
    name: str,
    *,
    default: int | None,
    maximum: int,
) -> int:
    raw = source.get(name)
    if raw is None:
        if default is None:
            raise ConfigurationError(f"Missing required deployment input: {name}")
        return default
    if not raw.isascii() or not raw.isdigit():
        raise ConfigurationError(f"Invalid deployment input: {name}")
    value = int(raw)
    if not 1 <= value <= maximum:
        raise ConfigurationError(f"Invalid deployment input: {name}")
    return value


def _strict_float(source: Mapping[str, str], name: str, *, default: str) -> float:
    raw = source.get(name, default)
    try:
        value = float(raw)
    except ValueError as error:
        raise ConfigurationError(f"Invalid deployment input: {name}") from error
    if not math.isfinite(value) or value <= 0:
        raise ConfigurationError(f"Invalid deployment input: {name}")
    return value


def _load_knowledge_limits(source: Mapping[str, str]) -> KnowledgeLimits:
    values = {
        "max_documents": _strict_int(
            source, "OPENAGENT_MAX_DOCUMENTS", default=10_000, maximum=10_000
        ),
        "max_chunks": _strict_int(
            source, "OPENAGENT_MAX_CHUNKS", default=100_000, maximum=100_000
        ),
        "max_chunks_per_document": _strict_int(
            source,
            "OPENAGENT_MAX_CHUNKS_PER_DOCUMENT",
            default=2_000,
            maximum=2_000,
        ),
        "max_indexed_bytes": _strict_int(
            source,
            "OPENAGENT_MAX_INDEXED_BYTES",
            default=1_073_741_824,
            maximum=1_073_741_824,
        ),
        "max_upload_bytes": _strict_int(
            source,
            "OPENAGENT_MAX_UPLOAD_BYTES",
            default=10_485_760,
            maximum=104_857_600,
        ),
        "max_top_k": _strict_int(source, "OPENAGENT_MAX_TOP_K", default=50, maximum=50),
        "max_concurrent_uploads": _strict_int(
            source,
            "OPENAGENT_MAX_CONCURRENT_UPLOADS",
            default=2,
            maximum=8,
        ),
    }
    return KnowledgeLimits(**values)
