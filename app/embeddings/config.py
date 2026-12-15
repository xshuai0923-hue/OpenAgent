"""Configuration for concrete embedding providers."""

from dataclasses import dataclass, field
from urllib.parse import urlparse

from app.embeddings.exceptions import EmbeddingError


@dataclass(frozen=True)
class EmbeddingProviderConfig:
    """Contain validated connection settings for an embedding provider."""

    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout: float
    max_batch_size: int = 2048

    def __post_init__(self) -> None:
        """Reject incomplete or invalid embedding provider configuration."""
        if not self.api_key.strip():
            raise EmbeddingError("Embedding provider API key must not be empty")
        if not self.base_url.strip():
            raise EmbeddingError("Embedding provider base URL must not be empty")
        parsed_base_url = urlparse(self.base_url)
        if (
            parsed_base_url.scheme not in {"http", "https"}
            or not parsed_base_url.netloc
        ):
            raise EmbeddingError("Embedding provider base URL must be a valid HTTP URL")
        if not self.model.strip():
            raise EmbeddingError("Embedding provider model must not be empty")
        if self.timeout <= 0:
            raise EmbeddingError("Embedding provider timeout must be greater than zero")
        if (
            isinstance(self.max_batch_size, bool)
            or not isinstance(self.max_batch_size, int)
            or not 1 <= self.max_batch_size <= 2048
        ):
            raise EmbeddingError("Embedding provider batch size is invalid")


@dataclass(frozen=True)
class OllamaEmbeddingProviderConfig:
    """Validated no-credential native Ollama embedding inputs."""

    base_url: str
    model: str
    timeout: float
    max_batch_size: int = 2048

    def __post_init__(self) -> None:
        try:
            parsed_base_url = urlparse(self.base_url)
        except ValueError as error:
            raise EmbeddingError("Embedding provider base URL is invalid") from error
        if (
            parsed_base_url.scheme not in {"http", "https"}
            or not parsed_base_url.netloc
        ):
            raise EmbeddingError("Embedding provider base URL is invalid")
        if not self.model.strip():
            raise EmbeddingError("Embedding provider model must not be empty")
        if self.timeout <= 0:
            raise EmbeddingError("Embedding provider timeout must be greater than zero")
        if (
            isinstance(self.max_batch_size, bool)
            or not isinstance(self.max_batch_size, int)
            or not 1 <= self.max_batch_size <= 2048
        ):
            raise EmbeddingError("Embedding provider batch size is invalid")
