"""Public interfaces for embedding providers."""

from app.embeddings.base import EmbeddingProvider
from app.embeddings.bounded import BoundedEmbeddingProvider
from app.embeddings.config import (
    EmbeddingProviderConfig,
    OllamaEmbeddingProviderConfig,
)
from app.embeddings.exceptions import EmbeddingError, EmbeddingTransportError
from app.embeddings.models import EmbeddingRequest, EmbeddingResponse
from app.embeddings.ollama import OllamaEmbeddingProvider
from app.embeddings.openai import OpenAIEmbeddingProvider

__all__ = [
    "BoundedEmbeddingProvider",
    "EmbeddingError",
    "EmbeddingTransportError",
    "EmbeddingProvider",
    "EmbeddingProviderConfig",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "OpenAIEmbeddingProvider",
    "OllamaEmbeddingProvider",
    "OllamaEmbeddingProviderConfig",
]
