"""Default retriever implementation."""

from app.embeddings.base import EmbeddingProvider
from app.embeddings.exceptions import EmbeddingTransportError
from app.embeddings.models import EmbeddingRequest
from app.retrievers.base import Retriever
from app.retrievers.exceptions import (
    RetrieverError,
    RetrieverIndexRebuildInProgressError,
    RetrieverIndexRebuildRequiredError,
    RetrieverUnavailableError,
)
from app.retrievers.models import RetrievalRequest, RetrievalResult
from app.vectorstores.base import VectorStore
from app.vectorstores.exceptions import (
    VectorStoreIndexRebuildInProgressError,
    VectorStoreIndexRebuildRequiredError,
    VectorStoreUnavailableError,
)


class DefaultRetriever(Retriever):
    """Retrieve vector-store matches using an embedding provider."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        """Store externally managed retrieval dependencies."""
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    async def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Embed the query and return matching vector-store results."""
        try:
            await self._vector_store.validate_search()
        except VectorStoreIndexRebuildRequiredError as error:
            raise RetrieverIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            ) from error
        except VectorStoreIndexRebuildInProgressError as error:
            raise RetrieverIndexRebuildInProgressError(
                "Knowledge index rebuild in progress"
            ) from error
        except VectorStoreUnavailableError as error:
            raise RetrieverUnavailableError("Retrieval unavailable") from error
        except Exception as error:
            raise RetrieverError("Vector store search failed") from error

        try:
            response = await self._embedding_provider.embed(
                EmbeddingRequest(texts=[request.query])
            )
        except EmbeddingTransportError as error:
            raise RetrieverUnavailableError("Retrieval unavailable") from error
        except Exception as error:
            raise RetrieverError("Embedding provider failed") from error

        if len(response.embeddings) != 1 or not response.embeddings[0]:
            raise RetrieverError("Embedding provider must return one embedding")

        try:
            results = await self._vector_store.search(
                response.embeddings[0],
                top_k=request.top_k,
            )
        except VectorStoreIndexRebuildRequiredError as error:
            raise RetrieverIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            ) from error
        except VectorStoreIndexRebuildInProgressError as error:
            raise RetrieverIndexRebuildInProgressError(
                "Knowledge index rebuild in progress"
            ) from error
        except VectorStoreUnavailableError as error:
            raise RetrieverUnavailableError("Retrieval unavailable") from error
        except Exception as error:
            raise RetrieverError("Vector store search failed") from error

        return RetrievalResult(results=results)
