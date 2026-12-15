"""Service for constructing retrieval-augmented context."""

from app.rag.context import RagContext
from app.rag.exceptions import (
    RagIndexRebuildInProgressError,
    RagIndexRebuildRequiredError,
    RagServiceError,
    RagUnavailableError,
)
from app.retrievers.base import Retriever
from app.retrievers.exceptions import (
    RetrieverError,
    RetrieverIndexRebuildInProgressError,
    RetrieverIndexRebuildRequiredError,
    RetrieverUnavailableError,
)
from app.retrievers.models import RetrievalRequest


class RagService:
    """Construct context from results supplied by a retriever."""

    def __init__(self, retriever: Retriever) -> None:
        """Store the externally managed retriever dependency."""
        self._retriever = retriever

    async def retrieve_context(self, request: RetrievalRequest) -> RagContext:
        """Retrieve matches and expose their original chunks as context."""
        try:
            retrieval = await self._retriever.retrieve(request)
        except RetrieverIndexRebuildRequiredError as error:
            raise RagIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            ) from error
        except RetrieverIndexRebuildInProgressError as error:
            raise RagIndexRebuildInProgressError(
                "Knowledge index rebuild in progress"
            ) from error
        except RetrieverUnavailableError as error:
            raise RagUnavailableError("Retrieval unavailable") from error
        except RetrieverError as error:
            raise RagServiceError("Context retrieval failed") from error

        results = tuple(retrieval.results)
        return RagContext(
            chunks=[result.chunk for result in results],
            results=results,
        )
