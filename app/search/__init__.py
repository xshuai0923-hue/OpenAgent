"""Provider-independent bounded Web Search interfaces."""

from app.search.base import SearchProvider
from app.search.exceptions import SearchError, SearchTransportError
from app.search.models import (
    SearchProviderConfig,
    SearchRequest,
    SearchResult,
    WebSearchEvidence,
)
from app.search.zhipu import ZhipuSearchProvider

__all__ = [
    "SearchError",
    "SearchProvider",
    "SearchProviderConfig",
    "SearchRequest",
    "SearchResult",
    "SearchTransportError",
    "WebSearchEvidence",
    "ZhipuSearchProvider",
]
