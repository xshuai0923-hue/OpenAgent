"""Bounded credential-required hosted OpenAI-compatible provider."""

from typing import Literal

import httpx

from app.providers.exceptions import ProviderError
from app.providers.models import GenerationRequest, GenerationResponse, ProviderConfig
from app.providers.openai import OpenAIProvider


class _HostedCompatibleProvider(OpenAIProvider):
    """Reuse Chat Completions while enforcing the approved capability subset."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        tool_capability: Literal["supported", "unsupported"] = "unsupported",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if tool_capability not in {"supported", "unsupported"}:
            raise ProviderError("Provider tool capability is invalid")
        self._tool_capability = tool_capability
        super().__init__(config, transport=transport)

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Reject unproven tools before dispatching a hosted provider request."""
        if request.tools and self._tool_capability != "supported":
            raise ProviderError("Provider does not support tools")
        return await super().generate(request)
