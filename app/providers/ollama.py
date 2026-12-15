"""No-credential Ollama provider using the tested OpenAI-compatible subset."""

from typing import Any

import httpx

from app.providers.base import BaseProvider
from app.providers.exceptions import ProviderError
from app.providers.models import (
    GenerationRequest,
    GenerationResponse,
    Message,
    _NoCredentialProviderConfig,
)


class OllamaProvider(BaseProvider):
    """Generate non-streaming text through an injected Ollama endpoint."""

    def __init__(
        self,
        config: _NoCredentialProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize a reusable client without authentication material."""
        if config.tool_capability != "unsupported":
            raise ProviderError("Provider tool capability is invalid")
        self._config = config
        self._client = httpx.AsyncClient(
            base_url=f"{config.base_url.rstrip('/')}/",
            timeout=config.timeout,
            transport=transport,
        )

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Send one non-streaming generation request."""
        if request.tools:
            raise ProviderError("Provider does not support tool requests")

        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": [
                self._message_payload(message) for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

        try:
            response = await self._client.post("chat/completions", json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise ProviderError("Provider request timed out") from error
        except httpx.HTTPStatusError as error:
            raise ProviderError("Provider returned an HTTP error") from error
        except httpx.RequestError as error:
            raise ProviderError("Provider connection failed") from error

        try:
            data = response.json()
            message = data["choices"][0]["message"]
            content = message["content"]
            tool_calls = message.get("tool_calls", [])
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ProviderError("Provider returned an invalid response") from error

        if not isinstance(content, str) or tool_calls:
            raise ProviderError("Provider returned an invalid response")

        return GenerationResponse(text=content)

    @staticmethod
    def _message_payload(message: Message) -> dict[str, Any]:
        """Map a Provider-independent message into the approved subset."""
        if message.tool_calls or message.role == "tool":
            raise ProviderError("Provider does not support tool messages")
        return {"role": message.role, "content": message.content}

    async def close(self) -> None:
        """Release the Provider-owned HTTP transport."""
        await self._client.aclose()
