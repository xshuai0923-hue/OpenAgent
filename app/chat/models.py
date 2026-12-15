"""Application-level chat data models."""

from dataclasses import dataclass

from app.chat.exceptions import ChatServiceError
from app.prompts.models import PromptResolution, RuntimePromptRequest
from app.providers.models import GenerationResponse, Message
from app.rag.context import RagContext
from app.retrievers.models import RetrievalRequest
from app.tools.models import ToolDefinition


@dataclass(frozen=True)
class ChatRequest:
    """Contain prompts and an optional retrieval request for one chat turn."""

    user_prompt: str
    system_prompt: str | None = None
    retrieval_request: RetrievalRequest | None = None
    tools: tuple[ToolDefinition, ...] = ()
    prompt_request: RuntimePromptRequest | None = None
    history: tuple[Message, ...] = ()

    def __post_init__(self) -> None:
        """Reject blank user prompts while preserving the original value."""
        if not self.user_prompt.strip():
            raise ChatServiceError("User prompt must not be empty")
        if self.tools is None:
            raise ChatServiceError("Chat request tools must not be None")
        object.__setattr__(self, "tools", tuple(self.tools))
        history = tuple(self.history)
        if any(
            item.role != ("user" if index % 2 == 0 else "assistant")
            or item.tool_call_id
            or item.tool_calls
            for index, item in enumerate(history)
        ) or (history and history[-1].role != "assistant"):
            raise ChatServiceError("Chat history is invalid")
        object.__setattr__(self, "history", history)


@dataclass(frozen=True)
class ChatOutcome:
    """Contain generation plus safe execution metadata for Runtime."""

    generation: GenerationResponse
    rag_context: RagContext | None = None
    prompt_resolution: PromptResolution | None = None


@dataclass(frozen=True)
class PreparedChat:
    """Contain request-local provider messages and preparation evidence."""

    messages: tuple[Message, ...]
    rag_context: RagContext | None = None
    prompt_resolution: PromptResolution | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(self.messages))
