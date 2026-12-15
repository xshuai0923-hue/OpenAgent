"""Transport-neutral internal adapter for the runtime boundary."""

from dataclasses import dataclass

from app.core.exceptions import ApplicationError
from app.prompts.models import PromptResolution, RuntimePromptRequest
from app.retrievers.models import RetrievalRequest
from app.runtime import (
    BaseRuntime,
    RuntimeError,
    RuntimeHistoryMessage,
    RuntimeIndexRebuildInProgressError,
    RuntimeIndexRebuildRequiredError,
    RuntimePromptFailureError,
    RuntimePromptNotFoundError,
    RuntimePromptUnavailableError,
    RuntimePromptValidationError,
    RuntimeRequest,
    RuntimeResponse,
    RuntimeRetrievalOutcome,
    RuntimeRetrievalUnavailableError,
    RuntimeToolsUnavailableError,
    RuntimeWebSearchOutcome,
    RuntimeWebSearchUnavailableError,
)

__all__: tuple[str, ...] = ()


@dataclass(frozen=True)
class _RuntimeAdapterInput:
    """Hold private input for one internal runtime invocation."""

    user_prompt: str
    system_prompt: str | None
    enable_rag: bool
    enable_tools: bool
    retrieval_request: RetrievalRequest | None = None
    prompt_request: RuntimePromptRequest | None = None
    history: tuple[RuntimeHistoryMessage, ...] = ()


@dataclass(frozen=True)
class _RuntimeAdapterResult:
    """Hold the private result of one internal runtime invocation."""

    response: str
    retrieval: RuntimeRetrievalOutcome | None = None
    prompt_resolution: PromptResolution | None = None
    web_search: RuntimeWebSearchOutcome | None = None


class _RuntimeAdapterError(ApplicationError):
    """Report a sanitized failure at the internal adapter boundary."""


class _RuntimeAdapterRetrievalUnavailableError(_RuntimeAdapterError):
    """Report classified retrieval unavailability."""


class _RuntimeAdapterIndexRebuildRequiredError(_RuntimeAdapterError):
    """Report an incompatible active index fingerprint."""


class _RuntimeAdapterIndexRebuildInProgressError(_RuntimeAdapterError):
    """Report a rebuild with no usable active generation."""


class _RuntimeAdapterPromptValidationError(_RuntimeAdapterError):
    pass


class _RuntimeAdapterPromptNotFoundError(_RuntimeAdapterError):
    pass


class _RuntimeAdapterPromptUnavailableError(_RuntimeAdapterError):
    pass


class _RuntimeAdapterPromptFailureError(_RuntimeAdapterError):
    pass


class _RuntimeAdapterToolsUnavailableError(_RuntimeAdapterError):
    pass


class _RuntimeAdapterWebSearchUnavailableError(_RuntimeAdapterError):
    pass


class _RuntimeAdapter:
    """Map private input to an injected runtime and return a private result."""

    def __init__(self, runtime: BaseRuntime) -> None:
        """Store the externally assembled runtime dependency."""
        self._runtime = runtime

    async def run(self, adapter_input: _RuntimeAdapterInput) -> _RuntimeAdapterResult:
        """Invoke Runtime without exposing its failure chain to adapter callers."""
        request = RuntimeRequest(
            user_prompt=adapter_input.user_prompt,
            system_prompt=adapter_input.system_prompt,
            enable_rag=adapter_input.enable_rag,
            enable_tools=adapter_input.enable_tools,
            retrieval_request=adapter_input.retrieval_request,
            prompt_request=adapter_input.prompt_request,
            history=adapter_input.history,
        )
        response, category = await self._invoke(request)
        if category == "rebuild_required":
            raise _RuntimeAdapterIndexRebuildRequiredError(
                "Knowledge index rebuild required"
            )
        if category == "rebuild_in_progress":
            raise _RuntimeAdapterIndexRebuildInProgressError(
                "Knowledge index rebuild in progress"
            )
        if category == "retrieval_unavailable":
            raise _RuntimeAdapterRetrievalUnavailableError("Retrieval unavailable")
        if category == "prompt_invalid":
            raise _RuntimeAdapterPromptValidationError("Invalid input")
        if category == "prompt_not_found":
            raise _RuntimeAdapterPromptNotFoundError("Prompt not found")
        if category == "prompt_unavailable":
            raise _RuntimeAdapterPromptUnavailableError("Prompt service unavailable")
        if category == "prompt_failure":
            raise _RuntimeAdapterPromptFailureError("Prompt operation failed")
        if category == "tools_unavailable":
            raise _RuntimeAdapterToolsUnavailableError("Tools unavailable")
        if category == "web_search_unavailable":
            raise _RuntimeAdapterWebSearchUnavailableError("Web search unavailable")
        if category == "failure":
            raise _RuntimeAdapterError("Runtime adapter failed")
        if response is None:
            raise AssertionError("Runtime returned no response without failing")
        return _RuntimeAdapterResult(
            response=response.response,
            retrieval=response.retrieval,
            prompt_resolution=response.prompt_resolution,
            web_search=response.web_search,
        )

    async def _invoke(
        self,
        request: RuntimeRequest,
    ) -> tuple[RuntimeResponse | None, str | None]:
        try:
            return await self._runtime.run(request), None
        except RuntimeIndexRebuildRequiredError:
            return None, "rebuild_required"
        except RuntimeIndexRebuildInProgressError:
            return None, "rebuild_in_progress"
        except RuntimeRetrievalUnavailableError:
            return None, "retrieval_unavailable"
        except RuntimePromptValidationError:
            return None, "prompt_invalid"
        except RuntimePromptNotFoundError:
            return None, "prompt_not_found"
        except RuntimePromptUnavailableError:
            return None, "prompt_unavailable"
        except RuntimePromptFailureError:
            return None, "prompt_failure"
        except RuntimeToolsUnavailableError:
            return None, "tools_unavailable"
        except RuntimeWebSearchUnavailableError:
            return None, "web_search_unavailable"
        except RuntimeError:
            return None, "failure"
