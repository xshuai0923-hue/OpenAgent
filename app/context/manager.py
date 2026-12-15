"""Internal deterministic context-window selection."""

from app.context.exceptions import _ContextError, _ContextOverflowError
from app.context.models import _ContextPolicy, _ContextWindow
from app.context.token_counter import _TokenCounter
from app.providers.models import Message
from app.tools.models import ToolDefinition


class _ContextManager:
    """Select one bounded, structurally complete model-input view."""

    def __init__(self, policy: _ContextPolicy, counter: _TokenCounter) -> None:
        """Store explicitly supplied policy and counting behavior."""
        if not isinstance(policy, _ContextPolicy):
            raise _ContextError("policy must be a _ContextPolicy")
        if not isinstance(counter, _TokenCounter):
            raise _ContextError("counter must implement _TokenCounter")
        self._policy = policy
        self._counter = counter

    def select(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> _ContextWindow:
        """Return the newest complete message suffix within the input budget."""
        self._validate_inputs(messages, tools)
        prefix_end, units = self._partition(messages)
        prefix = messages[:prefix_end]

        complete_count = self._count(messages, tools=tools)
        if complete_count <= self._policy.input_budget:
            return self._window(
                messages=messages,
                token_count=complete_count,
                source_size=len(messages),
            )

        prefix_count = self._count(prefix, tools=tools)
        if prefix_count > self._policy.input_budget:
            raise _ContextOverflowError(
                "protected system messages and tools exceed the input budget"
            )
        if not units:
            raise _ContextOverflowError("no valid context window can fit")

        newest = prefix + units[-1]
        newest_count = self._count(newest, tools=tools)
        if newest_count > self._policy.input_budget:
            raise _ContextOverflowError(
                "newest message unit cannot fit the input budget"
            )

        selected = newest
        selected_count = newest_count
        for unit in reversed(units[:-1]):
            candidate = prefix + unit + selected[len(prefix) :]
            candidate_count = self._count(candidate, tools=tools)
            if candidate_count > self._policy.input_budget:
                break
            selected = candidate
            selected_count = candidate_count

        return self._window(
            messages=selected,
            token_count=selected_count,
            source_size=len(messages),
        )

    @staticmethod
    def _validate_inputs(
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> None:
        if not isinstance(messages, tuple):
            raise _ContextError("messages must be a tuple")
        if not messages:
            raise _ContextError("messages must not be empty")
        if not all(isinstance(message, Message) for message in messages):
            raise _ContextError("messages must contain only Message values")
        if not isinstance(tools, tuple):
            raise _ContextError("tools must be a tuple")
        if not all(isinstance(tool, ToolDefinition) for tool in tools):
            raise _ContextError("tools must contain only ToolDefinition values")

    @classmethod
    def _partition(
        cls,
        messages: tuple[Message, ...],
    ) -> tuple[int, tuple[tuple[Message, ...], ...]]:
        prefix_end = 0
        while prefix_end < len(messages) and messages[prefix_end].role == "system":
            prefix_end += 1

        units: list[tuple[Message, ...]] = []
        index = prefix_end
        while index < len(messages):
            message = messages[index]
            if message.role == "tool":
                raise _ContextError("tool result has no preceding assistant tool call")
            if message.role != "assistant" or not message.tool_calls:
                units.append((message,))
                index += 1
                continue

            call_ids = tuple(call.call_id for call in message.tool_calls)
            cls._validate_call_ids(call_ids)
            end = index + 1 + len(call_ids)
            if end > len(messages):
                raise _ContextError("assistant tool call group is incomplete")
            results = messages[index + 1 : end]
            result_ids = tuple(result.tool_call_id for result in results)
            if any(result.role != "tool" for result in results):
                raise _ContextError("assistant tool call group is incomplete")
            if result_ids != call_ids:
                raise _ContextError("tool results do not match assistant tool calls")
            units.append(messages[index:end])
            index = end

        return prefix_end, tuple(units)

    @staticmethod
    def _validate_call_ids(call_ids: tuple[str, ...]) -> None:
        if any(not call_id.strip() for call_id in call_ids):
            raise _ContextError("tool call IDs must not be empty")
        if len(set(call_ids)) != len(call_ids):
            raise _ContextError("tool call IDs must not be duplicated")

    def _count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        try:
            count = self._counter.count(messages, tools=tools)
        except Exception as error:
            raise _ContextError("token counting failed") from error
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise _ContextError("token counter must return a non-negative integer")
        return count

    def _window(
        self,
        *,
        messages: tuple[Message, ...],
        token_count: int,
        source_size: int,
    ) -> _ContextWindow:
        return _ContextWindow(
            messages=messages,
            token_count=token_count,
            max_tokens=self._policy.input_budget,
            omitted_messages=source_size - len(messages),
        )
