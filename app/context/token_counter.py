"""Internal replaceable token-counting behavior."""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from app.providers.models import Message
from app.tools.models import ToolCall, ToolDefinition, ToolParameter


class _TokenCounter(ABC):
    """Define deterministic counting supplied explicitly to Context."""

    @abstractmethod
    def count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        """Return deterministic input units for messages and tools."""
        raise NotImplementedError


class _DeterministicTokenEstimator(_TokenCounter):
    """Estimate input units from payload text without provider framing."""

    def count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        """Count stable payload units without mutating input objects."""
        return sum(self._message_units(message) for message in messages) + sum(
            self._tool_definition_units(tool) for tool in tools
        )

    @classmethod
    def _message_units(cls, message: Message) -> int:
        units = len(message.role) + len(message.content) + len(message.tool_call_id)
        return units + sum(cls._tool_call_units(call) for call in message.tool_calls)

    @classmethod
    def _tool_call_units(cls, call: ToolCall) -> int:
        return (
            len(call.tool_name) + len(call.call_id) + cls._value_units(call.arguments)
        )

    @classmethod
    def _tool_definition_units(cls, tool: ToolDefinition) -> int:
        return (
            len(tool.name)
            + len(tool.description)
            + sum(cls._tool_parameter_units(parameter) for parameter in tool.parameters)
        )

    @staticmethod
    def _tool_parameter_units(parameter: ToolParameter) -> int:
        return (
            len(parameter.name)
            + len(parameter.description)
            + len(str(parameter.required))
        )

    @classmethod
    def _value_units(cls, value: object) -> int:
        if value is None:
            return len("null")
        if isinstance(value, bool):
            return len(str(value).lower())
        if isinstance(value, (str, int, float)):
            return len(str(value))
        if isinstance(value, Mapping):
            return sum(
                len(str(key)) + cls._value_units(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            )
        if isinstance(value, (tuple, list)):
            return sum(cls._value_units(item) for item in value)
        return len(f"{type(value).__module__}.{type(value).__qualname__}")
