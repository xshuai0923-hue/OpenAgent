"""Tests for internal deterministic Context selection."""

import pytest

from app.context.exceptions import _ContextError, _ContextOverflowError
from app.context.manager import _ContextManager
from app.context.models import _ContextPolicy
from app.context.token_counter import (
    _DeterministicTokenEstimator,
    _TokenCounter,
)
from app.providers.models import Message
from app.tools.models import ToolCall, ToolDefinition, ToolParameter


class _ContentCounter(_TokenCounter):
    """Count message content and tool names for exact test budgets."""

    def count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        return sum(len(message.content) for message in messages) + sum(
            len(tool.name) for tool in tools
        )


class _ReturningCounter(_TokenCounter):
    """Return one configured value regardless of input."""

    def __init__(self, value: object) -> None:
        self._value = value

    def count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        return self._value


class _FailingCounter(_TokenCounter):
    """Raise one stable failure for exception-chain testing."""

    def count(
        self,
        messages: tuple[Message, ...],
        *,
        tools: tuple[ToolDefinition, ...],
    ) -> int:
        raise RuntimeError("counter failed")


def _manager(*, input_budget: int) -> _ContextManager:
    return _ContextManager(
        _ContextPolicy(max_tokens=input_budget + 1, reserved_tokens=1),
        _ContentCounter(),
    )


def _call(call_id: str, *, name: str = "lookup") -> ToolCall:
    return ToolCall(tool_name=name, arguments={"query": "value"}, call_id=call_id)


def _assistant_with_calls(*calls: ToolCall) -> Message:
    return Message(role="assistant", content="", tool_calls=calls)


def _tool_result(call_id: str, content: str = "r") -> Message:
    return Message(role="tool", content=content, tool_call_id=call_id)


def test_estimator_is_stable_and_accumulates_messages() -> None:
    estimator = _DeterministicTokenEstimator()
    first = Message(role="user", content="alpha")
    second = Message(role="assistant", content="beta")

    one = estimator.count((first,), tools=())
    two = estimator.count((first, second), tools=())

    assert estimator.count((first, second), tools=()) == two
    assert two > one > 0


def test_estimator_handles_empty_messages_and_counts_tools() -> None:
    estimator = _DeterministicTokenEstimator()
    tool = ToolDefinition(
        name="lookup",
        description="Find a value",
        parameters=(ToolParameter(name="query", description="Search query"),),
    )

    assert estimator.count((), tools=()) == 0
    assert estimator.count((), tools=(tool,)) > 0


def test_estimator_stably_counts_nested_tool_arguments() -> None:
    estimator = _DeterministicTokenEstimator()
    message = _assistant_with_calls(
        ToolCall(
            tool_name="lookup",
            call_id="call-1",
            arguments={"nested": {"b": 2, "a": [1, True, None]}},
        )
    )

    first = estimator.count((message,), tools=())
    second = estimator.count((message,), tools=())

    assert first == second


def test_manager_requires_explicit_internal_dependencies() -> None:
    policy = _ContextPolicy(max_tokens=10, reserved_tokens=1)

    with pytest.raises(_ContextError, match="policy"):
        _ContextManager(object(), _ContentCounter())
    with pytest.raises(_ContextError, match="counter"):
        _ContextManager(policy, object())


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_manager_rejects_invalid_counter_values(value: object) -> None:
    manager = _ContextManager(
        _ContextPolicy(max_tokens=10, reserved_tokens=1),
        _ReturningCounter(value),
    )

    with pytest.raises(_ContextError, match="non-negative integer"):
        manager.select((Message(role="user", content="question"),))


def test_manager_preserves_counter_failure_as_cause() -> None:
    manager = _ContextManager(
        _ContextPolicy(max_tokens=10, reserved_tokens=1),
        _FailingCounter(),
    )

    with pytest.raises(_ContextError, match="counting failed") as captured:
        manager.select((Message(role="user", content="question"),))

    assert isinstance(captured.value.__cause__, RuntimeError)


def test_complete_input_is_returned_unchanged_when_it_fits() -> None:
    system = Message(role="system", content="sys")
    user = Message(role="user", content="question")
    messages = (system, user)

    window = _manager(input_budget=20).select(messages)

    assert window.messages is messages
    assert window.messages[0] is system
    assert window.messages[1] is user
    assert window.token_count == 11
    assert window.max_tokens == 20
    assert window.omitted_messages == 0


def test_selection_retains_system_prefix_and_newest_contiguous_suffix() -> None:
    system = Message(role="system", content="sys")
    old_user = Message(role="user", content="older")
    old_assistant = Message(role="assistant", content="reply")
    current_user = Message(role="user", content="new")
    messages = (system, old_user, old_assistant, current_user)

    window = _manager(input_budget=11).select(messages)

    assert window.messages == (system, old_assistant, current_user)
    assert window.token_count == 11
    assert window.omitted_messages == 1


def test_selection_does_not_skip_newer_unit_for_older_unit() -> None:
    old_small = Message(role="user", content="a")
    newer_large = Message(role="assistant", content="123456")
    newest = Message(role="user", content="z")
    messages = (old_small, newer_large, newest)

    window = _manager(input_budget=3).select(messages)

    assert window.messages == (newest,)
    assert window.omitted_messages == 2


def test_tool_call_group_is_selected_atomically() -> None:
    system = Message(role="system", content="s")
    old = Message(role="user", content="old history")
    assistant = _assistant_with_calls(_call("call-1"))
    result = _tool_result("call-1")
    current = Message(role="user", content="u")
    messages = (system, old, assistant, result, current)

    window = _manager(input_budget=3).select(messages)

    assert window.messages == (system, assistant, result, current)
    assert window.messages[1] is assistant
    assert window.messages[2] is result
    assert window.omitted_messages == 1


def test_tool_call_group_is_omitted_atomically() -> None:
    assistant = _assistant_with_calls(_call("call-1"))
    result = _tool_result("call-1", content="result")
    current = Message(role="user", content="u")

    window = _manager(input_budget=1).select((assistant, result, current))

    assert window.messages == (current,)
    assert window.omitted_messages == 2


@pytest.mark.parametrize(
    "messages",
    [
        (_assistant_with_calls(_call("call-1")),),
        (_tool_result("call-1"),),
        (
            _assistant_with_calls(_call("call-1"), _call("call-2")),
            _tool_result("call-2"),
            _tool_result("call-1"),
        ),
        (
            _assistant_with_calls(_call("call-1")),
            _tool_result("unexpected"),
        ),
        (
            _assistant_with_calls(_call("same"), _call("same")),
            _tool_result("same"),
            _tool_result("same"),
        ),
    ],
)
def test_malformed_tool_groups_are_rejected(
    messages: tuple[Message, ...],
) -> None:
    with pytest.raises(_ContextError):
        _manager(input_budget=100).select(messages)


def test_protected_prefix_overflow_is_rejected() -> None:
    messages = (
        Message(role="system", content="system"),
        Message(role="user", content="u"),
    )

    with pytest.raises(_ContextOverflowError, match="protected"):
        _manager(input_budget=5).select(messages)


def test_newest_unit_overflow_is_rejected() -> None:
    messages = (
        Message(role="system", content="s"),
        Message(role="user", content="large"),
    )

    with pytest.raises(_ContextOverflowError, match="newest"):
        _manager(input_budget=5).select(messages)


def test_tool_definitions_consume_input_budget() -> None:
    tool = ToolDefinition(name="tool", description="description")
    messages = (Message(role="system", content="s"),)

    with pytest.raises(_ContextOverflowError, match="protected"):
        _manager(input_budget=4).select(messages, tools=(tool,))


def test_selection_does_not_mutate_messages_tools_or_objects() -> None:
    system = Message(role="system", content="s")
    old = Message(role="user", content="old")
    newest = Message(role="user", content="new")
    tool = ToolDefinition(name="t", description="tool")
    messages = (system, old, newest)
    tools = (tool,)
    before_messages = tuple(messages)
    before_tools = tuple(tools)

    window = _manager(input_budget=5).select(messages, tools=tools)

    assert messages == before_messages
    assert tools == before_tools
    assert messages[0] is system
    assert messages[1] is old
    assert messages[2] is newest
    assert tools[0] is tool
    assert window.messages == (system, newest)


def test_selection_is_deterministic() -> None:
    messages = (
        Message(role="system", content="s"),
        Message(role="user", content="older"),
        Message(role="assistant", content="new"),
    )
    manager = _manager(input_budget=4)

    first = manager.select(messages)
    second = manager.select(messages)

    assert first == second


@pytest.mark.parametrize(
    ("messages", "tools"),
    [
        ([], ()),
        ((), []),
        ((), ()),
        ((object(),), ()),
        ((Message(role="user", content="u"),), (object(),)),
    ],
)
def test_selection_rejects_invalid_input_collections(
    messages: object,
    tools: object,
) -> None:
    with pytest.raises(_ContextError):
        _manager(input_budget=10).select(messages, tools=tools)
