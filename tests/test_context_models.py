"""Tests for internal immutable Context models."""

from dataclasses import FrozenInstanceError

import pytest

from app.context.exceptions import _ContextError
from app.context.models import _ContextPolicy, _ContextWindow
from app.providers.models import Message


def test_context_policy_exposes_explicit_input_budget() -> None:
    policy = _ContextPolicy(max_tokens=100, reserved_tokens=20)

    assert policy.max_tokens == 100
    assert policy.reserved_tokens == 20
    assert policy.input_budget == 80


@pytest.mark.parametrize(
    ("max_tokens", "reserved_tokens"),
    [
        (0, 1),
        (-1, 1),
        (10, 0),
        (10, -1),
        (10, 10),
        (10, 11),
        (True, 1),
        (10, False),
        (10.0, 1),
        (10, 1.0),
    ],
)
def test_context_policy_rejects_invalid_token_values(
    max_tokens: object,
    reserved_tokens: object,
) -> None:
    with pytest.raises(_ContextError):
        _ContextPolicy(
            max_tokens=max_tokens,
            reserved_tokens=reserved_tokens,
        )


def test_context_policy_is_frozen() -> None:
    policy = _ContextPolicy(max_tokens=10, reserved_tokens=1)

    with pytest.raises(FrozenInstanceError):
        policy.max_tokens = 20


def test_context_window_preserves_message_tuple_identity_and_order() -> None:
    first = Message(role="system", content="system")
    second = Message(role="user", content="question")
    messages = (first, second)

    window = _ContextWindow(
        messages=messages,
        token_count=8,
        max_tokens=10,
        omitted_messages=2,
    )

    assert window.messages is messages
    assert window.messages == (first, second)
    assert window.messages[0] is first
    assert window.messages[1] is second
    assert window.token_count == 8
    assert window.max_tokens == 10
    assert window.omitted_messages == 2


def test_context_window_is_frozen() -> None:
    window = _ContextWindow(
        messages=(Message(role="user", content="question"),),
        token_count=8,
        max_tokens=10,
        omitted_messages=0,
    )

    with pytest.raises(FrozenInstanceError):
        window.token_count = 9


@pytest.mark.parametrize(
    ("messages", "token_count", "max_tokens", "omitted_messages"),
    [
        ([], 0, 1, 0),
        ((), -1, 1, 0),
        ((), True, 1, 0),
        ((), 0, 0, 0),
        ((), 0, True, 0),
        ((), 0, 1, -1),
        ((), 0, 1, False),
        ((), 2, 1, 0),
    ],
)
def test_context_window_rejects_invalid_values(
    messages: object,
    token_count: object,
    max_tokens: object,
    omitted_messages: object,
) -> None:
    with pytest.raises(_ContextError):
        _ContextWindow(
            messages=messages,
            token_count=token_count,
            max_tokens=max_tokens,
            omitted_messages=omitted_messages,
        )
