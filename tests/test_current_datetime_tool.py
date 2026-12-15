"""Tests for the bounded server-owned current date/time tool."""

import asyncio
import json
from datetime import UTC, datetime

import pytest

from app.tools import CurrentDateTimeTool, ToolCall, ToolError


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (0, "2026-10-12T00:00:00+00:00"),
        (480, "2026-10-12T08:00:00+08:00"),
        (-300, "2026-10-11T19:00:00-05:00"),
        (840, "2026-10-12T14:00:00+14:00"),
        (-840, "2026-10-11T10:00:00-14:00"),
    ],
)
def test_current_datetime_tool_returns_fixed_offset_json(
    offset: int, expected: str
) -> None:
    tool = CurrentDateTimeTool(
        clock=lambda: datetime(2026, 10, 12, 0, 0, 0, 999999, tzinfo=UTC),
        utc_offset_minutes=offset,
    )

    result = asyncio.run(tool.invoke(ToolCall("get_current_datetime", {}, "call-time")))

    assert json.loads(result.content) == {
        "current_datetime": expected,
        "utc_offset_minutes": offset,
    }
    assert tool.definition.name == "get_current_datetime"
    assert tool.definition.parameters == ()
    assert len(result.content) < 1024


@pytest.mark.parametrize("offset", [-841, 841, True, 1.5])
def test_current_datetime_tool_rejects_invalid_offset(offset: object) -> None:
    with pytest.raises(ToolError, match="offset"):
        CurrentDateTimeTool(  # type: ignore[arg-type]
            clock=lambda: datetime.now(UTC),
            utc_offset_minutes=offset,
        )


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("other", {}, "call-time"),
        ToolCall("get_current_datetime", {"zone": "UTC"}, "call-time"),
    ],
)
def test_current_datetime_tool_rejects_invalid_call(call: ToolCall) -> None:
    tool = CurrentDateTimeTool(
        clock=lambda: datetime.now(UTC),
        utc_offset_minutes=0,
    )

    with pytest.raises(ToolError, match="Invalid current date/time tool call"):
        asyncio.run(tool.invoke(call))


@pytest.mark.parametrize(
    "clock_value",
    [datetime(2026, 10, 12), "2026-10-12"],
)
def test_current_datetime_tool_rejects_invalid_clock(clock_value: object) -> None:
    tool = CurrentDateTimeTool(
        clock=lambda: clock_value,  # type: ignore[return-value]
        utc_offset_minutes=0,
    )

    with pytest.raises(ToolError, match="Clock returned an invalid value"):
        asyncio.run(tool.invoke(ToolCall("get_current_datetime", {}, "call-time")))
