"""Bounded server-owned current date/time tool."""

import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from app.tools.base import BaseTool
from app.tools.exceptions import ToolError
from app.tools.models import ToolCall, ToolDefinition, ToolResult


class CurrentDateTimeTool(BaseTool):
    """Return one clock instant converted to a validated fixed UTC offset."""

    _DEFINITION = ToolDefinition(
        name="get_current_datetime",
        description="Return the configured local current date and time.",
    )

    def __init__(
        self,
        *,
        clock: Callable[[], datetime],
        utc_offset_minutes: int,
    ) -> None:
        if (
            isinstance(utc_offset_minutes, bool)
            or not isinstance(utc_offset_minutes, int)
            or not -840 <= utc_offset_minutes <= 840
        ):
            raise ToolError("Current date/time offset is invalid")
        self._clock = clock
        self._utc_offset_minutes = utc_offset_minutes

    @property
    def definition(self) -> ToolDefinition:
        return self._DEFINITION

    async def invoke(self, call: ToolCall) -> ToolResult:
        if call.tool_name != self._DEFINITION.name or dict(call.arguments) != {}:
            raise ToolError("Invalid current date/time tool call")
        value = self._clock()
        if (
            not isinstance(value, datetime)
            or value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ToolError("Clock returned an invalid value")
        offset = timezone(timedelta(minutes=self._utc_offset_minutes))
        local_value = value.astimezone(offset).replace(microsecond=0)
        content = json.dumps(
            {
                "current_datetime": local_value.isoformat(),
                "utc_offset_minutes": self._utc_offset_minutes,
            },
            separators=(",", ":"),
        )
        if len(content.encode("utf-8")) >= 1024:
            raise ToolError("Current date/time result is invalid")
        return ToolResult(content=content)
