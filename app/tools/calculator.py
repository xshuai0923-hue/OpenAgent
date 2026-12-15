"""Bounded decimal calculator with no code or I/O execution."""

import json
from decimal import Decimal, DecimalException, localcontext

from app.tools.base import BaseTool
from app.tools.exceptions import ToolError
from app.tools.models import ToolCall, ToolDefinition, ToolParameter, ToolResult

_MAX_EXPRESSION_LENGTH = 256
_MAX_LITERAL_DIGITS = 50
_MAX_NODES = 64
_MAX_DEPTH = 16
_MAX_RESULT_BYTES = 256


class _CalculatorParser:
    """Parse and evaluate the approved arithmetic grammar."""

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._position = 0
        self._nodes = 0

    def parse(self) -> Decimal:
        """Return one complete expression value or fail safely."""
        value = self._parse_expression(depth=0)
        self._skip_whitespace()
        if self._position != len(self._expression):
            raise ToolError("Calculator expression is invalid")
        return value

    def _parse_expression(self, *, depth: int) -> Decimal:
        value = self._parse_term(depth=depth)
        while True:
            operator = self._take_operator("+-")
            if operator is None:
                return value
            self._add_node()
            right = self._parse_term(depth=depth)
            value = value + right if operator == "+" else value - right

    def _parse_term(self, *, depth: int) -> Decimal:
        value = self._parse_factor(depth=depth)
        while True:
            operator = self._take_operator("*/")
            if operator is None:
                return value
            self._add_node()
            right = self._parse_factor(depth=depth)
            value = value * right if operator == "*" else value / right

    def _parse_factor(self, *, depth: int) -> Decimal:
        self._skip_whitespace()
        operator = self._peek()
        if operator in {"+", "-"}:
            self._position += 1
            self._add_node()
            value = self._parse_factor(depth=depth)
            return value if operator == "+" else -value
        if operator == "(":
            if depth >= _MAX_DEPTH:
                raise ToolError("Calculator expression is too deeply nested")
            self._position += 1
            value = self._parse_expression(depth=depth + 1)
            self._skip_whitespace()
            if self._peek() != ")":
                raise ToolError("Calculator expression is invalid")
            self._position += 1
            return value
        return self._parse_number()

    def _parse_number(self) -> Decimal:
        self._skip_whitespace()
        start = self._position
        digit_count = 0
        while self._peek().isdigit() and self._peek().isascii():
            self._position += 1
            digit_count += 1
        if self._peek() == ".":
            self._position += 1
            while self._peek().isdigit() and self._peek().isascii():
                self._position += 1
                digit_count += 1
        if digit_count == 0 or digit_count > _MAX_LITERAL_DIGITS:
            raise ToolError("Calculator numeric literal is invalid")
        self._add_node()
        try:
            return Decimal(self._expression[start : self._position])
        except DecimalException as error:
            raise ToolError("Calculator numeric literal is invalid") from error

    def _take_operator(self, allowed: str) -> str | None:
        self._skip_whitespace()
        value = self._peek()
        if not value or value not in allowed:
            return None
        self._position += 1
        return value

    def _skip_whitespace(self) -> None:
        while self._peek() in {" ", "\t", "\r", "\n"}:
            self._position += 1

    def _peek(self) -> str:
        if self._position >= len(self._expression):
            return ""
        return self._expression[self._position]

    def _add_node(self) -> None:
        self._nodes += 1
        if self._nodes > _MAX_NODES:
            raise ToolError("Calculator expression is too complex")


class CalculatorTool(BaseTool):
    """Evaluate one bounded arithmetic expression with decimal semantics."""

    _DEFINITION = ToolDefinition(
        name="calculate",
        description="Calculate a bounded decimal arithmetic expression.",
        parameters=(
            ToolParameter(
                name="expression",
                description="Decimal arithmetic using +, -, *, /, and parentheses.",
            ),
        ),
    )

    @property
    def definition(self) -> ToolDefinition:
        return self._DEFINITION

    async def invoke(self, call: ToolCall) -> ToolResult:
        arguments = dict(call.arguments)
        expression = arguments.get("expression")
        if (
            call.tool_name != self._DEFINITION.name
            or set(arguments) != {"expression"}
            or not isinstance(expression, str)
            or not expression.strip()
            or len(expression) > _MAX_EXPRESSION_LENGTH
            or not expression.isascii()
        ):
            raise ToolError("Calculator call is invalid")
        try:
            with localcontext() as context:
                context.prec = 50
                value = _CalculatorParser(expression).parse()
        except (DecimalException, ZeroDivisionError) as error:
            raise ToolError("Calculator evaluation failed") from error
        if not value.is_finite():
            raise ToolError("Calculator result is invalid")
        rendered = "0" if value.is_zero() else format(value, "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        content = json.dumps({"result": rendered}, separators=(",", ":"))
        if len(content.encode("utf-8")) > _MAX_RESULT_BYTES:
            raise ToolError("Calculator result is too large")
        return ToolResult(content=content)
