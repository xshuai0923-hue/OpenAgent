"""Tests for the bounded server-owned calculator tool."""

import asyncio
import inspect

import pytest

from app.tools import CalculatorTool, ToolCall, ToolError


def _calculate(expression: object, **extra: object) -> str:
    arguments = {"expression": expression, **extra}
    result = asyncio.run(
        CalculatorTool().invoke(
            ToolCall(
                tool_name="calculate",
                arguments=arguments,
                call_id="call-1",
            )
        )
    )
    return result.content


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", '{"result":"7"}'),
        ("(1 + 2) * 3", '{"result":"9"}'),
        ("-.5 + +1.25", '{"result":"0.75"}'),
        ("1 / 3", '{"result":"0.33333333333333333333333333333333333333333333333333"}'),
        ("10.5000 - 0.5", '{"result":"10"}'),
    ],
)
def test_calculator_evaluates_only_bounded_decimal_grammar(
    expression: str,
    expected: str,
) -> None:
    assert _calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "",
        " ",
        "1 ** 2",
        "2 // 1",
        "2 ^ 3",
        "abs(1)",
        "1e3",
        "True",
        "__import__('os')",
        "1; 2",
        "１ + ２",
        "1 / 0",
        ".",
        "()",
    ],
)
def test_calculator_rejects_invalid_or_unsafe_expressions(expression: str) -> None:
    with pytest.raises(ToolError, match="Calculator"):
        _calculate(expression)


def test_calculator_rejects_wrong_name_argument_type_and_extra_fields() -> None:
    tool = CalculatorTool()

    with pytest.raises(ToolError, match="Calculator"):
        asyncio.run(
            tool.invoke(
                ToolCall(
                    tool_name="other",
                    arguments={"expression": "1+1"},
                )
            )
        )
    with pytest.raises(ToolError, match="Calculator"):
        _calculate(12)
    with pytest.raises(ToolError, match="Calculator"):
        _calculate("1+1", unexpected="value")


def test_calculator_enforces_expression_literal_node_and_depth_bounds() -> None:
    invalid = (
        "1" * 257,
        "1" * 51,
        "+".join("1" for _ in range(34)),
        "(" * 17 + "1" + ")" * 17,
    )

    for expression in invalid:
        with pytest.raises(ToolError, match="Calculator"):
            _calculate(expression)


def test_calculator_result_is_bounded_and_definition_is_exact() -> None:
    tool = CalculatorTool()

    assert tool.definition.name == "calculate"
    assert [parameter.name for parameter in tool.definition.parameters] == [
        "expression"
    ]
    assert tool.definition.parameters[0].required is True
    assert len(_calculate("1 / 7").encode("utf-8")) <= 256


def test_calculator_implementation_does_not_use_code_or_io_primitives() -> None:
    source = inspect.getsource(__import__("app.tools.calculator", fromlist=["*"]))
    forbidden = (
        "eval(",
        "exec(",
        "compile(",
        "subprocess",
        "socket",
        "httpx",
        "requests",
        "pathlib",
        "open(",
    )

    for value in forbidden:
        assert value not in source
