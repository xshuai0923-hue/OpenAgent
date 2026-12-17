"""Integration checks for the bounded synthetic business-tool demo."""

import asyncio
import json

import pytest

from app.tools import ToolCall
from examples.project_blockers_demo import END, START, ProjectBlockersTool, run_demo


@pytest.mark.parametrize(
    ("scenario", "status", "task_ids"),
    [
        ("success", "ok", ["TASK-17", "TASK-29"]),
        ("empty", "ok", []),
        ("invalid_date", "invalid_arguments", None),
        ("timeout", "timeout", None),
    ],
)
def test_model_tool_round_trip(scenario, status, task_ids):
    trace = asyncio.run(run_demo(scenario))
    [call] = trace["calls"]
    [reply] = trace["tool_results"]
    assert call["tool"] == "list_project_blockers"
    assert call["call_id"] == reply["call_id"]
    assert set(call["arguments"]) == {"start_date", "end_date"}
    result = json.loads(reply["result"])
    assert result["status"] == status
    if task_ids is None:
        assert "tasks" not in result
    else:
        assert [item["task_id"] for item in result["tasks"]] == task_ids
    if scenario == "success":
        assert all(task_id in trace["answer"] for task_id in task_ids)
        assert "OTHER-10" not in trace["answer"]
    if scenario == "timeout":
        assert "无法确定" in trace["answer"]


@pytest.mark.parametrize(
    "arguments",
    [
        {"start_date": START},
        {"start_date": START, "end_date": END, "project_id": "DEMO-2"},
        {"start_date": END, "end_date": START},
        {"start_date": START, "end_date": "2027-01-31"},
        {"start_date": "20261214", "end_date": END},
    ],
)
def test_invalid_arguments_never_reach_the_data_source(arguments):
    async def unexpected_read(project):
        pytest.fail("Invalid input must not reach the data source.")

    tool = ProjectBlockersTool("DEMO-1", unexpected_read)
    reply = asyncio.run(tool.invoke(ToolCall(tool.definition.name, arguments)))
    assert json.loads(reply.content)["status"] == "invalid_arguments"
