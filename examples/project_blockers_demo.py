"""Run a read-only synthetic project through the existing tool-calling loop."""

import argparse
import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date

import httpx

from app.agents import AgentLoop
from app.chat import ChatRequest, ChatService
from app.prompts import PromptBuilder
from app.providers import OpenAIProvider, ProviderConfig
from app.tools import (
    BaseTool,
    ToolCall,
    ToolDefinition,
    ToolExecutor,
    ToolParameter,
    ToolRegistry,
    ToolResult,
)

PROJECT = "DEMO-1"
START, END = "2026-12-14", "2026-12-20"
QUESTION = f"请查询当前项目在 {START} 至 {END} 到期的阻塞任务，列出编号和原因。"
SCENARIOS = ("success", "invalid_date", "empty", "timeout")


@dataclass(frozen=True)
class Blocker:
    task_id: str
    due: date
    reason: str


class ProjectBlockersTool(BaseTool):
    """Let the model filter the project already selected by the host."""

    _definition = ToolDefinition(
        "list_project_blockers",
        "List currently blocked tasks due within a date range in the current project.",
        (
            ToolParameter("start_date", "Inclusive start date in YYYY-MM-DD."),
            ToolParameter("end_date", "Inclusive end date in YYYY-MM-DD."),
        ),
    )

    def __init__(
        self,
        project: str,
        read_blockers: Callable[[str], Awaitable[tuple[Blocker, ...]]],
        *,
        timeout: float = 1.0,
    ) -> None:
        self._project = project
        self._read_blockers = read_blockers
        self._timeout = timeout

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, call: ToolCall) -> ToolResult:
        args = call.arguments
        try:
            if call.tool_name != self.definition.name or set(args) != {
                "start_date",
                "end_date",
            }:
                raise ValueError
            start, end = (_parse_date(args[key]) for key in ("start_date", "end_date"))
            if not 0 <= (end - start).days < 31:
                raise ValueError
        except ValueError:
            return _result("invalid_arguments")

        try:
            async with asyncio.timeout(self._timeout):
                blockers = await self._read_blockers(self._project)
        except TimeoutError:
            return _result("timeout")

        return _result(
            "ok",
            tuple(blocker for blocker in blockers if start <= blocker.due <= end),
        )


def _parse_date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError
    return parsed


def _result(status: str, blockers: tuple[Blocker, ...] = ()) -> ToolResult:
    data: dict[str, object] = {"status": status}
    if status == "ok":
        data["tasks"] = [
            {"task_id": item.task_id, "reason": item.reason} for item in blockers
        ]
    else:
        data["message"] = {
            "invalid_arguments": "Supply ordered YYYY-MM-DD dates within 31 days.",
            "timeout": "The task source timed out. The result is unknown.",
        }[status]
    return ToolResult(json.dumps(data, ensure_ascii=False))


def _mock_model(scenario: str, request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    tool_results = [
        message for message in payload["messages"] if message["role"] == "tool"
    ]
    if not tool_results:
        start, end = {
            "invalid_date": ("2026-02-30", END),
            "empty": ("2026-12-19", END),
        }.get(scenario, (START, END))
        message = {
            "content": None,
            "tool_calls": [
                {
                    "id": "demo-call-1",
                    "type": "function",
                    "function": {
                        "name": ProjectBlockersTool._definition.name,
                        "arguments": json.dumps({"start_date": start, "end_date": end}),
                    },
                }
            ],
        }
    else:
        if tool_results[-1]["tool_call_id"] != "demo-call-1":
            raise RuntimeError("Tool response did not preserve the demo call ID.")
        data = json.loads(tool_results[-1]["content"])
        text = {
            "invalid_arguments": "查询日期无效，请提供正确的日期范围。",
            "timeout": "查询超时，目前无法确定有哪些阻塞任务。",
        }.get(data["status"])
        if data["status"] == "ok":
            text = (
                "；".join(
                    f"{task['task_id']}：{task['reason']}" for task in data["tasks"]
                )
                or "这段日期没有到期的阻塞任务。"
            )
        message = {"content": text}
    return httpx.Response(200, json={"choices": [{"message": message}]})


async def run_demo(
    scenario: str = "success", *, live_config: ProviderConfig | None = None
) -> dict[str, object]:
    blockers = {
        PROJECT: (
            Blocker("TASK-17", date(2026, 12, 14), "等待测试环境"),
            Blocker("TASK-29", date(2026, 12, 18), "等待接口联调"),
            Blocker("TASK-41", date(2026, 12, 21), "等待验收"),
        ),
        "DEMO-2": (Blocker("OTHER-10", date(2026, 12, 16), "另一个项目的阻塞"),),
    }

    async def read_blockers(project: str) -> tuple[Blocker, ...]:
        if scenario == "timeout":
            await asyncio.Event().wait()
        return blockers[project]

    registry = ToolRegistry()
    registry.register(ProjectBlockersTool(PROJECT, read_blockers, timeout=0.05))
    config = live_config or ProviderConfig(
        "synthetic", "https://demo.test/v1", "demo", 5
    )
    transport = (
        None
        if live_config
        else httpx.MockTransport(lambda request: _mock_model(scenario, request))
    )
    provider = OpenAIProvider(config, transport=transport)
    try:
        agent = AgentLoop(
            ChatService(provider, PromptBuilder()),
            ToolExecutor(registry),
            registry.list_tools(),
            max_iterations=3,
        )
        result = await agent.run(
            ChatRequest(
                user_prompt=QUESTION,
                system_prompt=(
                    "先查询当前项目。仅根据工具结果回答，列出任务编号和原因。"
                    "如果查询失败，请说明结果未知，不得把失败当作无任务。"
                ),
            )
        )
    finally:
        await provider.close()

    return {
        "mode": "live-model" if live_config else "model-fixture",
        "scenario": scenario,
        "project": PROJECT,
        "question": QUESTION,
        "calls": [
            {
                "call_id": call.call_id,
                "tool": call.tool_name,
                "arguments": dict(call.arguments),
            }
            for message in result.messages
            for call in message.tool_calls
        ],
        "tool_results": [
            {"call_id": message.tool_call_id, "result": message.content}
            for message in result.messages
            if message.role == "tool"
        ],
        "answer": result.response,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="success")
    parser.add_argument(
        "--live", action="store_true", help="Use OpenAI with synthetic data."
    )
    args = parser.parse_args()
    config = None
    if args.live:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or args.scenario != "success":
            parser.error("--live requires OPENAI_API_KEY and the success scenario.")
        model = os.getenv("OPENAGENT_DEMO_MODEL", "gpt-5-mini")
        config = ProviderConfig(api_key, "https://api.openai.com/v1", model, 30)
    trace = asyncio.run(run_demo(args.scenario, live_config=config))
    print(json.dumps(trace, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
