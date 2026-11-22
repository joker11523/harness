"""工具结果序列化不变式测试。

工具返回不可 JSON 序列化的对象时，agent_loop 必须把它规范化为 is_error 文本，
保证落盘事件与后续请求编码都不会因工具返回值炸掉。
"""
import asyncio
import json

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


class _FakeLLM:
    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)

    async def stream(self, request):
        if not self._pages:
            raise RuntimeError("剧本用完")
        for chunk in self._pages.pop(0):
            yield chunk


def test_non_serializable_result_becomes_error(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("测试"))

    async def bad(args):
        return {"o": object()}  # dict 里嵌了不可序列化对象

    registry.register(ToolSpec(name="bad", description="", parameters={}), bad)

    ctx.set_service("llm", _FakeLLM([
        [ToolCallChunk(id="c1", name="bad", arguments="{}"), Finish(reason="tool_calls")],
        [TextDelta(text="done"), Finish(reason="stop")],
    ]))

    agent = Agent(ctx, log)
    out = run(agent.run_turn("go"))
    assert out == "done"

    event = next(e for e in log.events() if e.type == "tool/result")
    assert event.is_error is True
    assert "不可序列化" in str(event.result)

    # 投影仍是合法 JSON（不会因原始对象炸掉）
    json.dumps(agent.project_messages(), ensure_ascii=False)
