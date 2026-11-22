"""重复工具调用提醒插件测试。

覆盖：
1. 计数到阈值才提醒，且不否决/不改写结果；
2. 用户插话（turn/started）重置链条；
3. 参数不同不累积；
4. 端到端：提醒作为 user/message(source=repeat-tool-reminder) 注入，
   且必须排在触发它的 tool/result 之后。
"""
import asyncio

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.events import UserMessage
from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
from agent_framework.plugins.repeat_tool_reminder import RepeatToolReminder
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


def _payload(name="echo", args=None, call_id="c1"):
    return {
        "call_id": call_id,
        "tool_name": name,
        "args": args if args is not None else {"x": 1},
        "result": {"ok": True},
        "is_error": False,
    }


# ---------------------------------------------------------------------------
# 水位线级：计数 / 阈值 / 重置 / 不否决
# ---------------------------------------------------------------------------

def test_reminder_only_at_threshold_and_never_vetoes():
    ctx = Context()
    plugin = RepeatToolReminder(thresholds=(3,))
    dispose = plugin.setup(ctx)
    try:
        d1 = run(ctx.emit_waterfall("tools/post-execute", _payload(call_id="c1")))
        d2 = run(ctx.emit_waterfall("tools/post-execute", _payload(call_id="c2")))
        d3 = run(ctx.emit_waterfall("tools/post-execute", _payload(call_id="c3")))
    finally:
        dispose()

    assert not d1.get("additionalContexts")
    assert not d2.get("additionalContexts")
    extra = d3.get("additionalContexts")
    assert extra and extra[0]["source"] == "repeat-tool-reminder"
    assert d3["result"] == {"ok": True}  # 只提醒，不改结果


def test_turn_started_resets_chain():
    ctx = Context()
    plugin = RepeatToolReminder(thresholds=(3,))
    dispose = plugin.setup(ctx)
    try:
        run(ctx.emit_waterfall("tools/post-execute", _payload(call_id="c1")))
        run(ctx.emit_waterfall("tools/post-execute", _payload(call_id="c2")))
        run(ctx.emit("turn/started", {}))          # 用户插话 → 重置
        d3 = run(ctx.emit_waterfall("tools/post-execute", _payload(call_id="c3")))
    finally:
        dispose()

    assert not d3.get("additionalContexts")        # 重置后只算 1 次


def test_different_arguments_do_not_accumulate():
    ctx = Context()
    plugin = RepeatToolReminder(thresholds=(3,))
    dispose = plugin.setup(ctx)
    try:
        run(ctx.emit_waterfall("tools/post-execute", _payload(args={"x": 1}, call_id="c1")))
        run(ctx.emit_waterfall("tools/post-execute", _payload(args={"x": 2}, call_id="c2")))
        d3 = run(ctx.emit_waterfall("tools/post-execute", _payload(args={"x": 1}, call_id="c3")))
    finally:
        dispose()

    # {x:1} 出现第 2 次（中间隔了 {x:2}），未达 3 阈值
    assert not d3.get("additionalContexts")


# ---------------------------------------------------------------------------
# 端到端：注入顺序（提醒在 tool/result 之后）
# ---------------------------------------------------------------------------

class _FakeLLM:
    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)

    async def stream(self, request):
        if not self._pages:
            raise RuntimeError("剧本用完")
        for chunk in self._pages.pop(0):
            yield chunk


def test_reminder_injected_after_tool_result(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("测试"))

    async def echo(args):
        return {"ok": True}

    registry.register(ToolSpec(name="echo", description="echo", parameters={}), echo)

    plugin = RepeatToolReminder(thresholds=(2,))
    plugin.setup(ctx)

    pages = [
        [ToolCallChunk(id="c1", name="echo", arguments='{"x": 1}'), Finish(reason="tool_calls")],
        [ToolCallChunk(id="c2", name="echo", arguments='{"x": 1}'), Finish(reason="tool_calls")],
        [TextDelta(text="done"), Finish(reason="stop")],
    ]
    ctx.set_service("llm", _FakeLLM(pages))

    agent = Agent(ctx, log)
    out = run(agent.run_turn("开始"))
    assert out == "done"

    events = log.events()
    note_idx = [
        i for i, e in enumerate(events)
        if isinstance(e, UserMessage) and e.source == "repeat-tool-reminder"
    ]
    assert len(note_idx) == 1
    idx = note_idx[0]
    # 提醒必须紧跟（排在）触发它的工具结果之后
    assert events[idx - 1].type == "tool/result"
    assert events[idx - 1].tool_name == "echo"

    # 投影后模型能看到这条提醒
    messages = agent.project_messages()
    assert any(
        m["role"] == "user" and "重复" in (m.get("content") or "")
        for m in messages
    )
