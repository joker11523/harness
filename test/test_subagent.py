"""subagent.py 的行为测试。

覆盖：主→子委托链路、子会话独立落盘、防递归（子表无 subagent）、
能力共享（llm/prompt/工具）、子失败不炸主 turn、截断、卸载。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
from agent_framework.session_log import SessionLog
from agent_framework.subagent import SubagentTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


def make_pages(*texts):
    return [[TextDelta(text=t), Finish(reason="stop")] for t in texts]


class FakeLLM:
    """按调用次序回放剧本页；tool_call 页由构造方显式给出。"""

    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        if not self._pages:
            raise RuntimeError("FakeLLM 剧本用完")
        page = self._pages.pop(0)
        for chunk in page:
            yield chunk

    @property
    def remaining(self):
        return len(self._pages)


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="main", logdir_path=str(tmp_path / "sessions"))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("主提示"))

    async def echo(args):
        return args.get("text", "")

    registry.register(ToolSpec(name="echo", description="回显"), echo)
    return SimpleNamespace(
        ctx=ctx, log=log, registry=registry, sessions=str(tmp_path / "sessions")
    )


def mount_subagent(env):
    plugin = SubagentTools(sessions_dir=env.sessions, parent_session_id="main")
    dispose = plugin.setup(env.ctx)
    return plugin, dispose


# ---------------------------------------------------------------------------
# 委托链路
# ---------------------------------------------------------------------------

def test_subagent_delegation_roundtrip(env):
    """主 agent 调 subagent 工具 → 子跑一轮 → 汇报进主 tool/result。"""
    # 剧本：页1 主agent 发起 tool_call(subagent)；页2 子agent 干活（用 echo）；页3 主 agent 汇总
    subagent_call = [
        ToolCallChunk(id="c0", name="subagent", arguments='{"task": "帮我查看示例文本"}'),
        Finish(reason="tool_calls"),
    ]
    sub_first = [
        ToolCallChunk(id="c1", name="echo", arguments='{"text": "示例文本"}'),
        Finish(reason="tool_calls"),
    ]
    sub_final = make_pages("子任务完成：看到了 示例文本")[0]
    main_final = make_pages("子代理报告：看到了示例文本")[0]

    llm = FakeLLM([subagent_call, sub_first, sub_final, main_final])
    env.ctx.set_service("llm", llm)
    mount_subagent(env)
    agent = Agent(env.ctx, env.log)

    out = run(agent.run_turn("请用子代理查看示例文本"))

    assert out == "子代理报告：看到了示例文本"
    # 主会话事件：subagent 的 tool/call + tool/result 落在主日志
    types = [e.type for e in env.log.events()]
    assert "tool/call" in types and "tool/result" in types
    call = next(e for e in env.log.events() if e.type == "tool/call")
    assert call.tool_name == "subagent"
    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert result.is_error is False
    assert "子任务完成" in str(result.result)

    # 子会话独立落库（sessions.db 中存在 main-sub 开头的独立会话）
    sub_ids = [s["id"] for s in SessionLog.list_sessions(env.sessions)
               if s["id"].startswith("main-sub")]
    assert len(sub_ids) == 1

    # 母子会话各自可 replay
    sub_log = SessionLog(session_id=sub_ids[0], logdir_path=env.sessions)
    sub_events = sub_log.replay()
    assert any(e.type == "user/message" and "示例文本" in e.content for e in sub_events)


def test_child_registry_excludes_subagent(env):
    """防递归：子注册表里没有 subagent 工具。"""
    mount_subagent(env)
    child = SubagentTools._child_registry(env.ctx)
    names = {s.name for s, _ in child.entries()}
    assert "subagent" in {s.name for s, _ in env.registry.entries()}   # 主表有
    assert "subagent" not in names                                       # 子表没有
    assert "echo" in names                                               # 其他工具照常复制


def test_child_registry_is_copy_not_reference(env):
    """子表独立：往子表注册不反写主表。"""
    mount_subagent(env)
    child = SubagentTools._child_registry(env.ctx)

    async def extra(_args):
        return "x"

    child.register(ToolSpec(name="child_only", description="只在子表"), extra)

    assert {s.name for s, _ in env.registry.entries()} == {"echo", "subagent", "subagent_send"}


def test_shared_llm_and_prompt(env):
    """子 agent 共用主 llm 实例；system_prompt 按 A1 独立派生（身份段+继承固定段）。"""
    pages = [
        [ToolCallChunk(id="c0", name="subagent", arguments='{"task": "hi"}'), Finish(reason="tool_calls")],
        make_pages("子的回复")[0],
        make_pages("收到")[0],
    ]
    llm = FakeLLM(pages)
    env.ctx.set_service("llm", llm)
    mount_subagent(env)
    agent = Agent(env.ctx, env.log)
    run(agent.run_turn("x"))

    # 3 次请求：主发起、子干活、主收尾——都打在同个 FakeLLM 上
    assert len(llm.requests) == 3
    # A1：子用独立身份段开场，不复用母提示词；母固定段（"主提示"）被继承
    from agent_framework.subagent import SUBAGENT_IDENTITY
    assert llm.requests[1].messages[0]["content"] == SUBAGENT_IDENTITY + "\n\n主提示"


def test_subagent_failure_returns_error_result(env):
    """子代理内部出错（步数熔断）：主 turn 不炸，错误转结果回灌。"""
    main_call = [ToolCallChunk(id="c0", name="subagent", arguments='{"task": "x"}'), Finish(reason="tool_calls")]
    # 子的剧本：调 echo → 子还想继续（tool_calls finish）→ 超过子 max_steps=1 → RuntimeError
    loop_page = [ToolCallChunk(id="k1", name="echo", arguments="{}"), Finish(reason="tool_calls")]

    llm = FakeLLM([main_call, loop_page, make_pages("主收尾")[0]])
    env.ctx.set_service("llm", llm)
    plugin = SubagentTools(sessions_dir=env.sessions, parent_session_id="main", max_steps=1)
    plugin.setup(env.ctx)
    agent = Agent(env.ctx, env.log)

    out = run(agent.run_turn("x"))
    assert out == "主收尾"
    # 子失败被 SubagentTools 转成结构化失败报告（工具不抛异常，is_error=False）
    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert result.is_error is False
    assert "最大步数" in str(result.result)     # 失败原因（RuntimeError 文本）在结果里
    assert "RuntimeError" in str(result.result)


def test_missing_task_is_error(env):
    """缺 task 参数：工具层报错回灌。"""
    pages = [
        [ToolCallChunk(id="c0", name="subagent", arguments="{}"), Finish(reason="tool_calls")],
        make_pages("主收尾")[0],
    ]
    llm = FakeLLM(pages)
    env.ctx.set_service("llm", llm)
    mount_subagent(env)
    agent = Agent(env.ctx, env.log)

    out = run(agent.run_turn("x"))
    assert out == "主收尾"
    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert result.is_error is True
    assert "task" in str(result.result)


def test_long_answer_truncated(env):
    """子回复超长：截断并打标。"""
    long_answer = "长" * 100
    pages = [
        [ToolCallChunk(id="c0", name="subagent", arguments='{"task": "x"}'), Finish(reason="tool_calls")],
        make_pages(long_answer)[0],
        make_pages("主收尾")[0],
    ]
    llm = FakeLLM(pages)
    env.ctx.set_service("llm", llm)
    plugin = SubagentTools(
        sessions_dir=env.sessions, parent_session_id="main", max_result_chars=50
    )
    plugin.setup(env.ctx)
    agent = Agent(env.ctx, env.log)

    run(agent.run_turn("x"))
    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert "已截断" in str(result.result)


def test_dispose_removes_subagent_tool(env):
    """卸载插件：subagent / subagent_send 工具从主表消失。"""
    plugin, dispose = mount_subagent(env)
    assert {s.name for s, _ in env.registry.entries()} == {"echo", "subagent", "subagent_send"}
    dispose()
    assert {s.name for s, _ in env.registry.entries()} == {"echo"}