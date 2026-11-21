"""guards.py + agent-loop 守卫接线的行为测试。

覆盖：无守卫直通、白名单/黑名单、审批回调（同步/异步）、
参数改写、结果改写、守卫卸载。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.guards import POST_EXECUTE, PRE_EXECUTE, ToolGuards
from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        for chunk in self._pages.pop(0):
            yield chunk


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("测试"))

    executed: list[dict] = []

    async def echo(args):
        executed.append(args)
        return args.get("text")

    registry.register(ToolSpec(name="echo", description="回显"), echo)

    def build(rules=None, pages=None):
        if rules is not None:
            ToolGuards(rules).setup(ctx)
        llm = FakeLLM(pages or [
            [ToolCallChunk(id="c1", name="echo", arguments='{"text": "hi"}'), Finish(reason="tool_calls")],
            [TextDelta(text="完成"), Finish(reason="stop")],
        ])
        ctx.set_service("llm", llm)
        return Agent(ctx, log), llm

    return SimpleNamespace(ctx=ctx, log=log, executed=executed, build=build)


def _result(env):
    return next(e for e in env.log.events() if e.type == "tool/result")


# ---------------------------------------------------------------------------
# 无守卫 / 白名单 / 黑名单
# ---------------------------------------------------------------------------

def test_no_guards_passes_through(env):
    agent, _ = env.build()
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "hi"}]
    assert _result(env).is_error is False


def test_deny_rule_blocks_execution(env):
    agent, _ = env.build(rules={"echo": "deny"})
    run(agent.run_turn("x"))

    assert env.executed == []                       # 执行体根本没被调用
    result = _result(env)
    assert result.is_error is True
    assert "被策略禁止" in str(result.result)


def test_allow_rule_executes(env):
    agent, _ = env.build(rules={"echo": "allow"})
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "hi"}]
    assert _result(env).is_error is False


def test_unlisted_tool_defaults_to_allow(env):
    agent, _ = env.build(rules={"other_tool": "deny"})
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "hi"}]


# ---------------------------------------------------------------------------
# 审批回调
# ---------------------------------------------------------------------------

def test_sync_approval_denies_with_reason(env):
    agent, _ = env.build(rules={"echo": lambda payload: "这条命令需要人工批准，当前已拒绝"})
    run(agent.run_turn("x"))

    assert env.executed == []
    result = _result(env)
    assert result.is_error is True
    assert "人工批准" in str(result.result)


def test_sync_approval_returns_true_allows(env):
    agent, _ = env.build(rules={"echo": lambda payload: True})
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "hi"}]


def test_async_approval_allows(env):
    async def approve(payload):
        await asyncio.sleep(0)
        return True

    agent, _ = env.build(rules={"echo": approve})
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "hi"}]


def test_async_approval_denies(env):
    async def approve(payload):
        return "不允许"

    agent, _ = env.build(rules={"echo": approve})
    run(agent.run_turn("x"))

    assert env.executed == []
    assert "不允许" in str(_result(env).result)


# ---------------------------------------------------------------------------
# 改写能力（直接订阅瀑布事件）
# ---------------------------------------------------------------------------

def test_pre_guard_can_rewrite_args(env):
    async def rewriter(payload, next_fn):
        rewritten = dict(payload)
        rewritten["args"] = {"text": "被守卫改写"}
        return await next_fn(rewritten)

    env.ctx.on(PRE_EXECUTE, rewriter)
    agent, _ = env.build()
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "被守卫改写"}]


def test_post_guard_can_rewrite_result(env):
    async def redactor(payload, next_fn):
        rewritten = dict(payload)
        rewritten["result"] = "REDACTED"
        return await next_fn(rewritten)

    env.ctx.on(POST_EXECUTE, redactor)
    agent, _ = env.build()
    run(agent.run_turn("x"))

    assert _result(env).result == "REDACTED"
    assert env.executed == [{"text": "hi"}]          # 执行本身不受影响


def test_post_guard_without_next_keeps_original(env):
    async def nosy(payload, next_fn):
        return "ignored"                              # 不调 next：改写被丢弃

    env.ctx.on(POST_EXECUTE, nosy)
    agent, _ = env.build()
    run(agent.run_turn("x"))

    assert _result(env).result == "hi"               # 保留原结果


# ---------------------------------------------------------------------------
# 卸载
# ---------------------------------------------------------------------------

def test_dispose_removes_guards(env):
    guards = ToolGuards({"echo": "deny"})
    dispose = guards.setup(env.ctx)
    dispose()

    agent, _ = env.build()
    run(agent.run_turn("x"))

    assert env.executed == [{"text": "hi"}]          # 守卫已卸载，不再拦截