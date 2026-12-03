"""E1 异步 subagent 的行为测试。

覆盖 plan 验收：
- async 派发后母 turn 不阻塞，可继续走完
- 子完成后的通知出现在母日志（source="subagent-notice" 可区分）
- sync 模式行为与现状一致（回归）
- subagent_send：运行中拒绝、完成后追加对话
- dispose 取消后台任务
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
from agent_framework.session_log import SessionLog
from agent_framework.subagent import SubagentTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    """剧本回放：子代理请求（system 以"你是子代理"开头）挂起 0.3s 再回，母请求立即回。

    用挂起制造"子还在跑、母已继续"的时序窗口，使 async 语义可稳定断言。
    """

    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        system = request.messages[0]["content"] if request.messages else ""
        if system.startswith("你是子代理"):
            await asyncio.sleep(0.3)
        page = self._pages.pop(0)
        for chunk in page:
            yield chunk


def page_text(t):
    return [TextDelta(text=t), Finish(reason="stop")]


def page_call(name, args):
    import json
    return [ToolCallChunk(id="c0", name=name, arguments=json.dumps(args)), Finish(reason="tool_calls")]


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    parent_log = SessionLog(session_id="main", logdir_path=str(tmp_path / "sessions"))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("主提示"))
    # 真实场景由 Agent.__init__ 注册；工具级测试手动补齐（async 通知回写依赖它）
    ctx.set_service("session_log", parent_log)

    plugin = SubagentTools(sessions_dir=str(tmp_path / "sessions"), parent_session_id="main")
    dispose = plugin.setup(ctx)

    return SimpleNamespace(
        ctx=ctx, log=parent_log, registry=registry, plugin=plugin,
        dispose=dispose, sessions=str(tmp_path / "sessions"),
    )


def execute(env, name, args):
    return run(env.registry.execute_tool(name, "cid", args))


def notice_events(env):
    return [e for e in env.log.events()
            if e.type == "user/message" and getattr(e, "source", None) == "subagent-notice"]


def multi_step(env, coro_factory):
    """在同一事件循环里跑多步异步场景。

    async 子代理依赖宿主循环存活：asyncio.run 退出时会取消未完成任务，
    因此派发与等待必须同循环（真实 CLI 是长活循环，不存在此问题）。
    """
    return run(coro_factory())


# ---------------------------------------------------------------------------
# async 派发：立即返回 + 完成通知
# ---------------------------------------------------------------------------

class TestAsyncDispatch:
    def test_async_returns_immediately(self, env):
        """async：工具立即返回 running，不等子跑完。"""
        llm = FakeLLM([page_text("子的汇报")])
        env.ctx.set_service("llm", llm)

        start = time.monotonic()
        result = execute(env, "subagent", {"task": "做一件事", "mode": "async"})
        elapsed = time.monotonic() - start

        assert elapsed < 0.2                          # 没等 0.3s 的子任务
        assert result.is_error is False
        assert result.result["status"] == "running"
        assert result.result["agent_id"] == "main-sub1"
        assert "不要预测" in result.result["notice"]    # Claude 风格纪律文案

    def test_completion_notice_written_to_parent_log(self, env):
        """子完成：母日志出现 source=subagent-notice 的通知，含子回答。"""
        llm = FakeLLM([page_text("子已把文件整理完毕")])
        env.ctx.set_service("llm", llm)

        async def scenario():
            result = await env.registry.execute_tool(
                "subagent", "cid", {"task": "整理文件", "mode": "async"}
            )
            await asyncio.sleep(0.5)               # 同循环等子跑完
            return result

        result = multi_step(env, scenario)
        assert result.result["status"] == "running"

        notices = notice_events(env)
        assert len(notices) == 1
        assert "main-sub1 已完成" in notices[0].content
        assert "子已把文件整理完毕" in notices[0].content

    def test_parent_suspends_until_async_child_completes(self, env):
        """验收①：收尾时仍有后台子代理 → 母挂起等待，通知到达后整合并收尾。

        旧语义（母直接结束、通知等下一次用户输入）已废弃：通知若没人消费，
        用户可能永远看不到子代理结果。
        """
        llm = FakeLLM([
            page_call("subagent", {"task": "探索", "mode": "async"}),
            page_text("先说明一下进度"),                 # 首次想收尾 → 触发挂起
            page_text("子的探索结果"),                   # 子代理的汇报
            page_text("整合后的最终答复"),                # 母收到通知后收尾
        ])
        env.ctx.set_service("llm", llm)
        agent = Agent(env.ctx, env.log)

        async def scenario():
            start = time.monotonic()
            answer = await agent.run_turn("派个后台子代理")
            elapsed = time.monotonic() - start
            return answer, elapsed

        answer, elapsed = multi_step(env, scenario)

        assert answer == "整合后的最终答复"              # 子结果被消费进最终答复
        assert elapsed >= 0.25                          # 母确实等子跑完（子挂起 0.3s）
        assert len(llm.requests) == 4                    # 3 步母 + 1 次子
        assert notice_events(env)                        # 完成通知已回写母日志
        # 挂起提示已作为 system-reminder 进母日志（source 可审计）
        waits = [e for e in env.log.events() if getattr(e, "source", None) == "subagent-wait"]
        assert len(waits) == 1

    def test_parent_not_suspended_without_async_child(self, env):
        """回归：没有后台子代理时收尾行为不变（不注入挂起提示）。"""
        llm = FakeLLM([page_text("直接答复")])
        env.ctx.set_service("llm", llm)
        agent = Agent(env.ctx, env.log)

        answer = multi_step(env, lambda: agent.run_turn("你好"))

        assert answer == "直接答复"
        assert len(llm.requests) == 1
        assert not [e for e in env.log.events() if getattr(e, "source", None) == "subagent-wait"]


# ---------------------------------------------------------------------------
# subagent_send
# ---------------------------------------------------------------------------

class TestSubagentSend:
    def test_send_to_running_agent_denied(self, env):
        """运行中的子代理：send 拒绝（等完成通知）。"""
        llm = FakeLLM([page_text("子的汇报")])
        env.ctx.set_service("llm", llm)

        async def scenario():
            first = await env.registry.execute_tool(
                "subagent", "cid", {"task": "干活", "mode": "async"}
            )
            send = await env.registry.execute_tool(
                "subagent_send", "cid", {"to": "main-sub1", "message": "催一下"}
            )
            await asyncio.sleep(0.5)                   # 收尾：让子退出挂起，避免循环残留任务
            return first, send

        _, send = multi_step(env, scenario)
        assert send.is_error is True
        assert "仍在运行" in str(send.result)

    def test_send_after_completion_appends_turn(self, env):
        """完成后 send：向子代理追加一轮对话，拿到新回答。"""
        llm = FakeLLM([
            page_text("第一轮结果"),
            page_text("第二轮追加回答"),
        ])
        env.ctx.set_service("llm", llm)

        async def scenario():
            await env.registry.execute_tool(
                "subagent", "cid", {"task": "干活", "mode": "async"}
            )
            await asyncio.sleep(0.5)                  # 等子完成（通知已落盘）
            send = await env.registry.execute_tool(
                "subagent_send", "cid", {"to": "main-sub1", "message": "再查一下细节"}
            )
            return send

        send = multi_step(env, scenario)

        assert send.is_error is False
        assert send.result["ok"] is True
        assert send.result["answer"] == "第二轮追加回答"
        assert len(llm.requests) == 2                  # 子会话共两轮

    def test_send_unknown_agent(self, env):
        llm = FakeLLM([page_text("x")])
        env.ctx.set_service("llm", llm)

        result = execute(env, "subagent_send", {"to": "nope", "message": "hi"})
        assert result.is_error is True
        assert "未知子代理" in str(result.result)


# ---------------------------------------------------------------------------
# 生命周期
# ---------------------------------------------------------------------------

class TestLifecycle:
    def test_dispose_cancels_running_task(self, env):
        """dispose：仍在运行的后台子代理被取消，不再回写通知。"""
        llm = FakeLLM([page_text("子的汇报")])
        env.ctx.set_service("llm", llm)

        execute(env, "subagent", {"task": "慢活", "mode": "async"})
        task = env.plugin._tasks["main-sub1"]

        env.dispose()
        run(asyncio.sleep(0.05))

        assert task.cancelled()
        run(asyncio.sleep(0.5))                        # 等可能的（不应发生的）完成窗口
        assert notice_events(env) == []                # 被取消，无通知

    def test_sync_mode_unchanged(self, env):
        """验收③：sync 模式与现状完全一致——跑完才返回结果。"""
        llm = FakeLLM([page_text("同步结果")])
        env.ctx.set_service("llm", llm)

        start = time.monotonic()
        result = execute(env, "subagent", {"task": "做一件事"})
        elapsed = time.monotonic() - start

        assert result.is_error is False
        assert result.result["ok"] is True
        assert result.result["answer"] == "同步结果"
        assert result.result.get("status") is None      # 无 async 字段
        assert elapsed >= 0.25                          # 等子挂起跑完（子挂起 0.3s）
        assert len(env.plugin._tasks) == 0              # sync 不登记后台任务