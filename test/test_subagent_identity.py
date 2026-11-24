"""A1 子代理独立身份的行为测试（plan 验收项）。

覆盖：
- 子代理请求的 system 消息与母会话不同（身份段置顶）
- 继承母 provider 的固定段（结果汇报准则等全员适用内容）
- 不继承母身份段与运行时上下文段（记忆召回不泄漏给子代理）
- 母 provider 为自定义实现时的退化行为
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.llm.base import Finish, TextDelta
from agent_framework.session_log import SessionLog
from agent_framework.subagent import SUBAGENT_IDENTITY, SubagentTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    """单页剧本：一次文本回复即收尾。"""

    model_name = "fake-model"

    def __init__(self):
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        yield TextDelta(text="子代理已完成任务")
        yield Finish(reason="stop")


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="main", logdir_path=str(tmp_path / "sessions"))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    provider = SystemPromptProvider(
        "## 结果汇报准则\n- 只汇报实际观察到的事实。",
        "## 工具使用规范\n- 优先用专用工具，shell 兑底。",
    )
    provider.set_identity("你是主代理，负责指挥子代理。")
    ctx.set_service("system_prompt", provider)

    llm = FakeLLM()
    ctx.set_service("llm", llm)

    SubagentTools(
        sessions_dir=str(tmp_path / "sessions"), parent_session_id="main"
    ).setup(ctx)

    return SimpleNamespace(ctx=ctx, log=log, llm=llm, provider=provider)


# ---------------------------------------------------------------------------
# SystemPromptProvider 身份段单元行为
# ---------------------------------------------------------------------------

class TestIdentityApi:
    def test_build_starts_with_identity(self):
        p = SystemPromptProvider("固定段")
        p.set_identity("身份段")
        assert p.build().startswith("身份段")

    def test_identity_empty_is_noop(self):
        p = SystemPromptProvider("固定段")
        p.set_identity("   ")
        assert p.build() == "固定段"

    def test_fixed_sections_copy_not_reference(self):
        p = SystemPromptProvider("A", "B")
        copied = p.fixed_sections()
        copied.append("C")
        assert p.fixed_sections() == ["A", "B"]        # 副本，改不动原件


# ---------------------------------------------------------------------------
# 子代理身份派生（端到端）
# ---------------------------------------------------------------------------

class TestSubagentIdentity:
    def test_sub_system_message_differs_from_parent(self, env):
        """验收①：子会话发给模型的 system 与母会话不同。"""
        parent_system = env.provider.build()
        result = run(env.ctx.get_service("tools").execute_tool(
            "subagent", "cid", {"task": "做一件事"}
        ))

        assert result.is_error is False
        sub_system = env.llm.requests[0].messages[0]["content"]
        assert sub_system != parent_system
        assert sub_system.startswith("你是子代理")

    def test_sub_identity_is_first(self, env):
        """验收②：build() 输出以身份段开头（SUBAGENT_IDENTITY）。"""
        run(env.ctx.get_service("tools").execute_tool(
            "subagent", "cid", {"task": "做一件事"}
        ))

        sub_system = env.llm.requests[0].messages[0]["content"]
        assert sub_system.split("\n\n")[0] == SUBAGENT_IDENTITY

    def test_sub_inherits_fixed_sections(self, env):
        """继承：母 provider 的固定段（结果汇报准则）传给子代理。"""
        run(env.ctx.get_service("tools").execute_tool(
            "subagent", "cid", {"task": "做一件事"}
        ))

        sub_system = env.llm.requests[0].messages[0]["content"]
        assert "结果汇报准则" in sub_system           # 固定段继承
        assert "工具使用规范" in sub_system             # 固定段继承
        assert "你是主代理" not in sub_system           # 母身份不继承

    def test_runtime_context_not_leaked_to_sub(self, env):
        """隔离：母会话的运行时上下文（记忆召回）不进子的 system。"""
        env.provider.set_context_section("母会话刚召回的记忆：用户喜欢 Python")

        run(env.ctx.get_service("tools").execute_tool(
            "subagent", "cid", {"task": "做一件事"}
        ))

        sub_system = env.llm.requests[0].messages[0]["content"]
        assert "母会话刚召回的记忆" not in sub_system
        assert "system-reminder" not in sub_system     # 母的动态注入不泄漏

    def test_custom_parent_provider_degrades_gracefully(self, tmp_path):
        """母 provider 不是 SystemPromptProvider：退化为纯身份，不 crash。"""

        class CustomProvider:
            def build(self):
                return "自定义 provider"

        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        ctx.set_service("system_prompt", CustomProvider())
        llm = FakeLLM()
        ctx.set_service("llm", llm)
        SubagentTools(
            sessions_dir=str(tmp_path / "s"), parent_session_id="main"
        ).setup(ctx)

        result = run(registry.execute_tool("subagent", "cid", {"task": "做一件事"}))

        assert result.is_error is False
        assert llm.requests[0].messages[0]["content"] == SUBAGENT_IDENTITY

    def test_sub_session_log_replay_keeps_distinct_system(self, env, tmp_path):
        """验收①的 replay 视角：子会话日志独立落盘，投影出的 system 与母不同。

        存储无关断言：不假设底层是 JSONL 文件还是 SQLite，
        只依赖 SessionLog(session_id, dir).replay() 契约。
        """
        run(env.ctx.get_service("tools").execute_tool(
            "subagent", "cid", {"task": "做一件事"}
        ))

        fresh = SessionLog(session_id="main-sub1", logdir_path=str(tmp_path / "sessions"))
        sub_events = fresh.replay()
        assert len(sub_events) >= 4                # turn/start, user/message, assistant, turn/end

        # 母会话投影 ≠ 子会话的 system（子带独立身份）
        sub_system = env.llm.requests[0].messages[0]["content"]
        assert sub_system.startswith("你是子代理")
        assert env.provider.build().startswith("你是主代理")