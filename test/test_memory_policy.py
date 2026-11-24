"""plan C1/C2：记忆体积预算与分类排序的行为测试。"""
import asyncio

import pytest

from agent_framework import Context
from agent_framework.memory import JsonlMemory, MemoryPlugin
from agent_framework.system_prompt import SystemPromptProvider


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def log_sink():
    """捕获 loguru WARNING 日志，供告警断言。"""
    from agent_framework.log import logger

    msgs: list[str] = []
    sink_id = logger.add(lambda m: msgs.append(str(m)), level="WARNING")
    yield msgs
    logger.remove(sink_id)


def make_env(tmp_path, **plugin_kwargs):
    ctx = Context()
    provider = SystemPromptProvider("测试")
    ctx.set_service("system_prompt", provider)
    backend = JsonlMemory(tmp_path / "memory" / "m.jsonl")
    plugin = MemoryPlugin(backend, **plugin_kwargs)
    plugin.setup(ctx)
    return ctx, provider, backend, plugin


# ---------------------------------------------------------------------------
# C1 记忆体积预算
# ---------------------------------------------------------------------------

class TestBudget:
    def test_over_budget_truncates_with_notice(self, tmp_path, log_sink):
        """超预算：按相关度序截断，留截断说明，发告警日志。"""
        _, provider, backend, plugin = make_env(tmp_path, max_context_chars=120)

        run(backend.remember("第一条记忆内容很长" + "甲" * 80))
        run(backend.remember("第二条记忆内容也很长" + "乙" * 80))

        run(plugin._on_turn_started({"user_input": "记忆"}))

        text = provider.build()
        assert "第一条记忆内容很长" in text          # 高相关（排前）被保留
        assert "第二条记忆内容也很长" not in text     # 超预算被截断
        assert "超过注入预算未展示" in text           # 显式说明，非静默丢弃
        assert any("超预算" in m for m in log_sink)   # 告警日志

    def test_within_budget_keeps_all(self, tmp_path, log_sink):
        """预算内：全部注入，无告警。"""
        _, provider, backend, plugin = make_env(tmp_path, max_context_chars=40_000)

        run(backend.remember("短记忆甲"))
        run(backend.remember("短记忆乙"))

        run(plugin._on_turn_started({"user_input": "短记忆"}))

        text = provider.build()
        assert "短记忆甲" in text
        assert "短记忆乙" in text
        assert "未展示" not in text
        assert log_sink == []

    def test_no_hits_no_injection(self, tmp_path):
        """无命中：不写上下文段（预算逻辑不触发）。"""
        _, provider, _, plugin = make_env(tmp_path, max_context_chars=100)

        run(plugin._on_turn_started({"user_input": "完全无关的问题"}))

        assert "相关记忆" not in provider.build()
