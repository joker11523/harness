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


# ---------------------------------------------------------------------------
# C2 记忆分类与排序（不可推导的隐性知识优先）
# ---------------------------------------------------------------------------

class TestMemoryKinds:
    def test_add_rule_always_recalled_on_top(self, tmp_path):
        """add_rule 的规则条目：无关查询也召回，且排最前。"""
        _, provider, backend, plugin = make_env(tmp_path)

        run(plugin.add_rule("部署走华为 ARM64 离线包，永远不要在线 pip 安装依赖"))

        run(plugin._on_turn_started({"user_input": "今天天气怎么样"}))   # 无关查询

        text = provider.build()
        assert "永远不要在线 pip" in text            # 无关也注入（always_load）

    def test_rule_ranked_above_relevant_facts(self, tmp_path):
        """规则（gotcha）置顶，高相关普通记忆排后。"""
        _, _, backend, plugin = make_env(tmp_path)

        run(plugin.add_rule("永远不要把凭证写进仓库"))
        run(backend.remember("凭证管理的密钥放在环境变量"))
        run(backend.remember("密钥轮换周期是 90 天"))

        hits = run(backend.recall("密钥", top_k=5))

        assert hits[0]["text"] == "永远不要把凭证写进仓库"   # always_load 置顶
        assert hits[0]["metadata"]["always_load"] is True
        assert any("环境变量" in h["text"] for h in hits[1:])  # 相关事实随后

    def test_gotcha_beats_higher_scored_fact(self, tmp_path):
        """同为相关命中时：gotcha（隐性知识）优先于高分的普通 fact。"""
        _, _, backend, plugin = make_env(tmp_path)

        run(backend.remember(
            "旧接口返回 XML，但坑在于 Content-Type 却标 json（别重构 auth 模块）",
            {"kind": "gotcha"},
        ))
        run(backend.remember("XML 是可扩展标记语言 XML 是可扩展标记语言", {"kind": "fact"}))

        hits = run(backend.recall("XML", top_k=5))
        hits = plugin._order_hits(hits)

        assert "坑在于" in hits[0]["text"]              # gotcha 优先

    def test_rule_persists_across_backend_reopen(self, tmp_path):
        """规则持久化：后端重开（新进程）仍无条件召回。"""
        store = tmp_path / "memory" / "m.jsonl"
        backend = JsonlMemory(store)
        plugin = MemoryPlugin(backend)
        run(plugin.add_rule("生产主线只认 Gitee main，别动别推"))

        fresh = JsonlMemory(store)                     # 模拟重启
        hits = run(fresh.recall("随便什么查询", top_k=3))

        assert hits and hits[0]["text"] == "生产主线只认 Gitee main，别动别推"
