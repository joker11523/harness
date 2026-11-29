"""budget_reminder（探索预算提醒）的行为测试。

阈值依据：主任务库 174 采样工具调用中位 6、p90=10、max 19；
GAIA 断网运行暴露"按次数感知不到贵调用"（ping -n 200 单次烧 200s），
故 0.2 版升级为次数 + 累计时长双口径，硬提醒后再消耗即回报
force_wrap（由 agent_loop 升级为禁工具强制收尾）。
"""
import asyncio

from agent_framework.plugins.budget_reminder import BudgetReminder


def fire(plugin, is_error=False, duration=None):
    """模拟一次 tools/post-execute。"""
    payload = {
        "tool_name": "run_command",
        "args": {},
        "result": "ok",
        "is_error": is_error,
        "duration": duration,
    }
    downstream = {"result": "ok", "is_error": is_error, "additionalContexts": []}

    async def next_fn(p):
        return downstream

    return asyncio.run(plugin._post_execute(payload, next_fn))


def contexts(out):
    return [c["content"] for c in (out.get("additionalContexts") or [])]


def test_soft_threshold_fires_once():
    p = BudgetReminder(soft_threshold=3, hard_threshold=5)
    msgs = []
    for i in range(1, 7):
        msgs.extend(contexts(fire(p)))
    # 软一次 + 硬一次；硬提醒后不再重复提醒
    assert len(msgs) == 2
    assert "开始收尾" in msgs[0] or "收敛" in msgs[0]
    assert "立即停止" in msgs[1]


def test_hard_escalates_to_force_wrap():
    """硬提醒后再消耗（次数口径）：回报 force_wrap。"""
    p = BudgetReminder(soft_threshold=3, hard_threshold=5)
    for _ in range(5):
        out = fire(p)
        assert not out.get("force_wrap")
    # 硬提醒已触发；再 3 次（ESCALATE_EXTRA_CALLS）→ force_wrap
    out = None
    for _ in range(3):
        out = fire(p)
    assert out.get("force_wrap") is True


def test_time_dimension_triggers_soft():
    """累计时长口径：少数贵调用（如 ping sleep）也触发软提醒。"""
    p = BudgetReminder(
        soft_threshold=100, hard_threshold=200,
        soft_seconds=30.0, hard_seconds=120.0,
    )
    msgs = []
    # 2 次烧 20s 的"贵调用"（ping -n 200 型）= 40s ≥ 30s → 软提醒
    for _ in range(2):
        msgs.extend(contexts(fire(p, duration=20.0)))
    assert len(msgs) == 1
    assert "收敛" in msgs[0] or "开始收尾" in msgs[0]


def test_time_dimension_escalates():
    """时长口径：硬提醒后再烧 60s+ → force_wrap。"""
    p = BudgetReminder(
        soft_threshold=100, hard_threshold=200,
        soft_seconds=30.0, hard_seconds=120.0,
    )
    fire(p, duration=130.0)         # 直接触发硬提醒（130 ≥ 120）
    out = fire(p, duration=65.0)    # 再烧 65s ≥ ESCALATE_EXTRA_SECONDS
    assert out.get("force_wrap") is True


def test_turn_started_resets():
    p = BudgetReminder(soft_threshold=2, hard_threshold=4)
    fire(p); fire(p)

    async def turn_evt():
        await p._on_turn_started({})

    asyncio.run(turn_evt())
    out = fire(p)
    assert not contexts(out)
    assert not out.get("force_wrap")


def test_fail_streak_fires():
    p = BudgetReminder(soft_threshold=50, hard_threshold=100, fail_streak_threshold=3)
    msgs = []
    for _ in range(4):
        msgs.extend(contexts(fire(p, is_error=True)))
    assert len(msgs) == 1
    assert "连续失败" in msgs[0]


def test_normal_task_never_fires():
    """主库中位 6 次 / GAIA 通过采样中位 ~49s：默认阈值零打扰。"""
    p = BudgetReminder()
    msgs = []
    for _ in range(10):
        msgs.extend(contexts(fire(p, duration=8.0)))
    assert msgs == []


def test_wall_clock_dimension_fires(monkeypatch):
    """挂钟口径：工具本身很快但 LLM 思考把总时长拖到阈值 → 仍然触发。

    实测依据（2026-11-29 GAIA）：L3 任务 17 次调用、工具时长不足 360s，
    但 step→tool 间隙（LLM 思考）12~106s/次，挂钟已到 615s 被超时杀掉。
    """
    monkeypatch.delenv("EVAL_TASK_TIMEOUT", raising=False)
    p = BudgetReminder(
        soft_threshold=998, hard_threshold=999,
        soft_seconds=9999.0, hard_seconds=99999.0,
        soft_wall_seconds=0.05, hard_wall_seconds=0.10,
    )
    msgs = []
    import asyncio
    import time as _t

    async def turn_start():
        await p._on_turn_started({})

    asyncio.run(turn_start())          # 挂钟起点
    _t.sleep(0.06)                     # 越过软挂钟阈值
    msgs.extend(contexts(fire(p, duration=0.01)))
    assert len(msgs) == 1 and ("收敛" in msgs[0] or "开始收尾" in msgs[0])
    _t.sleep(0.06)                     # 越过硬挂钟阈值
    out = fire(p, duration=0.01)
    assert any("立即停止" in c for c in contexts(out))


def test_wall_thresholds_adaptive_from_env(monkeypatch):
    """EVAL_TASK_TIMEOUT 存在时按 0.5/0.75 自适应（600s → 300/450）。"""
    monkeypatch.setenv("EVAL_TASK_TIMEOUT", "600")
    p = BudgetReminder()
    assert p.soft_wall_seconds == 300.0
    assert p.hard_wall_seconds == 450.0

    monkeypatch.setenv("EVAL_TASK_TIMEOUT", "120")
    p2 = BudgetReminder()
    assert p2.soft_wall_seconds == 60.0
    assert p2.hard_wall_seconds == 90.0


def test_wall_thresholds_fallback_without_env(monkeypatch):
    monkeypatch.delenv("EVAL_TASK_TIMEOUT", raising=False)
    p = BudgetReminder()
    assert p.soft_wall_seconds == 300.0   # 600*0.5
    assert p.hard_wall_seconds == 450.0   # 600*0.75


def test_invalid_thresholds_rejected():
    import pytest
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=1, hard_threshold=5)
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=10, hard_threshold=10)
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=3, hard_threshold=5, fail_streak_threshold=1)
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=3, hard_threshold=5,
                       soft_seconds=60.0, hard_seconds=30.0)


# ---------------------------------------------------------------------------
# agent_loop 接线：force_wrap → 注入收尾提醒 + 下 step 禁工具
# ---------------------------------------------------------------------------

import pytest


@pytest.fixture
def env(tmp_path):
    """与 test_agent_loop.env 同构（该文件不便跨文件共享 fixture）。"""
    from types import SimpleNamespace

    from agent_framework import Context
    from agent_framework.agent_loop import Agent
    from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
    from agent_framework.session_log import SessionLog
    from agent_framework.system_prompt import SystemPromptProvider
    from agent_framework.tools import ToolRegistry

    class FakeLLM:
        model_name = "fake-model"

        def __init__(self, pages):
            self._pages = list(pages)
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            if not self._pages:
                raise RuntimeError("FakeLLM 剧本用完了")
            page = self._pages.pop(0)
            for chunk in page:
                yield chunk

    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("你是测试助手。"))

    def build(pages, max_steps=20):
        llm = FakeLLM(pages)
        ctx.set_service("llm", llm)
        return Agent(ctx, log, max_steps=max_steps), llm

    return SimpleNamespace(ctx=ctx, log=log, registry=registry, build=build)


def test_force_wrap_disables_tools_next_step(env):
    import asyncio

    from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
    from agent_framework.tools import ToolSpec

    force_wrap_state = {"wrap": False}

    class WrapPlugin:
        name = "wrap_sim"
        version = "0.1.0"

        def setup(self, ctx):
            async def handler(payload, next_fn):
                downstream = await next_fn(payload)
                if isinstance(downstream, dict) and force_wrap_state["wrap"]:
                    downstream = dict(downstream)
                    downstream["force_wrap"] = True
                return downstream
            return ctx.on("tools/post-execute", handler)

    async def echo(args):
        return "ok"

    env.registry.register(ToolSpec(name="echo", description="回显"), echo)
    env.ctx  # ensure
    from agent_framework.plugins.host import PluginHost
    host = PluginHost(env.ctx)
    host.mount(WrapPlugin())

    # 3 个回合：①正常工具；②工具（触发 wrap）→ 注入提醒；③禁工具纯文本
    force_wrap_state["wrap"] = False
    pages = [
        [ToolCallChunk(id="c1", name="echo", arguments="{}"), Finish(reason="tool_calls")],
        [ToolCallChunk(id="c2", name="echo", arguments="{}"), Finish(reason="tool_calls")],
        [TextDelta(text="收尾：任务完成度 60%，未能联网验证。"), Finish(reason="stop")],
    ]
    agent, llm = env.build(pages)

    force_wrap_state["wrap"] = True  # 从第 2 次工具后开始回报
    out = asyncio.run(agent.run_turn("任务"))

    assert "收尾" in out
    # 第 3 个请求（wrap 后）不应带 tools
    assert llm.requests[2].tools is None
    sources = [e.source for e in env.log.events() if e.type == "user/message"]
    assert "budget-wrap" in sources
