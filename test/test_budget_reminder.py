"""budget_reminder（探索预算提醒）的行为测试。

阈值依据：agent_eval 174 采样工具调用中位 6、p90=10、max 19，
故软阈值 12 / 硬阈值 18 不打扰正常任务，只在发散试探时触发。
"""
import asyncio
from types import SimpleNamespace

from agent_framework import Context
from agent_framework.plugins.budget_reminder import BudgetReminder


def make_ctx():
    ctx = Context()
    captured = []

    async def noop(payload, next_fn):
        return await next_fn(payload)

    # 简化：不走完整 waterfall，直接构造 handler 的调用形态
    return ctx, captured


def fire(plugin, is_error=False):
    """模拟一次 tools/post-execute。"""
    payload = {"tool_name": "run_command", "args": {}, "result": "ok",
               "is_error": is_error}
    downstream = {"result": "ok", "is_error": is_error,
                  "additionalContexts": []}

    async def next_fn(p):
        return downstream

    return asyncio.run(plugin._post_execute(payload, next_fn))


def test_soft_threshold_fires_once():
    p = BudgetReminder(soft_threshold=3, hard_threshold=5)
    msgs = []
    for i in range(1, 7):
        out = fire(p)
        ctxs = out.get("additionalContexts") or []
        msgs.extend(c["content"] for c in ctxs)
    # 软一次 + 硬一次，共两条；硬提醒后不再重复
    assert len(msgs) == 2
    assert "开始收尾" in msgs[0] or "收敛" in msgs[0]
    assert "立即停止" in msgs[1]


def test_turn_started_resets():
    p = BudgetReminder(soft_threshold=2, hard_threshold=4)
    fire(p); fire(p)
    async def turn_evt(payload=None):
        await p._on_turn_started({})
    asyncio.run(turn_evt())
    # 重置后再来 1 次不触发软提醒
    out = fire(p)
    assert not (out.get("additionalContexts") or [])


def test_fail_streak_fires():
    p = BudgetReminder(soft_threshold=50, hard_threshold=100, fail_streak_threshold=3)
    msgs = []
    for _ in range(4):
        out = fire(p, is_error=True)
        msgs.extend(c["content"] for c in (out.get("additionalContexts") or []))
    assert len(msgs) == 1
    assert "连续失败" in msgs[0]


def test_normal_task_never_fires():
    """中位 6 次调用的正常任务：默认阈值下零打扰。"""
    p = BudgetReminder()
    msgs = []
    for _ in range(10):
        out = fire(p)
        msgs.extend(c["content"] for c in (out.get("additionalContexts") or []))
    assert msgs == []


def test_invalid_thresholds_rejected():
    import pytest
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=1, hard_threshold=5)
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=10, hard_threshold=10)
    with pytest.raises(ValueError):
        BudgetReminder(soft_threshold=3, hard_threshold=5, fail_streak_threshold=1)
