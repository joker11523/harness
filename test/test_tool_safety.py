"""工具安全闸门测试：注册表级超时 + 审批 seam。

- 超时：工具超预算 → is_error 结果（不炸循环）；预算内正常返回；默认超时生效。
- 审批：规则 "ask" 走 ctx.approval；无通道默认拒绝；批准放行；拒绝带原因。
"""
import asyncio

from agent_framework import Context
from agent_framework.guards import ToolGuards
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# 工具级超时
# ---------------------------------------------------------------------------

def test_tool_timeout_returns_error():
    ctx = Context()
    registry = ToolRegistry(ctx)

    async def slow(args):
        await asyncio.sleep(1.0)
        return "done"

    registry.register(ToolSpec(name="slow", description="", parameters={}), slow, timeout=0.05)

    result = run(registry.execute_tool("slow", "c1", {}))
    assert result.is_error is True
    assert "timed out" in str(result.result)


def test_tool_within_timeout_ok():
    ctx = Context()
    registry = ToolRegistry(ctx)

    async def fast(args):
        return {"ok": True}

    registry.register(ToolSpec(name="fast", description="", parameters={}), fast, timeout=1.0)

    result = run(registry.execute_tool("fast", "c1", {}))
    assert result.is_error is False
    assert result.result == {"ok": True}


def test_default_timeout_applies():
    ctx = Context()
    registry = ToolRegistry(ctx, default_timeout=0.05)

    async def slow(args):
        await asyncio.sleep(1.0)

    registry.register(ToolSpec(name="slow", description="", parameters={}), slow)
    result = run(registry.execute_tool("slow", "c1", {}))
    assert result.is_error is True
    assert "timed out" in str(result.result)


# ---------------------------------------------------------------------------
# 审批 seam
# ---------------------------------------------------------------------------

def _pre_payload(tool="run_command"):
    return {"call_id": "c1", "tool_name": tool, "args": {}, "args_ok": True}


def test_ask_without_channel_fails_closed():
    ctx = Context()
    guards = ToolGuards({"run_command": "ask"}, audit=False)
    guards.setup(ctx)

    decision = run(ctx.emit_waterfall("tools/pre-execute", _pre_payload()))
    assert isinstance(decision, str)
    assert "未配置审批通道" in decision


def test_ask_with_async_approval_allows():
    ctx = Context()
    guards = ToolGuards({"run_command": "ask"}, audit=False)
    guards.setup(ctx)

    async def approve(payload):
        return True

    ctx.set_service("approval", approve)
    decision = run(ctx.emit_waterfall("tools/pre-execute", _pre_payload()))
    # 放行 → 返回原 payload（dict），交由后续管线继续
    assert isinstance(decision, dict)
    assert decision["tool_name"] == "run_command"


def test_ask_with_reason_denies():
    ctx = Context()
    guards = ToolGuards({"run_command": "ask"}, audit=False)
    guards.setup(ctx)

    async def deny(payload):
        return "用户拒绝了该命令"

    ctx.set_service("approval", deny)
    decision = run(ctx.emit_waterfall("tools/pre-execute", _pre_payload()))
    assert decision == "用户拒绝了该命令"


def test_ask_with_false_denies():
    ctx = Context()
    guards = ToolGuards({"run_command": "ask"}, audit=False)
    guards.setup(ctx)

    ctx.set_service("approval", lambda payload: False)
    decision = run(ctx.emit_waterfall("tools/pre-execute", _pre_payload()))
    assert isinstance(decision, str)
    assert "未获批准" in decision
