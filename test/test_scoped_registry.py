"""作用域化工具注册表测试：派生隔离、可排除、超时随派生复制。"""
import asyncio

from agent_framework import Context
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


def _names(registry):
    return {s["function"]["name"] for s in registry.schema()}


def _make_parent():
    ctx = Context()
    parent = ToolRegistry(ctx)

    async def a(args):
        return "A"

    parent.register(ToolSpec(name="a", description="", parameters={}), a)
    return parent


def test_scoped_is_isolated_from_parent():
    parent = _make_parent()
    child = parent.scoped()

    async def b(args):
        return "B"

    child.register(ToolSpec(name="b", description="", parameters={}), b)

    assert _names(parent) == {"a"}
    assert _names(child) == {"a", "b"}


def test_scoped_exclude():
    parent = _make_parent()
    child = parent.scoped(exclude=("a",))
    assert _names(child) == set()


def test_scoped_copies_timeout():
    ctx = Context()
    parent = ToolRegistry(ctx)

    async def slow(args):
        await asyncio.sleep(1.0)

    parent.register(ToolSpec(name="slow", description="", parameters={}), slow, timeout=0.05)

    child = parent.scoped()
    result = run(child.execute_tool("slow", "c1", {}))
    assert result.is_error is True
    assert "timed out" in str(result.result)
