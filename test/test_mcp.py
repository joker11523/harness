"""plugins/mcp.py 的行为测试。

用测试自带的 fake MCP server（真 stdio JSON-RPC，零网络）验证：
握手、工具映射、调用成功/业务失败、卸载关闭进程。
"""
import asyncio
import sys
from pathlib import Path

import pytest

from agent_framework import Context
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.mcp import McpTools
from agent_framework.tools import ToolRegistry

FAKE_SERVER = Path(__file__).with_name("fake_mcp_server.py")


def _config():
    return {
        "mcpServers": {
            "fake": {
                "command": sys.executable,
                "args": [str(FAKE_SERVER)],
            }
        }
    }


def test_mcp_end_to_end():
    """一个事件循环内完成：装载 → 列工具 → 调用 → 业务失败 → 卸载。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        await host.amount(McpTools(_config()))

        names = {t["function"]["name"] for t in registry.schema()}
        assert names == {"fake__echo", "fake__fail"}

        ok = await registry.execute_tool("fake__echo", "c1", {"text": "hi"})
        assert ok.is_error is False
        assert ok.result == "ECHO:hi"

        bad = await registry.execute_tool("fake__fail", "c2", {})
        assert bad.is_error is True
        assert "boom" in str(bad.result)

        await host.aunmount_all()
        assert registry.schema() == []
        assert host.mounted == []

    asyncio.run(scenario())


def test_mcp_tool_starts_in_clean_state():
    """重复装载/卸载（新实例）不残留工具。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        for _ in range(2):
            await host.amount(McpTools(_config()))
            assert len(registry.schema()) == 2
            await host.aunmount_all()
            assert registry.schema() == []

    asyncio.run(scenario())


def test_mcp_missing_server_fails_loud():
    """命令不存在 → 装载失败并清场（不留半启动进程）。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        plugin = McpTools(
            {"mcpServers": {"broken": {"command": "definitely-not-exists-xyz", "args": []}}}
        )
        with pytest.raises(Exception):
            await host.amount(plugin)

        assert host.mounted == []
        assert registry.schema() == []

    asyncio.run(scenario())


def test_mcp_on_sync_host_raises_helpful_error():
    """异步插件用同步 mount → fail loud，提示改用 amount。"""
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    host = PluginHost(ctx)

    with pytest.raises(TypeError, match="amount"):
        host.mount(McpTools(_config()))