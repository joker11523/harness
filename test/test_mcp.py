"""plugins/mcp.py 的行为测试（多 server 可管理版）。

用测试自带的 fake MCP server（真 stdio JSON-RPC，零网络）验证：
握手、工具映射、调用成功/业务失败、卸载关闭进程、配置文件契约、
失败隔离、enabled 开关、运行时启停（/mcp on|off 的插件面）。
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from agent_framework import Context
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.mcp import (
    McpConfigError,
    McpServerConfig,
    McpTools,
    load_mcp_config,
)
from agent_framework.tools import ToolRegistry

FAKE_SERVER = Path(__file__).with_name("fake_mcp_server.py")
FAKE_BIG_SERVER = Path(__file__).with_name("fake_mcp_big_tools.py")


def _config(enabled: bool | None = None):
    entry = {"command": sys.executable, "args": [str(FAKE_SERVER)]}
    if enabled is not None:
        entry["enabled"] = enabled
    return {"mcpServers": {"fake": entry}}


def _config_file(tmp_path: Path, servers: dict, name: str = "mcp_servers.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"servers": servers}, ensure_ascii=False), encoding="utf-8")
    return path


def _fake_entry(enabled: bool | None = None) -> dict:
    entry = {"command": sys.executable, "args": [str(FAKE_SERVER)]}
    if enabled is not None:
        entry["enabled"] = enabled
    return entry


def test_mcp_end_to_end():
    """一个事件循环内完成：装载 → 列工具 → 调用 → 业务失败 → 卸载。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        await host.amount(McpTools(_config()))

        names = {t["function"]["name"] for t in registry.schema()}
        assert names == {"mcp__fake__echo", "mcp__fake__fail"}

        ok = await registry.execute_tool("mcp__fake__echo", "c1", {"text": "hi"})
        assert ok.is_error is False
        assert ok.result == "ECHO:hi"

        bad = await registry.execute_tool("mcp__fake__fail", "c2", {})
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


def test_mcp_broken_server_isolated():
    """坏 server 失败隔离：插件照常装载，好 server 工具可用，坏 server 记入 status。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        plugin = McpTools(
            {
                "mcpServers": {
                    "good": _fake_entry(),
                    "broken": {"command": "definitely-not-exists-xyz", "args": []},
                }
            }
        )
        await host.amount(plugin)  # 不再抛错（旧版是全有或全无）

        assert host.mounted == ["mcp"]
        assert {t["function"]["name"] for t in registry.schema()} == {
            "mcp__good__echo",
            "mcp__good__fail",
        }
        assert "broken" in plugin.failures
        assert "good" not in plugin.failures

        rows = {row["name"]: row for row in plugin.status()}
        assert rows["good"]["running"] is True
        assert rows["good"]["tools"] == 2
        assert rows["broken"]["running"] is False
        assert rows["broken"]["error"]

        # 好 server 的工具真的能调
        ok = await registry.execute_tool("mcp__good__echo", "c1", {"text": "yo"})
        assert ok.is_error is False and ok.result == "ECHO:yo"

        await host.aunmount_all()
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


# ---------------------------------------------------------------------------
# 配置文件（mcp_servers.json）
# ---------------------------------------------------------------------------

def test_mcp_config_file_loads(tmp_path):
    file = _config_file(
        tmp_path,
        {"fake": _fake_entry(), "off": _fake_entry(enabled=False)},
    )
    configs = {c.name: c for c in load_mcp_config(file)}
    assert set(configs) == {"fake", "off"}
    assert configs["fake"].enabled is True
    assert configs["off"].enabled is False
    assert configs["fake"].command == sys.executable


def test_mcp_config_file_fail_loud(tmp_path):
    """缺文件/坏 JSON/空 servers/缺 command/坏 timeout → McpConfigError（fail closed）。"""
    with pytest.raises(McpConfigError, match="不存在"):
        load_mcp_config(tmp_path / "nope.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(McpConfigError, match="无法解析"):
        load_mcp_config(bad_json)

    empty = _config_file(tmp_path, {}, name="empty.json")
    with pytest.raises(McpConfigError, match="非空 servers"):
        load_mcp_config(empty)

    missing_cmd = _config_file(tmp_path, {"x": {"args": ["a"]}}, name="missing_cmd.json")
    with pytest.raises(McpConfigError, match="command"):
        load_mcp_config(missing_cmd)

    bad_timeout = _config_file(
        tmp_path, {"x": {**_fake_entry(), "timeout": "abc"}}, name="bad_timeout.json"
    )
    with pytest.raises(McpConfigError, match="timeout"):
        load_mcp_config(bad_timeout)

    zero_timeout = _config_file(
        tmp_path, {"x": {**_fake_entry(), "timeout": 0}}, name="zero_timeout.json"
    )
    with pytest.raises(McpConfigError, match="timeout"):
        load_mcp_config(zero_timeout)


def test_mcp_config_timeout_field(tmp_path):
    """per-server timeout 字段：解析 + 传递（冷启动慢的 server 可单独放宽）。"""
    file = _config_file(
        tmp_path, {"slow": {**_fake_entry(), "timeout": 180}}, name="slow.json"
    )
    configs = {c.name: c for c in load_mcp_config(file)}
    assert configs["slow"].timeout == 180.0


def test_mcp_large_tools_list_single_line():
    """回归（rea 实证）：tools/list 单行应答超 asyncio 默认 64KB 上限，
    需 _STREAM_LIMIT 放宽才能装载，否则读循环崩溃/请求挂死。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        plugin = McpTools(
            {"mcpServers": {"big": {"command": sys.executable, "args": [str(FAKE_BIG_SERVER)]}}}
        )
        await host.amount(plugin)

        names = {t["function"]["name"] for t in registry.schema()}
        assert names == {"mcp__big__big", "mcp__big__small"}
        assert len(host.mounted) == 1  # 装载未因超限而失败

        ok = await registry.execute_tool("mcp__big__small", "c1", {})
        assert ok.is_error is False and ok.result == "ok"

        await host.aunmount_all()

    asyncio.run(scenario())


def test_mcp_config_file_plugin_roundtrip(tmp_path):
    """McpTools(配置文件路径)：disabled 不启动，enabled 正常工作。"""

    async def scenario():
        file = _config_file(
            tmp_path,
            {"on": _fake_entry(), "off": _fake_entry(enabled=False)},
        )
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        plugin = McpTools(file)
        assert plugin.config_path == file
        await host.amount(plugin)

        assert {t["function"]["name"] for t in registry.schema()} == {
            "mcp__on__echo",
            "mcp__on__fail",
        }
        rows = {row["name"]: row for row in plugin.status()}
        assert rows["on"]["running"] is True
        assert rows["off"]["running"] is False and rows["off"]["enabled"] is False

        await host.aunmount_all()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 运行时启停（/mcp on|off）
# ---------------------------------------------------------------------------

def test_mcp_runtime_start_stop():
    """运行时启停单个 server：启动注册工具、停止撤销、可重启；disabled 的也能手动开。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        plugin = McpTools([
            McpServerConfig(
                name="s1",
                command=sys.executable,
                args=[str(FAKE_SERVER)],
                enabled=False,
            )
        ])
        await host.amount(plugin)

        assert registry.schema() == []

        message = await plugin.start("s1")  # disabled 的也能运行时开
        assert "已启动" in message
        assert len(registry.schema()) == 2

        message = await plugin.start("s1")  # 幂等：已在运行
        assert "已在运行" in message

        message = await plugin.stop("s1")
        assert "已停止" in message
        assert registry.schema() == []

        message = await plugin.start("s1")  # 可重启
        assert "已启动" in message
        assert len(registry.schema()) == 2

        message = await plugin.stop("nope")  # 未知 server
        assert "未在运行" in message

        message = await plugin.start("nope")
        assert "未知 MCP server" in message

        await host.aunmount_all()
        assert registry.schema() == []

    asyncio.run(scenario())


def test_mcp_two_servers_tool_prefix():
    """两个同配置 server：工具名带各自前缀，互不冲突。"""

    async def scenario():
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        plugin = McpTools(
            {
                "mcpServers": {
                    "a": _fake_entry(),
                    "b": _fake_entry(),
                }
            }
        )
        await host.amount(plugin)

        assert {t["function"]["name"] for t in registry.schema()} == {
            "mcp__a__echo",
            "mcp__a__fail",
            "mcp__b__echo",
            "mcp__b__fail",
        }

        await host.aunmount_all()

    asyncio.run(scenario())


def test_mcp_prefix_never_conflicts_with_local_tools():
    """D2 验收：mcp__ 前缀保证与本地工具名冲突不可能发生。

    本地已注册同名工具 echo，远端也叫 echo——两个工具并存、各归各。
    """

    async def scenario():
        from agent_framework.tools import ToolSpec

        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        host = PluginHost(ctx)

        async def local_echo(args):
            return "local"

        registry.register(ToolSpec(name="echo", description="本地同名工具"), local_echo)

        await host.amount(McpTools(_config()))

        names = {t["function"]["name"] for t in registry.schema()}
        assert "echo" in names                    # 本地的还在
        assert "mcp__fake__echo" in names         # 远端带前缀，不冲突

        ok_local = await registry.execute_tool("echo", "c1", {})
        assert ok_local.result == "local"

        ok_remote = await registry.execute_tool("mcp__fake__echo", "c2", {"text": "hi"})
        assert ok_remote.result == "ECHO:hi"

        await host.aunmount_all()
        assert {t["function"]["name"] for t in registry.schema()} == {"echo"}  # 撤销只撤远端

    asyncio.run(scenario())
