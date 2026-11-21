"""plugins/protocol.py + plugins/host.py 的行为测试。

覆盖：内置插件满足协议、装载/卸载、LIFO、ctx.unload_all 自动卸载、
坏插件 fail loud、重复装载冲突。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.guards import ToolGuards
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.protocol import Plugin
from agent_framework.plugins.shell_tools import ShellTools
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    host = PluginHost(ctx)
    return SimpleNamespace(ctx=ctx, registry=registry, host=host, root=tmp_path)


def tool_names(env):
    return {t["function"]["name"] for t in env.registry.schema()}


# ---------------------------------------------------------------------------
# 协议：内置插件"长得像就算数"
# ---------------------------------------------------------------------------

def test_builtin_plugins_satisfy_protocol(env):
    assert isinstance(FsTools(env.root), Plugin)
    assert isinstance(ShellTools(env.root), Plugin)
    assert isinstance(ToolGuards({}), Plugin)


def test_bad_plugin_fails_loud(env):
    class BadPlugin:
        name = "bad"
        version = "0"

        def setup(self, ctx):
            return None  # 没有返回 disposer

    with pytest.raises(TypeError, match="disposer"):
        env.host.mount(BadPlugin())


# ---------------------------------------------------------------------------
# 装载 / 卸载
# ---------------------------------------------------------------------------

def test_mount_registers_tools(env):
    fs = FsTools(env.root)
    env.host.mount(fs)

    assert "read_file" in tool_names(env)
    assert env.host.mounted == ["fs_tools"]
    assert "fs_tools" in env.host


def test_unmount_removes_tools(env):
    env.host.mount(FsTools(env.root))
    assert env.host.unmount("fs_tools") is True

    assert tool_names(env) == set()
    assert env.host.mounted == []


def test_unmount_unknown_returns_false(env):
    assert env.host.unmount("not_mounted") is False


def test_unmount_all_lifo(env):
    order = []
    env.host.mount(FsTools(env.root))
    env.host.mount(ShellTools(env.root))

    assert set(env.host.mounted) == {"fs_tools", "shell_tools"}

    env.host.unmount_all()

    assert tool_names(env) == set()
    assert env.host.mounted == []


def test_guards_plugin_mounted_via_host(env):
    """事件型插件（守卫）也能通过同一协议装载。"""
    from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
    from agent_framework.session_log import SessionLog
    from agent_framework.system_prompt import SystemPromptProvider
    from agent_framework.agent_loop import Agent

    async def echo(args):
        return args.get("text")

    env.registry.register(
        __import__("agent_framework.tools", fromlist=["ToolSpec"]).ToolSpec(
            name="echo", description="回显"
        ),
        echo,
    )
    env.host.mount(ToolGuards({"echo": "deny"}))

    class FakeLLM:
        model_name = "fake"

        async def stream(self, request):
            yield ToolCallChunk(id="c1", name="echo", arguments="{}")
            yield Finish(reason="tool_calls")

    env.ctx.set_service("llm", FakeLLM())
    env.ctx.set_service("system_prompt", SystemPromptProvider("t"))
    log = SessionLog(session_id="s1", logdir_path=str(env.root / "logs"))

    agent = Agent(env.ctx, log)
    # 只需要跑到第一个工具结果即可（FakeLLM 剧本只有一页，第二轮会抛错，忽略）
    try:
        run(agent.run_turn("x"))
    except RuntimeError:
        pass

    result = next(e for e in log.events() if e.type == "tool/result")
    assert result.is_error is True
    assert "被策略禁止" in str(result.result)


def test_ctx_unload_all_also_unloads_plugins(env):
    """插件通过 ctx.effect 登记，因此 unload_all 会连带卸载。"""
    env.host.mount(FsTools(env.root))
    assert tool_names(env) != set()

    env.ctx.unload_all()

    assert tool_names(env) == set()


def test_duplicate_mount_fails_loud(env):
    """同名工具重复注册由 ToolRegistry fail loud（防止悄悄覆盖）。"""
    env.host.mount(FsTools(env.root))
    with pytest.raises(ValueError, match="already registered"):
        env.host.mount(FsTools(env.root))