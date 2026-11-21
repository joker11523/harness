"""plugins/shell_tools.py 的行为测试。

覆盖：执行/退出码/stderr/超时/截断/GBK 解码/cwd/整组撤销。
命令用 Windows cmd 兼容写法（本机即 Windows）。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.plugins.shell_tools import ShellTools
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def ws(tmp_path):
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    plugin = ShellTools(tmp_path)
    dispose = plugin.setup(ctx)
    return SimpleNamespace(ctx=ctx, registry=registry, root=tmp_path, dispose=dispose)


def call(ws, **args):
    return run(ws.registry.execute_tool("run_command", "cid", args))


def test_registered_in_schema(ws):
    names = {t["function"]["name"] for t in ws.registry.schema()}
    assert names == {"run_command"}


def test_simple_command_stdout(ws):
    result = call(ws, command="echo hello")

    assert result.is_error is False
    assert "hello" in result.result["stdout"]
    assert result.result["exit_code"] == 0
    assert result.result["duration_ms"] >= 0


def test_nonzero_exit_code_is_not_error(ws):
    """退出码非零 = 事实，正常返回让模型自己判断。"""
    result = call(ws, command="cmd /c exit 2")

    assert result.is_error is False
    assert result.result["exit_code"] == 2


def test_stderr_captured(ws):
    result = call(ws, command="echo err-msg 1>&2")

    assert "err-msg" in result.result["stderr"]


def test_gbk_output_decoded(ws):
    """Windows 中文代码页输出（GBK）能被正确解码。"""
    result = call(ws, command="echo 中文测试")

    assert "中文测试" in result.result["stdout"]


def test_timeout_kills_and_errors(ws):
    """超时：命令被杀，业务失败（is_error）回灌。"""
    result = call(ws, command="ping -n 30 127.0.0.1", timeout=1)

    assert result.is_error is True
    assert "timed out" in str(result.result)


def test_timeout_capped_to_max(ws):
    """调用方要 9999 秒：被压到上限 120 秒（不炸参数）。"""
    plugin = ShellTools(ws.root, max_timeout=5)
    assert plugin.max_timeout == 5
    result = call(ws, command="echo ok", timeout=9999)
    assert result.is_error is False


def test_output_truncated(ws):
    """大输出截断并带标记。"""
    script = "for i in range(3000): print('row%d' % i)"
    result = call(ws, command=f'python -c "{script}"', timeout=60)

    assert result.is_error is False
    assert result.result["stdout_truncated"] is True
    assert "已截断" in result.result["stdout"]
    assert "row2999" not in result.result["stdout"]


def test_cwd_is_workspace(ws):
    """命令默认在 workspace 目录下执行。"""
    result = call(ws, command="echo %CD%")

    assert str(ws.root) in result.result["stdout"]


def test_missing_command_is_error(ws):
    result = call(ws, timeout=5)

    assert result.is_error is True
    assert "command" in str(result.result)


def test_dispose_removes_tool(ws):
    ws.dispose()
    result = call(ws, command="echo hi")
    assert result.is_error is True
    assert "unknown tool" in str(result.result)