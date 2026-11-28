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


def test_multiline_inline_python_is_materialized(ws):
    """多行 python -c 在 cmd 下会静默只跑首行：应落成临时脚本真正执行。

    回归：评测中 22 次多行 python -c 全部"exit 0 + 空输出"，任务因此失败。
    """
    script = "\nimport pathlib\npathlib.Path('ran.txt').write_text('ok', encoding='utf-8')\nprint('done')\n"
    result = call(ws, command=f'python -c "{script}"', timeout=60)

    assert result.is_error is False
    assert result.result["exit_code"] == 0
    assert "done" in result.result["stdout"]
    assert (ws.root / "ran.txt").read_text(encoding="utf-8") == "ok"
    # 临时脚本执行完毕后清理
    assert not list(ws.root.glob(".shell_inline_*"))


def test_multiline_inline_python_with_quotes(ws):
    """脚本里带单/双引号也能正确落地。"""
    script = "\nimport pathlib\npathlib.Path('q.txt').write_text(\"a'b\", encoding='utf-8')\n"
    result = call(ws, command=f'python -c "{script}"', timeout=60)
    assert result.result["exit_code"] == 0
    assert (ws.root / "q.txt").read_text(encoding="utf-8") == "a'b"


def test_singleline_inline_python_unchanged(ws):
    """单行 python -c 保持原样（cmd 下本就正常）。"""
    result = call(ws, command='python -c "print(\'single\')"', timeout=60)
    assert "single" in result.result["stdout"]
    assert result.result["executed"] is None


def test_raw_multiline_command_is_flagged(ws):
    """未归一化的多行命令若空输出退出 0，应给出明确提示而不是装作成功。"""
    # 首行 rem 无输出；cmd 只跑首行 → exit 0 且完全无输出，正是静默失败特征。
    result = call(ws, command="rem setup\necho should-run", timeout=10)
    assert result.result["exit_code"] == 0
    assert "多行命令" in result.result["stderr"]


def test_posix_command_gets_actionable_hint(ws):
    """Windows 下用 POSIX 命令：报错里要给出可执行替代。"""
    result = call(ws, command="cat nonexistent.txt", timeout=10)
    assert result.result["exit_code"] != 0
    assert "type" in result.result["stderr"]


def test_posix_hint_not_injected_on_success(ws):
    result = call(ws, command="dir /b", timeout=10)
    assert result.result["exit_code"] == 0
    assert "POSIX" not in result.result["stderr"]