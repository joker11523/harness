"""Shell 命令工具（插件形式）。

提供 ``run_command``：在 workspace 目录执行命令，返回
stdout / stderr / exit_code / 耗时，输出截断、超时杀进程。

安全边界（诚实声明）：
- shell 命令内部可以访问任意路径，**没有路径级沙箱**。
- 本插件的防线是：默认 cwd 锁定 workspace、超时上限、输出截断、
  每次执行记审计日志。
- 危险操作的人工审批依赖后续的 ``tools/pre-execute`` 守卫管线
  （阶段 A），届时给本工具挂审批钩子。

失败分级：
- 命令执行了、退出码非零 → **正常结果**（退出码是事实，模型自己判断）。
- 超时 / 无法启动 → 业务失败（抛 ``ShellError``，转 is_error 结果）。

用法：
    plugin = ShellTools(workspace_root)
    dispose = plugin.setup(ctx)
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Callable

from agent_framework.log import logger
from agent_framework.tools import ToolSpec


class ShellError(Exception):
    """shell 工具的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


class ShellTools:
    """命令执行插件：持有 workspace root 与超时/截断上限。"""

    name = "shell_tools"
    version = "0.1.0"

    def __init__(
        self,
        root: str | Path,
        *,
        default_timeout: float = 30.0,
        max_timeout: float = 120.0,
        max_output_chars: int = 20_000,
    ) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.default_timeout = default_timeout
        self.max_timeout = max_timeout
        self.max_output_chars = max_output_chars

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        registry = ctx.get_service("tools")
        return registry.register(self._spec(), self.run_command)

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    async def run_command(self, args: dict) -> dict:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ShellError("缺少参数 command")

        timeout = args.get("timeout", self.default_timeout)
        try:
            timeout = float(timeout)
        except (TypeError, ValueError):
            raise ShellError("timeout 必须是数字") from None
        timeout = min(max(timeout, 0.1), self.max_timeout)

        # 审计：每次执行命令都留痕（守卫管线接上前，先靠这条防线）
        logger.warning("[shell] exec: {!r} (cwd={}, timeout={:.0f}s)", command, self.root, timeout)

        start = time.monotonic()
        spawn_kwargs = dict(
            cwd=str(self.root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if os.name != "nt":
            # POSIX：新开进程组，超时可整组击杀。
            spawn_kwargs["start_new_session"] = True
        proc = await asyncio.create_subprocess_shell(command, **spawn_kwargs)
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            await self._kill_tree(proc)     # 杀整棵进程树，避免子进程成孤儿
            raise ShellError(
                f"command timed out after {timeout:.0f}s (killed): {command}"
            ) from None

        duration_ms = int((time.monotonic() - start) * 1000)
        stdout, stdout_truncated = self._truncate(self._decode(stdout_b))
        stderr, stderr_truncated = self._truncate(self._decode(stderr_b))

        return {
            "command": command,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "duration_ms": duration_ms,
        }

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    async def _kill_tree(self, proc) -> None:
        """超时后击杀整棵进程树（Windows: taskkill /T；POSIX: 进程组 SIGKILL）。"""
        pid = proc.pid
        if os.name == "nt":
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/F", "/T", "/PID", str(pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await killer.wait()
            except Exception:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        else:
            import signal
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        try:
            await proc.wait()
        except Exception:
            pass

    def _truncate(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.max_output_chars:
            return text, False
        head = text[: self.max_output_chars]
        return f"{head}\n…[输出已截断，完整长度 {len(text)} 字符]", True

    @staticmethod
    def _decode(data: bytes) -> str:
        """Windows 中文环境下命令输出可能是 GBK：UTF-8 失败则退 GBK。"""
        if not data:
            return ""
        for encoding in ("utf-8", "gbk"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace")

    @staticmethod
    def _spec() -> ToolSpec:
        return ToolSpec(
            name="run_command",
            description=(
                "在 workspace 目录执行 shell 命令（Windows 下为 cmd），"
                "返回 stdout/stderr/exit_code/耗时。"
                "输出超过 2 万字符截断；超时（默认 30 秒，上限 120 秒）会终止命令并报错。"
                "退出码非零不代表执行失败——请结合 stderr 自行判断。"
                "IMPORTANT: 优先使用专用工具（read_file/write_file/edit_file/list_dir/grep 等）"
                "完成文件操作，仅当专用工具无法完成或用户明确要求时才用本工具——"
                "专用工具更易审查、可走细粒度权限（B1 参数级规则）。"
                "运行命令前先用一句话说明该命令做什么。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的命令行"},
                    "timeout": {"type": "number", "description": "超时秒数，默认 30，上限 120"},
                },
                "required": ["command"],
            },
        )