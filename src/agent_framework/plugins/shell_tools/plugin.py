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
import re
import shlex
import tempfile
import time
from pathlib import Path
from typing import Callable

from agent_framework.log import logger
from agent_framework.tools import ToolSpec


class ShellError(Exception):
    """shell 工具的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


# 内联代码命令：``python -c "..."`` / ``node -e "..."``（可带 ``py`` 别名与路径前缀）。
# 目的：Windows ``cmd /c`` 遇到换行只执行首行并静默返回 0——多行内联代码必须
# 先落地成临时脚本再执行，否则会"看起来成功、实际什么都没跑"。
_INLINE_CODE_RE = re.compile(
    r'^\s*(?P<interp>(?:[\w.\\/:-]*[\\/])?(?:python[\w.]*|py|node|nodejs))'
    r'(?P<flag>\s+-[ce])\s+'
    r'(?P<quote>["\'])(?P<code>.*)(?P=quote)\s*$',
    re.DOTALL,
)

# 常见 POSIX 命令 → Windows 等价物（仅用于给出可执行的提示，不做自动改写）。
_POSIX_HINTS = {
    "cat": "type <file>",
    "head": "用 powershell \"Get-Content <file> -TotalCount N\" 或 python -c 读取",
    "tail": "用 powershell \"Get-Content <file> -Tail N\"",
    "wc": "用 python -c 统计行数，或 find /c /v \"\" <file>",
    "grep": "findstr /n <pattern> <file>（或用 grep 工具）",
    "ls": "dir /b",
    "rm": "del <file> / rmdir /s /q <dir>",
    "cp": "copy <src> <dst>",
    "mv": "move <src> <dst>",
    "touch": "type nul > <file>",
    "which": "where <name>",
    "pwd": "cd",
    "find": "dir /s /b <pattern>",
    "sed": "用 python -c 做替换",
    "awk": "用 python -c",
}

# 仅在命令**首词**（管道/顺序段的第一个程序名）上判定 POSIX 用法，避免误伤
# 参数里出现的同名子串。
_POSIX_FIRST_TOKEN_RE = re.compile(
    r"(?:^|[\s&|;(])\s*(?P<cmd>" + "|".join(sorted(_POSIX_HINTS)) + r")(?=\s|$)"
)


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

        # 多行内联代码（python -c / node -e）先落地成临时脚本：Windows cmd /c
        # 遇换行只跑首行且返回 0，不处理就会"静默成功、实际未执行"。
        original_command = command
        temp_path: Path | None = None
        command, temp_path = self._materialize_inline_code(command)

        # POSIX 命令在 Windows cmd 下不可用：给出明确的可执行替代提示，
        # 让模型能立刻改正，而不是拿到一句"不是内部或外部命令"反复试探。
        hint = self._posix_hint(command)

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
        try:
            proc = await asyncio.create_subprocess_shell(command, **spawn_kwargs)
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                await self._kill_tree(proc)     # 杀整棵进程树，避免子进程成孤儿
                raise ShellError(
                    f"command timed out after {timeout:.0f}s (killed): {original_command}"
                ) from None
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink()
                except OSError:
                    pass

        duration_ms = int((time.monotonic() - start) * 1000)
        stdout, stdout_truncated = self._truncate(self._decode(stdout_b))
        stderr, stderr_truncated = self._truncate(self._decode(stderr_b))

        # 多行命令（未能归一化、原样交给 cmd）若成功且**完全没输出**，
        # 几乎必然是 cmd 吞掉了后续行：明确标记，避免模型把"空输出 + exit 0"
        # 误判为执行成功而陷入反复试探。
        if (
            command == original_command
            and "\n" in original_command.strip()
            and proc.returncode == 0
            and not stdout.strip()
            and not stderr.strip()
        ):
            stderr = (
                "[shell] 多行命令在 Windows cmd 下只执行了首行且无输出，"
                "请改成单行命令（用 ; 或 & 连接），或把代码写入 .py 文件后执行。"
            )
            stderr_truncated = False

        if hint and proc.returncode != 0:
            stderr = (stderr + "\n" if stderr else "") + hint
            stderr_truncated = False

        return {
            "command": original_command,
            "executed": command if command != original_command else None,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "duration_ms": duration_ms,
        }

    # ------------------------------------------------------------------
    # 命令归一化
    # ------------------------------------------------------------------

    def _materialize_inline_code(self, command: str) -> tuple[str, Path | None]:
        """把 ``python -c "多行代码"`` / ``node -e "..."`` 改写为执行临时脚本文件。

        单行内联代码保持原样（cmd 下工作正常，无需改动语义）；仅多行时才落地，
        且仅在整条命令就是一条内联代码调用时（复杂组合交由模型自行拆分）。
        返回 (实际执行的命令, 需清理的临时文件或 None)。
        """
        m = _INLINE_CODE_RE.match(command)
        if not m:
            return command, None
        code = m.group("code")
        if "\n" not in code.strip():
            return command, None

        interp = m.group("interp")
        is_node = "node" in Path(interp).name.lower()
        suffix = ".js" if is_node else ".py"
        try:
            fd, raw = tempfile.mkstemp(prefix=".shell_inline_", suffix=suffix, dir=str(self.root))
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(code)
            temp_path = Path(raw)
        except OSError as exc:
            logger.warning("[shell] 无法落地内联脚本，回退原命令: %s", exc)
            return command, None

        # 用解释器直接跑脚本文件（带引号路径），避免 cmd 再多一层解析。
        return f'{interp} "{temp_path}"', temp_path

    @staticmethod
    def _posix_hint(command: str) -> str | None:
        """命令在 Windows 下用到 POSIX 程序时，返回可执行的替代提示。"""
        if os.name != "nt":
            return None
        names = []
        for m in _POSIX_FIRST_TOKEN_RE.finditer(command):
            name = m.group("cmd")
            if name not in names:
                names.append(name)
        if not names:
            return None
        parts = [f"`{n}` → {_POSIX_HINTS[n]}" for n in names]
        return (
            "[shell] 当前是 Windows cmd，不存在 POSIX 命令。请改用："
            + "；".join(parts)
            + "。也可改用 read_file/list_dir/grep 等专用工具。"
        )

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
                "在 workspace 目录执行 shell 命令（Windows 下为 cmd，不是 bash），"
                "返回 stdout/stderr/exit_code/耗时。"
                "平台约定：① 这是 cmd，没有 cat/head/wc/grep/ls/find 等 POSIX 命令——"
                "用 type、dir /b、findstr，或用 read_file/list_dir/grep 工具；"
                "② 多行命令会被 cmd 截断，请写成单行（用 && 或 & 连接），"
                "需要多行脚本时用 write_file 写成 .py 再执行；"
                "③ python -c/node -e 的多行代码会被自动落成临时脚本执行。"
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


def create_plugin(config: dict):
    """清单驱动工厂：config.root = 工作区根（默认 workspace）。"""
    return ShellTools(config.get("root", "workspace"))