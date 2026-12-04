"""只读命令校验（readOnlyValidation）插件。

对齐 Claude Code 的 ``src/tools/BashTool/readOnlyValidation.ts`` 设计：
把"确定只读、可安全免审批执行"的 shell 命令识别出来，让它们直接放行，
减少审批打扰；其余命令交回常规守卫流程（审批 / 拒绝）。

核心原则（与 Claude Code 一致）：
- 只读判定 = **命令 × 枚举安全 flag**，不是"命令名看起来只读"。
  例：``git log`` 只读，但 ``git log --exec=...`` 不是。
- 刻意排除写操作：``git fetch`` / ``git pull`` / ``git clean`` 不在只读集
  （它们会写磁盘）。``find`` 的 ``-exec`` / ``-delete`` 一律非只读。
- 前缀通配放行是危险的（``git log *`` 会放行所有 flag 形式），
  因此本插件只做**精确命令 + flag 白名单**，不做通配放行。

用法：
    plugin = ReadOnlyGuards(enabled=True)
    dispose = plugin.setup(ctx)      # 挂 tools/pre-execute

契约（与 guards.py 一致）：
- 放行 → ``await next_fn(payload)``
- 判定为"非只读" → 同样 ``await next_fn(payload)``，交给后续守卫处理
  （本插件只负责"识别只读并快速放行"，不做拒绝决策）
"""
from __future__ import annotations

import shlex
from typing import Callable

from agent_framework.log import logger

PRE_EXECUTE = "tools/pre-execute"

# ---------------------------------------------------------------------------
# 只读命令表
# ---------------------------------------------------------------------------

# 完全无参数即只读的命令（带任何参数都不在此列，除非在 READONLY_FLAGS 里声明）
READONLY_NOARGS: frozenset[str] = frozenset({
    "pwd", "whoami", "date", "hostname", "uname", "uptime",
})

# 精确命令（整体匹配，不含额外参数）
READONLY_EXACT: frozenset[str] = frozenset({
    "ls", "dir", "git status", "git branch", "git remote -v",
    "docker ps", "docker images",
})

# 命令 -> 允许的 flag 白名单（值以 "-" 开头；空集表示仅允许裸命令）
READONLY_FLAGS: dict[str, frozenset[str]] = {
    "ls": frozenset({"-l", "-a", "-la", "-al", "-h", "-lh", "-lah", "-R", "-t", "-r", "-S"}),
    "dir": frozenset({"/b", "/s", "/a", "/w"}),
    "cat": frozenset({"-n", "-b", "-s", "-A"}),
    "head": frozenset({"-n"}),
    "tail": frozenset({"-n", "-f"}),
    "wc": frozenset({"-l", "-w", "-c"}),
    "git status": frozenset({"-s", "--short", "--porcelain", "-b", "--branch"}),
    "git log": frozenset({
        "--oneline", "--graph", "--stat", "--name-only", "--name-status",
        "-n", "--pretty", "--format", "--no-merges", "--all", "--decorate",
        "--abbrev-commit", "-p", "--patch",
    }),
    "git diff": frozenset({"--stat", "--name-only", "--name-status", "--cached", "--staged", "--no-color"}),
    "git show": frozenset({"--stat", "--name-only", "--oneline", "--no-patch"}),
    "git branch": frozenset({"-a", "-r", "-v", "-vv", "--all", "--list"}),
    "git remote": frozenset({"-v", "--verbose"}),
    "grep": frozenset({"-i", "-n", "-r", "-R", "-l", "-c", "-v", "-E", "-F", "-w"}),
    "rg": frozenset({"-i", "-n", "-l", "-c", "-v", "-w", "--hidden", "--no-heading"}),
}

# 绝不放行的命令（写操作 / 任意执行 / 危险）
DENY_ALWAYS: frozenset[str] = frozenset({
    "rm", "rmdir", "del", "mv", "cp", "chmod", "chown", "mkfs", "dd",
    "shutdown", "reboot", "kill", "pkill", "taskkill",
    "git fetch", "git pull", "git push", "git clean", "git reset", "git checkout",
    "git commit", "git merge", "git rebase", "git stash", "git apply",
    "sudo", "su", "eval", "exec",
    "python", "python3", "node", "bash", "sh", "powershell", "cmd",
})

# 危险 flag：命中即非只读（即便命令本身在只读集）
DANGER_FLAGS: frozenset[str] = frozenset({
    "--exec", "-exec", "-delete", "-execdir", "--output", "-o",
    "--upload-pack", "--receive-pack",
})


def _normalize(cmd: str) -> str:
    return " ".join(cmd.strip().split())


def _parse(command: str) -> list[str]:
    try:
        return shlex.split(command, posix=(__import__("os").name != "nt"))
    except ValueError:
        return command.split()


def classify(command: str) -> tuple[bool, str]:
    """判定命令是否只读。返回 (is_readonly, reason)。

    只读 → (True, 命中的规则描述)；非只读 → (False, 原因)。
    """
    raw = command.strip()
    if not raw:
        return False, "空命令"

    # 命令链 / 重定向 / 命令替换：一律非只读（可能藏写操作）
    for marker in ("&&", "||", ";", "|", ">", "<", "$(", "`"):
        if marker in raw:
            return False, f"含命令链/替换/重定向标记 {marker!r}"

    tokens = _parse(raw)
    if not tokens:
        return False, "无法解析"

    # 取命令 + 可能的子命令（两词组合）
    head = tokens[0].lower()
    two = " ".join(t.lower() for t in tokens[:2])

    if head in DENY_ALWAYS or two in DENY_ALWAYS:
        return False, f"{two!r} 属写操作/任意执行，非只读"

    # flag 提取（含 --flag=value 形式；组合短 flag 拆开逐字符）
    flags = []
    for tok in tokens[1:]:
        if not tok.startswith("-"):
            continue
        base = tok.split("=", 1)[0]
        if base.startswith("--"):
            flags.append(base)
        elif len(base) > 2:   # 组合短 flag，如 -rn → -r, -n
            flags.extend("-" + c for c in base[1:])
        else:
            flags.append(base)

    for f in flags:
        if f in DANGER_FLAGS:
            return False, f"危险 flag {f!r}"

    # 1) 无参即只读
    if head in READONLY_NOARGS and len(tokens) == 1:
        return True, f"{head}（无参只读）"

    # 2) 精确命令
    if two in READONLY_EXACT and len(tokens) == 2:
        return True, f"{two}（精确只读）"

    # 3) 命令 + flag 白名单（数值 flag：-n 后跟数字，或 -5 这类简写数量，属合法只读用法）
    for key in (two, head):
        if key in READONLY_FLAGS:
            allowed = READONLY_FLAGS[key]
            unknown = []
            idx = 0
            toks = tokens[1:]
            while idx < len(toks):
                tok = toks[idx]
                if not tok.startswith("-"):
                    idx += 1
                    continue
                base = tok.split("=", 1)[0]
                # 纯数字 flag（如 -5 = 最近 5 条）→ 数值，跳过
                if base[1:].isdigit():
                    idx += 1
                    continue
                # 数值/计数 flag 后跟独立数字参数（-n 5）
                if base in ("-n", "-c", "-l") and idx + 1 < len(toks) and not toks[idx + 1].startswith("-"):
                    idx += 2
                    continue
                if base.startswith("--"):
                    flags2 = [base]
                elif len(base) > 2:
                    flags2 = ["-" + c for c in base[1:]]
                else:
                    flags2 = [base]
                unknown.extend(f for f in flags2 if f not in allowed)
                idx += 1
            if unknown:
                return False, f"{key} 含未列入白名单的 flag: {unknown}"
            return True, f"{key}（flag 白名单内）"

    return False, f"{two!r} 不在只读白名单"


class ReadOnlyGuards:
    """只读命令快速放行插件（挂 tools/pre-execute）。"""

    name = "readonly_guards"
    version = "0.1.0"

    def __init__(self, *, enabled: bool = True, audit: bool = True) -> None:
        self._enabled = enabled
        self._audit = audit

    def setup(self, ctx) -> Callable[[], None]:
        if not self._enabled:
            return lambda: None
        return ctx.on(PRE_EXECUTE, self._pre_execute)

    async def _pre_execute(self, payload: dict, next_fn):
        # 只处理 shell 类工具；其他工具直接放行
        if payload.get("tool_name") != "run_command":
            return await next_fn(payload)

        args = payload.get("args") or {}
        command = args.get("command")
        if not isinstance(command, str):
            return await next_fn(payload)

        is_ro, reason = classify(command)
        if is_ro:
            if self._audit:
                logger.debug("[readonly] 免审批放行: {!r} — {}", command, reason)
            # 标记：下游守卫可据此跳过审批（不改参数）
            new_payload = dict(payload)
            new_payload["readonly"] = True
            return await next_fn(new_payload)

        if self._audit:
            logger.debug("[readonly] 非只读，交回常规守卫: {!r} — {}", command, reason)
        return await next_fn(payload)


__all__ = ["ReadOnlyGuards", "classify", "READONLY_FLAGS", "READONLY_EXACT", "READONLY_NOARGS"]


def create_plugin(config: dict):
    """清单驱动工厂：config.enabled / config.audit。"""
    return ReadOnlyGuards(
        enabled=bool(config.get("enabled", True)),
        audit=bool(config.get("audit", True)),
    )
