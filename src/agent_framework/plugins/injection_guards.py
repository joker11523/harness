"""命令注入防护插件（UNTRUSTED 输入检查）。

对齐 Claude Code 的安全提示设计：模型产出的命令/路径字符串属于
**不可信输入**——其中的 ``$(...)``、反引号、``-`` 开头的路径在进入
shell 的瞬间就会变成命令注入 / 选项注入。

检查规则：
1. 命令字段（``command``）：按链标记（&& || ; |）拆段，
   **任何一段**出现命令替换语法（``$(...)``、反引号）→ 拒绝。
   （命令链本身不拒绝——``cd x && pytest`` 是合法写法。）
2. 路径类参数（``path`` / ``file``）：
   - 以 ``-`` 开头 → 选项注入风险，拒绝；
   - 含换行符 → 参数逃逸风险，拒绝。

拒绝文案必须包含"如何改写"的建议（不是只说不行）——
本框架日志是唯一真相，拒绝原因会作为 is_error 结果回灌模型，
形成"模型自我纠正"闭环。
"""
from __future__ import annotations

import re
from typing import Callable

from agent_framework.log import logger

PRE_EXECUTE = "tools/pre-execute"

# 命令替换语法：出现在任何命令段即拒绝
_SUBSTITUTION = re.compile(r"\$\(|`")

# 命令链拆分标记：&& || ; |
_CHAIN_SPLIT = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")

# 结构化路径参数（值以 - 开头 = 选项注入；含换行 = 参数逃逸）
_PATH_KEYS = ("path", "file")

_REWRITE_HINT = (
    "改写建议：1) 命令里不要用 $(...) 或反引号做替换——先调用工具拿到结果，"
    "再发起下一条命令；2) 文件操作优先用专用工具（read_file/write_file/edit_file），"
    "它们按参数传递、不经过 shell 解析；3) 以 '-' 开头的文件名请重命名，"
    "或用 './' 前缀（如 ./-rf）。"
)


def find_injection_issues(args: dict) -> list[str]:
    """扫描一次工具调用的参数，返回注入风险描述列表（空 = 干净）。"""
    issues: list[str] = []

    command = args.get("command")
    if isinstance(command, str) and command.strip():
        segments = [seg for seg in _CHAIN_SPLIT.split(command) if seg.strip()]
        for index, segment in enumerate(segments, start=1):
            if _SUBSTITUTION.search(segment):
                issues.append(
                    f"命令第 {index} 段含命令替换语法（$(…) 或反引号）: {segment.strip()[:60]!r}"
                )

    for key in _PATH_KEYS:
        value = args.get(key)
        if not isinstance(value, str) or not value:
            continue
        if value.startswith("-"):
            issues.append(f"参数 {key} 以 '-' 开头，可能被 shell 解析为选项（option 注入）: {value[:60]!r}")
        if "\n" in value:
            issues.append(f"参数 {key} 含换行符，存在参数逃逸风险")

    return issues


class InjectionGuards:
    """命令注入防护插件（挂 tools/pre-execute）。"""

    name = "injection_guards"
    version = "0.1.0"

    def __init__(self, *, enabled: bool = True, audit: bool = True) -> None:
        self._enabled = enabled
        self._audit = audit

    def setup(self, ctx) -> Callable[[], None]:
        if not self._enabled:
            return lambda: None
        return ctx.on(PRE_EXECUTE, self._pre_execute)

    async def _pre_execute(self, payload: dict, next_fn):
        args = payload.get("args") or {}
        issues = find_injection_issues(args)
        if issues:
            if self._audit:
                logger.warning("[inject] 拒绝疑似注入调用: {} -> {!r}", payload.get("tool_name"), issues)
            return (
                "检测到疑似命令注入特征，已拒绝："
                + "；".join(issues)
                + "。"
                + _REWRITE_HINT
            )
        return await next_fn(payload)


__all__ = ["InjectionGuards", "find_injection_issues"]


def create_plugin(config: dict):
    """清单驱动工厂：config.enabled / config.audit。"""
    return InjectionGuards(
        enabled=bool(config.get("enabled", True)),
        audit=bool(config.get("audit", True)),
    )
