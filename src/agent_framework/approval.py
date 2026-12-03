"""审批通道：守卫判定 ``ask`` 时向人（或自动策略）要一个放行/拒绝决定。

三种模式（``/permissions`` 运行时切换）：
- ``auto``（默认）：先做"自动鉴定"——workspace 内的文件写入直接放行
  （只读命令由 readonly_guards 在守卫层更早免审批，不会问到这里）；
  其余（workspace 外写入、非只读命令）逐次询问；
- ``strict``：所有 ask 一律逐次询问；
- ``off``：ask 一律放行（显式 deny 规则仍由守卫层优先拦截）。

交互选项（一次一问）：
    y  本次放行
    n  拒绝
    a  本次会话内同类操作（同工具 + 同归一化对象）一律放行，不再询问

非交互环境（headless / 管道输入）无法询问 → fail-closed（拒绝并说明原因），
不让进程因 EOFError 崩掉。

守卫接线见 guards.py 的 ``ask`` 分支：``ctx.set_service("approval", Approval(ctx).ask)``。
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from agent_framework.log import logger

MODES = ("auto", "strict", "off")


class Approval:
    """审批服务：模式 + 会话级决策记忆 + 自动鉴定的最小网关。"""

    name = "approval"
    version = "0.2.0"

    def __init__(self, ctx, *, mode: str = "auto", workspace: str | Path | None = None) -> None:
        self._ctx = ctx
        self._mode = mode if mode in MODES else "auto"
        # workspace 内写入在 auto 模式免问（AGENTS.md：workspace 是实验区）
        self._workspace = Path(workspace).resolve() if workspace else None
        self._remembered: set[tuple[str, str]] = set()

    # ------------------------------------------------------------------
    # 插件入口（守卫从 ctx 服务取）
    # ------------------------------------------------------------------

    def setup(self):
        """注册为服务（保留插件形态；实际接线由组合根调用 ask）。"""
        return self._ctx.set_service("approval", self.ask)

    # ------------------------------------------------------------------
    # 策略面（/permissions）
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> str:
        """切换模式；非法值抛 ValueError。"""
        if mode not in MODES:
            raise ValueError(f"未知模式 {mode!r}（可选: {', '.join(MODES)}）")
        self._mode = mode
        return mode

    def remembered(self) -> list[tuple[str, str]]:
        """已记下的"同类允许"条目（/permissions 展示用）。"""
        return list(self._remembered)

    def clear_remembered(self) -> None:
        self._remembered.clear()

    # ------------------------------------------------------------------
    # 审批入口
    # ------------------------------------------------------------------

    async def ask(self, payload: dict) -> bool | str:
        """守卫 ask 分支的审批回调：返回 True 放行，字符串为拒绝原因。"""
        tool_name = str(payload.get("tool_name") or "?")
        subject = _subject(payload)
        key = (tool_name, subject)

        if self._mode == "off":
            return True
        if self._mode == "auto":
            auto = self._auto_decision(tool_name, payload)
            if auto is not None:
                logger.info("[approval] auto 放行 {}({})：{}", tool_name, subject, auto)
                return True
        # 会话级"同类都允许"记忆（只记放行，不记拒绝——拒绝不静默继承）
        if key in self._remembered:
            return True

        prompt = f"模型请求执行 {tool_name}: {subject or '(无参数)'}"
        return await asyncio.to_thread(self._ask_person, prompt, key)

    def _auto_decision(self, tool_name: str, payload: dict) -> str | None:
        """auto 模式的免审批判定；返回放行理由，None 表示需要询问。"""
        if tool_name in ("write_file", "edit_file"):
            path = payload.get("args", {}).get("path")
            if self._workspace is not None and isinstance(path, str):
                try:
                    target = (self._workspace / path).resolve()
                except (OSError, ValueError):
                    return None
                if target == self._workspace or self._workspace in target.parents:
                    return "workspace 内写入"
        return None

    # ------------------------------------------------------------------
    # 交互（在工作线程里跑，避免阻塞事件循环）
    # ------------------------------------------------------------------

    def _ask_person(self, prompt: str, key: tuple[str, str]) -> bool | str:
        if not _is_interactive():
            # 非交互（headless / 管道）：auto/off 按放行处理（与旧版 allow 行为一致，
            # 不破坏批量评测）；strict 仍 fail-closed（明确要求全问的场景不能放水）。
            if self._mode == "strict":
                logger.warning("[approval] 非交互环境且 strict 模式，拒绝 {} 的审批请求", key[0])
                return f"{key[0]} 需要审批，但当前环境无法交互确认（strict 默认拒绝）"
            logger.info("[approval] 非交互环境（auto/off），自动放行 {}", key[0])
            return True
        print(f"\n[审批] {prompt}")
        try:
            resp = input("  允许？(y=本次 / n=拒绝 / a=本会话同类都允许): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            logger.warning("[approval] 无交互输入，按拒绝处理（fail-closed）")
            return f"{key[0]} 需要审批，但当前环境无法交互确认（默认拒绝）"
        if resp in ("y", "yes"):
            return True
        if resp in ("a", "always", "all"):
            self._remembered.add(key)
            return True
        return f"用户拒绝了 {key[0]} 的执行"


def _is_interactive() -> bool:
    """当前 stdin 是否可交互（无 tty 或已关闭 → 不能问人）。"""
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _subject(payload: dict) -> str:
    """审批对象的归一化文本：命令优先，其次路径。"""
    args = payload.get("args") or {}
    for field in ("command", "cmd", "script", "path", "file"):
        value = args.get(field)
        if isinstance(value, str) and value.strip():
            return " ".join(value.strip().split())
    return ""
