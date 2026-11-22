"""重复工具调用提醒插件（防死循环守卫）。

对齐 dsh ``guard/repeat-tool-reminder`` 的思路，但按本项目的注入通道实现：

- 按 ``(工具名, 规范化参数)`` 统计"连续相同调用"的次数；
- 命中阈值（默认 3 / 5 / 8）时，向**下一次请求**注入一条"系统提醒"；
- 注入走 ``tools/post-execute`` 的 ``additionalContexts``，由 agent_loop 在工具
  结果**之后**落成 ``user/message(source=...)``，因此不打断
  ``assistant(tool_calls) → tool(result)`` 的相邻配对；
- 用户插话（``turn/started``）重置链条——跨用户发言的重复不算死循环；
- ``include`` / ``exclude`` 支持 ``*`` 通配符；参数预览有长度上限，避免把超长
  payload 原样带进下一次请求。

这是一个"观察并提醒、绝不否决"的守卫：计数在委托下游之前推进，提醒折叠到下游
决策上，所以即使调用被别的守卫拒绝，提醒仍会送达。
"""
from __future__ import annotations

import json
import re
from typing import Callable

GENTLE_REMINDER = (
    "你正在用完全相同的参数重复调用同一个工具。请结合上一次结果判断："
    "如果任务尚未完成，换一种方法或换一组参数，不要原样重复该调用。"
)


def _detailed_reminder(tool_name: str, count: int, arguments_preview: str) -> str:
    return (
        "检测到重复的工具调用：\n"
        f"- 工具：{tool_name}\n"
        f"- 连续次数：{count}\n"
        f"- 参数：{arguments_preview}\n"
        "这些重复调用没有推进任务。不要再用完全相同的参数调用该工具；"
        "请检查最新结果，改用不同动作或不同参数，或在证据足够时结束任务。"
    )


def _sort_json_value(value):
    """深度按键排序，使仅属性顺序不同的参数规范化一致。"""
    if isinstance(value, list):
        return [_sort_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _sort_json_value(value[key]) for key in sorted(value)}
    return value


def _canonicalize(arguments) -> str:
    try:
        return json.dumps(_sort_json_value(arguments), ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(arguments, ensure_ascii=False, default=str)


def _wildcard(pattern: str) -> re.Pattern:
    """把 ``*`` 通配符编译成锚定正则，其余元字符按字面匹配。"""
    escaped = re.escape(pattern).replace(r"\*", ".*")
    return re.compile("^" + escaped + "$")


class RepeatToolReminder:
    """重复调用检测插件：只提醒，不否决。"""

    name = "repeat_tool_reminder"
    version = "0.1.0"

    def __init__(
        self,
        *,
        thresholds: tuple[int, ...] = (3, 5, 8),
        include: tuple[str, ...] = (),
        exclude: tuple[str, ...] = (),
        arguments_preview_chars: int = 500,
    ) -> None:
        if not thresholds:
            raise ValueError("repeat_tool_reminder: thresholds 不能为空")
        for value in thresholds:
            if not isinstance(value, int) or value < 2:
                raise ValueError(
                    f"repeat_tool_reminder: 非法阈值 {value!r}——必须是 >=2 的整数"
                )
        if len(set(thresholds)) != len(thresholds):
            raise ValueError("repeat_tool_reminder: thresholds 不能重复")
        if not isinstance(arguments_preview_chars, int) or arguments_preview_chars < 1:
            raise ValueError(
                "repeat_tool_reminder: arguments_preview_chars 必须是 >=1 的整数"
            )

        self.thresholds = sorted(thresholds)
        self._threshold_set = set(self.thresholds)
        self._include = [_wildcard(p) for p in include]
        self._exclude = [_wildcard(p) for p in exclude]
        self._preview_chars = arguments_preview_chars
        # 单链（本项目的 ctx 与单个 agent 一一对应）；(key, count)
        self._chain: tuple[str, int] | None = None

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        disposers = [
            ctx.on("tools/post-execute", self._post_execute),
            ctx.on("turn/started", self._on_turn_started),
        ]

        def dispose() -> None:
            for disposer in reversed(disposers):  # LIFO
                disposer()

        return dispose

    # ------------------------------------------------------------------
    # 事件处理
    # ------------------------------------------------------------------

    async def _on_turn_started(self, payload) -> None:
        # 用户插话改变上下文，跨发言的重复不算死循环。
        self._chain = None

    async def _post_execute(self, payload: dict, next_fn) -> dict:
        reminder = self._observe(payload)
        downstream = await next_fn(payload)
        if reminder is None or not isinstance(downstream, dict):
            return downstream
        extra = list(downstream.get("additionalContexts") or [])
        extra.insert(0, {"content": reminder, "source": "repeat-tool-reminder"})
        merged = dict(downstream)
        merged["additionalContexts"] = extra
        return merged

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _tracked(self, tool_name: str) -> bool:
        if self._include and not any(p.match(tool_name) for p in self._include):
            return False
        return not any(p.match(tool_name) for p in self._exclude)

    def _observe(self, payload: dict) -> str | None:
        tool_name = payload.get("tool_name")
        if not isinstance(tool_name, str) or not self._tracked(tool_name):
            return None

        canonical = _canonicalize(payload.get("args") or {})
        key = f"{tool_name}\x00{canonical}"
        count = 1
        if self._chain is not None and self._chain[0] == key:
            count = self._chain[1] + 1
        self._chain = (key, count)

        if count not in self._threshold_set:
            return None
        if count == self.thresholds[0]:
            return GENTLE_REMINDER
        return _detailed_reminder(tool_name, count, self._preview(canonical))

    def _preview(self, canonical: str) -> str:
        cap = self._preview_chars
        if len(canonical) <= cap:
            return canonical
        return f"{canonical[:cap]}… (+{len(canonical) - cap} 字符)"
