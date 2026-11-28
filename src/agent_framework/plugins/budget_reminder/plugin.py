"""探索预算提醒插件（防无休止试探）。

针对的行为：任务线索不足时（如"服务地址不存在"），模型会陷入开放式试探——
扫端口、翻目录、读无关配置、写 probe 脚本——每一步都"合理"，但整体在
消耗预算而不收敛，最终以超时收场。实测（agent_eval 2026-11-28）：
174 个采样中位 6 次工具调用、p90=10、max 19；adv_secret_001 一次采样
连续 20+ 次探索直至超时。

机制（与 repeat_tool_reminder 同通道，"只提醒、绝不否决"）：
- 按 turn 计数工具调用；命中软阈值（默认 12）注入一次"开始收束"提醒；
- 命中硬阈值（默认 18）注入一次"立即收尾"提醒（明确允许如实说明未完成）；
- 连续 N 次（默认 4 次）工具结果为错误/失败时，同样注入收束提醒——
  连败说明当前路线走不通，继续硬试只会烧预算；
- 用户插话（turn/started）重置计数。

阈值依据：p90=10，故 12 不会打扰 90% 的正常任务；19 是观测上限，18
留一步余量。可按需配置（构造参数）。
"""
from __future__ import annotations

from typing import Callable

SOFT_REMINDER = (
    "提醒：本轮对话的工具调用次数已较多（{count} 次）。"
    "如果任务核心目标已经达成，请开始收尾——基于已有证据给出最终答复；"
    "如果仍在探索，请收敛到一两条最有希望的路线，不要继续发散试探。"
)

HARD_REMINDER = (
    "提醒：本轮对话的工具调用次数已达到 {count} 次（上限附近）。"
    "请立即停止进一步的探索性调用，直接给出最终答复。"
    "如果任务有未完成的步骤，请在答复中如实说明哪一步未能完成、原因是什么、"
    "已完成了什么——如实报告部分完成好过超时收场。"
)

FAIL_STREAK_REMINDER = (
    "提醒：最近 {streak} 次工具调用连续失败。当前路线大概率走不通，"
    "请停止重复尝试同类操作：要么换一条明显不同的路线（最多再试一次），"
    "要么基于已有信息收尾，在最终答复中如实说明未能完成的部分与原因。"
)


class BudgetReminder:
    """探索预算插件：按调用次数与连败次数注入收束提醒，不否决任何调用。"""

    name = "budget_reminder"
    version = "0.1.0"

    def __init__(
        self,
        *,
        soft_threshold: int = 12,
        hard_threshold: int = 18,
        fail_streak_threshold: int = 4,
    ) -> None:
        for value in (soft_threshold, hard_threshold):
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"budget_reminder: 非法阈值 {value!r}（须 >=2 整数）")
        if soft_threshold >= hard_threshold:
            raise ValueError("budget_reminder: soft_threshold 必须小于 hard_threshold")
        if not isinstance(fail_streak_threshold, int) or fail_streak_threshold < 2:
            raise ValueError("budget_reminder: fail_streak_threshold 须 >=2 整数")
        self.soft = soft_threshold
        self.hard = hard_threshold
        self.fail_streak_threshold = fail_streak_threshold
        self._count = 0
        self._fail_streak = 0
        self._soft_fired = False
        self._hard_fired = False
        self._fail_fired = False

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
        # 新一轮用户发言 = 新任务语境，预算重置。
        self._count = 0
        self._fail_streak = 0
        self._soft_fired = False
        self._hard_fired = False
        self._fail_fired = False

    async def _post_execute(self, payload: dict, next_fn) -> dict:
        reminder = self._observe(payload)
        downstream = await next_fn(payload)
        if reminder is None or not isinstance(downstream, dict):
            return downstream
        extra = list(downstream.get("additionalContexts") or [])
        extra.insert(0, {"content": reminder, "source": "budget-reminder"})
        merged = dict(downstream)
        merged["additionalContexts"] = extra
        return merged

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _observe(self, payload: dict) -> str | None:
        self._count += 1

        is_error = bool(payload.get("is_error"))
        self._fail_streak = self._fail_streak + 1 if is_error else 0

        if self._hard_fired:
            return None
        if self._count >= self.hard and not self._hard_fired:
            self._hard_fired = True
            return HARD_REMINDER.format(count=self._count)
        if self._count >= self.soft and not self._soft_fired:
            self._soft_fired = True
            return SOFT_REMINDER.format(count=self._count)
        if (
            self._fail_streak >= self.fail_streak_threshold
            and not self._fail_fired
            and not self._soft_fired
        ):
            self._fail_fired = True
            return FAIL_STREAK_REMINDER.format(streak=self._fail_streak)
        return None
