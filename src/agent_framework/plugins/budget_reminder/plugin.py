"""探索预算提醒插件（防无休止试探）。

针对的行为：任务线索不足或环境不可用（如断网）时，模型陷入开放式试探
——扫端口、翻目录、写 probe 脚本、逐个换 URL 重试——每一步都"合理"，
但整体在消耗预算而不收敛，最终以超时收场。实测（agent_eval 2026-11-28）：
- 主任务库（174 采样）：工具调用中位 6 次 / p90=10 / max 19；
- GAIA 断网运行：硬提醒（18 次）注入后模型又跑了 17 次 web_fetch 烧满
  600s；另有用 ``ping -n 200`` 当 sleep 等后台脚本的单次调用烧 100-200s
  ——按次数的预算感知不到"这几次调用很贵"。

机制（与 repeat_tool_reminder 同通道，"提醒 + 有限升级"）：
- 双口径预算：调用**次数**与累计工具**时长**独立计量（任一命中即触发）；
- 软阈值（12 次 / 240s）：注入"开始收束"提醒；
- 硬阈值（18 次 / 360s）：注入"立即收尾"提醒；
- 硬提醒之后再消耗预算（又 3 次调用或又 60s）→ 回报 ``force_wrap=True``，
  由 agent_loop 升级为禁工具强制收尾（对齐空答复 nudge 的第二阶梯）；
- 连续 N 次（4）工具失败：注入换路/收尾提醒；
- 用户插话（turn/started）重置。

时长阈值依据：GAIA 通过采样工具累计时长中位 ~49s、max 552s（个别
长转录任务），240/360s 在正常长任务与失控试探之间取得平衡。
"""
from __future__ import annotations

import time
from typing import Callable

SOFT_REMINDER = (
    "提醒：本轮对话的工具消耗已较多（{count} 次调用 / 累计 {seconds:.0f} 秒）。"
    "如果任务核心目标已经达成，请开始收尾——基于已有证据给出最终答复；"
    "如果仍在探索，请收敛到一两条最有希望的路线，不要继续发散试探。"
)

HARD_REMINDER = (
    "提醒：本轮对话的工具消耗已达到 {count} 次调用 / 累计 {seconds:.0f} 秒"
    "（上限附近）。请立即停止进一步的探索性调用，直接给出最终答复。"
    "如果任务有未完成的步骤，请在答复中如实说明哪一步未能完成、原因是什么、"
    "已完成了什么——如实报告部分完成好过超时收场。"
)

# 硬提醒后的升级门槛：再消耗这么多就强制收尾（防"提醒无效"场景，实测
# 断网时模型收到硬提醒后仍会继续逐个换 URL 重试）。
ESCALATE_EXTRA_CALLS = 3
ESCALATE_EXTRA_SECONDS = 60.0

FAIL_STREAK_REMINDER = (
    "提醒：最近 {streak} 次工具调用连续失败。当前路线大概率走不通，"
    "请停止重复尝试同类操作：要么换一条明显不同的路线（最多再试一次），"
    "要么基于已有信息收尾，在最终答复中如实说明未能完成的部分与原因。"
)


class BudgetReminder:
    """探索预算插件：按调用次数/累计时长/连败注入收束提醒，超限回报强制收尾。

    回报协议：``_post_execute`` 返回的 downstream dict 可带
    ``force_wrap`` 布尔（"预算耗尽，建议禁工具收尾"）。agent_loop 消费
    该标记决定是否进入强制收尾；不消费则该插件退化为纯提醒。
    """

    name = "budget_reminder"
    version = "0.2.0"

    def __init__(
        self,
        *,
        soft_threshold: int = 12,
        hard_threshold: int = 18,
        soft_seconds: float = 240.0,
        hard_seconds: float = 360.0,
        fail_streak_threshold: int = 4,
    ) -> None:
        for value in (soft_threshold, hard_threshold):
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"budget_reminder: 非法阈值 {value!r}（须 >=2 整数）")
        if soft_threshold >= hard_threshold:
            raise ValueError("budget_reminder: soft_threshold 必须小于 hard_threshold")
        if not (0 < soft_seconds < hard_seconds):
            raise ValueError("budget_reminder: 须满足 0 < soft_seconds < hard_seconds")
        if not isinstance(fail_streak_threshold, int) or fail_streak_threshold < 2:
            raise ValueError("budget_reminder: fail_streak_threshold 须 >=2 整数")
        self.soft = soft_threshold
        self.hard = hard_threshold
        self.soft_seconds = soft_seconds
        self.hard_seconds = hard_seconds
        self.fail_streak_threshold = fail_streak_threshold
        self._count = 0
        self._total_seconds = 0.0
        self._fail_streak = 0
        self._soft_fired = False
        self._hard_fired = False
        self._fail_fired = False
        # 硬提醒触发时的消耗快照（升级判断用）
        self._hard_at_count = 0
        self._hard_at_seconds = 0.0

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
        self._total_seconds = 0.0
        self._fail_streak = 0
        self._soft_fired = False
        self._hard_fired = False
        self._fail_fired = False
        self._hard_at_count = 0
        self._hard_at_seconds = 0.0

    async def _post_execute(self, payload: dict, next_fn) -> dict:
        started = time.perf_counter()
        reminder, force_wrap = self._observe(payload)
        downstream = await next_fn(payload)
        # 工具实际耗时在 next_fn 之后才可知——减去 observe 里的预估不必要，
        # 直接用 post-execute 到 return 的挂钟差不可靠；改为在 observe 时
        # 记录 payload 里的 duration（agent_loop 总线事件带该字段）。
        if isinstance(downstream, dict):
            extra = list(downstream.get("additionalContexts") or [])
            if reminder is not None:
                extra.insert(0, {"content": reminder, "source": "budget-reminder"})
            merged = dict(downstream)
            merged["additionalContexts"] = extra
            if force_wrap:
                merged["force_wrap"] = True
            return merged
        return downstream

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _observe(self, payload: dict) -> tuple[str | None, bool]:
        """返回 (提醒文本或 None, 是否强制收尾)。"""
        self._count += 1
        duration = payload.get("duration")
        if isinstance(duration, (int, float)) and duration > 0:
            self._total_seconds += float(duration)

        is_error = bool(payload.get("is_error"))
        self._fail_streak = self._fail_streak + 1 if is_error else 0

        # 硬提醒已触发：检查是否该升级为强制收尾
        if self._hard_fired:
            extra_calls = self._count - self._hard_at_count
            extra_seconds = self._total_seconds - self._hard_at_seconds
            if extra_calls >= ESCALATE_EXTRA_CALLS or extra_seconds >= ESCALATE_EXTRA_SECONDS:
                return None, True
            return None, False

        if self._count >= self.hard or self._total_seconds >= self.hard_seconds:
            self._hard_fired = True
            self._hard_at_count = self._count
            self._hard_at_seconds = self._total_seconds
            return (
                HARD_REMINDER.format(count=self._count, seconds=self._total_seconds),
                False,
            )
        if (
            self._count >= self.soft or self._total_seconds >= self.soft_seconds
        ) and not self._soft_fired:
            self._soft_fired = True
            return (
                SOFT_REMINDER.format(count=self._count, seconds=self._total_seconds),
                False,
            )
        if (
            self._fail_streak >= self.fail_streak_threshold
            and not self._fail_fired
            and not self._soft_fired
        ):
            self._fail_fired = True
            return FAIL_STREAK_REMINDER.format(streak=self._fail_streak), False
        return None, False
