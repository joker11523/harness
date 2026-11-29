"""探索预算提醒插件（防无休止试探）。

针对的行为：任务线索不足或环境不可用（如断网）时，模型陷入开放式试探
——扫端口、翻目录、写 probe 脚本、逐个换 URL 重试——每一步都"合理"，
但整体在消耗预算而不收敛，最终以超时收场。实测（agent_eval 2026-11-28）：
- 主任务库（174 采样）：工具调用中位 6 次 / p90=10 / max 19；
- GAIA 断网运行：硬提醒（18 次）注入后模型又跑了 17 次 web_fetch 烧满
  600s；另有用 ``ping -n 200`` 当 sleep 等后台脚本的单次调用烧 100-200s
  ——按次数的预算感知不到"这几次调用很贵"。

机制（与 repeat_tool_reminder 同通道，"提醒 + 有限升级"）：
- 三口径预算（任一命中即触发）：
  - 调用**次数**；
  - 累计工具**时长**；
  - **turn 挂钟时间**——2026-11-29 GAIA 轮补：L3 任务的大头成本是
    LLM 思考（step_start→tool/call 间隙 12~106s/次），工具本身很快，
    只看工具时长会漏检（实测 17 次调用 + 工具时长不足 360s，但挂钟
    已到 615s 被杀）。
- 软阈值（12 次 / 240s 工具 / 300s 挂钟）：注入"开始收束"提醒；
- 硬阈值（18 次 / 360s 工具 / 480s 挂钟）：注入"立即收尾"提醒；
- 硬提醒之后再消耗预算（又 3 次调用 / 又 60s / 又 30s 挂钟）→ 回报
  ``force_wrap=True``，由 agent_loop 升级为禁工具强制收尾；
- 连续 N 次（4）工具失败：注入换路/收尾提醒；
- 用户插话（turn/started）重置。

阈值依据：
- 次数：主任务库 174 采样中位 6 / p90 10 / max 19；
- 工具时长：GAIA 通过采样中位 ~49s / max 552s（长转录任务）；
- 挂钟：GAIA 超时 600s，强制收尾后的 LLM 响应还需 ~60-100s，
  故硬阈值须在 ~480s 前触发（留 120s+ 给收尾回合）。
"""
from __future__ import annotations

import os
import time
from typing import Callable


def _env_wall_thresholds() -> tuple[float, float]:
    """按任务超时推导 (软, 硬) 挂钟阈值。

    评测装置会注入 ``EVAL_TASK_TIMEOUT``（任务声明超时秒数）；取
    0.5 / 0.75 两档：软档是"该检查进度了"，硬档留 25% 预算给收尾
    回合的 LLM 响应。无该变量时按 600s 兜底（GAIA 档位）。
    """
    raw = os.environ.get("EVAL_TASK_TIMEOUT")
    try:
        timeout = float(raw) if raw else 600.0
    except (TypeError, ValueError):
        timeout = 600.0
    if timeout <= 0:
        timeout = 600.0
    return timeout * 0.5, timeout * 0.75

SOFT_REMINDER = (
    "提醒：本轮对话的消耗已较多（{count} 次调用 / 工具 {tool_seconds:.0f} 秒 / "
    "总耗时 {wall_seconds:.0f} 秒）。"
    "如果任务核心目标已经达成，请开始收尾——基于已有证据给出最终答复；"
    "如果仍在探索，请收敛到一两条最有希望的路线，不要继续发散试探。"
)

HARD_REMINDER = (
    "提醒：本轮对话的消耗已达到 {count} 次调用 / 工具 {tool_seconds:.0f} 秒 / "
    "总耗时 {wall_seconds:.0f} 秒（上限附近）。请立即停止进一步的探索性调用，"
    "直接给出最终答复。如果任务有未完成的步骤，请在答复中如实说明哪一步"
    "未能完成、原因是什么、已完成了什么——如实报告部分完成好过超时收场。"
)

# 硬提醒后的升级门槛：再消耗这么多就强制收尾（防"提醒无效"场景，实测
# 断网时模型收到硬提醒后仍会继续逐个换 URL 重试）。
ESCALATE_EXTRA_CALLS = 3
ESCALATE_EXTRA_SECONDS = 60.0
ESCALATE_EXTRA_WALL = 30.0

FAIL_STREAK_REMINDER = (
    "提醒：最近 {streak} 次工具调用连续失败。当前路线大概率走不通，"
    "请停止重复尝试同类操作：要么换一条明显不同的路线（最多再试一次），"
    "要么基于已有信息收尾，在最终答复中如实说明未能完成的部分与原因。"
)


class BudgetReminder:
    """探索预算插件：按调用次数/工具时长/挂钟时长/连败注入提醒，超限回报强制收尾。

    回报协议：``_post_execute`` 返回的 downstream dict 可带
    ``force_wrap`` 布尔（"预算耗尽，建议禁工具收尾"）。agent_loop 消费
    该标记决定是否进入强制收尾；不消费则该插件退化为纯提醒。
    """

    name = "budget_reminder"
    version = "0.3.0"

    def __init__(
        self,
        *,
        soft_threshold: int = 12,
        hard_threshold: int = 18,
        soft_seconds: float = 240.0,
        hard_seconds: float = 360.0,
        soft_wall_seconds: float | None = None,
        hard_wall_seconds: float | None = None,
        fail_streak_threshold: int = 4,
    ) -> None:
        for value in (soft_threshold, hard_threshold):
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"budget_reminder: 非法阈值 {value!r}（须 >=2 整数）")
        if soft_threshold >= hard_threshold:
            raise ValueError("budget_reminder: soft_threshold 必须小于 hard_threshold")
        if not (0 < soft_seconds < hard_seconds):
            raise ValueError("budget_reminder: 须满足 0 < soft_seconds < hard_seconds")
        # 挂钟阈值：未显式给时按任务超时自适应（评测注入 EVAL_TASK_TIMEOUT）
        env_soft, env_hard = _env_wall_thresholds()
        if soft_wall_seconds is None:
            soft_wall_seconds = env_soft
        if hard_wall_seconds is None:
            hard_wall_seconds = env_hard
        if not (0 < soft_wall_seconds < hard_wall_seconds):
            raise ValueError(
                "budget_reminder: 须满足 0 < soft_wall_seconds < hard_wall_seconds"
            )
        if not isinstance(fail_streak_threshold, int) or fail_streak_threshold < 2:
            raise ValueError("budget_reminder: fail_streak_threshold 须 >=2 整数")
        self.soft = soft_threshold
        self.hard = hard_threshold
        self.soft_seconds = soft_seconds
        self.hard_seconds = hard_seconds
        self.soft_wall_seconds = float(soft_wall_seconds)
        self.hard_wall_seconds = float(hard_wall_seconds)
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
        self._hard_at_wall = 0.0
        # turn 起点（挂钟口径）
        self._turn_started_at: float | None = None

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
        self._hard_at_wall = 0.0
        self._turn_started_at = time.monotonic()

    async def _post_execute(self, payload: dict, next_fn) -> dict:
        reminder, force_wrap = self._observe(payload)
        downstream = await next_fn(payload)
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

    def _wall_seconds(self) -> float:
        """本 turn 已消耗的挂钟秒数（含 LLM 思考时间，是超时风险的真正来源）。"""
        if self._turn_started_at is None:
            return 0.0
        return max(0.0, time.monotonic() - self._turn_started_at)

    def _observe(self, payload: dict) -> tuple[str | None, bool]:
        """返回 (提醒文本或 None, 是否强制收尾)。"""
        self._count += 1
        duration = payload.get("duration")
        if isinstance(duration, (int, float)) and duration > 0:
            self._total_seconds += float(duration)
        wall = self._wall_seconds()

        is_error = bool(payload.get("is_error"))
        self._fail_streak = self._fail_streak + 1 if is_error else 0

        # 硬提醒已触发：检查是否该升级为强制收尾
        if self._hard_fired:
            extra_calls = self._count - self._hard_at_count
            extra_seconds = self._total_seconds - self._hard_at_seconds
            extra_wall = wall - self._hard_at_wall
            if (
                extra_calls >= ESCALATE_EXTRA_CALLS
                or extra_seconds >= ESCALATE_EXTRA_SECONDS
                or extra_wall >= ESCALATE_EXTRA_WALL
            ):
                return None, True
            return None, False

        if (
            self._count >= self.hard
            or self._total_seconds >= self.hard_seconds
            or wall >= self.hard_wall_seconds
        ):
            self._hard_fired = True
            self._hard_at_count = self._count
            self._hard_at_seconds = self._total_seconds
            self._hard_at_wall = wall
            return (
                HARD_REMINDER.format(
                    count=self._count, tool_seconds=self._total_seconds, wall_seconds=wall
                ),
                False,
            )
        if not self._soft_fired and (
            self._count >= self.soft
            or self._total_seconds >= self.soft_seconds
            or wall >= self.soft_wall_seconds
        ):
            self._soft_fired = True
            return (
                SOFT_REMINDER.format(
                    count=self._count, tool_seconds=self._total_seconds, wall_seconds=wall
                ),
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
