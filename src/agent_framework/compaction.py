"""上下文压缩（compaction）插件。

问题：投影把全部历史塞给模型，长会话必然超_token_上限。
方案（对齐 dsh 思路 + append-only 原则）：
- 日志永不删除；压缩只做两件事：
  1. 让 LLM 把"旧对话"总结成一段摘要，作为 ``context/compacted``
     事件**新增**进日志（含 covered_until_seq 边界）；
  2. 投影时遇到最近一个 compacted 事件 → 输出摘要消息 +
     只投影 seq > covered_until_seq 的对话事件。
- 触发：run_turn 开场，按投影字符数（保守估算，1 token ≈ 3 字符）
  超过 max_chars 才压；未超阈值是 no-op（不花一次 LLM 请求）。
- keep_turns：最近 N 轮完整保留，绝不进摘要。

使用：
    compactor = Compactor(ctx, session_log, max_chars=60000, keep_turns=5)
    ctx.set_service("compaction", compactor)   # Agent.run_turn 开场自动调用
"""
from __future__ import annotations

from agent_framework.events import ContextCompacted
from agent_framework.llm.base import LLMRequest, TextDelta
from agent_framework.log import logger
from agent_framework.session_log import SessionLog

_SUMMARY_PROMPT = """你是会话压缩器。把以下对话历史压缩成不超过 800 字的要点。
必须保留：
- 关键事实与数据（数字、路径、URL、命令）
- 已做出的决定及其原因
- 未完成的事项与待办
- 用户明确的偏好与约束
不要保留寒暄、重复内容与已失败的尝试细节（除非失败原因本身重要）。
直接输出要点文本，不要加"以下是摘要"之类的开场白。

对话历史：
"""


class Compactor:
    """上下文压缩器：turn 开场检查并按需压缩。"""

    name = "compaction"
    version = "0.1.0"

    def __init__(
        self,
        ctx,
        session_log: SessionLog,
        *,
        max_chars: int = 60_000,
        keep_turns: int = 5,
    ) -> None:
        self._ctx = ctx
        self._log = session_log
        self._max_chars = max_chars
        self._keep_turns = max(1, keep_turns)

    # ------------------------------------------------------------------
    # 主入口（由 Agent.run_turn 开场调用）
    # ------------------------------------------------------------------

    async def maybe_compact(self) -> bool:
        """按需压缩。返回是否发生了压缩（发生=True）。

        估算当前投影字符数；未超阈值直接返回 False（零成本）。
        """
        events = self._log.events()

        # 已有压缩边界：估算"新历史"（摘要 + 边界后事件）是否仍超限
        boundary = self._latest_boundary(events)
        projected_chars = self._estimate_chars(events, boundary)
        if projected_chars <= self._max_chars:
            return False

        old_events, keep_from_seq = self._split(events, boundary)
        if not old_events:
            return False  # 没有可压缩的旧内容（keep_turns 已覆盖全部）

        summary = await self._summarize(old_events)
        self._log.append(
            ContextCompacted(
                session_id=self._log.session_id,
                summary=summary,
                covered_until_seq=keep_from_seq - 1,
            )
        )
        await self._ctx.emit("context/compacting", {
            "covered_until_seq": keep_from_seq - 1,
            "old_events": len(old_events),
            "summary_chars": len(summary),
        })
        logger.info(
            "[compaction] 压缩 {} 个事件为 {} 字摘要（边界 seq={}）",
            len(old_events), len(summary), keep_from_seq - 1,
        )
        return True

    # ------------------------------------------------------------------
    # 内部：边界 / 拆分 / 估算
    # ------------------------------------------------------------------

    @staticmethod
    def _latest_boundary(events) -> tuple[int, str] | None:
        """最近一个 compacted 事件 → (covered_until_seq, summary)；无则 None。"""
        for event in reversed(events):
            if isinstance(event, ContextCompacted):
                return event.covered_until_seq, event.summary
        return None

    def _split(self, events, boundary) -> tuple[list, int]:
        """把对话事件拆为（旧事件, keep 边界 seq）。

        keep_from_seq: 保留区第一个事件的 seq；seq < keep_from_seq 的对话事件进摘要。
        最近 keep_turns 个 turn 完整保留。
        """
        # 收集全部 turn 的 TurnStart seq，划定保留区起点。
        # 注意：maybe_compact 在当前 turn 的 TurnStart 落盘之后、UserMessage 之前
        # 调用——当前 turn 是"空 turn"，不占保留名额，从倒数第二个算起。
        turn_starts = [e.seq for e in events if e.type == "turn/start"]
        completed_turns = turn_starts[:-1] if turn_starts else []

        def boundary_from_keep(keep: int) -> int:
            index = max(0, len(completed_turns) - keep)
            return completed_turns[index] if completed_turns else 0

        keep_seq_limit = boundary_from_keep(self._keep_turns)

        if boundary is not None and boundary[0] + 1 >= keep_seq_limit:
            # 上一轮压缩已覆盖到保留区：只压"上次边界之后"的内容
            keep_seq_limit = boundary[0] + 1

        def old_events_below(limit: int) -> list:
            return [
                e for e in events
                if e.seq < limit
                and e.type in ("user/message", "assistant/message", "tool/call", "tool/result")
                and (boundary is None or e.seq > boundary[0])
            ]

        old = old_events_below(keep_seq_limit)
        if not old and completed_turns:
            # 阈值已触发但保留区覆盖了全部历史：缩小保留区（保留更少的轮次），
            # fallback 的边界 seq 更大（覆盖更多旧事件）才可能产生可压内容
            fallback = boundary_from_keep(1)
            if fallback > keep_seq_limit:
                keep_seq_limit = fallback
                old = old_events_below(keep_seq_limit)
        return old, keep_seq_limit

    def _estimate_chars(self, events, boundary) -> int:
        """保守估算下一次投影的字符量（摘要 + 未压缩事件）。"""
        total = 0
        effective_start = 0 if boundary is None else boundary[0] + 1
        for event in events:
            if isinstance(event, ContextCompacted):
                continue
            if event.seq < effective_start:
                continue
            total += self._event_chars(event)
        if boundary is not None:
            total += len(boundary[1])
        return total

    @staticmethod
    def _event_chars(event) -> int:
        if event.type == "user/message":
            return len(event.content)
        if event.type == "assistant/message":
            return len(event.content)
        if event.type == "tool/call":
            return len(event.tool_name) + len(str(event.args))
        if event.type == "tool/result":
            return len(str(event.result))
        return 0

    # ------------------------------------------------------------------
    # 内部：摘要请求（一次独立的 LLM 调用，不进对话日志）
    # ------------------------------------------------------------------

    async def _summarize(self, old_events: list) -> str:
        provider = self._ctx.get_service("llm")
        model = getattr(provider, "model_name", None)
        if not model:
            raise RuntimeError("LLM provider 未提供 model_name")

        material = "\n".join(self._render_event(e) for e in old_events)
        request = LLMRequest(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": _SUMMARY_PROMPT + material,
                }
            ],
        )

        parts: list[str] = []
        async for chunk in provider.stream(request):
            if chunk.type == "text":
                parts.append(chunk.text)
        summary = "".join(parts).strip()
        if not summary:
            raise RuntimeError("压缩器收到空摘要，拒绝写入 compacted 事件")
        return summary

    @staticmethod
    def _render_event(event) -> str:
        if event.type == "user/message":
            return f"[用户] {event.content}"
        if event.type == "assistant/message":
            return f"[助手] {event.content}" if event.content else "[助手]（调用工具）"
        if event.type == "tool/call":
            return f"[工具调用] {event.tool_name}({event.args})"
        if event.type == "tool/result":
            return f"[工具结果] {str(event.result)[:200]}"
        return ""