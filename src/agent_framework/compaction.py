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

        关键安全约束（对齐 dsh compaction/tool-pairing）：切口必须落在
        「未应答工具调用数 = 0」的平衡位置，绝不能把 ``tool/call`` 与它的
        ``tool/result`` 切到两侧——否则投影出的保留区会以一条没有前置
        assistant tool_calls 的 ``role=tool`` 消息开头，OpenAI 兼容接口直接 400。
        """
        prev_boundary = boundary[0] if boundary is not None else -1

        # 日志里若还有未闭合的工具调用（崩溃现场），此刻不压缩：保留区会带着
        # 一条没有结果的 assistant tool_calls，投影必 400。等 replay 修复后再压。
        open_calls: set[str] = set()
        for event in events:
            if event.type == "tool/call":
                open_calls.add(event.call_id)
            elif event.type == "tool/result":
                open_calls.discard(event.call_id)
        if open_calls:
            return [], prev_boundary + 1


        # 收集全部 turn 的 TurnStart seq，划定保留区起点。
        # 注意：maybe_compact 在当前 turn 的 TurnStart 落盘之后、UserMessage 之前
        # 调用——当前 turn 是"空 turn"，不占保留名额，从倒数第二个算起。
        turn_starts = [e.seq for e in events if e.type == "turn/start"]
        completed_turns = turn_starts[:-1] if turn_starts else []

        def boundary_from_keep(keep: int) -> int:
            index = max(0, len(completed_turns) - keep)
            return completed_turns[index] if completed_turns else 0

        desired = boundary_from_keep(self._keep_turns)

        # 只在平衡切口里挑：起点必须晚于上一道边界（不能回卷已压区），
        # 且不晚于 desired（不把 keep_turns 区域压掉，宁少压不多压）。
        candidates = [
            cut for cut in self._balanced_cut_seqs(events)
            if prev_boundary < cut <= desired
        ]
        if not candidates:
            return [], desired
        keep_from_seq = max(candidates)

        old_events = [
            e for e in events
            if prev_boundary < e.seq < keep_from_seq
            and e.type in ("user/message", "assistant/message", "tool/call", "tool/result")
        ]
        return old_events, keep_from_seq

    @staticmethod
    def _balanced_cut_seqs(events) -> list[int]:
        """返回所有「工具配对平衡」的切口 seq（该 seq 作为保留区首事件）。

        维护一个未应答 call_id 集合；在每个事件前若集合为空，则该事件的 seq
        是一个安全切口。末尾若集合为空，再补一个 events[-1].seq + 1。
        """
        open_calls: set[str] = set()
        cuts: list[int] = []
        for event in events:
            if not open_calls:
                cuts.append(event.seq)
            if event.type == "tool/call":
                open_calls.add(event.call_id)
            elif event.type == "tool/result":
                open_calls.discard(event.call_id)
        if not open_calls and events:
            cuts.append(events[-1].seq + 1)
        return cuts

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