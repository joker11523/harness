"""compaction.py + agent_loop 投影接线的测试。

FakeLLM 用多页剧本：压缩触发的摘要请求是第一页，对话回复是后续页。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.compaction import Compactor
from agent_framework.events import ContextCompacted
from agent_framework.llm.base import Finish, TextDelta
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        if not self._pages:
            raise RuntimeError("FakeLLM 剧本用完")
        for chunk in self._pages.pop(0):
            yield chunk


def make_env(tmp_path, pages, *, max_chars=60_000, keep_turns=5, with_compactor=True):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("测试"))
    llm = FakeLLM(pages)
    ctx.set_service("llm", llm)
    compactor = None
    if with_compactor:
        compactor = Compactor(ctx, log, max_chars=max_chars, keep_turns=keep_turns)
        ctx.set_service("compaction", compactor)
    agent = Agent(ctx, log)
    return SimpleNamespace(ctx=ctx, log=log, llm=llm, agent=agent, compactor=compactor)


def _big_text(n: int) -> str:
    return "字" * n


# ---------------------------------------------------------------------------
# 未超阈值：no-op
# ---------------------------------------------------------------------------

def test_no_compaction_below_threshold(tmp_path):
    """历史不大时：不落压缩事件、不发摘要请求、投影全量。"""
    env = make_env(tmp_path, [[TextDelta(text="ok"), Finish(reason="stop")]])
    run(env.agent.run_turn("短问题"))
    assert len(env.llm.requests) == 1          # 只有对话请求，没有摘要请求

    compacted = [e for e in env.log.events() if e.type == "context/compacted"]
    assert compacted == []

    messages = env.agent.project_messages()
    assert messages[1] == {"role": "user", "content": "短问题"}


# ---------------------------------------------------------------------------
# 超阈值：摘要 + 边界 + 投影替换
# ---------------------------------------------------------------------------

def test_compaction_replaces_old_history(tmp_path):
    """超阈值：恰好一次摘要请求、事件落盘、投影 = 摘要 + 保留区。"""
    # 三轮对话：前两轮为旧历史（超阈值），keep_turns=1 保最近一轮
    env = make_env(
        tmp_path,
        [
            [TextDelta(text="第一轮回复 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="第二轮回复 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="这是压缩后的要点。"), Finish(reason="stop")],   # 第三轮开场触发的摘要回复
            [TextDelta(text="第三轮回复"), Finish(reason="stop")],
        ],
        max_chars=200, keep_turns=1,
    )
    run(env.agent.run_turn("第一个问题"))
    run(env.agent.run_turn("第二个问题"))
    assert len(env.llm.requests) == 2          # 前两轮无压缩

    run(env.agent.run_turn("第三个问题"))       # 历史（~300 字）超 200 → 开场压缩

    compacted = [e for e in env.log.events() if e.type == "context/compacted"]
    assert len(compacted) == 1
    assert "压缩后的要点" in compacted[0].summary

    # 四次请求：前两轮对话 + 摘要 + 第三轮对话
    assert len(env.llm.requests) == 4
    # 摘要请求的 prompt 含被压旧内容
    assert "第一轮回复" in env.llm.requests[2].messages[0]["content"]

    # 投影：system + 摘要 + 保留区（第二轮为最近已完成轮，第三轮是当前轮）
    messages = env.agent.project_messages()
    assert "[历史摘要]" in messages[1]["content"]
    user_texts = [m["content"] for m in messages if m["role"] == "user" and "历史摘要" not in m["content"]]
    assert user_texts == ["第二个问题", "第三个问题"]
    assistant_texts = [m["content"] for m in messages if m["role"] == "assistant"]
    assert assistant_texts == ["第二轮回复 " + "字"*150, "第三轮回复"]


def test_keep_turns_content_never_summarized(tmp_path):
    """keep_turns=1：最近一轮的对话绝不进摘要，逐字保留。"""
    env = make_env(
        tmp_path,
        [
            [TextDelta(text="第一轮旧回复 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="第二轮旧回复 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="摘要：重要事实。"), Finish(reason="stop")],   # 第三轮开场摘要
            [TextDelta(text="第三轮新回复"), Finish(reason="stop")],
        ],
        max_chars=200, keep_turns=1,
    )
    run(env.agent.run_turn("第一轮问题"))
    run(env.agent.run_turn("第二轮问题"))
    run(env.agent.run_turn("第三轮问题"))     # 触发压缩（历史超限）

    messages = env.agent.project_messages()
    user_texts = [m["content"] for m in messages if m["role"] == "user" and "历史摘要" not in m["content"]]
    assert user_texts == ["第二轮问题", "第三轮问题"]   # 最近已完成轮 + 当前轮完整保留
    assert "第一轮问题" not in str([m.get("content") for m in messages])     # 旧区被摘要替代

    compacted = [e for e in env.log.events() if e.type == "context/compacted"][-1]
    assert compacted.summary == "摘要：重要事实。"
    # 摘要素材包含第一轮（被压区）但不含保留区
    summary_request = env.llm.requests[2].messages[0]["content"]
    assert "第一轮问题" in summary_request
    assert "第二轮问题" not in summary_request
    assert "第三轮" not in summary_request

def test_summarize_request_is_isolated(tmp_path):
    """摘要请求不进对话日志（日志里无多余对话事件），请求 prompt 仅含压缩指令。"""
    env = make_env(
        tmp_path,
        [
            [TextDelta(text="第一轮回复 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="第二轮回复 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="要点。"), Finish(reason="stop")],      # 摘要回复
            [TextDelta(text="第三轮回复"), Finish(reason="stop")],
        ],
        max_chars=200, keep_turns=1,
    )
    run(env.agent.run_turn("问题一"))
    run(env.agent.run_turn("问题二"))
    run(env.agent.run_turn("问题三"))     # 触发压缩

    # 摘要回复不会变成 assistant/message（只进入 compacted 事件）
    assistant_msgs = [e for e in env.log.events() if e.type == "assistant/message"]
    assert [e.content for e in assistant_msgs] == ["第一轮回复 " + "字"*150, "第二轮回复 " + "字"*150, "第三轮回复"]


def test_no_compactor_service_still_works(tmp_path):
    """没挂 compaction 服务：run_turn 正常（可选依赖语义）。"""
    env = make_env(
        tmp_path,
        [[TextDelta(text="ok"), Finish(reason="stop")]],
        with_compactor=False,
    )
    out = run(env.agent.run_turn("hi"))
    assert out == "ok"


# ---------------------------------------------------------------------------
# replay 一致性
# ---------------------------------------------------------------------------

def test_projection_survives_replay_after_compaction(tmp_path):
    """压缩后 replay，投影与内存结果一致（日志是唯一真相源）。"""
    env = make_env(
        tmp_path,
        [
            [TextDelta(text="旧回复一 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="旧回复二 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="要点。"), Finish(reason="stop")],
            [TextDelta(text="新回复"), Finish(reason="stop")],
        ],
        max_chars=200, keep_turns=1,
    )
    run(env.agent.run_turn("第一问"))
    run(env.agent.run_turn("第二问"))
    run(env.agent.run_turn("第三问"))     # 触发压缩
    expected = env.agent.project_messages()

    fresh = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    fresh.replay()
    rebuilt = Agent(env.ctx, fresh).project_messages()

    assert rebuilt == expected


# ---------------------------------------------------------------------------
# 事件解析
# ---------------------------------------------------------------------------

def test_context_compacted_event_parses_from_sqlite(tmp_path):
    """context/compacted 事件可判别解析（判别联合体三处齐全）。"""
    import sqlite3

    from agent_framework.events import EVENT_ADAPTER
    from agent_framework.session_log import SESSION_DB_FILENAME

    env = make_env(
        tmp_path,
        [
            [TextDelta(text="旧一 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="旧二 " + _big_text(150)), Finish(reason="stop")],
            [TextDelta(text="S"), Finish(reason="stop")],
            [TextDelta(text="R"), Finish(reason="stop")],
        ],
        max_chars=200, keep_turns=1,
    )
    run(env.agent.run_turn("q1"))
    run(env.agent.run_turn("q2"))
    run(env.agent.run_turn("q3"))     # 触发压缩

    conn = sqlite3.connect(str(tmp_path / SESSION_DB_FILENAME))
    payloads = [row[0] for row in conn.execute(
        "SELECT payload FROM events WHERE session_id = 's1' ORDER BY seq"
    )]
    conn.close()
    parsed_types = {type(EVENT_ADAPTER.validate_json(p)).__name__ for p in payloads}
    assert "ContextCompacted" in parsed_types


# ---------------------------------------------------------------------------
# 工具配对安全：压缩切口不得把 tool/call 与 tool/result 切到两侧
# ---------------------------------------------------------------------------

def test_split_keeps_tool_pair_on_one_side(tmp_path):
    """平衡历史：被压区里每个 tool/call 都有对应的 tool/result（不产生孤儿）。"""
    from agent_framework.events import (
        AssistantMessage,
        ToolCall,
        ToolResultEvent,
        TurnStart,
        UserMessage,
    )

    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    log.append(TurnStart(session_id="s1", turn_id="t1"))
    log.append(UserMessage(session_id="s1", content="q1"))
    log.append(AssistantMessage(session_id="s1", content=""))
    log.append(ToolCall(session_id="s1", call_id="c1", tool_name="echo", args={}))
    log.append(ToolResultEvent(session_id="s1", call_id="c1", tool_name="echo", result="ok"))
    log.append(TurnStart(session_id="s1", turn_id="t2"))
    log.append(UserMessage(session_id="s1", content="q2"))
    log.append(TurnStart(session_id="s1", turn_id="t3"))  # 当前空 turn

    comp = Compactor(Context(), log, max_chars=1, keep_turns=1)
    old, cut = comp._split(log.events(), None)

    old_calls = {e.call_id for e in old if e.type == "tool/call"}
    old_results = {e.call_id for e in old if e.type == "tool/result"}
    assert old_calls == old_results
    # 被压区确实是完整的 turn1
    assert "q1" in [e.content for e in old if e.type == "user/message"]


def test_split_skips_when_open_tool_call_exists(tmp_path):
    """存在未闭合调用（崩溃现场）：本轮跳过压缩，等 replay 修复后再压。"""
    from agent_framework.events import (
        AssistantMessage,
        ToolCall,
        TurnStart,
        UserMessage,
    )

    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    log.append(TurnStart(session_id="s1", turn_id="t1"))
    log.append(UserMessage(session_id="s1", content="q1"))
    log.append(AssistantMessage(session_id="s1", content=""))
    log.append(ToolCall(session_id="s1", call_id="c1", tool_name="echo", args={}))
    # 故意不写 c1 的结果，模拟进程中断
    log.append(TurnStart(session_id="s1", turn_id="t2"))
    log.append(TurnStart(session_id="s1", turn_id="t3"))

    comp = Compactor(Context(), log, max_chars=1, keep_turns=1)
    old, cut = comp._split(log.events(), None)
    assert old == []  # 有未闭合调用 → 不压缩
