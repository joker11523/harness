"""Session 事件类型定义（append-only 日志的"词汇表"）。

设计要点：
- 每种事件一个 pydantic 子类，持有自己的强类型字段（不是通用 payload: dict）。
- 每个子类有一个固定的 ``type`` 字面量标签，作为判别联合体的判别字段。
- 公共字段（session_id / seq / ts）抽到基类。
- ``SessionEvent`` 是判别联合类型的别名，配 ``EVENT_ADAPTER`` 使用：
    EVENT_ADAPTER.validate_python({...})  # dict -> 自动分派到正确子类
    EVENT_ADAPTER.validate_json(line)     # JSONL 单行 -> 自动分派
"""
from datetime import datetime, timezone
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter


def _utcnow() -> datetime:
    """事件时间戳统一用 UTC，跨时区可审计。"""
    return datetime.now(timezone.utc)


class _EventBase(BaseModel):
    """所有事件的公共字段。seq 由 SessionLog 统一分配，构造时给 -1 占位。"""

    session_id: str
    seq: int = Field(default=-1, description="单调递增序号，由 SessionLog.append 分配")
    ts: datetime = Field(default_factory=_utcnow, description="事件时间（UTC）")


class TurnStart(_EventBase):
    """一轮对话开始。"""

    type: Literal["turn/start"] = "turn/start"
    turn_id: str


class UserMessage(_EventBase):
    """用户输入的消息。

    ``source`` 区分"真实用户"与"系统/守卫注入"（如防死循环提醒）。
    投影时二者都作为 user 角色进入模型历史，但审计时可据此区分来源。
    """

    type: Literal["user/message"] = "user/message"
    content: str
    source: str = "user"


class AssistantMessage(_EventBase):
    """模型回复的文本内容（工具调用另记 tool/call）。"""

    type: Literal["assistant/message"] = "assistant/message"
    content: str


class ToolCall(_EventBase):
    """模型发起的一次工具调用。call_id 用于与 ToolResult 配对。"""

    type: Literal["tool/call"] = "tool/call"
    call_id: str
    tool_name: str
    args: dict


class ToolResultEvent(_EventBase):
    """工具执行结果。is_error 标记失败，失败结果也要入日志（不丢事实）。"""

    type: Literal["tool/result"] = "tool/result"
    call_id: str
    tool_name: str
    result: Union[str, dict, list, int, float, bool, None] = None
    is_error: bool = False


class StepStart(_EventBase):
    """一次模型请求（步骤）开始。"""

    type: Literal["step/start"] = "step/start"
    step_id: str


class StepEnd(_EventBase):
    """一次模型请求（步骤）结束。"""

    type: Literal["step/end"] = "step/end"
    step_id: str


class TurnEnd(_EventBase):
    """一轮对话结束。"""

    type: Literal["turn/end"] = "turn/end"
    turn_id: str


class ContextCompacted(_EventBase):
    """上下文压缩标记：seq <= covered_until_seq 的对话事件由本摘要替代。

    由 Compactor 落盘；投影时遇到本事件即输出摘要消息，
    并跳过 seq <= covered_until_seq 的 user/assistant/tool 事件。
    日志本身 append-only（不删旧事件），压缩只新增。
    """

    type: Literal["context/compacted"] = "context/compacted"
    summary: str
    covered_until_seq: int
    strategy: str = "default"


# 判别联合体：按 type 字段自动分派到上面的子类
SessionEvent = Annotated[
    Union[
        TurnStart,
        UserMessage,
        AssistantMessage,
        ToolCall,
        ToolResultEvent,
        StepStart,
        StepEnd,
        TurnEnd,
        ContextCompacted,
    ],
    Field(discriminator="type"),
]

# 验证/解析入口：validate_python(dict) / validate_json(JSONL 行)
EVENT_ADAPTER: TypeAdapter[SessionEvent] = TypeAdapter(SessionEvent)

__all__ = [
    "SessionEvent",
    "EVENT_ADAPTER",
    "TurnStart",
    "UserMessage",
    "AssistantMessage",
    "ToolCall",
    "ToolResultEvent",
    "StepStart",
    "StepEnd",
    "TurnEnd",
    "ContextCompacted",
]