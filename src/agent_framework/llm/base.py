from pydantic import BaseModel, Field
from datetime import datetime, timezone
from typing import Protocol, Union, Annotated, Literal
from collections.abc import AsyncIterator
def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class LLMRequest(BaseModel):
    model: str
    messages: list[dict] = []
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int | None = None
    tools: list[dict] | None = None


class _ChunkBase(BaseModel):
    type: str  # 判别字段
    ts: datetime = Field(default_factory=_utcnow)

class TextDelta(_ChunkBase):
    type: Literal["text"] = "text"
    text: str

class ToolCallChunk(_ChunkBase):
    type: Literal["tool_call"] = "tool_call"
    id: str  # call_id
    name: str
    arguments: str

class Finish(_ChunkBase):
    reason: str
    type: Literal["finish"] = "finish"

LLMChunk = Annotated[
    Union[TextDelta, ToolCallChunk, Finish],
    Field(discriminator="type"),
]


class StreamStallError(RuntimeError):
    """流式响应停顿超时（F1 看门狗触发）。

    首字节超时或流中停顿超时抛出。与普通网络错误区分，
    上层可据此决定策略（流已产出部分内容时重试会重复输出，
    通常不重试，向上报错）。
    """

    def __init__(self, message: str, *, got_first_chunk: bool) -> None:
        super().__init__(message)
        self.got_first_chunk = got_first_chunk

class LLMProvider(Protocol):

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:...

