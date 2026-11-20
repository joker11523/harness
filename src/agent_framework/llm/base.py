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

class LLMProvider(Protocol):

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:...

