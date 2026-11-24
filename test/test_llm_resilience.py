"""F1 流式停顿看门狗 / F3 重试账本的行为测试（全部走 MockTransport，零网络）。"""
import asyncio

import httpx
import pytest

from agent_framework.llm.base import LLMRequest, StreamStallError
from agent_framework.llm.openai_compat import OpenAICompatProvider

REQ = LLMRequest(model="m", messages=[{"role": "user", "content": "hi"}])


def make_provider(transport, **kwargs):
    return OpenAICompatProvider(
        "m", "http://127.0.0.1:10000/v1", "k", transport, **kwargs
    )


def sse(*events):
    """拼一段合法 SSE 字节流。"""
    lines = "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"
    return lines.encode("utf-8")


def collect(gen, wall_timeout=3.0):
    """消费流，带外层保险超时（防止看门狗失效时测试卡死）。"""
    async def _run():
        return [c async for c in gen]

    return asyncio.run(asyncio.wait_for(_run(), timeout=wall_timeout))


class TestF1StallWatchdog:
    def test_first_byte_timeout_raises(self):
        """服务端永不吐数据：first_byte_timeout 后抛 StreamStallError，不永挂。"""

        async def hang_body():
            while True:
                await asyncio.sleep(2)
                yield b""

        transport = httpx.MockTransport(lambda req: httpx.Response(200, content=hang_body()))
        provider = make_provider(transport, first_byte_timeout=0.1)

        with pytest.raises(StreamStallError) as exc_info:
            collect(provider.stream(REQ))

        assert exc_info.value.got_first_chunk is False
        assert "首字节" in str(exc_info.value)

    def test_midstream_stall_raises(self):
        """首行正常、中途长时间停顿：stall_timeout 后抛出，got_first_chunk=True。"""

        async def stutter_body():
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            await asyncio.sleep(2)
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

        transport = httpx.MockTransport(lambda req: httpx.Response(200, content=stutter_body()))
        provider = make_provider(transport, first_byte_timeout=5.0, stall_timeout=0.1)

        with pytest.raises(StreamStallError) as exc_info:
            collect(provider.stream(REQ))

        assert exc_info.value.got_first_chunk is True

    def test_normal_stream_unaffected(self):
        """正常流：看门狗不误伤，chunks 完整。"""
        body = sse(
            '{"choices":[{"delta":{"content":"你"}}]}',
            '{"choices":[{"delta":{"content":"好"}}]}',
            '{"choices":[{"delta":{},"finish_reason":"stop"}]}',
        )
        provider = make_provider(httpx.MockTransport(lambda r: httpx.Response(200, content=body)))

        chunks = collect(provider.stream(REQ))

        texts = [c.text for c in chunks if c.type == "text"]
        assert "".join(texts) == "你好"
        assert chunks[-1].type == "finish"