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


class TestF3RetryLedger:
    """建流阶段重试：网络错/5xx 指数退避重试；4xx 不重试。"""

    OK_BODY = sse(
        '{"choices":[{"delta":{"content":"ok"}}]}',
        '{"choices":[{"delta":{},"finish_reason":"stop"}]}',
    )

    def _fast_kwargs(self):
        return dict(first_byte_timeout=1.0, retry_backoff_base=0.01)

    def test_500_then_200_retries_and_succeeds(self):
        """500 → 200：重试成功，共 2 次请求，chunks 正常。"""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(500, content=b'{"error": "upstream boom"}')
            return httpx.Response(200, content=self.OK_BODY)

        provider = make_provider(httpx.MockTransport(handler), **self._fast_kwargs())

        chunks = collect(provider.stream(REQ))

        assert calls["n"] == 2
        texts = [c.text for c in chunks if c.type == "text"]
        assert texts == ["ok"]

    def test_500_exhausts_retries_then_raises(self):
        """持续 500：重试 max_retries 后上抛，不无限循环。"""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(500, content=b"boom")

        provider = make_provider(
            httpx.MockTransport(handler), max_retries=2, **self._fast_kwargs()
        )

        with pytest.raises(RuntimeError, match="HTTP 500"):
            collect(provider.stream(REQ))

        assert calls["n"] == 3                     # 1 次原始 + 2 次重试

    def test_401_no_retry(self):
        """4xx（鉴权错）：不重试立即抛。"""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(401, content=b'{"error": "invalid key"}')

        provider = make_provider(httpx.MockTransport(handler), **self._fast_kwargs())

        with pytest.raises(RuntimeError, match="HTTP 401"):
            collect(provider.stream(REQ))

        assert calls["n"] == 1                     # 没有重试

    def test_connect_error_retries_then_succeeds(self):
        """连接错误：重试后成功。"""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, content=self.OK_BODY)

        provider = make_provider(httpx.MockTransport(handler), **self._fast_kwargs())

        chunks = collect(provider.stream(REQ))

        assert calls["n"] == 2
        assert [c.text for c in chunks if c.type == "text"] == ["ok"]

    def test_retry_logged(self):
        """重试账本：日志可见重试次数与原因。"""
        from agent_framework.log import logger

        msgs: list[str] = []
        sink_id = logger.add(lambda m: msgs.append(str(m)), level="DEBUG")
        try:
            def handler(request):
                return httpx.Response(200, content=self.OK_BODY)

            provider = make_provider(httpx.MockTransport(handler), **self._fast_kwargs())
            collect(provider.stream(REQ))
        finally:
            logger.remove(sink_id)

        assert not any("重试" in m for m in msgs)   # 成功路径无重试日志

        msgs2: list[str] = []
        sink_id2 = logger.add(lambda m: msgs2.append(str(m)), level="DEBUG")
        try:
            def handler2(request):
                return httpx.Response(500, content=b"boom")

            provider2 = make_provider(httpx.MockTransport(handler2), **self._fast_kwargs())
            with pytest.raises(RuntimeError):
                collect(provider2.stream(REQ))
        finally:
            logger.remove(sink_id2)

        assert any("重试" in m for m in msgs2)      # 失败重试有账本记录