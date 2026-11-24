"""OpenAI / DeepSeek 兼容协议的流式适配器实现。

把一次 LLMRequest 变成 OpenAI chat/completions 的流式 HTTP 请求，
再把 SSE 响应翻译成本框架协议的 LLMChunk（TextDelta / ToolCallChunk / Finish）。

协议要点（OpenAI chat/completions, stream=true）：
- 请求体：{model, messages, stream: true, tools?, temperature?, top_p?, max_tokens?}
- 响应是一个 SSE 流，每行形如 ``data: {json}``，最后一行 ``data: [DONE]``
- 每个 JSON 的增量在 choices[0].delta 里：content（文本增量）、
  tool_calls（工具调用分片）、finish_reason（结束原因）
- 工具调用分片规则：首个分片带 id 和 function.name，后续分片只有
  function.arguments 的字符串片段，按 tool_calls[].index 归组累积，
  流结束时拼成完整调用整块交付。
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import httpx

from agent_framework.llm.base import (
    Finish,
    LLMChunk,
    LLMRequest,
    StreamStallError,
    TextDelta,
    ToolCallChunk,
)
from agent_framework.log import logger

_DEFAULT_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


class _ToolCallAccumulator:
    """按 index 累积流式到达的工具调用分片，flush 时整块产出。"""

    def __init__(self) -> None:
        self._calls: dict[int, dict] = {}

    def feed(self, piece: dict) -> None:
        """喂入一个 delta.tool_calls 项（可能只含 arguments 片段）。"""
        index = int(piece.get("index", 0))
        slot = self._calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
        if piece.get("id"):
            slot["id"] = piece["id"]
        function = piece.get("function") or {}
        if function.get("name"):
            slot["name"] = function["name"]
        if function.get("arguments"):
            slot["arguments"] += function["arguments"]

    def flush(self) -> list[ToolCallChunk]:
        """按 index 顺序产出完整的工具调用块，并清空累积状态。"""
        calls = [
            ToolCallChunk(id=slot["id"], name=slot["name"], arguments=slot["arguments"])
            for _, slot in sorted(self._calls.items())
        ]
        self._calls.clear()
        return calls


class OpenAICompatProvider:
    """OpenAI / DeepSeek 兼容的 LLMProvider 实现。"""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        first_byte_timeout: float = 30.0,
        stall_timeout: float = 60.0,
        max_retries: int = 2,
        retry_backoff_base: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        # transport 仅供测试注入（httpx.MockTransport），业务调用不传
        self._transport = transport
        # F1 看门狗：首字节超时 / 流中停顿超时（秒）
        self._first_byte_timeout = max(float(first_byte_timeout), 0.0)
        self._stall_timeout = max(float(stall_timeout), 0.0)
        # F3 重试账本：建流阶段失败重试（指数退避）
        self._max_retries = max(int(max_retries), 0)
        self._retry_backoff_base = max(float(retry_backoff_base), 0.0)
        # 本机/内网地址必须绕过系统代理（如 Clash），否则请求被劫持导致 502
        host = urlparse(base_url).hostname or ""
        self._trust_env = host not in ("localhost", "127.0.0.1", "::1")

    # ------------------------------------------------------------------
    # 协议方法
    # ------------------------------------------------------------------

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        """发起流式请求，把 SSE 翻译成协议 chunk。

        失败分级（fail loud）：
        - 建立流阶段（连接/超时/5xx）：F3 指数退避重试，超限上抛；
        - 4xx（鉴权/参数错）：不重试立即抛；
        - 流已建立后的停顿：F1 看门狗抛 StreamStallError（不重试——
          已产出内容重试会重复输出）。
        """
        payload = self._build_payload(request)
        headers: dict[str, str] = {}
        if self.api_key:
            # 无 key 的本地服务（如 Ollama / LM Studio）不带 Authorization
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"
        accumulator = _ToolCallAccumulator()

        client = httpx.AsyncClient(
            transport=self._transport,
            trust_env=self._trust_env,
            timeout=_DEFAULT_TIMEOUT,
        )
        response = None
        try:
            response = await self._send_with_retry(client, url, payload, headers)

            # F1 看门狗：逐行拉取，首字节阶段 / 流中阶段分别限时；
            # 超时拖出 StreamStallError 而非永挂
            sse = self._sse_lines(response)
            got_first_chunk = False
            while True:
                timeout = self._stall_timeout if got_first_chunk else self._first_byte_timeout
                if timeout <= 0:
                    try:
                        line = await sse.__anext__()
                    except StopAsyncIteration:
                        break
                else:
                    try:
                        line = await asyncio.wait_for(sse.__anext__(), timeout=timeout)
                    except asyncio.TimeoutError as exc:
                        raise StreamStallError(
                            ("首字节超时：服务端 {} 秒内未返回任何流数据"
                             if not got_first_chunk else
                             "流中停顿超时：{} 秒无新数据").format(timeout),
                            got_first_chunk=got_first_chunk,
                        ) from exc
                    except StopAsyncIteration:
                        break
                got_first_chunk = True
                event = json.loads(line)
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}

                content = delta.get("content")
                if content:
                    yield TextDelta(text=content)

                for piece in delta.get("tool_calls") or []:
                    accumulator.feed(piece)

                finish_reason = choice.get("finish_reason")
                if finish_reason:
                    # 先冲刷完整工具调用，再宣告结束
                    for call in accumulator.flush():
                        yield call
                    yield Finish(reason=finish_reason)
        finally:
            if response is not None:
                await response.aclose()
            await client.aclose()

    # ------------------------------------------------------------------
    # F3 重试账本：仅覆盖"建立流"阶段
    # ------------------------------------------------------------------

    async def _send_with_retry(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict,
        headers: dict[str, str],
    ) -> httpx.Response:
        """建立流式响应。可重试：连接错误/超时/5xx（指数退避）；4xx 立即抛。"""
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            request = client.build_request("POST", url, json=payload, headers=headers)
            try:
                response = await client.send(request, stream=True)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt >= self._max_retries:
                    raise
                await self._retry_backoff(attempt, exc)
                continue

            if 500 <= response.status_code < 600:
                body = (await response.aread()).decode("utf-8", "replace")[:300]
                await response.aclose()
                last_error = RuntimeError(f"HTTP {response.status_code}: {body}")
                if attempt >= self._max_retries:
                    raise last_error
                await self._retry_backoff(attempt, last_error)
                continue

            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", "replace")[:500]
                await response.aclose()
                raise RuntimeError(
                    f"LLM 请求失败 HTTP {response.status_code}: {body}"
                )

            return response

        raise last_error or RuntimeError("unreachable")

    async def _retry_backoff(self, attempt: int, reason: Exception) -> None:
        """指数退避 + 重试日志（账本）。"""
        delay = self._retry_backoff_base * (2 ** attempt)
        logger.debug(
            "[llm] 建流失败，第 {} / {} 次重试（等待 {:.2f}s）: {}",
            attempt + 1, self._max_retries, delay, reason,
        )
        await asyncio.sleep(delay)

    # ------------------------------------------------------------------
    # 便捷消费者（不是旁路：复用 stream 的同一条代码路径）
    # ------------------------------------------------------------------

    async def request_once(self, request: LLMRequest) -> str:
        """把整次流式回复的文本拼成一个字符串返回（忽略工具调用）。

        用途：连通性冒烟、单元测试。它内部走 stream()，
        因此测它等于测主路径。
        """
        parts: list[str] = []
        async for chunk in self.stream(request):
            if isinstance(chunk, TextDelta):
                parts.append(chunk.text)
        return "".join(parts)

    # ------------------------------------------------------------------
    # 私有辅助
    # ------------------------------------------------------------------

    def _build_payload(self, request: LLMRequest) -> dict:
        """LLMRequest -> OpenAI wire 格式，只带非 None 的可选字段。"""
        payload: dict = {
            "model": request.model,
            "messages": request.messages,
            "stream": True,
        }
        if request.tools:
            payload["tools"] = request.tools
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        return payload

    @staticmethod
    async def _sse_lines(response: httpx.Response) -> AsyncIterator[str]:
        """把 SSE 响应剥成纯 JSON 行（去掉 data: 前缀、跳过注释/空行/[DONE]）。"""
        async for raw in response.aiter_lines():
            line = raw.strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                line = line[len("data:"):].strip()
            if line == "[DONE]":
                return
            yield line