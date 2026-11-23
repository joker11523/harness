"""Ollama provider 测试。

用 httpx.MockTransport 模拟 Ollama 的 OpenAI 兼容流式响应，验证：
- 能正确解析 SSE 为 TextDelta/Finish；
- 无 api-key 时不发送 Authorization 头；
- 默认指向本机 11434 的 /v1 入口；
- 通用 OpenAICompatProvider 在空 key 时同样不带头。
"""
import asyncio

import httpx
import pytest

from agent_framework.cli import parse_args
from agent_framework.llm.base import Finish, LLMRequest, TextDelta
from agent_framework.llm.ollama import OLLAMA_BASE_URL_EXAMPLE, OllamaProvider
from agent_framework.llm.openai_compat import OpenAICompatProvider


def run(coro):
    return asyncio.run(coro)


async def _collect(provider, model="llama3.1"):
    request = LLMRequest(model=model, messages=[{"role": "user", "content": "hi"}])
    return [chunk async for chunk in provider.stream(request)]


_SSE = "\n".join([
    'data: {"choices":[{"delta":{"content":"Hel"}}]}',
    'data: {"choices":[{"delta":{"content":"lo"}}]}',
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
    "data: [DONE]",
    "",
]).encode("utf-8")


def test_ollama_streams_text_and_omits_auth():
    captured = {}

    def handler(request):
        captured["lower_headers"] = {k.lower() for k in request.headers.keys()}
        captured["url"] = str(request.url)
        return httpx.Response(200, content=_SSE)

    provider = OllamaProvider(
        model_name="llama3.1",
        base_url=OLLAMA_BASE_URL_EXAMPLE,
        transport=httpx.MockTransport(handler),
    )
    chunks = run(_collect(provider))

    text = "".join(c.text for c in chunks if isinstance(c, TextDelta))
    assert text == "Hello"
    assert any(isinstance(c, Finish) for c in chunks)

    assert "authorization" not in captured["lower_headers"]
    assert captured["url"].endswith("/chat/completions")
    assert "11434" in captured["url"]


def test_ollama_requires_explicit_config_and_no_key():
    """不设默认模型/地址：缺 base_url 必须报错；显式给出时 api_key 为空。"""
    with pytest.raises(TypeError):
        OllamaProvider(model_name="qwen2.5")  # 缺 base_url → TypeError

    provider = OllamaProvider(model_name="qwen2.5", base_url=OLLAMA_BASE_URL_EXAMPLE)
    assert provider.base_url == OLLAMA_BASE_URL_EXAMPLE
    assert provider.api_key == ""


def test_openai_compat_empty_key_omits_auth():
    captured = {}

    def handler(request):
        captured["lower_headers"] = {k.lower() for k in request.headers.keys()}
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        )

    provider = OpenAICompatProvider(
        model_name="m",
        base_url="http://127.0.0.1:9999/v1",
        api_key="",
        transport=httpx.MockTransport(handler),
    )
    run(_collect(provider, model="m"))
    assert "authorization" not in captured["lower_headers"]


def test_cli_provider_flag_defaults():
    args = parse_args(["--provider", "ollama"])
    assert args.provider == "ollama"
    # 未显式指定时留空，由 main 按 provider 解析默认值
    assert args.model is None
    assert args.base_url is None