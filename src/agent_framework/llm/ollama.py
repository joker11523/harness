"""Ollama 本地 LLM provider（无 api-key）。

实现思路：复用 OpenAI 兼容协议的流式适配器，指向 Ollama 的 OpenAI 兼容入口
（形如 ``http://127.0.0.1:11434/v1``）。Ollama 自 0.3 起提供
``/v1/chat/completions``（流式 SSE、支持工具调用），因此无需另写一套 NDJSON
协议，直接继承 :class:`OpenAICompatProvider` 即可。

设计约束（按使用者要求）：
- **不设默认模型/默认地址**：`model_name` 与 `base_url` 都由调用方（CLI）显式
  传入，避免把"Ollama 可用"当成本项目的默认假设；
- 不需要 api-key：构造时 api_key 固定为空，父类在无 key 时省略 Authorization 头；
- 本机地址天然绕过系统代理（父类对 localhost/127.0.0.1 设 trust_env=False）。

用法：
    provider = OllamaProvider(
        model_name="你本地已拉的模型名",
        base_url="http://127.0.0.1:11434/v1",
    )
"""
from __future__ import annotations

import httpx

from agent_framework.llm.openai_compat import OpenAICompatProvider

# 仅作为 CLI 提示里的示例参考，不作为隐式默认值自动套用。
OLLAMA_BASE_URL_EXAMPLE = "http://127.0.0.1:11434/v1"


class OllamaProvider(OpenAICompatProvider):
    """Ollama 的 OpenAI 兼容 provider（本地、无 key）。模型与地址必须显式给定。"""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key="",  # Ollama 不需要鉴权
            transport=transport,
        )