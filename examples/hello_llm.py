"""最小真实链路验证：连 OpenAI 兼容网关，流式打印一次回复。

用法（PowerShell，在项目根目录执行）：
    $env:LLM_API_KEY = "your_api_key_here"            # 网关 .env 里的 API_KEY
    $env:LLM_BASE_URL = "http://127.0.0.1:10000/v1"   # 可选，默认值
    $env:LLM_MODEL    = "chat-lite"                    # 可选，默认值
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\hello_llm.py

说明：key 只从环境变量读取，绝不写进代码或文件。
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_framework.llm.base import LLMRequest
from agent_framework.llm.openai_compat import OpenAICompatProvider


async def main() -> None:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("缺少 key：请先设置环境变量 LLM_API_KEY")
        return
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10000/v1")
    model = os.environ.get("LLM_MODEL", "chat-lite")

    provider = OpenAICompatProvider(
        model_name=model, base_url=base_url, api_key=api_key
    )
    request = LLMRequest(
        model=model,
        messages=[{"role": "user", "content": "用一句话介绍你自己，不超过30个字。"}],
    )

    print(f"[model={model} base_url={base_url}] 回复: ", end="", flush=True)
    saw_text = False
    async for chunk in provider.stream(request):
        if chunk.type == "text":
            print(chunk.text, end="", flush=True)
            saw_text = True
        elif chunk.type == "tool_call":
            print(f"\n[tool_call] {chunk.name} args={chunk.arguments}")
        else:
            print(f"\n[finish] {chunk.reason}")
    if not saw_text:
        print("[没有文本输出]")


if __name__ == "__main__":
    asyncio.run(main())