"""真实全链路演示：Context + SessionLog + LLM + Tools + Agent 串起来跑一轮。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_agent.py

会做：注册两个工具 → 真调模型 → 若模型调工具则执行并回灌 → 打印最终回复
和本次会话的事件序列（可审计）。
"""
import asyncio
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.openai_compat import OpenAICompatProvider
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec


async def main() -> None:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("缺少 key：请先设置环境变量 LLM_API_KEY")
        api_key="your_api_key_here"
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10000/v1")
    model = os.environ.get("LLM_MODEL", "chat-lite")

    ctx = Context()

    # 1) 服务注册：模型 / 工具 / 系统提示全部走 service（无特权内核）
    ctx.set_service(
        "llm",
        OpenAICompatProvider(model_name=model, base_url=base_url, api_key=api_key),
    )
    ctx.set_service(
        "system_prompt",
        SystemPromptProvider(
            "你是一个通用智能体。需要事实性信息时优先调用工具，不要编造。"
        ),
    )

    registry = ToolRegistry(ctx)

    async def get_time(_args):
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    async def echo(args):
        return args.get("text")

    registry.register(
        ToolSpec(
            name="get_time",
            description="获取当前本地时间",
            parameters={"type": "object", "properties": {}},
        ),
        get_time,
    )
    registry.register(
        ToolSpec(
            name="echo",
            description="原样返回输入文本",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string", "description": "要回显的文本"}},
                "required": ["text"],
            },
        ),
        echo,
    )
    ctx.set_service("tools", registry)

    # 2) 会话日志：append-only JSONL，唯一真相源
    session_id = f"S{int(time.time())}"
    log = SessionLog(session_id=session_id, logdir_path=str(ROOT / "sessions"))

    # 3) 跑一轮
    agent = Agent(ctx, log)
    question = "现在几点了？请用工具查询，然后告诉我。"
    print(f"[session={session_id}] 用户: {question}")
    answer = await agent.run_turn(question)
    print(f"assistant: {answer}")

    # 4) 打印事件序列（可审计）
    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = ""
        if event.type in ("tool/call", "tool/result"):
            detail = f" {event.tool_name}"
        print(f"  {event.seq:>2} {event.type}{detail}")
    print(f"\n日志文件: {log.jsonl_path}")


if __name__ == "__main__":
    asyncio.run(main())