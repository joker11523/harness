"""真 agent + TencentDB 记忆后端演示。

前置：docker start tdai-memory-core（127.0.0.1:8420）
用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_memory_core_agent.py
"""
import asyncio
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.openai_compat import OpenAICompatProvider
from agent_framework.plugins.memory_core import MemoryCoreBackend
from agent_framework.memory import MemoryPlugin
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


async def build_and_run(question: str) -> tuple[str, SessionLog]:
    ctx = Context()
    ctx.set_service(
        "llm",
        OpenAICompatProvider(
            model_name=os.environ.get("LLM_MODEL", "chat-lite"),
            base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10000/v1"),
            api_key=os.environ.get("LLM_API_KEY", ""),
        ),
    )
    ctx.set_service("system_prompt", SystemPromptProvider("你是一个有长期记忆的智能体。"))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    # TencentDB MemoryCore 后端：给数据带上隔离三元组
    MemoryPlugin(
        MemoryCoreBackend(
            endpoint="http://127.0.0.1:8420",
            api_key="local",
            service_id="default",
            session_id="dsh-py-framework",
            team_id="dsh-team",
            agent_id="deepseek-harness-python",
            user_id="owner",
        )
    ).setup(ctx)

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    return await Agent(ctx, log).run_turn(question), log


async def main() -> None:
    if not os.environ.get("LLM_API_KEY"):
        print("缺少 key：请先设置环境变量 LLM_API_KEY（另需 docker start tdai-memory-core）")
        return

    print("=== 会话 1：沉淀一条事实（写入 MemoryCore L0） ===")
    q1 = "请记住：养老院机器人巡检平台用 Python 复刻了 deepseek-harness 内核骨架。"
    answer1, _ = await build_and_run(q1)
    print(f"assistant: {answer1}\n")

    print("=== 会话 2（独立上下文）：相关提问（应自动召回） ===")
    q2 = "我之前让你记过什么关于 deepseek-harness 内核的事？用记忆工具查。"
    answer2, log2 = await build_and_run(q2)
    print(f"assistant: {answer2}\n")

    print("=== 会话 2 事件序列 ===")
    for event in log2.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())


if __name__ == "__main__":
    asyncio.run(main())