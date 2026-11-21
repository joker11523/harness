"""跨会话记忆演示：两个独立进程式会话，验证记忆沉淀与召回注入。

第一回合：用户告知一个事实（沉淀进 JSONL 记忆）。
新 SessionLog（模拟新会话/重启）：用户问相关问题（自动召回 → 注入 system prompt），
另有一次模型驱动的 memory_search 深挖。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_memory_agent.py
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
from agent_framework.memory import JsonlMemory, MemoryPlugin
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

MEMORY_FILE = ROOT / "memory" / "mem.jsonl"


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

    # 记忆插件：同一个文件后端 → 跨会话共享
    MemoryPlugin(JsonlMemory(MEMORY_FILE)).setup(ctx)

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)
    answer = await agent.run_turn(question)
    return answer, log


async def main() -> None:
    if not os.environ.get("LLM_API_KEY"):
        print("缺少 key：请先设置环境变量 LLM_API_KEY")
        return

    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_FILE.touch()

    print("=== 会话 1：告知事实（沉淀记忆） ===")
    q1 = "请记住这个事实：8.137 测试环境的后端由 systemd 用户单元 sub-agent-demo-api.service 托管，端口 18080。"
    answer1, _ = await build_and_run(q1)
    print(f"assistant: {answer1}\n")

    print("=== 会话 2（完全独立的上下文）：相关提问（应触发自动召回） ===")
    q2 = "8.137 测试环境的后端进程是怎么托管和管理的？"
    answer2, log2 = await build_and_run(q2)
    print(f"assistant: {answer2}\n")

    print("=== 会话 3：模型显式深挖（memory_search 工具） ===")
    q3 = "用记忆工具查一下之前聊过的部署细节，然后总结。"
    answer3, log3 = await build_and_run(q3)
    print(f"assistant: {answer3}\n")

    print("=== 会话 3 事件序列（看是否调用了 memory_search） ===")
    for event in log3.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    print(f"\n记忆文件: {MEMORY_FILE}")
    print(f"当前记忆条数: {len(MEMORY_FILE.read_text(encoding='utf-8').strip().splitlines())}")


if __name__ == "__main__":
    asyncio.run(main())