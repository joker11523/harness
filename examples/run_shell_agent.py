"""真实全链路 + fs/shell 组合：agent 写一个脚本，自己跑起来，汇报输出。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_shell_agent.py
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
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.plugins.shell_tools import ShellTools
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


async def main() -> None:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("缺少 key：请先设置环境变量 LLM_API_KEY")
        return
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10000/v1")
    model = os.environ.get("LLM_MODEL", "chat-lite")

    ctx = Context()
    ctx.set_service(
        "llm",
        OpenAICompatProvider(model_name=model, base_url=base_url, api_key=api_key),
    )
    ctx.set_service(
        "system_prompt",
        SystemPromptProvider(
            "你是一个通用智能体，可以读写文件、执行命令。"
            "路径一律用相对 workspace 根的相对路径；跑完命令要核对退出码。"
        ),
    )
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    workspace = ROOT / "workspace"
    FsTools(workspace).setup(ctx)
    ShellTools(workspace).setup(ctx)

    session_id = f"S{int(time.time())}"
    log = SessionLog(session_id=session_id, logdir_path=str(ROOT / "sessions"))

    agent = Agent(ctx, log)
    question = (
        "在工作区创建 scripts/greet.py，内容为打印 'Hello from agent'，"
        "然后用命令行运行它，把命令的实际输出原样告诉我。"
    )
    print(f"用户: {question}")
    answer = await agent.run_turn(question)
    print(f"assistant: {answer}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    script = workspace / "scripts" / "greet.py"
    print(f"\n脚本实际存在: {script.exists()}")
    if script.exists():
        print(f"脚本内容: {script.read_text(encoding='utf-8')!r}")


if __name__ == "__main__":
    asyncio.run(main())