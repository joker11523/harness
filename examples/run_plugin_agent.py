"""插件宿主演示：fs/shell/guards 全部通过 PluginHost 统一装载与卸载。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_plugin_agent.py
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
from agent_framework.guards import ToolGuards
from agent_framework.llm.openai_compat import OpenAICompatProvider
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.plugins.host import PluginHost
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
    ctx.set_service("system_prompt", SystemPromptProvider("你是一个通用智能体，可以读写文件。"))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    # 统一装载：三个插件一个入口
    host = PluginHost(ctx)
    host.mount(FsTools(ROOT / "workspace"))
    host.mount(ShellTools(ROOT / "workspace"))
    host.mount(ToolGuards({"write_file": "allow", "read_file": "allow"}, audit=False))
    print(f"已装载插件: {host.mounted}")

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    print(await agent.run_turn("看看 workspace 目录里有哪些文件，用一句话总结。"))

    # 卸载：整组能力一次性撤销（LIFO）
    host.unmount_all()
    print(f"\n卸载后插件: {host.mounted}")
    print(f"卸载后工具数: {len(registry.schema())}")


if __name__ == "__main__":
    asyncio.run(main())