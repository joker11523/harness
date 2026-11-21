"""web_search 全链路演示：共享 playwright server，同时挂浏览器工具 + 搜索 + 抓取，
让 agent 完成"搜索 → 抓正文 → 引用来源回答"。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_search_agent.py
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
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.mcp import McpServer, McpServerConfig, McpToolError
from agent_framework.plugins.search_tools import BrowserSearchTools
from agent_framework.plugins.web_tools import WebTools
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec

PLAYWRIGHT_ARGS = [
    "--yes", "@playwright/mcp@0.0.75", "--headless",
    "--output-mode", "file",
    "--output-dir", str(ROOT / ".temp" / "playwright-mcp"),
]


class SharedMcpPlugin:
    """把一个已启动的 MCP server 的工具注册进 registry（不管理进程生命周期）。"""

    name = "mcp"
    version = "0.1.0"

    def __init__(self, server: McpServer) -> None:
        self._server = server

    async def setup(self, ctx):
        registry = ctx.get_service("tools")
        disposers = [
            registry.register(
                ToolSpec(
                    name=f"{self._server.config.name}__{tool['name']}",
                    description=tool.get("description") or "",
                    parameters=tool.get("inputSchema") or {"type": "object"},
                ),
                self._make_caller(tool["name"]),
            )
            for tool in self._server.tools
        ]

        async def dispose():
            for disposer in reversed(disposers):
                disposer()
            # 共享模式：不关闭 server 进程，由主人管理

        return dispose

    def _make_caller(self, remote_name: str):
        async def call(args: dict) -> str:
            text, is_error = await self._server.call_tool(remote_name, args)
            if is_error:
                raise McpToolError(text or f"MCP tool {remote_name} failed")
            return text

        return call


async def main() -> None:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("缺少 key：请先设置环境变量 LLM_API_KEY")
        return

    ctx = Context()
    ctx.set_service(
        "llm",
        OpenAICompatProvider(
            model_name=os.environ.get("LLM_MODEL", "chat-lite"),
            base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10000/v1"),
            api_key=api_key,
        ),
    )
    ctx.set_service(
        "system_prompt",
        SystemPromptProvider(
            "你是一个通用智能体，具备联网搜索和网页抓取能力。"
            "回答事实性问题时附上你实际读过内容的来源链接，不得编造。"
        ),
    )
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    # 共享的 playwright 浏览器：browser_* 工具与 web_search 用同一个实例
    shared = McpServer(
        McpServerConfig(name="playwright", command="npx", args=PLAYWRIGHT_ARGS),
        request_timeout=120,
    )
    await shared.start()

    host = PluginHost(ctx)
    await host.amount(SharedMcpPlugin(shared))          # browser_* 工具
    await host.amount(BrowserSearchTools(server=shared))  # web_search（复用同一浏览器）
    host.mount(WebTools())                              # web_fetch（轻量 HTTP）

    print(f"装载插件: {host.mounted}")
    print(f"工具数: {len(registry.schema())}")

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    question = (
        "搜索一下最新的 Python 3.14 正式版发布时间和主要新特性，"
        "至少给出 2 个来源链接，用两三句话总结。"
    )
    print(f"\n用户: {question}")
    print(f"assistant: {await agent.run_turn(question)}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    await host.aunmount_all()
    await shared.close()   # 共享浏览器由主人最后关闭
    print(f"\n卸载后插件: {host.mounted}，工具数: {len(registry.schema())}")


if __name__ == "__main__":
    asyncio.run(main())