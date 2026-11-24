"""MCP 插件演示（多 server 可管理版）：接入 Everything MCP server，让 agent 调用真实工具。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\anaconda\envs\deepseek-harness-python\python.exe examples\run_mcp_agent.py

要点：
- 推荐用配置文件声明多 server（见 examples/mcp_servers.json），
  CLI 里 --mcp-config 指定即可；
- 运行时可启停单个 server：plugin.start(name) / plugin.stop(name)，
  REPL 里对应 /mcp on|off <server>；
- 单个 server 启动失败只记入 status（失败隔离），不炸整个插件。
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
from agent_framework.plugins.mcp import McpTools
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

# 内联形态（兼容旧写法）；多 server 推荐改用配置文件：McpTools("examples/mcp_servers.json")
MCP_CONFIG = {
    "servers": {
        "everything": {
            "enabled": True,
            "command": "bunx",
            "args": ["@danielsimonjr/everything-mcp"],
            "env": {"ES_PATH": r"F:\Everything\es.exe"},
        }
    }
}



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
            "你是一个通用智能体。需要文件信息时优先调用工具，不要编造路径。"
        ),
    )
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    host = PluginHost(ctx)
    plugin = McpTools(MCP_CONFIG)
    await host.amount(plugin)
    print(f"装载插件: {host.mounted}")
    print(f"远端工具映射: {[t['function']['name'] for t in registry.schema()]}")
    print(f"server 状态: {plugin.status()}")

    # 运行时启停演示（REPL 里对应 /mcp off|on <server>）：
    #   print(await plugin.stop("everything"))   # 停止并撤销其工具
    #   print(await plugin.start("everything"))   # 重新启动并注册

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    question = (
        "用 everything 工具搜索 F:\\pycharmproject\\Agent\\deepseek-harness-python\\src 下的 .py 文件"
        "（最多 5 个），把第一个文件的完整路径告诉我。"
    )
    print(f"\n用户: {question}")
    print(f"assistant: {await agent.run_turn(question)}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    await host.aunmount_all()
    print(f"\n卸载后插件: {host.mounted}，工具数: {len(registry.schema())}")


if __name__ == "__main__":
    asyncio.run(main())