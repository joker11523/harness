"""Web 全链路演示：skill + web_fetch + playwright MCP 组合，
让 cctv-news-digest 技能跑出 Step 1（抓取列表）+ Step 2（条目列表）。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_cctv_agent.py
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
from agent_framework.plugins.skill_tools import SkillTools
from agent_framework.plugins.web_tools import WebTools
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

SKILLS_DIR = Path(r"C:\Users\dell\.config\TeleAgent\skills")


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
            "你是一个通用智能体。引用任何链接前必须真正用工具抓取或核实过，"
            "不得编造 URL。"
        ),
    )
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    host = PluginHost(ctx)
    host.mount(SkillTools(SKILLS_DIR / "cctv-news-digest"))
    host.mount(WebTools())
    print(f"装载插件: {host.mounted}")

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    question = (
        "运用 cctv-news-digest 技能：先抓取 https://tv.cctv.com/lm/xwlb/ 列表页，"
        "找到最近一期《新闻联播》的节目页，再抓取节目页，"
        "把这一期节目的条目标题列出来（前 8 条即可）。"
    )
    print(f"\n用户: {question}")
    print(f"assistant: {await agent.run_turn(question)}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    host.unmount_all()
    print(f"\n卸载后插件: {host.mounted}，工具数: {len(registry.schema())}")


if __name__ == "__main__":
    asyncio.run(main())