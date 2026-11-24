"""Skill 插件演示：装载真实技能包，让 agent 自己发现并加载技能。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_skill_agent.py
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
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

SKILLS_DIR = Path(r"C:\Users\dell\.config\TeleAgent\skills")
# 多目录合并：SkillTools([dir_a, dir_b])；CLI：--skills "a;b"（分号分隔）
# 运行时热刷新：plugin.refresh()（REPL 里对应 /skills refresh）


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
    provider = SystemPromptProvider("你是一个通用智能体。")
    ctx.set_service("system_prompt", provider)
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    host = PluginHost(ctx)
    skill_plugin = SkillTools(SKILLS_DIR)
    host.mount(skill_plugin)
    print(f"装载插件: {host.mounted}（技能 {len(skill_plugin.skills)} 个）")
    print(f"系统提示中的技能段:\n{provider.build()}\n")

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    question = (
        "请先列出当前可用的技能，然后加载 cctv-news-digest 技能的完整工作流，"
        "用三句话概括它的核心步骤。"
    )
    print(f"用户: {question}")
    print(f"assistant: {await agent.run_turn(question)}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    host.unmount_all()
    print(f"\n卸载后插件: {host.mounted}，工具数: {len(registry.schema())}")
    print(f"卸载后系统提示:\n{provider.build()}")


if __name__ == "__main__":
    asyncio.run(main())