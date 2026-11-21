"""compaction 演示：多轮对话超阈值后自动压缩，投影保持窗口内。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_compaction_agent.py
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
from agent_framework.compaction import Compactor
from agent_framework.llm.openai_compat import OpenAICompatProvider
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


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
    ctx.set_service("system_prompt", SystemPromptProvider("你是一个通用智能体，请简短回答。"))
    ctx.set_service("tools", ToolRegistry(ctx))

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    # 故意调低阈值演示：3000 字符即触发压缩
    ctx.set_service("compaction", Compactor(ctx, log, max_chars=3000, keep_turns=2))
    agent = Agent(ctx, log)

    questions = [
        "你好，我叫张三，是一名电力系统的工程师，今天想请你帮忙。",
        "我们团队在做一个配网巡检机器人项目，记住这个背景。",
        "巡检机器人用的是 ROS2，配了 3 个摄像头和 1 个激光雷达。",
        "机器人每天巡检 4 次，每次大约 2 小时，主要看设备外观和温度。",
        "最近遇到的问题是电池续航不够，2 小时会掉电 30%。",
        "我的名字是什么？我做什么工作？我们在做什么项目？机器人的传感器配置和续航问题是什么？",
    ]
    for i, q in enumerate(questions, 1):
        answer = await agent.run_turn(q)
        compacted = [e for e in log.events() if e.type == "context/compacted"]
        marker = f" [已压缩 {len(compacted)} 次]" if compacted else ""
        print(f"[{i}] 用户: {q[:30]}…{marker}")
        print(f"    助手: {answer[:60]}")

    print("\n--- 最后一次投影的消息结构 ---")
    for m in agent.project_messages():
        role = m["role"]
        content = str(m.get("content") or "")[:50].replace("\n", " ")
        print(f"  [{role}] {content}")

    events = log.events()
    print(f"\n事件总数: {len(events)}（日志全部保留，append-only）")
    compacted = [e for e in events if e.type == "context/compacted"]
    if compacted:
        print(f"压缩事件: {len(compacted)} 个，摘要示例：\n{compacted[0].summary[:300]}")


if __name__ == "__main__":
    asyncio.run(main())