"""守卫演示：run_command 走审批（自动批准，真实场景换成人工确认），
edit_file 被策略禁止。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe examples\\run_guard_agent.py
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
from agent_framework.plugins.shell_tools import ShellTools
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

APPROVALS: list[str] = []


async def approve_command(payload: dict):
    """模拟人工审批：真实 CLI 场景应改成 input() 询问。这里自动批准并留痕。"""
    command = payload.get("args", {}).get("command", "")
    APPROVALS.append(command)
    print(f"  [审批] 收到 run_command 请求: {command!r} -> 批准")
    return True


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
            "你是一个通用智能体，可以读写文件、执行命令。路径用相对 workspace 的相对路径。"
            "工具被拒绝时，如实向用户说明拒绝原因，不要绕过策略。"
        ),
    )
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    workspace = ROOT / "workspace"
    FsTools(workspace).setup(ctx)
    ShellTools(workspace).setup(ctx)

    # 守卫：写文件放行；执行命令需审批；编辑文件被策略禁止
    ToolGuards(
        {
            "write_file": "allow",
            "read_file": "allow",
            "run_command": approve_command,
            "edit_file": "deny",
        },
        audit=True,
    ).setup(ctx)

    session_id = f"S{int(time.time())}"
    log = SessionLog(session_id=session_id, logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    q1 = "创建 scripts/hello.py，内容打印 'Hello'，然后运行它并告诉我输出。"
    print(f"\n[Turn 1] {q1}")
    print(await agent.run_turn(q1))

    q2 = "把 scripts/hello.py 里的 'Hello' 改成 'Hi'，请用 edit_file 完成。"
    print(f"\n[Turn 2] {q2}")
    print(await agent.run_turn(q2))

    print(f"\n审批过的命令: {APPROVALS}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        suffix = ""
        if event.type == "tool/result":
            suffix = f" is_error={event.is_error}"
        print(f"  {event.seq:>2} {event.type} {detail}{suffix}".rstrip())


if __name__ == "__main__":
    asyncio.run(main())