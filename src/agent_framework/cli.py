"""CLI / REPL：deepseek-harness-python 的交互入口。

用法（PowerShell，项目根目录）：
    $env:LLM_API_KEY = "your_api_key_here"
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe -m agent_framework.cli

    # 常用参数
    ... -m agent_framework.cli --prompt "你好"          # headless：跑一轮就退出
    ... -m agent_framework.cli --session s-12345        # 接续指定会话（REPL）
    ... -m agent_framework.cli --workspace ./workspace  # 指定 fs/shell 工作区
    ... -m agent_framework.cli --no-skills              # 不装载技能
    ... -m agent_framework.cli --plain                  # 关闭流式逐字打印

REPL 内置命令（以 / 开头的输入）：
    /help          命令帮助
    /tools         列出当前装载的工具
    /plugins       列出当前装载的插件
    /events        打印当前会话的事件序列（审计）
    /sessions      列出历史会话文件
    /clear         开新会话（清上下文，日志另起文件）
    /exit          退出（也可 Ctrl+C / Ctrl+D）
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.compaction import Compactor
from agent_framework.guards import ToolGuards
from agent_framework.llm.base import TextDelta
from agent_framework.llm.openai_compat import OpenAICompatProvider
from agent_framework.log import logger
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.shell_tools import ShellTools
from agent_framework.plugins.skill_tools import SkillTools
from agent_framework.session_log import SessionLog
from agent_framework.subagent import SubagentTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

DEFAULT_SKILLS_DIR = r"C:\Users\dell\.config\TeleAgent\skills"


# ---------------------------------------------------------------------------
# 装配：一次把服务与插件装好
# ---------------------------------------------------------------------------

class App:
    """组合根：Context + 服务 + 插件宿主 + 会话。"""

    def __init__(
        self,
        *,
        workspace: Path,
        sessions_dir: Path,
        skills_dir: Path | None,
        api_key: str,
        base_url: str,
        model: str,
    ) -> None:
        self.ctx = Context()
        ctx = self.ctx

        ctx.set_service(
            "llm",
            OpenAICompatProvider(model_name=model, base_url=base_url, api_key=api_key),
        )
        sections = [
            "你是一个通用智能体（deepseek-harness-python），可以读写文件、执行命令、联网搜索。",
            "用户不在意你的内部实现，直接完成任务并简短汇报。",
        ]
        if skills_dir:
            sections.append("需要方法指导时可查阅技能（list_skills）。")
        ctx.set_service("system_prompt", SystemPromptProvider(*sections))

        self.registry = ToolRegistry(ctx)
        ctx.set_service("tools", self.registry)
        self.host = PluginHost(ctx)

        self.host.mount(FsTools(workspace))
        self.host.mount(ShellTools(workspace))
        self.host.mount(WebTools())
        self.host.mount(ToolGuards({"run_command": "allow"}, audit=False))
        if skills_dir and Path(skills_dir).is_dir():
            self.host.mount(SkillTools(skills_dir))
        self.session_log: SessionLog | None = None
        self.agent: Agent | None = None
        self.sessions_dir = sessions_dir

    def new_session(self, session_id: str | None = None) -> None:
        from time import time
        sid = session_id or f"S{int(time())}"
        self.session_log = SessionLog(session_id=sid, logdir_path=str(self.sessions_dir))
        # 持久化服务由 Agent 每次 run_turn 开场自行调用（可选服务语义）
        self.ctx.set_service("compaction", Compactor(self.ctx, self.session_log))
        # subagent 以当前会话为母
        self._mount_subagent(sid)
        self.agent = Agent(self.ctx, self.session_log)

    def _mount_subagent(self, sid: str) -> None:
        if "subagent_tools" in self.host:
            self.host.unmount("subagent_tools")
        self.host.mount(
            SubagentTools(sessions_dir=self.sessions_dir, parent_session_id=sid)
        )

    def resume_session(self, session_id: str) -> None:
        self.session_log = SessionLog(session_id=session_id, logdir_path=str(self.sessions_dir))
        events = self.session_log.replay()
        self.ctx.set_service("compaction", Compactor(self.ctx, self.session_log))
        self._mount_subagent(session_id)
        self.agent = Agent(self.ctx, self.session_log)
        return events

    # ------------------------------------------------------------------
    # REPL 命令
    # ------------------------------------------------------------------

    def cmd_tools(self) -> str:
        schemas = self.registry.schema()
        return f"工具数: {len(schemas)}\n" + "\n".join(
            f"  - {t['function']['name']}" for t in schemas
        )

    def cmd_plugins(self) -> str:
        mounted = self.host.mounted
        return f"插件数: {len(mounted)}\n" + "\n".join(f"  - {n}" for n in mounted)

    def cmd_events(self) -> str:
        assert self.session_log is not None
        lines = [f"{e.seq:>3} {e.type} {getattr(e, 'tool_name', '')}".rstrip() for e in self.session_log.events()]
        return f"事件数: {len(lines)}\n" + "\n".join(lines)

    def cmd_sessions(self) -> str:
        items = sorted(self.sessions_dir.glob("*.jsonl"))
        if not items:
            return "（无历史会话）"
        return "历史会话:\n" + "\n".join(f"  - {p.stem}" for p in items)

    async def shutdown(self) -> None:
        """卸载插件（含异步 disposer），最后关 Context。"""
        await self.host.aunmount_all()
        self.ctx.unload_all()


async def run_once(app: App, prompt: str, plain: bool) -> str:
    """headless：一轮问答后返回。"""
    app.new_session()
    assert app.agent is not None

    if plain:
        return await app.agent.run_turn(prompt)

    async def on_stream(chunk):
        if getattr(chunk, "type", "") == "text":
            print(chunk.text, end="", flush=True)

    disposer = app.ctx.on("assistant/stream", on_stream)
    try:
        answer = await app.agent.run_turn(prompt)
    finally:
        disposer()
    print()  # 流结束后换行
    return answer


def _welcome(app: App) -> str:
    sid = app.session_log.session_id if app.session_log else "-"
    return (
        f"deepseek-harness-python REPL | 会话: {sid} | 工具: {len(app.registry.schema())} | 插件: {len(app.host.mounted)}\n"
        f"输入 /help 查看命令；/exit 退出"
    )


async def repl(app: App, plain: bool, session_id: str | None) -> None:
    if session_id:
        events = app.resume_session(session_id)
        print(f"已恢复会话 {session_id}（{len(events)} 个事件）")
    else:
        app.new_session()
    print(_welcome(app))

    stream_disposer = None
    if not plain:
        async def on_stream(chunk):
            if getattr(chunk, "type", "") == "text":
                print(chunk.text, end="", flush=True)
        stream_disposer = app.ctx.on("assistant/stream", on_stream)

    commands = {
        "/help": lambda: _HELP,
        "/tools": app.cmd_tools,
        "/plugins": app.cmd_plugins,
        "/events": app.cmd_events,
        "/sessions": app.cmd_sessions,
    }

    while True:
        try:
            line = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            print("再见。")
            break
        if line == "/clear":
            app.new_session()
            print(f"新会话: {app.session_log.session_id}")
            continue
        if line in commands:
            print(commands[line]())
            continue
        if line.startswith("/"):
            print(f"未知命令 {line}（/help 查看）")
            continue

        assert app.agent is not None
        try:
            if plain:
                answer = await app.agent.run_turn(line)
                print(f"助手> {answer}")
            else:
                print()              # 提示词行后换行，流式正文直接打
                await app.agent.run_turn(line)
                print()              # 流结束后换行
        except Exception as exc:
            logger.exception("turn 失败")
            print(f"[出错] {type(exc).__name__}: {exc}")

    if stream_disposer is not None:
        stream_disposer()
    await app.shutdown()


_HELP = """可用命令:
  /help      显示本帮助
  /tools     列出装载的工具
  /plugins   列出装载的插件
  /events    查看当前会话事件序列（审计）
  /sessions  列出历史会话
  /clear     开新会话
  /exit      退出"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # src/agent_framework/cli.py → 项目根 = parents[2]（agent_framework, src, root）
    root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        prog="agent_framework",
        description="deepseek-harness-python CLI / REPL",
    )
    parser.add_argument("--prompt", help="headless 模式：跑一轮即退出")
    parser.add_argument("--session", help="REPL 模式下恢复指定会话 id")
    parser.add_argument("--workspace", default=str(root / "workspace"), help="fs/shell 工作区")
    parser.add_argument("--sessions", default=str(root / "sessions"), help="会话日志目录")
    parser.add_argument("--skills", default=DEFAULT_SKILLS_DIR, help="技能目录（'none' 关闭）")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "chat-lite"))
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10000/v1"))
    parser.add_argument("--plain", action="store_true", help="关闭流式逐字打印")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("缺少 key：请先设置环境变量 LLM_API_KEY")
        sys.exit(2)

    skills_dir = None if args.skills.lower() in ("none", "") else Path(args.skills)
    app = App(
        workspace=Path(args.workspace),
        sessions_dir=Path(args.sessions),
        skills_dir=skills_dir,
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
    )

    if args.prompt:
        answer = asyncio.run(run_once(app, args.prompt, plain=args.plain))
        if args.plain:
            print(answer)
        asyncio.run(app.shutdown())
        return

    asyncio.run(repl(app, plain=args.plain, session_id=args.session))


if __name__ == "__main__":
    main()