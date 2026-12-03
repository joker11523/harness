"""Subagent 插件：委托式子代理（'spawn' 工具形态）。

语义（对齐 dsh subagent 的最小对应）：
- 主 agent 调用 ``subagent(task="...", mode="sync"|"async")`` 工具；
- 框架为子任务构造独立的 SessionLog（干净上下文）与独立 Context，
  复用主装配的 llm，system_prompt 按 A1 派生子专属身份，并复制一份
  工具注册表（能力共享，状态隔离）；
- **sync**（默认）：子跑完 run_turn 后，最终回复作为工具结果返回；
- **async**（E1）：``asyncio.create_task`` 后台派发，工具立即返回
  ``{agent_id, status: running}``；完成后向母会话日志回写一条
  ``UserMessage(source="subagent-notice")`` 作为完成通知，
  下一个 step 模型自然看到；
- ``subagent_send(to, message)``：向已完成的子代理追加一轮对话
  （对齐 Claude Code 的 SendMessage）；运行中的子代理拒绝接收；
- 子的注册表里没有 subagent 工具（防无限递归）；

会话审计：子会话 id 由母会话 id 派生（``{parent}-sub{n}``），
事件可独立 replay；async 完成通知也会以 source 标记进母日志。
"""
from __future__ import annotations

import asyncio
import itertools
import subprocess
from pathlib import Path
from typing import Callable, Iterable

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.compaction import Compactor
from agent_framework.events import UserMessage
from agent_framework.log import logger
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolSpec, ToolRegistry

_MAX_RESULT_CHARS = 8_000

# A1 子代理独立身份（对齐 Claude Code 的身份变体设计）：
# 子代理与主代理不是同一个"人"——它只拿到一段任务描述，
# 用独立身份开场，避免继承主代理的人格/职责表述。
SUBAGENT_IDENTITY = (
    "你是子代理：你只拿到一段任务描述，看不到母会话的任何上下文。"
    "完成后用一段紧凑的汇报作答——事实优先，若失败请在第一句话说明。"
)

# E1 异步派发的返回文案（对齐 Claude Code Task 工具的纪律要求）
_ASYNC_NOTICE = (
    "子代理已在后台启动。在完成通知到来之前：不要预测或汇报它的结果，"
    "不要读取它的会话日志文件（会撑爆上下文），不要重复它的工作"
    "（避免操作同样的文件/主题）。完成后系统会自动回写通知。"
    "需要追加指示时用 subagent_send。"
)


class _StandaloneCtx:
    """子注册表用的 ctx 占位：effect 直接返回 disposer，不挂任何栈。

    子注册表随子会话销毁（子 Agent 用完即弃），不需要接入
    任何 Context 的 LIFO 卸载链。
    """

    def effect(self, dispose_fn):
        return dispose_fn


class SubagentTools:
    """subagent 工具插件：把"再起一个 agent 干活"变成一个工具。"""

    name = "subagent_tools"
    version = "0.1.0"

    def __init__(
        self,
        *,
        sessions_dir: str | Path,
        parent_session_id: str,
        max_steps: int = 20,
        max_result_chars: int = _MAX_RESULT_CHARS,
        git_root: str | Path | None = None,
        workspace_rebuilder: "Callable[[Path], Iterable] | None" = None,
    ) -> None:
        self._sessions_dir = Path(sessions_dir)
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._parent_session_id = parent_session_id
        self._max_steps = max_steps
        self._max_result_chars = max_result_chars
        # E2 worktree 隔离：git 仓库根 + 目录型插件重建器（由装配方注入，
        # 内核不认识具体插件；不传则 worktree 模式不可用）
        self._git_root = Path(git_root).resolve() if git_root else None
        self._workspace_rebuilder = workspace_rebuilder
        self._counter = itertools.count(1)
        # E1：后台子代理登记（async 派发 / send 追加对话 / dispose 取消）
        self._agents: dict[str, dict] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        # 收尾挂起用：每完成一个后台子代理 set 一次的"有变化"信号
        self._changed: asyncio.Event | None = None

    # ------------------------------------------------------------------
    # 收尾挂起（agent_loop 消费面）
    # ------------------------------------------------------------------

    def pending_ids(self) -> list[str]:
        """仍在运行的后台子代理 id 列表（空 = 没有要等的）。"""
        return [
            agent_id for agent_id, entry in self._agents.items() if not entry["done"]
        ]

    async def wait_for_one(self) -> None:
        """挂起直到至少一个后台子代理完成（用于逐次消费完成通知）。

        无 pending 时瞬时返回；挂在插件实例本身的 Event 上——母 turn 与子任务
        必须处于同一事件循环（真实 CLI 即如此）。
        """
        if self._changed is None:
            self._changed = asyncio.Event()
        while self.pending_ids():
            await self._changed.wait()
            self._changed.clear()

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        registry = ctx.get_service("tools")
        # llm / system_prompt / session_log 在运行时从母 ctx 现取（惰性）：
        # 它们可能晚于本插件装载，装载顺序不应成为约束
        disposers = [
            registry.register(self._spec(), self._make_runner(parent_ctx=ctx)),
            registry.register(self._send_spec(), self._make_sender(parent_ctx=ctx)),
        ]
        # 注册为服务：agent_loop 收尾时查询"是否有后台子代理"，有则挂起等通知
        # （而不是让母 turn 结束、通知永远等不到下一次用户输入）。
        ctx.set_service("subagents", self)

        def dispose() -> None:
            # E1：卸载时取消仍在运行的后台子代理，避免孤儿任务
            for task in list(self._tasks.values()):
                if not task.done():
                    task.cancel()
            self._tasks.clear()
            self._agents.clear()
            for d in reversed(disposers):
                d()

        return dispose

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    def _make_runner(self, parent_ctx) -> Callable[[dict], object]:
        async def run_subagent(args: dict) -> dict:
            task = args.get("task")
            if not isinstance(task, str) or not task.strip():
                raise ValueError("缺少参数 task")
            mode = args.get("mode") or "sync"
            if mode not in ("sync", "async"):
                raise ValueError(f"mode 只支持 sync/async，收到 {mode!r}")
            isolation = args.get("isolation") or "none"
            if isolation not in ("none", "worktree"):
                raise ValueError(f"isolation 只支持 none/worktree，收到 {isolation!r}")

            agent_id, sub_ctx, log, agent = self._spawn(parent_ctx, isolation)

            if mode == "async":
                # E1 异步：后台派发，工具立即返回
                self._agents[agent_id] = {
                    "agent": agent, "log": log, "done": False, "answer": None,
                }
                self._tasks[agent_id] = asyncio.create_task(
                    self._run_async(parent_ctx, agent_id, agent, task, sub_ctx)
                )
                return {
                    "agent_id": agent_id,
                    "status": "running",
                    "session_id": agent_id,
                    "notice": _ASYNC_NOTICE,
                }

            # sync（现状语义）：跑完再返回
            logger.info("[subagent] 派生 {}：{}", agent_id, task[:80])
            try:
                answer = await agent.run_turn(task)
            except Exception as exc:
                logger.exception("[subagent] 子任务 {} 失败", agent_id)
                return {
                    "subagent": agent_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                sub_ctx.unload_all()

            truncated = len(answer) > self._max_result_chars
            if truncated:
                answer = answer[: self._max_result_chars] + "\n…[子代理回复已截断]"
            return {
                "subagent": agent_id,
                "ok": True,
                "answer": answer,
                "truncated": truncated,
            }

        return run_subagent

    def _make_sender(self, parent_ctx) -> Callable[[dict], object]:
        """E1 subagent_send：向已完成的子代理追加一轮对话（SendMessage 对应物）。"""

        async def send_message(args: dict) -> dict:
            target = args.get("to")
            message = args.get("message")
            if not isinstance(target, str) or not target.strip():
                raise ValueError("缺少参数 to（agent_id）")
            if not isinstance(message, str) or not message.strip():
                raise ValueError("缺少参数 message")

            entry = self._agents.get(target)
            if entry is None:
                raise ValueError(f"未知子代理 {target}（可用的：{sorted(self._agents) or '无'}）")
            if not entry["done"]:
                raise ValueError(
                    f"子代理 {target} 仍在运行，请等待完成通知后再发消息"
                )

            answer = await entry["agent"].run_turn(message)
            truncated = len(answer) > self._max_result_chars
            if truncated:
                answer = answer[: self._max_result_chars] + "\n…[子代理回复已截断]"
            return {
                "agent_id": target,
                "ok": True,
                "answer": answer,
                "truncated": truncated,
            }

        return send_message

    async def _run_async(self, parent_ctx, agent_id, agent, task, sub_ctx) -> None:
        """E1 后台执行体：跑完回写完成通知到母日志。"""
        logger.info("[subagent] 后台派生 {}：{}", agent_id, task[:80])
        answer: str | None = None
        try:
            answer = await agent.run_turn(task)
        except asyncio.CancelledError:
            logger.warning("[subagent] 后台任务 {} 被取消", agent_id)
            raise
        except Exception as exc:
            logger.exception("[subagent] 后台子任务 {} 失败", agent_id)
            notice = f"[子代理 {agent_id} 失败]\n{type(exc).__name__}: {exc}"
        else:
            notice = f"[子代理 {agent_id} 已完成]\n{(answer or '')[:800]}"
        finally:
            entry = self._agents.get(agent_id)
            if entry is not None:
                entry["done"] = True
                entry["answer"] = answer
            sub_ctx.unload_all()
            # 唤醒可能在 run_turn 收尾处挂起的主代理
            if self._changed is not None:
                self._changed.set()

        parent_log = parent_ctx.get_optional_service("session_log")
        if parent_log is None:
            logger.warning(
                "[subagent] {} 的完成通知无处回写（母 ctx 无 session_log 服务），仅广播事件", agent_id,
            )
        else:
            parent_log.append(UserMessage(
                session_id=parent_log.session_id,
                content=notice,
                source="subagent-notice",
            ))
        await parent_ctx.emit("subagent/completed", {
            "agent_id": agent_id,
            "ok": answer is not None,
            "answer": answer,
        })

    def _spawn(self, parent_ctx, isolation: str = "none") -> tuple[str, Context, SessionLog, Agent]:
        """构造一个子代理（干净上下文）；sync/async 共用。

        isolation="worktree"（E2）：先 git worktree add 独立目录，
        子表不复用母表（工具闭包的 workspace root 指向母目录，复制无意义），
        而是用 workspace_rebuilder 在子 ctx 上重建目录型插件。
        产物（worktree 目录与分支）保留不自动删除——删除是破坏性动作，
        由调用方确认后手动清理或合并。
        """
        llm = parent_ctx.get_service("llm")
        sub_prompt = self._derive_prompt(parent_ctx)

        sub_no = next(self._counter)
        agent_id = f"{self._parent_session_id}-sub{sub_no}"
        log = SessionLog(session_id=agent_id, logdir_path=str(self._sessions_dir))

        sub_ctx = Context()
        sub_ctx.set_service("llm", llm)
        sub_ctx.set_service("system_prompt", sub_prompt)
        sub_ctx.set_service("compaction", Compactor(sub_ctx, log))

        if isolation == "worktree":
            worktree_dir = self._make_worktree(agent_id)
            child_registry = ToolRegistry(_StandaloneCtx())
            # 先注册子表，再跑重建器（插件 setup 内部会 get_service("tools")）
            sub_ctx.set_service("tools", child_registry)
            for plugin in self._workspace_rebuilder(worktree_dir):
                plugin.setup(sub_ctx)
        else:
            child_registry = self._child_registry(parent_ctx)
            if child_registry is not None:
                sub_ctx.set_service("tools", child_registry)

        agent = Agent(sub_ctx, log, max_steps=self._max_steps)
        return agent_id, sub_ctx, log, agent

    def _make_worktree(self, agent_id: str) -> Path:
        """git worktree add 独立目录 + 分支；返回 worktree 路径。"""
        if self._git_root is None:
            raise ValueError("worktree 隔离需要 SubagentTools(git_root=<仓库根>)")
        if self._workspace_rebuilder is None:
            raise ValueError(
                "worktree 隔离需要 workspace_rebuilder（给定目录 → 目录型插件列表，"
                "由装配方注入，如 lambda d: [FsTools(d), ShellTools(d)]）"
            )

        worktree_dir = self._sessions_dir.parent / "worktrees" / agent_id
        if worktree_dir.exists():
            raise ValueError(f"worktree 目录已存在：{worktree_dir}")
        branch = f"wt/{agent_id}"

        result = subprocess.run(
            ["git", "-C", str(self._git_root),
             "worktree", "add", "-b", branch, str(worktree_dir)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"git worktree add 失败（分支 {branch}）：{result.stderr.strip()[:300]}"
            )
        logger.info("[subagent] worktree 就绪：{}（分支 {}）", worktree_dir, branch)
        return worktree_dir

    @staticmethod
    def _derive_prompt(parent_ctx) -> SystemPromptProvider:
        """A1：子代理独立身份派生 system_prompt。

        - 继承母 provider 的**固定段**（结果汇报准则等"适用于全体 agent"的内容）；
        - 不继承身份段（那是主代理的人格）；
        - 不继承运行时上下文段（母会话的记忆召回不应泄漏给子代理）；
        - 母 provider 不是 SystemPromptProvider（自定义实现）时，
          退化为纯身份 provider（不 crash，行为确定）。
        """
        base = parent_ctx.get_optional_service("system_prompt")
        if isinstance(base, SystemPromptProvider):
            prompt = SystemPromptProvider(*base.fixed_sections())
        else:
            prompt = SystemPromptProvider()
        prompt.set_identity(SUBAGENT_IDENTITY)
        return prompt

    @staticmethod
    def _child_registry(parent_ctx) -> ToolRegistry | None:
        """复制主注册表（排除 subagent 工具，防递归）。

        子表独立注册：子会话内注册/卸载不反写主表。
        """
        parent_registry = parent_ctx.get_optional_service("tools")
        if parent_registry is None:
            return None
        # 作用域化派生：复制工具与超时，剔除 subagent/subagent_send 防递归与消息混乱，
        # 状态与主表隔离。
        return parent_registry.scoped(_StandaloneCtx(), exclude=("subagent", "subagent_send"))

    # ------------------------------------------------------------------
    # 工具声明
    # ------------------------------------------------------------------

    @staticmethod
    def _spec() -> ToolSpec:
        return ToolSpec(
            name="subagent",
            description=(
                "派生一个子代理完成独立任务（子代理拥有全套工具但不继承本对话上下文）。"
                "适合：需要大量探索/独立搜索、希望结果压缩成一段汇报的场景。"
                "task 里要写清楚目标、可用信息与期望产出格式。"
                "mode=sync（默认）等待结果直接返回；mode=async 后台执行立即返回 agent_id，"
                "完成后系统自动回写通知——通知到来前不要预测结果、不要读子会话日志、"
                "不要重复它的工作。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "给子代理的完整任务描述（它看不到本对话，信息要写全）",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["sync", "async"],
                        "description": "sync=等待结果（默认）；async=后台执行，立即返回 agent_id",
                    },
                    "isolation": {
                        "type": "string",
                        "enum": ["none", "worktree"],
                        "description": (
                            "none=默认，与母代理共享工具与 workspace；"
                            "worktree=git worktree 独立目录+分支，并行写同一仓库时必选，"
                            "产物保留在 worktree 分支上不自动删除"
                        ),
                    },
                },
                "required": ["task"],
            },
        )

    @staticmethod
    def _send_spec() -> ToolSpec:
        return ToolSpec(
            name="subagent_send",
            description=(
                "向一个已完成的异步子代理追加一轮对话（to 为 subagent 工具返回的 agent_id）。"
                "运行中的子代理不能接收消息——请等待完成通知。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "目标子代理的 agent_id"},
                    "message": {"type": "string", "description": "追加给它的消息/新指示"},
                },
                "required": ["to", "message"],
            },
        )