"""Subagent 插件：委托式子代理（'spawn' 工具形态）。

语义（对齐 dsh subagent 的最小对应）：
- 主 agent 调用 ``subagent(task="...")`` 工具；
- 框架为子任务构造独立的 SessionLog（干净上下文）与独立 Context，
  复用主装配的 llm / system_prompt，并复制一份工具注册表
  （能力共享，状态隔离）；
- 子跑完 run_turn 后，最终回复作为工具结果返回给主 agent；
- 子的注册表里没有 subagent 工具（防无限递归）；
- 主 Context 上的守卫（guards）挂在主 ctx 的事件总线上，不影响子会话
  （隔离档 A：完全隔离）。

会话审计：子会话文件名由母会话 id 派生（``{parent}-sub{n}``），
与母会话放同一 sessions 目录，事件可独立 replay。
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.compaction import Compactor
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
        max_steps: int = 10,
        max_result_chars: int = _MAX_RESULT_CHARS,
    ) -> None:
        self._sessions_dir = Path(sessions_dir)
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._parent_session_id = parent_session_id
        self._max_steps = max_steps
        self._max_result_chars = max_result_chars
        self._counter = itertools.count(1)

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        registry = ctx.get_service("tools")
        # llm / system_prompt 在运行时从母 ctx 现取（惰性）：
        # 它们可能晚于本插件装载，装载顺序不应成为约束
        return registry.register(
            self._spec(),
            self._make_runner(parent_ctx=ctx),
        )

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    def _make_runner(self, parent_ctx) -> Callable[[dict], object]:
        async def run_subagent(args: dict) -> dict:
            task = args.get("task")
            if not isinstance(task, str) or not task.strip():
                raise ValueError("缺少参数 task")

            # 惰性取主装配能力：llm / system_prompt / tools
            llm = parent_ctx.get_service("llm")
            sub_prompt = self._derive_prompt(parent_ctx)

            sub_no = next(self._counter)
            sub_session_id = f"{self._parent_session_id}-sub{sub_no}"
            log = SessionLog(session_id=sub_session_id, logdir_path=str(self._sessions_dir))

            # 能力共享：llm 复用主装配；system_prompt 用子专属身份派生；
            # 工具复制主表（去 subagent）
            sub_ctx = Context()
            sub_ctx.set_service("llm", llm)
            sub_ctx.set_service("system_prompt", sub_prompt)
            child_registry = self._child_registry(parent_ctx)
            if child_registry is not None:
                sub_ctx.set_service("tools", child_registry)
            sub_ctx.set_service("compaction", Compactor(sub_ctx, log))

            agent = Agent(sub_ctx, log, max_steps=self._max_steps)
            logger.info("[subagent] 派生 {}：{}", sub_session_id, task[:80])
            try:
                answer = await agent.run_turn(task)
            except Exception as exc:
                logger.exception("[subagent] 子任务 {} 失败", sub_session_id)
                return {
                    "subagent": sub_session_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                sub_ctx.unload_all()

            truncated = len(answer) > self._max_result_chars
            if truncated:
                answer = answer[: self._max_result_chars] + "\n…[子代理回复已截断]"
            return {
                "subagent": sub_session_id,
                "ok": True,
                "answer": answer,
                "truncated": truncated,
            }

        return run_subagent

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
        # 作用域化派生：复制工具与超时，剔除 subagent 防递归，状态与主表隔离。
        return parent_registry.scoped(_StandaloneCtx(), exclude=("subagent",))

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
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "给子代理的完整任务描述（它看不到本对话，信息要写全）",
                    },
                },
                "required": ["task"],
            },
        )