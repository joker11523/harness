"""记忆插件：把任意 MemoryBackend 接进 agent 生命周期。

接入点（全部来自既有框架事件，内核零改动）：
1. ``turn/started``  → recall(用户输入) → 命中结果写入 system prompt 的
   运行时上下文段（``set_context_section``），下轮覆盖。
2. ``turn/finished`` → 把 (user_input, final_text) 沉淀进后端（remember）。
3. 工具 ``memory_search`` → 模型显式深挖记忆（比自动召回的 top_k 更大）。

后端可替换：JsonlMemory（内置）/ CogneeBackend / MemoryCoreBackend
—— 只要满足 MemoryBackend 协议，本插件代码零改动。
"""
from __future__ import annotations

from typing import Any, Callable

from agent_framework.log import logger
from agent_framework.memory.backend import MemoryBackend
from agent_framework.tools import ToolSpec


class MemoryPlugin:
    """装配记忆后端到 agent 生命周期。"""

    name = "memory"
    version = "0.1.0"

    def __init__(
        self,
        backend: MemoryBackend,
        *,
        auto_remember: bool = True,
        auto_recall: bool = True,
        recall_top_k: int = 3,
        memory_label: str = "记忆",
        max_context_chars: int = 40_000,
    ) -> None:
        self._backend = backend
        self._auto_remember = auto_remember
        self._auto_recall = auto_recall
        self._recall_top_k = recall_top_k
        self._label = memory_label
        self._max_context_chars = max_context_chars
        self._ctx = None

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        self._ctx = ctx
        disposers: list[Callable[[], None]] = []

        disposers.append(ctx.on("turn/started", self._on_turn_started))
        disposers.append(ctx.on("turn/finished", self._on_turn_finished))

        registry = ctx.get_service("tools") if _has_service(ctx, "tools") else None
        if registry is not None:
            disposers.append(registry.register(self._memory_search_tool(), self._memory_search))

        def dispose() -> None:
            for d in reversed(disposers):
                d()

        return dispose

    # ------------------------------------------------------------------
    # 事件处理
    # ------------------------------------------------------------------

    async def _on_turn_started(self, payload: dict) -> None:
        """开轮召回：相关记忆写入 system prompt 运行时上下文段。"""
        if not self._auto_recall:
            return
        user_input = payload.get("user_input") or ""
        if not user_input.strip():
            return
        try:
            hits = await self._backend.recall(user_input, top_k=self._recall_top_k)
        except Exception:
            logger.exception("记忆召回失败（不影响本轮继续）")
            return
        if not hits:
            return
        hits = self._order_hits(hits)   # C2：always_load > gotcha/rationale > 按 score
        lines = [f"## 相关{self._label}（自动召回，仅供参考）"]
        # C1 体积预算：按预算截断（hits 已按相关度排序，保高相关），
        # 超限告警 + 显式说明，绝不静默丢弃
        budget = max(int(self._max_context_chars), 0)
        used = len(lines[0])
        dropped = 0
        for hit in hits:
            line = f"- {hit['text']}"
            if used + len(line) + 1 > budget:
                dropped += 1
                continue
            lines.append(line)
            used += len(line) + 1
        if dropped:
            lines.append(
                f"（另有 {dropped} 条因超过注入预算未展示，可用 memory_search 工具查询）"
            )
            logger.warning(
                "[memory] 召回注入超预算：{dropped} 条被截断（预算 {budget} 字符）",
                dropped=dropped, budget=budget,
            )
        _set_context_section(self, lines)

    async def _on_turn_finished(self, payload: dict) -> None:
        """闭轮沉淀：本轮问答对存进后端。"""
        if not self._auto_remember:
            return
        user_input = (payload.get("user_input") or "").strip()
        final_text = (payload.get("final_text") or "").strip()
        if not user_input:
            return
        entry = f"用户: {user_input}" + (f"\n助手: {final_text}" if final_text else "")
        metadata = {
            "turn_id": payload.get("turn_id"),
            "kind": "turn",
        }
        try:
            await self._backend.remember(entry, metadata)
        except Exception:
            logger.exception("记忆沉淀失败（不影响本轮结果）")

    async def add_rule(self, text: str) -> None:
        """C2：沉淀一条"永不落下"的规则（kind=gotcha, always_load=True）。

        对齐 Claude Code 的 "never move a never-do-X rule into lazy loading"：
        这类条目每次召回无条件置顶，不依赖相似度命中。
        """
        await self._backend.remember(text, {"kind": "gotcha", "always_load": True})

    # ------------------------------------------------------------------
    # memory_search 工具
    # ------------------------------------------------------------------

    async def _memory_search(self, args: dict) -> dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return {"error": "缺少参数 query", "is_error": True}
        top_k = args.get("top_k", 10)
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            top_k = 10
        top_k = max(1, min(top_k, 50))
        hits = await self._backend.recall(query, top_k=top_k)
        return {"query": query, "hits": hits, "count": len(hits)}

    @staticmethod
    def _order_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """C2 排序：不可推导的隐性知识优先。

        always_load（安全规则）> gotcha/rationale（不可从代码推导）> 其他（fact/
        turn 类可推导或可重得，靠相关性竞争）。
        无论后端是否已做同样排序，这里统一兑底（memory_core 等远端后端
        不感知 always_load）。
        """
        def rank(hit: dict[str, Any]):
            metadata = hit.get("metadata") or {}
            score = float(hit.get("score") or 0.0)
            if metadata.get("always_load"):
                return (0, 0.0)
            if metadata.get("kind") in ("gotcha", "rationale"):
                return (1, -score)
            return (2, -score)

        return sorted(hits, key=rank)

    def _memory_search_tool(self) -> ToolSpec:
        return ToolSpec(
            name="memory_search",
            description="搜索长期记忆（跨会话）。需要回看之前聊过什么、用户偏好、历史决策时使用。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                    "top_k": {"type": "integer", "description": "返回条数（1-50，默认 10）"},
                },
                "required": ["query"],
            },
        )


# ---------------------------------------------------------------------------
# 辅助（避免硬依赖具体 service/getter 形态，保持插件对 ctx 的最小假设）
# ---------------------------------------------------------------------------

def _has_service(ctx, name: str) -> bool:
    try:
        ctx.get_service(name)
        return True
    except Exception:
        return False


def _set_context_section(plugin: "MemoryPlugin", lines: list[str]) -> None:
    """尽力写入 system prompt 上下文段；没有该服务则跳过（不影响运行）。"""
    try:
        provider = plugin._ctx.get_service("system_prompt")
        provider.set_context_section("\n".join(lines))
    except Exception:
        logger.warning("system_prompt 服务不可用，记忆召回结果未注入提示词")