"""工具守卫：挂在 ``tools/pre-execute`` / ``tools/post-execute`` 瀑布线上的策略层。

契约（与 agent_loop 的对接约定）：
- pre-execute payload: ``{call_id, tool_name, args}``
    放行 → ``await next_fn(payload)``（可传入改写后的 payload 以改写参数）
    拒绝 → 不调 next，返回**字符串原因**（Agent 会转成 is_error 结果回灌给模型）
- post-execute payload: ``{call_id, tool_name, args, result, is_error}``
    放行 → ``await next_fn(payload)``（可改写 result / is_error）
    不调 next → Agent 忽略本次改写，保留原结果

规则表（构造参数 rules）：
    {"read_file": "allow",          # 显式放行
     "run_command": "deny",         # 显式拒绝
     "write_file": approve_cb}      # 审批回调：返回 True 放行，返回字符串作拒绝原因；
                                    # 可以是 async 函数
未在表中出现的工具默认放行（最小惊讶原则）。

用法：
    guards = ToolGuards({"write_file": approve_cb}, audit=True)
    dispose = guards.setup(ctx)
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Mapping

from agent_framework.log import logger

PRE_EXECUTE = "tools/pre-execute"
POST_EXECUTE = "tools/post-execute"

# "allow" | "deny" | 审批回调（接收 pre payload，返回 True / 拒绝原因字符串）
Rule = str | Callable[[dict], Any]


class ToolGuards:
    """工具守卫插件：按规则表对工具调用做放行/拒绝/审批，并可选审计。"""

    name = "tool_guards"
    version = "0.1.0"

    def __init__(
        self,
        rules: Mapping[str, Rule] | None = None,
        *,
        audit: bool = True,
    ) -> None:
        self._rules: dict[str, Rule] = dict(rules or {})
        self._audit = audit
        self._ctx = None

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        self._ctx = ctx
        disposers = [
            ctx.on(PRE_EXECUTE, self._pre_execute),
            ctx.on(POST_EXECUTE, self._post_execute),
        ]

        def dispose() -> None:
            for disposer in reversed(disposers):  # LIFO
                disposer()

        return dispose

    # ------------------------------------------------------------------
    # 瀑布 handler
    # ------------------------------------------------------------------

    async def _pre_execute(self, payload: dict, next_fn):
        tool_name = payload.get("tool_name")
        rule = self._rules.get(tool_name)

        if rule is None or rule == "allow":
            return await next_fn(payload)

        if rule == "deny":
            logger.warning("[guard] 拒绝工具 {!r}（策略 deny）", tool_name)
            return f"tool '{tool_name}' 被策略禁止"

        # readonly 标记消费（ReadOnlyGuards 等上游插件设置）：
        # 已判定为只读的命令免审批直接放行；显式 deny 在上面已优先拦截，
        # 因此这里不会绕过 deny。
        if payload.get("readonly"):
            logger.debug("[guard] 工具 {!r} 命中只读标记，免审批放行", tool_name)
            return await next_fn(payload)

        # 审批 seam：一次一问；没有审批通道时 fail-closed（默认拒绝）。
        if rule == "ask":
            approver = None
            if self._ctx is not None:
                approver = self._ctx.get_optional_service("approval")
            if approver is None:
                logger.warning("[guard] 工具 {!r} 需要审批但未配置审批通道，默认拒绝", tool_name)
                return f"tool '{tool_name}' 需要审批，但未配置审批通道（默认拒绝）"
            decision = approver(payload)
            if inspect.isawaitable(decision):
                decision = await decision
            if decision is True:
                return await next_fn(payload)
            if isinstance(decision, str) and decision:
                return decision
            return f"tool '{tool_name}' 未获批准"

        # 审批回调：同步或异步均可
        decision = rule(payload)
        if inspect.isawaitable(decision):
            decision = await decision
        if decision is True:
            return await next_fn(payload)
        if isinstance(decision, str) and decision:
            return decision
        return f"tool '{tool_name}' 未获批准"

    async def _post_execute(self, payload: dict, next_fn):
        if self._audit:
            logger.info(
                "[guard] {}({}) -> is_error={} result={!r}",
                payload.get("tool_name"),
                payload.get("call_id"),
                payload.get("is_error"),
                str(payload.get("result"))[:120],
            )
        return await next_fn(payload)